//! Minimal AArch64 emitter and x86-64 basic-block dynarec compiler for ProsceniaWIRE.
//!
//! Calling convention of emitted blocks:
//!   fn(state: *mut JitState, ops: *const JitMemOps) -> u32
//!
//! Fixed callee-saved registers across every emitted block:
//!   X19 = state (*mut JitState)
//!   X20 = ops   (*const JitMemOps)
//!   X21 = rd_tlb (*mut TlbSlot)
//!   X22 = wr_tlb (*mut TlbSlot)
//!   X23 = retired accumulator (u64)
//!   X24 = budget (u64)
//!
//! Scratch GP registers: X0..X15 (X16/X17 reserved for slow-path calls / trampolines).
//! Note: never mutate guest RSP/destination registers/flags before a checked memory
//! read/write succeeds, so `EXIT_FAULT` always leaves `JitState` at exact pre-instruction state.

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic as M, OpKind, Register as R};

use super::{
    JitMemOps, JitState, EXIT_BUDGET, EXIT_CHAIN, EXIT_FALLBACK, EXIT_FAULT, TLB_MASK,
};

// Offsets into #[repr(C)] JitState (verified by const asserts in jit.rs).
const OFF_GPRS: u32 = 0; // [u64; 16] (128 bytes)
const OFF_XMMS: u32 = 128; // [V128Bits; 16] (256 bytes)
const OFF_RIP: u32 = 384;
const OFF_GS_BASE: u32 = 392;
const OFF_FLAGS: u32 = 400; // u8
const OFF_EXIT_TARGET: u32 = 408;
const OFF_FAULT_RIP: u32 = 416;
const OFF_RETIRED: u32 = 424;
const OFF_BUDGET: u32 = 432;
const OFF_MEM_CTX: u32 = 440;

// Offsets into #[repr(C)] JitMemOps.
const OFF_OPS_READ: u32 = 0;
const OFF_OPS_WRITE: u32 = 8;
const OFF_OPS_READ128: u32 = 16;
const OFF_OPS_WRITE128: u32 = 24;
const OFF_OPS_RD_TLB: u32 = 32;
const OFF_OPS_WR_TLB: u32 = 40;

const X_STATE: u32 = 19;
const X_OPS: u32 = 20;
const X_RD_TLB: u32 = 21;
const X_WR_TLB: u32 = 22;
const X_RET: u32 = 23;
const X_BUD: u32 = 24;
const X_ZR: u32 = 31;
const X_SP: u32 = 31;

// Scratch registers
const T0: u32 = 9;
const T1: u32 = 10;
const T2: u32 = 11;
const T3: u32 = 12;
const T4: u32 = 13;
const T5: u32 = 14;
const T6: u32 = 15;

// Flag bit positions in JitState.flags (matches aot.rs rflags_to_flags).
const F_CF: u8 = 1 << 0;
const F_PF: u8 = 1 << 1;
const F_AF: u8 = 1 << 2;
const F_ZF: u8 = 1 << 3;
const F_SF: u8 = 1 << 4;
const F_OF: u8 = 1 << 5;
const F_ALL: u8 = F_CF | F_PF | F_AF | F_ZF | F_SF | F_OF;
const F_NO_CF: u8 = F_ALL & !F_CF;

// AArch64 condition codes.
const CC_EQ: u32 = 0b0000;
const CC_NE: u32 = 0b0001;
const CC_CS: u32 = 0b0010; // HS / unsigned >=
const CC_CC: u32 = 0b0011; // LO / unsigned <
const CC_MI: u32 = 0b0100;
const CC_VS: u32 = 0b0110;
const CC_HI: u32 = 0b1000;

pub(crate) struct CompiledBlockMeta {
    pub(crate) code_words: Vec<u32>,
    pub(crate) end_rip: u64,
}

struct Asm {
    code: Vec<u32>,
}

impl Asm {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(256),
        }
    }
    #[inline]
    fn pos(&self) -> usize {
        self.code.len()
    }
    #[inline]
    fn emit(&mut self, insn: u32) {
        self.code.push(insn);
    }

    // --- Branches & patchers ---
    fn b_placeholder(&mut self) -> usize {
        let idx = self.pos();
        self.emit(0x1400_0000);
        idx
    }
    fn b_cond_placeholder(&mut self, cond: u32) -> usize {
        let idx = self.pos();
        self.emit(0x5400_0000 | (cond & 0xf));
        idx
    }
    fn cbz_placeholder(&mut self, sf: u32, rt: u32) -> usize {
        let idx = self.pos();
        self.emit((sf << 31) | 0x3400_0000 | rt);
        idx
    }
    fn patch_b(&mut self, idx: usize, target: usize) {
        let diff = (target as isize) - (idx as isize);
        debug_assert!((-(1 << 25)..(1 << 25)).contains(&diff));
        let imm26 = (diff as u32) & 0x03ff_ffff;
        self.code[idx] = 0x1400_0000 | imm26;
    }
    fn patch_b_cond(&mut self, idx: usize, target: usize) {
        let diff = (target as isize) - (idx as isize);
        debug_assert!((-(1 << 18)..(1 << 18)).contains(&diff));
        let imm19 = ((diff as u32) & 0x7_ffff) << 5;
        self.code[idx] = (self.code[idx] & 0xff00_001f) | imm19;
    }
    fn patch_cb(&mut self, idx: usize, target: usize) {
        let diff = (target as isize) - (idx as isize);
        debug_assert!((-(1 << 18)..(1 << 18)).contains(&diff));
        let imm19 = ((diff as u32) & 0x7_ffff) << 5;
        self.code[idx] = (self.code[idx] & 0xff00_001f) | imm19;
    }
    fn blr(&mut self, rn: u32) {
        self.emit(0xd63f_0000 | (rn << 5));
    }
    fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }

    // --- Moves & immediates ---
    fn movz(&mut self, sf: u32, rd: u32, imm16: u16, hw: u32) {
        self.emit((sf << 31) | 0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd);
    }
    fn movk(&mut self, sf: u32, rd: u32, imm16: u16, hw: u32) {
        self.emit((sf << 31) | 0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd);
    }
    fn mov_imm64(&mut self, rd: u32, val: u64) {
        let h0 = (val & 0xffff) as u16;
        let h1 = ((val >> 16) & 0xffff) as u16;
        let h2 = ((val >> 32) & 0xffff) as u16;
        let h3 = ((val >> 48) & 0xffff) as u16;
        self.movz(1, rd, h0, 0);
        if h1 != 0 {
            self.movk(1, rd, h1, 1);
        }
        if h2 != 0 {
            self.movk(1, rd, h2, 2);
        }
        if h3 != 0 {
            self.movk(1, rd, h3, 3);
        }
    }
    fn mov_imm32(&mut self, rd: u32, val: u32) {
        let lo = (val & 0xffff) as u16;
        let hi = (val >> 16) as u16;
        self.movz(0, rd, lo, 0);
        if hi != 0 {
            self.movk(0, rd, hi, 1);
        }
    }
    fn mov_reg(&mut self, sf: u32, rd: u32, rm: u32) {
        // ORR rd, XZR, rm
        self.emit((sf << 31) | 0x2a00_03e0 | (rm << 16) | rd);
    }
    fn csel(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
        self.emit((sf << 31) | 0x1a80_0000 | (rm << 16) | (cond << 12) | (rn << 5) | rd);
    }
    fn cset(&mut self, sf: u32, rd: u32, cond: u32) {
        self.emit((sf << 31) | 0x1a9f_07e0 | ((cond ^ 1) << 12) | rd);
    }

    // --- Arithmetic / Logic (register) ---
    fn add_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x0b00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn add_reg_lsl(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, sh: u32) {
        self.emit((sf << 31) | 0x0b00_0000 | (rm << 16) | (sh << 10) | (rn << 5) | rd);
    }
    fn sub_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x4b00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn subs_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x6b00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn add_imm(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit((sf << 31) | 0x1100_0000 | (imm12 << 10) | (rn << 5) | rd);
    }
    fn sub_imm(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit((sf << 31) | 0x5100_0000 | (imm12 << 10) | (rn << 5) | rd);
    }
    fn subs_imm(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit((sf << 31) | 0x7100_0000 | (imm12 << 10) | (rn << 5) | rd);
    }
    fn cmp_reg(&mut self, sf: u32, rn: u32, rm: u32) {
        self.subs_reg(sf, X_ZR, rn, rm);
    }
    fn cmp_imm(&mut self, sf: u32, rn: u32, imm12: u32) {
        self.subs_imm(sf, X_ZR, rn, imm12);
    }
    fn and_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x0a00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn and_imm_mask(&mut self, sf: u32, rd: u32, rn: u32, mask_bits: u32) {
        // Encodes contiguous low-bits mask (1..=63).
        debug_assert!((1..=63).contains(&mask_bits));
        let n = if sf == 1 { 1u32 } else { 0u32 };
        let imms = mask_bits - 1;
        self.emit((sf << 31) | 0x1200_0000 | (n << 22) | (imms << 10) | (rn << 5) | rd);
    }
    fn orr_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x2a00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn eor_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x4a00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn eor_reg_lsr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, sh: u32) {
        self.emit((sf << 31) | 0x4a40_0000 | (rm << 16) | (sh << 10) | (rn << 5) | rd);
    }
    fn mvn_reg(&mut self, sf: u32, rd: u32, rm: u32) {
        self.emit((sf << 31) | 0x2a20_03e0 | (rm << 16) | rd);
    }
    fn lsl_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_2000 | (rm << 16) | (rn << 5) | rd);
    }
    fn lsr_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_2400 | (rm << 16) | (rn << 5) | rd);
    }
    fn asr_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_2800 | (rm << 16) | (rn << 5) | rd);
    }
    fn lsr_imm(&mut self, sf: u32, rd: u32, rn: u32, sh: u32) {
        let imms = if sf == 1 { 63 } else { 31 };
        self.emit((sf << 31) | 0x5300_0000 | (sf << 22) | (sh << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn lsl_imm(&mut self, sf: u32, rd: u32, rn: u32, sh: u32) {
        if sh == 0 {
            self.mov_reg(sf, rd, rn);
            return;
        }
        let width = if sf == 1 { 64 } else { 32 };
        let immr = width - sh;
        let imms = width - 1 - sh;
        self.emit((sf << 31) | 0x5300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn asr_imm(&mut self, sf: u32, rd: u32, rn: u32, sh: u32) {
        let imms = if sf == 1 { 63 } else { 31 };
        self.emit((sf << 31) | 0x1300_0000 | (sf << 22) | (sh << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn ubfx(&mut self, sf: u32, rd: u32, rn: u32, lsb: u32, width: u32) {
        let imms = lsb + width - 1;
        self.emit((sf << 31) | 0x5300_0000 | (sf << 22) | (lsb << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn sbfx(&mut self, sf: u32, rd: u32, rn: u32, lsb: u32, width: u32) {
        let imms = lsb + width - 1;
        self.emit((sf << 31) | 0x1300_0000 | (sf << 22) | (lsb << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn bfi(&mut self, sf: u32, rd: u32, rn: u32, lsb: u32, width: u32) {
        let reg_w = if sf == 1 { 64 } else { 32 };
        let immr = (reg_w - lsb) % reg_w;
        let imms = width - 1;
        self.emit((sf << 31) | 0x3300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd);
    }
    fn mul_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        // MADD rd, rn, rm, XZR
        self.emit((sf << 31) | 0x1b00_7c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn smulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9b40_7c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn smull(&mut self, rd: u32, rn: u32, rm: u32) {
        // SMADDL rd, wn, wm, XZR
        self.emit(0x9b20_7c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn rev(&mut self, sf: u32, rd: u32, rn: u32) {
        let opc = if sf == 1 { 3 } else { 2 };
        self.emit((sf << 31) | 0x5ac0_0000 | (opc << 10) | (rn << 5) | rd);
    }

    // --- Memory (unsigned offset) ---
    fn ldr_uoff(&mut self, size: u32, rt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> size;
        debug_assert!((byte_off & ((1 << size) - 1)) == 0 && imm12 < 4096);
        self.emit((size << 30) | 0x3940_0000 | (imm12 << 10) | (rn << 5) | rt);
    }
    fn str_uoff(&mut self, size: u32, rt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> size;
        debug_assert!((byte_off & ((1 << size) - 1)) == 0 && imm12 < 4096);
        self.emit((size << 30) | 0x3900_0000 | (imm12 << 10) | (rn << 5) | rt);
    }
    fn ldr_reg(&mut self, size: u32, rt: u32, rn: u32, rm: u32) {
        self.emit((size << 30) | 0x3860_6800 | (rm << 16) | (rn << 5) | rt);
    }
    fn str_reg(&mut self, size: u32, rt: u32, rn: u32, rm: u32) {
        self.emit((size << 30) | 0x3820_6800 | (rm << 16) | (rn << 5) | rt);
    }
    fn ldr_q_uoff(&mut self, qt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 4;
        debug_assert!((byte_off & 15) == 0 && imm12 < 4096);
        self.emit(0x3dc0_0000 | (imm12 << 10) | (rn << 5) | qt);
    }
    fn str_q_uoff(&mut self, qt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 4;
        debug_assert!((byte_off & 15) == 0 && imm12 < 4096);
        self.emit(0x3d80_0000 | (imm12 << 10) | (rn << 5) | qt);
    }
    fn ldr_d_uoff(&mut self, dt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 3;
        debug_assert!((byte_off & 7) == 0 && imm12 < 4096);
        self.emit(0xfd40_0000 | (imm12 << 10) | (rn << 5) | dt);
    }
    fn str_d_uoff(&mut self, dt: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 3;
        debug_assert!((byte_off & 7) == 0 && imm12 < 4096);
        self.emit(0xfd00_0000 | (imm12 << 10) | (rn << 5) | dt);
    }
    fn ldr_s_uoff(&mut self, st: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 2;
        debug_assert!((byte_off & 3) == 0 && imm12 < 4096);
        self.emit(0xbd40_0000 | (imm12 << 10) | (rn << 5) | st);
    }
    fn str_s_uoff(&mut self, st: u32, rn: u32, byte_off: u32) {
        let imm12 = byte_off >> 2;
        debug_assert!((byte_off & 3) == 0 && imm12 < 4096);
        self.emit(0xbd00_0000 | (imm12 << 10) | (rn << 5) | st);
    }
    fn stp_pre(&mut self, rt: u32, rt2: u32, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        self.emit(0xa980_0000 | (imm7 << 15) | (rt2 << 10) | (X_SP << 5) | rt);
    }
    fn ldp_post(&mut self, rt: u32, rt2: u32, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        self.emit(0xa8c0_0000 | (imm7 << 15) | (rt2 << 10) | (X_SP << 5) | rt);
    }
    fn stp_off(&mut self, rt: u32, rt2: u32, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        self.emit(0xa900_0000 | (imm7 << 15) | (rt2 << 10) | (X_SP << 5) | rt);
    }
    fn ldp_off(&mut self, rt: u32, rt2: u32, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        self.emit(0xa940_0000 | (imm7 << 15) | (rt2 << 10) | (X_SP << 5) | rt);
    }

    // --- Scalar FP / NEON ---
    fn fp_op(&mut self, is_f64: bool, opcode: u32, vd: u32, vn: u32, vm: u32) {
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1e20_0800 | (ftype << 22) | (vm << 16) | (opcode << 12) | (vn << 5) | vd);
    }
    fn fadd(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        self.fp_op(is_f64, 0b0010, vd, vn, vm);
    }
    fn fsub(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        self.fp_op(is_f64, 0b0011, vd, vn, vm);
    }
    fn fmul(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        self.fp_op(is_f64, 0b0000, vd, vn, vm);
    }
    fn fdiv(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        self.fp_op(is_f64, 0b0001, vd, vn, vm);
    }
    fn fcmp(&mut self, is_f64: bool, vn: u32, vm: u32) {
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1e20_2000 | (ftype << 22) | (vm << 16) | (vn << 5));
    }
    fn fcvt_s_to_d(&mut self, vd: u32, vn: u32) {
        self.emit(0x1e22_c000 | (vn << 5) | vd);
    }
    fn fcvt_d_to_s(&mut self, vd: u32, vn: u32) {
        self.emit(0x1e62_4000 | (vn << 5) | vd);
    }
    fn scvtf(&mut self, src_64: bool, dst_f64: bool, vd: u32, rn: u32) {
        let sf = if src_64 { 1u32 } else { 0u32 };
        let ftype = if dst_f64 { 1u32 } else { 0u32 };
        self.emit((sf << 31) | 0x1e22_0000 | (ftype << 22) | (rn << 5) | vd);
    }
    fn fmov_s_to_w(&mut self, rd: u32, vn: u32) {
        self.emit(0x1e26_0000 | (vn << 5) | rd);
    }
    fn fmov_d_to_x(&mut self, rd: u32, vn: u32) {
        self.emit(0x9e66_0000 | (vn << 5) | rd);
    }
    fn fmov_w_to_s(&mut self, vd: u32, rn: u32) {
        self.emit(0x1e27_0000 | (rn << 5) | vd);
    }
    fn fmov_x_to_d(&mut self, vd: u32, rn: u32) {
        self.emit(0x9e67_0000 | (rn << 5) | vd);
    }
    fn eor_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20_1c00 | (vm << 16) | (vn << 5) | vd);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RegInfo {
    idx: u8,
    bits: u8,
    high_byte: bool,
}

fn reg_info(r: R) -> Option<RegInfo> {
    let idx = match r.full_register() {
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
    let bits = (r.size() * 8) as u8;
    let high_byte = matches!(r, R::AH | R::BH | R::CH | R::DH);
    Some(RegInfo {
        idx,
        bits,
        high_byte,
    })
}

fn xmm_idx(r: R) -> Option<u8> {
    if (R::XMM0..=R::XMM15).contains(&r) {
        Some((r as usize - R::XMM0 as usize) as u8)
    } else {
        None
    }
}

fn x86_cond_code(m: M) -> Option<u8> {
    Some(match m {
        M::Jo | M::Cmovo | M::Seto => 0,
        M::Jno | M::Cmovno | M::Setno => 1,
        M::Jb | M::Cmovb | M::Setb => 2,
        M::Jae | M::Cmovae | M::Setae => 3,
        M::Je | M::Cmove | M::Sete => 4,
        M::Jne | M::Cmovne | M::Setne => 5,
        M::Jbe | M::Cmovbe | M::Setbe => 6,
        M::Ja | M::Cmova | M::Seta => 7,
        M::Js | M::Cmovs | M::Sets => 8,
        M::Jns | M::Cmovns | M::Setns => 9,
        M::Jp | M::Cmovp | M::Setp => 10,
        M::Jnp | M::Cmovnp | M::Setnp => 11,
        M::Jl | M::Cmovl | M::Setl => 12,
        M::Jge | M::Cmovge | M::Setge => 13,
        M::Jle | M::Cmovle | M::Setle => 14,
        M::Jg | M::Cmovg | M::Setg => 15,
        _ => return None,
    })
}

fn flag_effects(i: &Instruction) -> (u8, u8) {
    // Returns (read_mask, write_mask) in packed JitState.flags bits.
    let m = i.mnemonic();
    if x86_cond_code(m).is_some() {
        let rd = match x86_cond_code(m).unwrap() >> 1 {
            0 => F_OF,
            1 => F_CF,
            2 => F_ZF,
            3 => F_CF | F_ZF,
            4 => F_SF,
            5 => F_PF,
            6 => F_SF | F_OF,
            _ => F_ZF | F_SF | F_OF,
        };
        return (rd, 0);
    }
    match m {
        M::Adc | M::Sbb => (F_CF, F_ALL),
        M::Add | M::Sub | M::Cmp | M::Neg => (0, F_ALL),
        M::Inc | M::Dec => (0, F_NO_CF),
        M::And | M::Or | M::Xor | M::Test => (0, F_ALL),
        M::Shl | M::Sal | M::Shr | M::Sar => (F_ALL, F_ALL), // count==0 preserves flags
        M::Imul => {
            if i.op_count() >= 2 {
                (0, F_ALL)
            } else {
                (F_ALL, F_ALL)
            }
        }
        M::Ucomiss | M::Ucomisd => (0, F_ALL),
        M::Nop
        | M::Endbr64
        | M::Mov
        | M::Movzx
        | M::Movsx
        | M::Movsxd
        | M::Lea
        | M::Push
        | M::Pop
        | M::Not
        | M::Cdq
        | M::Cqo
        | M::Cdqe
        | M::Cwde
        | M::Bswap
        | M::Movss
        | M::Movsd
        | M::Movaps
        | M::Movups
        | M::Movdqa
        | M::Movdqu
        | M::Addss
        | M::Addsd
        | M::Subss
        | M::Subsd
        | M::Mulss
        | M::Mulsd
        | M::Divss
        | M::Divsd
        | M::Xorps
        | M::Xorpd
        | M::Cvtsi2ss
        | M::Cvtsi2sd
        | M::Cvtss2sd
        | M::Cvtsd2ss => (0, 0),
        _ => (F_ALL, 0),
    }
}

fn is_jcc_mnem(m: M) -> bool {
    matches!(
        m,
        M::Jo
            | M::Jno
            | M::Jb
            | M::Jae
            | M::Je
            | M::Jne
            | M::Jbe
            | M::Ja
            | M::Js
            | M::Jns
            | M::Jp
            | M::Jnp
            | M::Jl
            | M::Jge
            | M::Jle
            | M::Jg
    )
}
fn is_cmov_mnem(m: M) -> bool {
    matches!(
        m,
        M::Cmovo
            | M::Cmovno
            | M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg
    )
}
fn is_set_mnem(m: M) -> bool {
    matches!(
        m,
        M::Seto
            | M::Setno
            | M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg
    )
}

fn is_terminator(m: M) -> bool {
    matches!(m, M::Jmp | M::Call | M::Ret) || is_jcc_mnem(m)
}

fn is_supported(i: &Instruction) -> bool {
    let m = i.mnemonic();
    if i.segment_prefix() == R::FS {
        return false;
    }
    if i.has_lock_prefix() || i.has_rep_prefix() || i.has_repne_prefix() {
        return false;
    }
    // Skip exotic high-byte operands for simplicity (handled cleanly by interpreter).
    if i.op_count() > 0 && matches!(i.op_kind(0), OpKind::Register) {
        if matches!(i.op0_register(), R::AH | R::BH | R::CH | R::DH) {
            return false;
        }
    }
    if i.op_count() > 1 && matches!(i.op_kind(1), OpKind::Register) {
        if matches!(i.op1_register(), R::AH | R::BH | R::CH | R::DH) {
            return false;
        }
    }
    // Reject non-trivial segment prefixes on memory ops other than GS/None.
    if i.segment_prefix() != R::None && i.segment_prefix() != R::GS && i.segment_prefix() != R::DS
    {
        return false;
    }
    // Check memory operand base/index registers are supported 64/32-bit GPRs.
    let has_mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory);
    if has_mem && !i.is_ip_rel_memory_operand() {
        let b = i.memory_base();
        let ix = i.memory_index();
        if b != R::None && reg_info(b).map_or(true, |ri| ri.bits != 64 && ri.bits != 32) {
            return false;
        }
        if ix != R::None && reg_info(ix).map_or(true, |ri| ri.bits != 64 && ri.bits != 32) {
            return false;
        }
        if !matches!(i.memory_index_scale(), 0 | 1 | 2 | 4 | 8) {
            return false;
        }
    }
    match m {
        M::Nop | M::Endbr64 | M::Cdq | M::Cqo | M::Cdqe | M::Cwde => true,
        M::Bswap => {
            i.op_count() == 1
                && i.op_kind(0) == OpKind::Register
                && matches!(reg_info(i.op0_register()).map(|r| r.bits), Some(32 | 64))
        }
        M::Mov => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory || is_imm(i, 1))
                && matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
        }
        M::Movzx | M::Movsx | M::Movsxd => {
            i.op_count() == 2
                && is_gp_reg(i, 0)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(16 | 32 | 64))
                && matches!(op_bits(i, 1), Some(8 | 16 | 32))
        }
        M::Lea => {
            i.op_count() == 2
                && is_gp_reg(i, 0)
                && i.op_kind(1) == OpKind::Memory
                && matches!(op_bits(i, 0), Some(32 | 64))
        }
        M::Push => {
            i.op_count() == 1
                && (is_gp_reg_64(i, 0) || i.op_kind(0) == OpKind::Memory || is_imm(i, 0))
                && matches!(op_bits(i, 0).unwrap_or(64), 64)
        }
        M::Pop => {
            i.op_count() == 1
                && (is_gp_reg_64(i, 0) || i.op_kind(0) == OpKind::Memory)
                && op_bits(i, 0) == Some(64)
        }
        M::Add | M::Adc | M::Sub | M::Sbb | M::Cmp | M::And | M::Or | M::Xor | M::Test => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory || is_imm(i, 1))
                && matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
        }
        M::Inc | M::Dec | M::Neg | M::Not => {
            i.op_count() == 1
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
        }
        M::Shl | M::Sal | M::Shr | M::Sar => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(32 | 64))
                && (is_imm(i, 1) || (i.op_kind(1) == OpKind::Register && i.op1_register() == R::CL))
        }
        M::Imul => {
            (i.op_count() == 2
                && is_gp_reg(i, 0)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(32 | 64)))
                || (i.op_count() == 3
                    && is_gp_reg(i, 0)
                    && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                    && is_imm(i, 2)
                    && matches!(op_bits(i, 0), Some(32 | 64)))
        }
        M::Jmp | M::Call => {
            i.op_count() == 1
                && (i.op_kind(0) == OpKind::NearBranch64
                    || is_gp_reg_64(i, 0)
                    || (i.op_kind(0) == OpKind::Memory && i.memory_size().size() == 8))
        }
        M::Ret => i.op_count() == 0 || (i.op_count() == 1 && is_imm(i, 0)),
        M::Movss | M::Movsd => {
            i.op_count() == 2
                && ((is_xmm(i, 0) && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory))
                    || (i.op_kind(0) == OpKind::Memory && is_xmm(i, 1)))
        }
        M::Movaps | M::Movups | M::Movdqa | M::Movdqu => {
            i.op_count() == 2
                && ((is_xmm(i, 0) && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory))
                    || (i.op_kind(0) == OpKind::Memory && is_xmm(i, 1)))
        }
        M::Addss
        | M::Addsd
        | M::Subss
        | M::Subsd
        | M::Mulss
        | M::Mulsd
        | M::Divss
        | M::Divsd
        | M::Xorps
        | M::Xorpd
        | M::Cvtss2sd
        | M::Cvtsd2ss
        | M::Ucomiss
        | M::Ucomisd => {
            i.op_count() == 2 && is_xmm(i, 0) && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory)
        }
        M::Cvtsi2ss | M::Cvtsi2sd => {
            i.op_count() == 2
                && is_xmm(i, 0)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                && matches!(op_bits(i, 1), Some(32 | 64))
        }
        _ => {
            if x86_cond_code(m).is_some() {
                if is_jcc_mnem(m) {
                    return i.op_count() == 1 && i.op_kind(0) == OpKind::NearBranch64;
                }
                if is_cmov_mnem(m) {
                    return i.op_count() == 2
                        && is_gp_reg(i, 0)
                        && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                        && matches!(op_bits(i, 0), Some(16 | 32 | 64));
                }
                if is_set_mnem(m) {
                    return i.op_count() == 1
                        && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                        && op_bits(i, 0) == Some(8);
                }
            }
            false
        }
    }
}

fn is_gp_reg(i: &Instruction, op: u32) -> bool {
    i.op_kind(op) == OpKind::Register && reg_info(i.op_register(op)).is_some()
}
fn is_gp_reg_64(i: &Instruction, op: u32) -> bool {
    i.op_kind(op) == OpKind::Register && reg_info(i.op_register(op)).is_some_and(|r| r.bits == 64)
}
fn is_xmm(i: &Instruction, op: u32) -> bool {
    i.op_kind(op) == OpKind::Register && xmm_idx(i.op_register(op)).is_some()
}
fn is_imm(i: &Instruction, op: u32) -> bool {
    matches!(
        i.op_kind(op),
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}
fn read_imm(i: &Instruction, op: u32) -> u64 {
    match i.op_kind(op) {
        OpKind::Immediate8 => i.immediate8() as u64,
        OpKind::Immediate16 => i.immediate16() as u64,
        OpKind::Immediate32 => i.immediate32() as u64,
        OpKind::Immediate64 => i.immediate64(),
        OpKind::Immediate8to16 => i.immediate8to16() as u16 as u64,
        OpKind::Immediate8to32 => i.immediate8to32() as u32 as u64,
        OpKind::Immediate8to64 => i.immediate8to64() as u64,
        OpKind::Immediate32to64 => i.immediate32to64() as u64,
        _ => 0,
    }
}
fn op_bits(i: &Instruction, op: u32) -> Option<u8> {
    match i.op_kind(op) {
        OpKind::Register => {
            if let Some(ri) = reg_info(i.op_register(op)) {
                Some(ri.bits)
            } else if xmm_idx(i.op_register(op)).is_some() {
                Some(128)
            } else {
                None
            }
        }
        OpKind::Memory => Some((i.memory_size().size() * 8) as u8),
        OpKind::Immediate8 => Some(8),
        OpKind::Immediate16 | OpKind::Immediate8to16 => Some(16),
        OpKind::Immediate32 | OpKind::Immediate8to32 => Some(32),
        OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => Some(64),
        _ => None,
    }
}

pub(crate) fn compile_block(
    start_rip: u64,
    code_bytes: &[u8],
    is_boundary: impl Fn(u64) -> bool,
) -> Option<CompiledBlockMeta> {
    const MAX_BLOCK_INSNS: usize = 64;
    let page_end = (start_rip & !0xfff) + 4096;
    let avail = (page_end.saturating_sub(start_rip) as usize).min(code_bytes.len());
    if avail == 0 {
        return None;
    }

    let mut decoder = Decoder::with_ip(64, &code_bytes[..avail], start_rip, DecoderOptions::NONE);
    let mut insns: Vec<Instruction> = Vec::with_capacity(16);
    let mut cur_rip = start_rip;
    while insns.len() < MAX_BLOCK_INSNS && decoder.can_decode() {
        if insns.len() > 0 && is_boundary(cur_rip) {
            break;
        }
        let mut insn = Instruction::default();
        decoder.decode_out(&mut insn);
        if insn.is_invalid() || insn.next_ip() > page_end {
            break;
        }
        if !is_supported(&insn) {
            break;
        }
        let term = is_terminator(insn.mnemonic());
        cur_rip = insn.next_ip();
        insns.push(insn);
        if term {
            break;
        }
    }
    if insns.is_empty() {
        return None;
    }

    // Backward flag-liveness pass (assume all flags live on block exit).
    let mut live_after: Vec<u8> = vec![F_ALL; insns.len()];
    let mut live = F_ALL;
    for k in (0..insns.len()).rev() {
        live_after[k] = live;
        let (rd, wr) = flag_effects(&insns[k]);
        live = (live & !wr) | rd;
    }

    let mut a = Asm::new();
    let mut fault_patches: Vec<(usize, u64, usize)> = Vec::new(); // (branch_idx, fault_rip, retired_done)
    let mut budget_patches: Vec<(usize, u64, usize)> = Vec::new();

    // Prologue: save callee-saved GPRs and load state pointers.
    // Frame size: 64 bytes (X19..X24 + X29/X30).
    a.stp_pre(29, 30, -64);
    a.stp_off(19, 20, 16);
    a.stp_off(21, 22, 32);
    a.stp_off(23, 24, 48);
    a.mov_reg(1, X_STATE, 0);
    a.mov_reg(1, X_OPS, 1);
    a.ldr_uoff(3, X_RD_TLB, X_OPS, OFF_OPS_RD_TLB);
    a.ldr_uoff(3, X_WR_TLB, X_OPS, OFF_OPS_WR_TLB);
    a.ldr_uoff(3, X_RET, X_STATE, OFF_RETIRED);
    a.ldr_uoff(3, X_BUD, X_STATE, OFF_BUDGET);

    let mut terminated = false;
    for (idx, insn) in insns.iter().enumerate() {
        let ip = insn.ip();
        let next_ip = insn.next_ip();
        let want_flags = live_after[idx];

        // Budget check before executing instruction `idx` (skip on idx==0? caller guarantees remaining >= 1).
        if idx > 0 {
            a.cmp_reg(1, X_RET, X_BUD);
            let bp = a.b_cond_placeholder(CC_CS); // unsigned >=
            budget_patches.push((bp, ip, idx));
        }

        let is_term = emit_insn(&mut a, insn, want_flags, ip, next_ip, idx, &mut fault_patches);
        if is_term {
            terminated = true;
            break;
        }
        // Increment retired counter for completed non-terminating instruction.
        a.add_imm(1, X_RET, X_RET, 1);
    }

    if !terminated {
        // Fall-through exit to cur_rip -> EXIT_CHAIN.
        a.mov_imm64(T0, cur_rip);
        a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
        a.str_uoff(3, T0, X_STATE, OFF_RIP);
        a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
        a.mov_imm32(0, EXIT_CHAIN);
        emit_epilogue(&mut a);
    }

    // Shared budget-exit stubs (deduplicated per (ip, idx)).
    for (bp, ip, _done) in budget_patches {
        let target = a.pos();
        a.patch_b_cond(bp, target);
        a.mov_imm64(T0, ip);
        a.str_uoff(3, T0, X_STATE, OFF_RIP);
        a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
        a.mov_imm32(0, EXIT_BUDGET);
        emit_epilogue(&mut a);
    }

    // Shared fault-exit stubs (exact fault_rip, exact retired excluding faulting insn).
    for (fp, ip, _done) in fault_patches {
        let target = a.pos();
        a.patch_b(fp, target);
        a.mov_imm64(T0, ip);
        a.str_uoff(3, T0, X_STATE, OFF_FAULT_RIP);
        a.str_uoff(3, T0, X_STATE, OFF_RIP);
        a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
        a.mov_imm32(0, EXIT_FAULT);
        emit_epilogue(&mut a);
    }

    let _ = std::mem::size_of::<JitState>();
    let _ = std::mem::size_of::<JitMemOps>();
    let _ = EXIT_FALLBACK;

    Some(CompiledBlockMeta {
        code_words: a.code,
        end_rip: cur_rip,
    })
}

fn emit_epilogue(a: &mut Asm) {
    a.ldp_off(23, 24, 48);
    a.ldp_off(21, 22, 32);
    a.ldp_off(19, 20, 16);
    a.ldp_post(29, 30, 64);
    a.ret();
}

fn load_gpr(a: &mut Asm, rd: u32, ri: RegInfo) {
    let off = OFF_GPRS + (ri.idx as u32) * 8;
    a.ldr_uoff(3, rd, X_STATE, off);
    if ri.high_byte {
        a.ubfx(1, rd, rd, 8, 8);
    } else if ri.bits == 8 {
        a.ubfx(0, rd, rd, 0, 8);
    } else if ri.bits == 16 {
        a.ubfx(0, rd, rd, 0, 16);
    } else if ri.bits == 32 {
        a.mov_reg(0, rd, rd);
    }
}

fn load_gpr64(a: &mut Asm, rd: u32, idx: u8) {
    a.ldr_uoff(3, rd, X_STATE, OFF_GPRS + (idx as u32) * 8);
}

fn store_gpr(a: &mut Asm, src: u32, ri: RegInfo, tmp: u32) {
    let off = OFF_GPRS + (ri.idx as u32) * 8;
    match ri.bits {
        64 => a.str_uoff(3, src, X_STATE, off),
        32 => {
            a.mov_reg(0, tmp, src); // zero-extend to 64
            a.str_uoff(3, tmp, X_STATE, off);
        }
        16 => {
            a.ldr_uoff(3, tmp, X_STATE, off);
            a.bfi(1, tmp, src, 0, 16);
            a.str_uoff(3, tmp, X_STATE, off);
        }
        8 => {
            a.ldr_uoff(3, tmp, X_STATE, off);
            a.bfi(1, tmp, src, 0, 8);
            a.str_uoff(3, tmp, X_STATE, off);
        }
        _ => unreachable!(),
    }
}

fn emit_calc_addr(a: &mut Asm, insn: &Instruction, dst: u32, tmp: u32, apply_seg: bool) {
    if insn.is_ip_rel_memory_operand() {
        a.mov_imm64(dst, insn.ip_rel_memory_address());
    } else {
        let b = insn.memory_base();
        let ix = insn.memory_index();
        let scale = insn.memory_index_scale();
        let disp = insn.memory_displacement64();
        if b != R::None {
            let bri = reg_info(b).unwrap();
            load_gpr64(a, dst, bri.idx);
        } else {
            a.movz(1, dst, 0, 0);
        }
        if ix != R::None {
            let iri = reg_info(ix).unwrap();
            load_gpr64(a, tmp, iri.idx);
            let sh = scale.trailing_zeros();
            a.add_reg_lsl(1, dst, dst, tmp, sh);
        }
        if disp != 0 {
            if disp < 4096 {
                a.add_imm(1, dst, dst, disp as u32);
            } else {
                a.mov_imm64(tmp, disp);
                a.add_reg(1, dst, dst, tmp);
            }
        }
        // 32-bit address size override truncates address to u32.
        if (b != R::None && b.size() == 4) || (ix != R::None && ix.size() == 4) {
            a.mov_reg(0, dst, dst);
        }
    }
    if apply_seg && insn.segment_prefix() == R::GS {
        a.ldr_uoff(3, tmp, X_STATE, OFF_GS_BASE);
        a.add_reg(1, dst, dst, tmp);
    }
}

// Inline TLB read: addr in `addr_reg` (preserved? No, saved in T4!), result in `out_reg`.
// Uses T2, T3, T4, T5, T6 and may clobber caller-saved X0..X3 if slow path taken.
fn emit_mem_read(
    a: &mut Asm,
    addr_reg: u32,
    size_bytes: u32,
    out_reg: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) {
    debug_assert!(matches!(size_bytes, 1 | 2 | 4 | 8));
    let sz_log2 = size_bytes.trailing_zeros();
    a.mov_reg(1, T4, addr_reg);
    // Page-crossing check: (addr & 0xfff) <= 4096 - size (fits in 12-bit imm)
    a.and_imm_mask(1, T5, T4, 12);
    a.cmp_imm(1, T5, 4096 - size_bytes);
    let b_cross = a.b_cond_placeholder(CC_HI);
    // page = addr & !0xfff
    a.sub_reg(1, T2, T4, T5);
    // idx = ((page >> 12) ^ (page >> 23)) & TLB_MASK
    a.lsr_imm(1, T3, T2, 12);
    a.eor_reg_lsr(1, T3, T3, T2, 23);
    a.and_imm_mask(1, T3, T3, TLB_MASK.trailing_ones());
    a.lsl_imm(1, T3, T3, 4); // * 16 bytes per TlbSlot
    a.add_reg(1, T3, X_RD_TLB, T3);
    a.ldr_uoff(3, T6, T3, 0); // slot.page
    a.cmp_reg(1, T6, T2);
    let b_miss = a.b_cond_placeholder(CC_NE);
    a.ldr_uoff(3, T6, T3, 8); // slot.host
    a.cbz_placeholder(1, T6);
    let b_null = a.pos() - 1;
    // Hit! Load from host + offset.
    a.ldr_reg(sz_log2, out_reg, T6, T5);
    let b_done = a.b_placeholder();

    // Slow path: ops.read(state.mem_ctx, addr, size, &stack_out)
    let slow = a.pos();
    a.patch_b_cond(b_cross, slow);
    a.patch_b_cond(b_miss, slow);
    a.patch_cb(b_null, slow);
    a.sub_imm(1, X_SP, X_SP, 16);
    a.ldr_uoff(3, 0, X_STATE, OFF_MEM_CTX);
    a.mov_reg(1, 1, T4);
    a.mov_imm32(2, size_bytes);
    a.add_imm(1, 3, X_SP, 0);
    a.ldr_uoff(3, T6, X_OPS, OFF_OPS_READ);
    a.blr(T6);
    a.cmp_imm(0, 0, 0);
    let b_ok = a.b_cond_placeholder(CC_NE);
    // Fault: restore SP and jump to fault stub.
    a.add_imm(1, X_SP, X_SP, 16);
    let b_flt = a.b_placeholder();
    fault_patches.push((b_flt, fault_ip, idx));
    let ok = a.pos();
    a.patch_b_cond(b_ok, ok);
    a.ldr_uoff(sz_log2, out_reg, X_SP, 0);
    a.add_imm(1, X_SP, X_SP, 16);

    let done = a.pos();
    a.patch_b(b_done, done);
}

// Inline TLB write: addr in `addr_reg`, value in `val_reg`. Preserves `T4`? No, uses T2..T6.
// Caller must pass `val_reg` not in T2..T6 (use T0 or T1!).
fn emit_mem_write(
    a: &mut Asm,
    addr_reg: u32,
    size_bytes: u32,
    val_reg: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) {
    debug_assert!(matches!(size_bytes, 1 | 2 | 4 | 8));
    debug_assert!(val_reg < T2);
    let sz_log2 = size_bytes.trailing_zeros();
    a.mov_reg(1, T4, addr_reg);
    a.and_imm_mask(1, T5, T4, 12);
    a.cmp_imm(1, T5, 4096 - size_bytes);
    let b_cross = a.b_cond_placeholder(CC_HI);
    a.sub_reg(1, T2, T4, T5);
    a.lsr_imm(1, T3, T2, 12);
    a.eor_reg_lsr(1, T3, T3, T2, 23);
    a.and_imm_mask(1, T3, T3, TLB_MASK.trailing_ones());
    a.lsl_imm(1, T3, T3, 4);
    a.add_reg(1, T3, X_WR_TLB, T3);
    a.ldr_uoff(3, T6, T3, 0);
    a.cmp_reg(1, T6, T2);
    let b_miss = a.b_cond_placeholder(CC_NE);
    // Load host pointer and reject null (unallocated zero page / code page).
    a.ldr_uoff(3, T6, T3, 8);
    let b_null = a.cbz_placeholder(1, T6);
    a.str_reg(sz_log2, val_reg, T6, T5);
    let b_done = a.b_placeholder();

    let slow = a.pos();
    a.patch_b_cond(b_cross, slow);
    a.patch_b_cond(b_miss, slow);
    a.patch_cb(b_null, slow);
    // Put `val_reg` into X3 BEFORE loading `mem_ctx` into X0 (val_reg may be X0!).
    a.mov_reg(1, 3, val_reg);
    a.ldr_uoff(3, 0, X_STATE, OFF_MEM_CTX);
    a.mov_reg(1, 1, T4);
    a.mov_imm32(2, size_bytes);
    a.ldr_uoff(3, T6, X_OPS, OFF_OPS_WRITE);
    a.blr(T6);
    a.cmp_imm(0, 0, 0);
    let b_ok = a.b_cond_placeholder(CC_NE);
    let b_flt = a.b_placeholder();
    fault_patches.push((b_flt, fault_ip, idx));
    let ok = a.pos();
    a.patch_b_cond(b_ok, ok);

    let done = a.pos();
    a.patch_b(b_done, done);
}

fn emit_mem_read128(
    a: &mut Asm,
    addr_reg: u32,
    v_dst: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) {
    a.mov_reg(1, T4, addr_reg);
    a.and_imm_mask(1, T5, T4, 12);
    a.cmp_imm(1, T5, 4096 - 16);
    let b_cross = a.b_cond_placeholder(CC_HI);
    a.sub_reg(1, T2, T4, T5);
    a.lsr_imm(1, T3, T2, 12);
    a.eor_reg_lsr(1, T3, T3, T2, 23);
    a.and_imm_mask(1, T3, T3, TLB_MASK.trailing_ones());
    a.lsl_imm(1, T3, T3, 4);
    a.add_reg(1, T3, X_RD_TLB, T3);
    a.ldr_uoff(3, T6, T3, 0);
    a.cmp_reg(1, T6, T2);
    let b_miss = a.b_cond_placeholder(CC_NE);
    a.ldr_uoff(3, T6, T3, 8);
    let b_null = a.cbz_placeholder(1, T6);
    a.add_reg(1, T6, T6, T5);
    a.ldr_q_uoff(v_dst, T6, 0);
    let b_done = a.b_placeholder();

    let slow = a.pos();
    a.patch_b_cond(b_cross, slow);
    a.patch_b_cond(b_miss, slow);
    a.patch_cb(b_null, slow);
    a.sub_imm(1, X_SP, X_SP, 16);
    a.ldr_uoff(3, 0, X_STATE, OFF_MEM_CTX);
    a.mov_reg(1, 1, T4);
    a.add_imm(1, 2, X_SP, 0);
    a.ldr_uoff(3, T6, X_OPS, OFF_OPS_READ128);
    a.blr(T6);
    a.cmp_imm(0, 0, 0);
    let b_ok = a.b_cond_placeholder(CC_NE);
    a.add_imm(1, X_SP, X_SP, 16);
    let b_flt = a.b_placeholder();
    fault_patches.push((b_flt, fault_ip, idx));
    let ok = a.pos();
    a.patch_b_cond(b_ok, ok);
    a.ldr_q_uoff(v_dst, X_SP, 0);
    a.add_imm(1, X_SP, X_SP, 16);
    let done = a.pos();
    a.patch_b(b_done, done);
}

fn emit_mem_write128(
    a: &mut Asm,
    addr_reg: u32,
    v_src: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) {
    a.mov_reg(1, T4, addr_reg);
    a.and_imm_mask(1, T5, T4, 12);
    a.cmp_imm(1, T5, 4096 - 16);
    let b_cross = a.b_cond_placeholder(CC_HI);
    a.sub_reg(1, T2, T4, T5);
    a.lsr_imm(1, T3, T2, 12);
    a.eor_reg_lsr(1, T3, T3, T2, 23);
    a.and_imm_mask(1, T3, T3, TLB_MASK.trailing_ones());
    a.lsl_imm(1, T3, T3, 4);
    a.add_reg(1, T3, X_WR_TLB, T3);
    a.ldr_uoff(3, T6, T3, 0);
    a.cmp_reg(1, T6, T2);
    let b_miss = a.b_cond_placeholder(CC_NE);
    a.ldr_uoff(3, T6, T3, 8);
    let b_null = a.cbz_placeholder(1, T6);
    a.add_reg(1, T6, T6, T5);
    a.str_q_uoff(v_src, T6, 0);
    let b_done = a.b_placeholder();

    let slow = a.pos();
    a.patch_b_cond(b_cross, slow);
    a.patch_b_cond(b_miss, slow);
    a.patch_cb(b_null, slow);
    a.ldr_uoff(3, 0, X_STATE, OFF_MEM_CTX);
    a.mov_reg(1, 1, T4);
    a.str_q_uoff(v_src, X_SP, 0); // Wait: need stack space!
    // Replace previous line cleanly by allocating 16B on SP around call.
    a.code.pop();
    a.sub_imm(1, X_SP, X_SP, 16);
    a.str_q_uoff(v_src, X_SP, 0);
    a.ldr_uoff(3, 2, X_SP, 0);
    a.ldr_uoff(3, 3, X_SP, 8);
    a.add_imm(1, X_SP, X_SP, 16);
    a.ldr_uoff(3, T6, X_OPS, OFF_OPS_WRITE128);
    a.blr(T6);
    a.cmp_imm(0, 0, 0);
    let b_ok = a.b_cond_placeholder(CC_NE);
    let b_flt = a.b_placeholder();
    fault_patches.push((b_flt, fault_ip, idx));
    let ok = a.pos();
    a.patch_b_cond(b_ok, ok);
    let done = a.pos();
    a.patch_b(b_done, done);
}

// --- Flag helpers ---
// Writes ZF, SF, PF from `res` (with operand width `bits`) into `dst_flags` (clears CF/AF/OF).
// Uses `tmp` and `tmp2`.
fn emit_flags_logic(a: &mut Asm, res: u32, bits: u8, dst_flags: u32, tmp: u32, tmp2: u32) {
    let sf = if bits == 64 { 1 } else { 0 };
    // Clear dst_flags
    a.movz(0, dst_flags, 0, 0);
    // ZF: bit 3
    if bits == 8 {
        a.ubfx(0, tmp, res, 0, 8);
    } else if bits == 16 {
        a.ubfx(0, tmp, res, 0, 16);
    } else {
        a.mov_reg(sf, tmp, res);
    }
    a.cmp_imm(sf, tmp, 0);
    a.cset(0, tmp2, CC_EQ);
    a.lsl_imm(0, tmp2, tmp2, 3);
    a.orr_reg(0, dst_flags, dst_flags, tmp2);
    // SF: bit 4
    a.ubfx(sf, tmp2, tmp, (bits - 1) as u32, 1);
    a.lsl_imm(0, tmp2, tmp2, 4);
    a.orr_reg(0, dst_flags, dst_flags, tmp2);
    // PF: bit 1 (even parity of low 8 bits via 0x9669 lookup)
    a.ubfx(0, tmp, res, 0, 8);
    a.eor_reg_lsr(0, tmp, tmp, tmp, 4);
    a.and_imm_mask(0, tmp, tmp, 4);
    a.mov_imm32(tmp2, 0x9669);
    a.lsr_reg(0, tmp2, tmp2, tmp);
    a.and_imm_mask(0, tmp2, tmp2, 1);
    a.lsl_imm(0, tmp2, tmp2, 1);
    a.orr_reg(0, dst_flags, dst_flags, tmp2);
}

// Computes exact 6 x86-64 arithmetic flags for ADD/SUB (and ADC/SBB with `carry_in` 0/1 in `cin`).
// Preserves `a_reg`, `b_reg`, `res_reg`. Writes packed flags into `T6`.
fn emit_flags_arith(
    a: &mut Asm,
    a_reg: u32,
    b_reg: u32,
    res_reg: u32,
    bits: u8,
    sub: bool,
    keep_old_cf: bool,
    carry_in_reg: Option<u32>,
) {
    // Store packed flags in T6 using T2, T3, T4, T5 as scratch.
    let sf = if bits == 64 { 1 } else { 0 };
    // First compute ZF, SF, PF into T5 (clobbers T2, T3).
    emit_flags_logic(a, res_reg, bits, T5, T2, T3);

    // Mask operands into T2=am, T3=bm, T4=rm (for 8/16 bits).
    let mask_val = |a: &mut Asm, dst: u32, src: u32| match bits {
        8 => a.ubfx(0, dst, src, 0, 8),
        16 => a.ubfx(0, dst, src, 0, 16),
        _ => a.mov_reg(sf, dst, src),
    };
    mask_val(a, T2, a_reg);
    mask_val(a, T3, b_reg);
    mask_val(a, T4, res_reg);

    // AF: ((am ^ bm ^ rm) >> 4) & 1 -> bit 2
    a.eor_reg(sf, T6, T2, T3);
    a.eor_reg(sf, T6, T6, T4);
    a.ubfx(sf, T6, T6, 4, 1);
    a.lsl_imm(0, T6, T6, 2);
    a.orr_reg(0, T5, T5, T6);

    // OF: sub ? ((a^b) & (a^r)) >> (bits-1) : (~(a^b) & (a^r)) >> (bits-1) -> bit 5
    a.eor_reg(sf, T6, T2, T3);
    if !sub {
        a.mvn_reg(sf, T6, T6);
    }
    a.eor_reg(sf, T2, T2, T4); // wait: T2 overwritten, reload below for CF!
    a.and_reg(sf, T6, T6, T2);
    a.ubfx(sf, T6, T6, (bits - 1) as u32, 1);
    a.lsl_imm(0, T6, T6, 5);
    a.orr_reg(0, T5, T5, T6);

    // CF -> bit 0
    if keep_old_cf {
        a.ldr_uoff(0, T6, X_STATE, OFF_FLAGS);
        a.and_imm_mask(0, T6, T6, 1);
        a.orr_reg(0, T5, T5, T6);
    } else {
        // Reload masked `a` into T2 (since T2 was clobbered above).
        mask_val(a, T2, a_reg);
        if sub {
            // sub: a < b || (carry_in && a == b)
            a.cmp_reg(sf, T2, T3);
            a.cset(0, T6, CC_CC); // unsigned <
            if let Some(cin) = carry_in_reg {
                let _ = cin;
                // Already handled: if we passed cin, check (a == b && cin)
                a.cset(0, T2, CC_EQ);
                a.and_reg(0, T2, T2, cin);
                a.orr_reg(0, T6, T6, T2);
            }
        } else {
            // add: r < a || (carry_in && r == a)
            a.cmp_reg(sf, T4, T2);
            a.cset(0, T6, CC_CC);
            if let Some(cin) = carry_in_reg {
                a.cset(0, T2, CC_EQ);
                a.and_reg(0, T2, T2, cin);
                a.orr_reg(0, T6, T6, T2);
            }
        }
        a.orr_reg(0, T5, T5, T6);
    }

    // Store T5 to JitState.flags
    a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
}

// Evaluates x86-64 condition code `cc` (0..15) from JitState.flags into `dst` (0 or 1).
// Clobbers `tmp`, `tmp2`.
fn emit_eval_cond(a: &mut Asm, cc: u8, dst: u32, tmp: u32, tmp2: u32) {
    a.ldr_uoff(0, tmp, X_STATE, OFF_FLAGS);
    match cc >> 1 {
        0 => a.ubfx(0, dst, tmp, 5, 1), // OF
        1 => a.ubfx(0, dst, tmp, 0, 1), // CF
        2 => a.ubfx(0, dst, tmp, 3, 1), // ZF
        3 => {
            // CF | ZF
            a.ubfx(0, dst, tmp, 0, 1);
            a.ubfx(0, tmp2, tmp, 3, 1);
            a.orr_reg(0, dst, dst, tmp2);
        }
        4 => a.ubfx(0, dst, tmp, 4, 1), // SF
        5 => a.ubfx(0, dst, tmp, 1, 1), // PF
        6 => {
            // SF ^ OF
            a.ubfx(0, dst, tmp, 4, 1);
            a.ubfx(0, tmp2, tmp, 5, 1);
            a.eor_reg(0, dst, dst, tmp2);
        }
        _ => {
            // ZF | (SF ^ OF)
            a.ubfx(0, dst, tmp, 4, 1);
            a.ubfx(0, tmp2, tmp, 5, 1);
            a.eor_reg(0, dst, dst, tmp2);
            a.ubfx(0, tmp2, tmp, 3, 1);
            a.orr_reg(0, dst, dst, tmp2);
        }
    }
    if (cc & 1) != 0 {
        // Flip bit 0: dst = dst ^ 1
        a.mov_imm32(tmp2, 1);
        a.eor_reg(0, dst, dst, tmp2);
    }
}

fn load_op(
    a: &mut Asm,
    insn: &Instruction,
    op: u32,
    dst: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) -> u8 {
    match insn.op_kind(op) {
        OpKind::Register => {
            let ri = reg_info(insn.op_register(op)).unwrap();
            load_gpr(a, dst, ri);
            ri.bits
        }
        OpKind::Memory => {
            let sz = insn.memory_size().size() as u32;
            emit_calc_addr(a, insn, T2, T3, true);
            emit_mem_read(a, T2, sz, dst, fault_ip, idx, fault_patches);
            (sz * 8) as u8
        }
        _ => {
            let imm = read_imm(insn, op);
            a.mov_imm64(dst, imm);
            op_bits(insn, op).unwrap_or(64)
        }
    }
}

fn store_op_val_in_t0_or_t1(
    a: &mut Asm,
    insn: &Instruction,
    op: u32,
    val_reg: u32,
    fault_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) {
    debug_assert!(val_reg < T2);
    match insn.op_kind(op) {
        OpKind::Register => {
            let ri = reg_info(insn.op_register(op)).unwrap();
            store_gpr(a, val_reg, ri, T2);
        }
        OpKind::Memory => {
            let sz = insn.memory_size().size() as u32;
            emit_calc_addr(a, insn, T2, T3, true);
            emit_mem_write(a, T2, sz, val_reg, fault_ip, idx, fault_patches);
        }
        _ => unreachable!(),
    }
}

// Returns true if this instruction terminates the block (already wrote exit_target/rip/retired and epilogue).
fn emit_insn(
    a: &mut Asm,
    insn: &Instruction,
    want_flags: u8,
    ip: u64,
    next_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
) -> bool {
    let m = insn.mnemonic();
    match m {
        M::Nop | M::Endbr64 => return false,
        M::Cdq => {
            load_gpr64(a, T0, 0);
            a.sbfx(1, T0, T0, 31, 1);
            a.mov_reg(0, T0, T0);
            a.str_uoff(3, T0, X_STATE, OFF_GPRS + 2 * 8);
            return false;
        }
        M::Cqo => {
            load_gpr64(a, T0, 0);
            a.asr_imm(1, T0, T0, 63);
            a.str_uoff(3, T0, X_STATE, OFF_GPRS + 2 * 8);
            return false;
        }
        M::Cdqe => {
            load_gpr64(a, T0, 0);
            a.sbfx(1, T0, T0, 0, 32);
            a.str_uoff(3, T0, X_STATE, OFF_GPRS);
            return false;
        }
        M::Cwde => {
            load_gpr64(a, T0, 0);
            a.sbfx(0, T0, T0, 0, 16);
            a.str_uoff(3, T0, X_STATE, OFF_GPRS);
            return false;
        }
        M::Bswap => {
            let ri = reg_info(insn.op0_register()).unwrap();
            let sf = if ri.bits == 64 { 1 } else { 0 };
            load_gpr(a, 0, ri);
            a.rev(sf, 0, 0);
            store_gpr(a, 0, ri, T2);
            return false;
        }
        M::Mov => {
            let bits = op_bits(insn, 0).unwrap();
            if insn.op_kind(1) == OpKind::Memory && insn.op_kind(0) == OpKind::Register {
                load_op(a, insn, 1, 0, ip, idx, fault_patches);
                store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
            } else if insn.op_kind(0) == OpKind::Memory {
                load_op(a, insn, 1, 0, ip, idx, fault_patches);
                let sz = (bits / 8) as u32;
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, sz, 0, ip, idx, fault_patches);
            } else {
                load_op(a, insn, 1, 0, ip, idx, fault_patches);
                store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
            }
            return false;
        }
        M::Movzx => {
            let sbits = load_op(a, insn, 1, 0, ip, idx, fault_patches);
            match sbits {
                8 => a.ubfx(0, 0, 0, 0, 8),
                16 => a.ubfx(0, 0, 0, 0, 16),
                _ => a.mov_reg(0, 0, 0),
            }
            store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
            return false;
        }
        M::Movsx | M::Movsxd => {
            let sbits = load_op(a, insn, 1, 0, ip, idx, fault_patches);
            let dri = reg_info(insn.op0_register()).unwrap();
            let sf = if dri.bits == 64 { 1 } else { 0 };
            a.sbfx(sf, 0, 0, 0, sbits as u32);
            store_gpr(a, 0, dri, T2);
            return false;
        }
        M::Lea => {
            emit_calc_addr(a, insn, 0, T2, false);
            store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
            return false;
        }
        M::Push => {
            load_op(a, insn, 0, 0, ip, idx, fault_patches);
            load_gpr64(a, 1, 4); // RSP
            a.sub_imm(1, 1, 1, 8);
            // Store BEFORE updating RSP in JitState so faults remain precise!
            emit_mem_write(a, 1, 8, 0, ip, idx, fault_patches);
            load_gpr64(a, 1, 4);
            a.sub_imm(1, 1, 1, 8);
            a.str_uoff(3, 1, X_STATE, OFF_GPRS + 4 * 8);
            return false;
        }
        M::Pop => {
            load_gpr64(a, 1, 4); // RSP
            emit_mem_read(a, 1, 8, 0, ip, idx, fault_patches);
            if insn.op_kind(0) == OpKind::Memory {
                // Compute address with UPDATED RSP if mem operand references RSP (matches Intel SDM).
                // Preserve old/new RSP on the host stack so slow-path calls never clobber them.
                load_gpr64(a, 4, 4);
                a.add_imm(1, 5, 4, 8);
                a.sub_imm(1, X_SP, X_SP, 16);
                a.stp_off(4, 5, 0);
                a.str_uoff(3, 5, X_STATE, OFF_GPRS + 4 * 8);
                emit_calc_addr(a, insn, T2, T3, true);
                a.ldp_off(4, 5, 0);
                a.str_uoff(3, 4, X_STATE, OFF_GPRS + 4 * 8); // restore old RSP before checked write!
                emit_mem_write(a, T2, 8, 0, ip, idx, fault_patches);
                a.ldp_off(4, 5, 0);
                a.add_imm(1, X_SP, X_SP, 16);
                a.str_uoff(3, 5, X_STATE, OFF_GPRS + 4 * 8); // commit new RSP after success!
            } else {
                // Order per Intel SDM: POP RSP sets RSP to loaded value (don't overwrite with +8).
                let dri = reg_info(insn.op0_register()).unwrap();
                if dri.idx != 4 {
                    load_gpr64(a, 1, 4);
                    a.add_imm(1, 1, 1, 8);
                    a.str_uoff(3, 1, X_STATE, OFF_GPRS + 4 * 8);
                }
                store_gpr(a, 0, dri, T2);
            }
            return false;
        }
        M::Add | M::Adc | M::Sub | M::Sbb | M::Cmp | M::And | M::Or | M::Xor | M::Test => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            // Load src into X1 FIRST (may fault), then dst into X0 (may fault) -> keep src in X5 (saved across X0 read!).
            // Note: X4..X7 are NOT clobbered by emit_mem_read's slow path (only X0..X3? No, AArch64 ABI allows callee to clobber X0..X18!).
            // So save src value on AArch64 stack across dst load if dst is memory!
            if insn.op_kind(0) == OpKind::Memory && insn.op_kind(1) != OpKind::Register {
                load_op(a, insn, 1, 1, ip, idx, fault_patches);
                a.sub_imm(1, X_SP, X_SP, 16);
                a.str_uoff(3, 1, X_SP, 0);
                load_op(a, insn, 0, 0, ip, idx, fault_patches);
                a.ldr_uoff(3, 1, X_SP, 0);
                a.add_imm(1, X_SP, X_SP, 16);
            } else {
                load_op(a, insn, 0, 0, ip, idx, fault_patches);
                if insn.op_kind(1) == OpKind::Memory {
                    a.sub_imm(1, X_SP, X_SP, 16);
                    a.str_uoff(3, 0, X_SP, 0);
                    load_op(a, insn, 1, 1, ip, idx, fault_patches);
                    a.ldr_uoff(3, 0, X_SP, 0);
                    a.add_imm(1, X_SP, X_SP, 16);
                } else {
                    load_op(a, insn, 1, 1, ip, idx, fault_patches);
                }
            }
            // Save original a,b in X4,X5 for flag computation (we don't call slow paths during ALU).
            // For memory write after ALU, save computed result in X6 + flags in X7? Even simpler:
            // compute flags directly into state.flags ONLY AFTER memory write succeeds by saving raw (a,b,res) or writing flags right after store.
            let is_write = !matches!(m, M::Cmp | M::Test);
            let is_mem_dst = insn.op_kind(0) == OpKind::Memory;
            // Compute result into X2 (Wait: X2 is < T2, safe from mem_write!).
            let mut cin_reg: Option<u32> = None;
            match m {
                M::Add => a.add_reg(sf, 2, 0, 1),
                M::Adc => {
                    a.ldr_uoff(0, 3, X_STATE, OFF_FLAGS);
                    a.and_imm_mask(0, 3, 3, 1);
                    a.add_reg(sf, 2, 0, 1);
                    a.add_reg(sf, 2, 2, 3);
                    cin_reg = Some(3);
                }
                M::Sub | M::Cmp => a.sub_reg(sf, 2, 0, 1),
                M::Sbb => {
                    a.ldr_uoff(0, 3, X_STATE, OFF_FLAGS);
                    a.and_imm_mask(0, 3, 3, 1);
                    a.sub_reg(sf, 2, 0, 1);
                    a.sub_reg(sf, 2, 2, 3);
                    cin_reg = Some(3);
                }
                M::And | M::Test => a.and_reg(sf, 2, 0, 1),
                M::Or => a.orr_reg(sf, 2, 0, 1),
                M::Xor => a.eor_reg(sf, 2, 0, 1),
                _ => unreachable!(),
            }
            // Write memory destination BEFORE committing flags! (Save X0,X1,X3 on SP if mem write + flags.)
            if is_write && is_mem_dst {
                if want_flags != 0 {
                    a.sub_imm(1, X_SP, X_SP, 32);
                    a.stp_off(0, 1, 0);
                    a.stp_off(2, 3, 16);
                }
                a.mov_reg(1, 0, 2); // value in X0 for emit_mem_write
                let sz = (bits / 8) as u32;
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, sz, 0, ip, idx, fault_patches);
                if want_flags != 0 {
                    a.ldp_off(0, 1, 0);
                    a.ldp_off(2, 3, 16);
                    a.add_imm(1, X_SP, X_SP, 32);
                }
            } else if is_write {
                store_gpr(a, 2, reg_info(insn.op0_register()).unwrap(), T2);
            }
            if want_flags != 0 {
                match m {
                    M::Add => emit_flags_arith(a, 0, 1, 2, bits, false, false, None),
                    M::Adc => emit_flags_arith(a, 0, 1, 2, bits, false, false, cin_reg),
                    M::Sub | M::Cmp => emit_flags_arith(a, 0, 1, 2, bits, true, false, None),
                    M::Sbb => emit_flags_arith(a, 0, 1, 2, bits, true, false, cin_reg),
                    M::And | M::Or | M::Xor | M::Test => {
                        emit_flags_logic(a, 2, bits, T5, T2, T3);
                        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                    }
                    _ => unreachable!(),
                }
            }
            return false;
        }
        M::Inc | M::Dec | M::Neg | M::Not => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            load_op(a, insn, 0, 0, ip, idx, fault_patches);
            match m {
                M::Inc => {
                    a.mov_imm32(1, 1);
                    a.add_reg(sf, 2, 0, 1);
                }
                M::Dec => {
                    a.mov_imm32(1, 1);
                    a.sub_reg(sf, 2, 0, 1);
                }
                M::Neg => {
                    a.mov_reg(1, 1, 0);
                    a.movz(1, 0, 0, 0);
                    a.sub_reg(sf, 2, 0, 1);
                }
                M::Not => a.mvn_reg(sf, 2, 0),
                _ => unreachable!(),
            }
            if insn.op_kind(0) == OpKind::Memory {
                if want_flags != 0 && m != M::Not {
                    a.sub_imm(1, X_SP, X_SP, 32);
                    a.stp_off(0, 1, 0);
                    a.str_uoff(3, 2, X_SP, 16);
                }
                a.mov_reg(1, 0, 2);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                if want_flags != 0 && m != M::Not {
                    a.ldp_off(0, 1, 0);
                    a.ldr_uoff(3, 2, X_SP, 16);
                    a.add_imm(1, X_SP, X_SP, 32);
                }
            } else {
                store_gpr(a, 2, reg_info(insn.op0_register()).unwrap(), T2);
            }
            if want_flags != 0 {
                match m {
                    M::Inc => emit_flags_arith(a, 0, 1, 2, bits, false, true, None),
                    M::Dec => emit_flags_arith(a, 0, 1, 2, bits, true, true, None),
                    M::Neg => emit_flags_arith(a, 0, 1, 2, bits, true, false, None),
                    M::Not => {}
                    _ => unreachable!(),
                }
            }
            return false;
        }
        M::Shl | M::Sal | M::Shr | M::Sar => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            let mask_bits = if bits == 64 { 6 } else { 5 };
            load_op(a, insn, 0, 0, ip, idx, fault_patches);
            if insn.op_kind(1) == OpKind::Register {
                load_gpr64(a, 1, 1); // CL
                a.and_imm_mask(0, 1, 1, mask_bits);
            } else {
                let c = (read_imm(insn, 1) as u32) & ((1u32 << mask_bits) - 1);
                a.mov_imm32(1, c);
            }
            // Perform shift into X2 (if count==0, X2==X0 and skip flags).
            match m {
                M::Shl | M::Sal => a.lsl_reg(sf, 2, 0, 1),
                M::Shr => a.lsr_reg(sf, 2, 0, 1),
                M::Sar => a.asr_reg(sf, 2, 0, 1),
                _ => unreachable!(),
            }
            if insn.op_kind(0) == OpKind::Memory {
                if want_flags != 0 {
                    a.sub_imm(1, X_SP, X_SP, 32);
                    a.stp_off(0, 1, 0);
                    a.str_uoff(3, 2, X_SP, 16);
                }
                a.mov_reg(1, 0, 2);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                if want_flags != 0 {
                    a.ldp_off(0, 1, 0);
                    a.ldr_uoff(3, 2, X_SP, 16);
                    a.add_imm(1, X_SP, X_SP, 32);
                }
            } else {
                store_gpr(a, 2, reg_info(insn.op0_register()).unwrap(), T2);
            }
            if want_flags != 0 {
                let b_zero = a.cbz_placeholder(0, 1);
                emit_flags_logic(a, 2, bits, T5, T2, T3);
                // CF: last shifted-out bit -> bit 0
                match m {
                    M::Shl | M::Sal => {
                        // bit (bits - count) of original value `0`
                        a.mov_imm32(T2, bits as u32);
                        a.sub_reg(0, T2, T2, 1);
                        a.lsr_reg(sf, T3, 0, T2);
                        a.and_imm_mask(0, T3, T3, 1);
                        a.orr_reg(0, T5, T5, T3);
                        // For count == 1: OF = MSB(res) ^ CF
                        a.cmp_imm(0, 1, 1);
                        let b_not1 = a.b_cond_placeholder(CC_NE);
                        a.ubfx(sf, T2, 2, (bits - 1) as u32, 1);
                        a.eor_reg(0, T2, T2, T3);
                        a.lsl_imm(0, T2, T2, 5);
                        a.orr_reg(0, T5, T5, T2);
                        let end1 = a.pos();
                        a.patch_b_cond(b_not1, end1);
                    }
                    M::Shr | M::Sar => {
                        // bit (count - 1) of original value `0`
                        a.sub_imm(0, T2, 1, 1);
                        a.lsr_reg(sf, T3, 0, T2);
                        a.and_imm_mask(0, T3, T3, 1);
                        a.orr_reg(0, T5, T5, T3);
                        // For count == 1: SHR sets OF = MSB(src); SAR sets OF = 0.
                        if m == M::Shr {
                            a.cmp_imm(0, 1, 1);
                            let b_not1 = a.b_cond_placeholder(CC_NE);
                            a.ubfx(sf, T2, 0, (bits - 1) as u32, 1);
                            a.lsl_imm(0, T2, T2, 5);
                            a.orr_reg(0, T5, T5, T2);
                            let end1 = a.pos();
                            a.patch_b_cond(b_not1, end1);
                        }
                    }
                    _ => unreachable!(),
                }
                a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                let after = a.pos();
                a.patch_cb(b_zero, after);
            }
            return false;
        }
        M::Imul => {
            let dri = reg_info(insn.op0_register()).unwrap();
            let bits = dri.bits;
            let sf = if bits == 64 { 1 } else { 0 };
            if insn.op_count() == 2 {
                load_gpr(a, 0, dri);
                if insn.op_kind(1) == OpKind::Memory {
                    a.sub_imm(1, X_SP, X_SP, 16);
                    a.str_uoff(3, 0, X_SP, 0);
                    load_op(a, insn, 1, 1, ip, idx, fault_patches);
                    a.ldr_uoff(3, 0, X_SP, 0);
                    a.add_imm(1, X_SP, X_SP, 16);
                } else {
                    load_op(a, insn, 1, 1, ip, idx, fault_patches);
                }
            } else {
                load_op(a, insn, 1, 0, ip, idx, fault_patches);
                a.mov_imm64(1, read_imm(insn, 2));
            }
            a.mul_reg(sf, 2, 0, 1);
            store_gpr(a, 2, dri, T2);
            if want_flags != 0 {
                // CF = OF = (full_signed != sign_extend(low))
                if bits == 64 {
                    a.smulh(T2, 0, 1);
                    a.asr_imm(1, T3, 2, 63);
                    a.cmp_reg(1, T2, T3);
                } else {
                    a.smull(T2, 0, 1);
                    a.sbfx(1, T3, 2, 0, 32);
                    a.cmp_reg(1, T2, T3);
                }
                a.cset(0, T4, CC_NE);
                a.lsl_imm(0, T5, T4, 5);
                a.orr_reg(0, T4, T4, T5); // CF (bit 0) | OF (bit 5)
                a.str_uoff(0, T4, X_STATE, OFF_FLAGS);
            }
            return false;
        }
        M::Jmp => {
            if insn.op_kind(0) == OpKind::NearBranch64 {
                a.mov_imm64(T0, insn.near_branch64());
            } else {
                load_op(a, insn, 0, T0, ip, idx, fault_patches);
            }
            a.add_imm(1, X_RET, X_RET, 1);
            a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
            a.str_uoff(3, T0, X_STATE, OFF_RIP);
            a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
            a.mov_imm32(0, EXIT_CHAIN);
            emit_epilogue(a);
            return true;
        }
        M::Call => {
            // Load target FIRST (if indirect) before touching guest stack!
            if insn.op_kind(0) == OpKind::NearBranch64 {
                a.mov_imm64(1, insn.near_branch64());
            } else {
                load_op(a, insn, 0, 1, ip, idx, fault_patches);
            }
            // Save target on AArch64 stack across checked guest stack push.
            a.sub_imm(1, X_SP, X_SP, 16);
            a.str_uoff(3, 1, X_SP, 0);
            a.mov_imm64(0, next_ip);
            load_gpr64(a, T2, 4); // RSP
            a.sub_imm(1, T2, T2, 8);
            emit_mem_write(a, T2, 8, 0, ip, idx, fault_patches);
            // Push succeeded -> commit RSP and chain to saved target!
            load_gpr64(a, T2, 4);
            a.sub_imm(1, T2, T2, 8);
            a.str_uoff(3, T2, X_STATE, OFF_GPRS + 4 * 8);
            a.ldr_uoff(3, T0, X_SP, 0);
            a.add_imm(1, X_SP, X_SP, 16);
            a.add_imm(1, X_RET, X_RET, 1);
            a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
            a.str_uoff(3, T0, X_STATE, OFF_RIP);
            a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
            a.mov_imm32(0, EXIT_CHAIN);
            emit_epilogue(a);
            return true;
        }
        M::Ret => {
            let pop_extra = if insn.op_count() == 1 {
                read_imm(insn, 0) as u32
            } else {
                0
            };
            load_gpr64(a, T2, 4); // RSP
            emit_mem_read(a, T2, 8, T0, ip, idx, fault_patches);
            load_gpr64(a, T2, 4);
            a.add_imm(1, T2, T2, 8 + pop_extra);
            a.str_uoff(3, T2, X_STATE, OFF_GPRS + 4 * 8);
            a.add_imm(1, X_RET, X_RET, 1);
            a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
            a.str_uoff(3, T0, X_STATE, OFF_RIP);
            a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
            a.mov_imm32(0, EXIT_CHAIN);
            emit_epilogue(a);
            return true;
        }
        // --- Scalar SSE FP & XMM moves ---
        M::Movss => {
            if insn.op_kind(0) == OpKind::Memory {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.fmov_s_to_w(0, 0);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, 4, 0, ip, idx, fault_patches);
            } else if insn.op_kind(1) == OpKind::Memory {
                let d = xmm_idx(insn.op0_register()).unwrap();
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 4, 0, ip, idx, fault_patches);
                // Per Intel SDM, movss xmm, m32 zeroes upper 96 bits.
                a.movz(1, 1, 0, 0);
                a.str_uoff(2, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                a.str_uoff(2, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 4);
                a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
            } else {
                let d = xmm_idx(insn.op0_register()).unwrap();
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Movsd => {
            if insn.op_kind(0) == OpKind::Memory {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.fmov_d_to_x(0, 0);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, 8, 0, ip, idx, fault_patches);
            } else if insn.op_kind(1) == OpKind::Memory {
                let d = xmm_idx(insn.op0_register()).unwrap();
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 8, 0, ip, idx, fault_patches);
                // Per Intel SDM, movsd xmm, m64 zeroes upper 64 bits.
                a.movz(1, 1, 0, 0);
                a.str_uoff(3, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
            } else {
                let d = xmm_idx(insn.op0_register()).unwrap();
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Movaps | M::Movups | M::Movdqa | M::Movdqu => {
            if insn.op_kind(0) == OpKind::Memory {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write128(a, T2, 0, ip, idx, fault_patches);
            } else if insn.op_kind(1) == OpKind::Memory {
                let d = xmm_idx(insn.op0_register()).unwrap();
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 0, ip, idx, fault_patches);
                a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                let d = xmm_idx(insn.op0_register()).unwrap();
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Xorps | M::Xorpd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            a.eor_16b(0, 0, 1);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Addss | M::Subss | M::Mulss | M::Divss | M::Addsd | M::Subsd | M::Mulsd | M::Divsd => {
            let is_f64 = matches!(m, M::Addsd | M::Subsd | M::Mulsd | M::Divsd);
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                if is_f64 {
                    a.fmov_x_to_d(1, 0);
                } else {
                    a.fmov_w_to_s(1, 0);
                }
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                if is_f64 {
                    a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
                } else {
                    a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
                }
            }
            if is_f64 {
                a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            match m {
                M::Addss | M::Addsd => a.fadd(is_f64, 0, 0, 1),
                M::Subss | M::Subsd => a.fsub(is_f64, 0, 0, 1),
                M::Mulss | M::Mulsd => a.fmul(is_f64, 0, 0, 1),
                M::Divss | M::Divsd => a.fdiv(is_f64, 0, 0, 1),
                _ => unreachable!(),
            }
            if is_f64 {
                a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Cvtsi2ss | M::Cvtsi2sd => {
            let is_f64 = m == M::Cvtsi2sd;
            let d = xmm_idx(insn.op0_register()).unwrap();
            let sbits = load_op(a, insn, 1, 0, ip, idx, fault_patches);
            a.scvtf(sbits == 64, is_f64, 0, 0);
            if is_f64 {
                a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Cvtss2sd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 4, 0, ip, idx, fault_patches);
                a.fmov_w_to_s(1, 0);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.fcvt_s_to_d(0, 1);
            a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvtsd2ss => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 8, 0, ip, idx, fault_patches);
                a.fmov_x_to_d(1, 0);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.fcvt_d_to_s(0, 1);
            a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Ucomiss | M::Ucomisd => {
            let is_f64 = m == M::Ucomisd;
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                if is_f64 {
                    a.fmov_x_to_d(1, 0);
                } else {
                    a.fmov_w_to_s(1, 0);
                }
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                if is_f64 {
                    a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
                } else {
                    a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
                }
            }
            if is_f64 {
                a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            if want_flags != 0 {
                a.fcmp(is_f64, 0, 1);
                // Map AArch64 NZCV to x86 ZF/PF/CF (OF=SF=AF=0):
                // Unordered (VS): ZF=1, PF=1, CF=1 (0x0b)
                // Equal     (EQ): ZF=1, PF=0, CF=0 (0x08)
                // Less      (MI): ZF=0, PF=0, CF=1 (0x01)
                // Greater   (else): 0x00
                let b_un = a.b_cond_placeholder(CC_VS);
                let b_eq = a.b_cond_placeholder(CC_EQ);
                let b_lt = a.b_cond_placeholder(CC_MI);
                a.mov_imm32(T5, 0x00);
                let b_st = a.b_placeholder();
                let l_un = a.pos();
                a.patch_b_cond(b_un, l_un);
                a.mov_imm32(T5, (F_ZF | F_PF | F_CF) as u32);
                let b_st2 = a.b_placeholder();
                let l_eq = a.pos();
                a.patch_b_cond(b_eq, l_eq);
                a.mov_imm32(T5, F_ZF as u32);
                let b_st3 = a.b_placeholder();
                let l_lt = a.pos();
                a.patch_b_cond(b_lt, l_lt);
                a.mov_imm32(T5, F_CF as u32);
                let l_st = a.pos();
                a.patch_b(b_st, l_st);
                a.patch_b(b_st2, l_st);
                a.patch_b(b_st3, l_st);
                a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
            }
            return false;
        }
        _ => {
            let cc = x86_cond_code(m).expect("supported mnemonic");
            if is_jcc_mnem(m) {
                emit_eval_cond(a, cc, T0, T1, T2);
                a.mov_imm64(T1, insn.near_branch64());
                a.mov_imm64(T2, next_ip);
                a.cmp_imm(0, T0, 0);
                a.csel(1, T0, T1, T2, CC_NE);
                a.add_imm(1, X_RET, X_RET, 1);
                a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
                a.str_uoff(3, T0, X_STATE, OFF_RIP);
                a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
                a.mov_imm32(0, EXIT_CHAIN);
                emit_epilogue(a);
                return true;
            }
            if is_cmov_mnem(m) {
                let dri = reg_info(insn.op0_register()).unwrap();
                // Per Intel SDM, 32-bit CMOVcc zeroes upper 32 bits even when condition is FALSE!
                emit_eval_cond(a, cc, T0, T1, T2);
                let b_skip = a.cbz_placeholder(0, T0);
                load_op(a, insn, 1, 0, ip, idx, fault_patches);
                store_gpr(a, 0, dri, T2);
                let b_end = a.b_placeholder();
                let l_skip = a.pos();
                a.patch_cb(b_skip, l_skip);
                if dri.bits == 32 {
                    load_gpr(a, 0, dri);
                    store_gpr(a, 0, dri, T2);
                }
                let l_end = a.pos();
                a.patch_b(b_end, l_end);
                return false;
            }
            if is_set_mnem(m) {
                emit_eval_cond(a, cc, 0, T1, T2);
                store_op_val_in_t0_or_t1(a, insn, 0, 0, ip, idx, fault_patches);
                return false;
            }
            unreachable!("unhandled JIT mnemonic {m:?}")
        }
    }
}
