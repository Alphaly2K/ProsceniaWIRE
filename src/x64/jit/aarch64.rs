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
    ENTRY_CACHE_MASK, EXIT_BUDGET, EXIT_CHAIN, EXIT_FAULT, TLB_MASK,
};

// Offsets into #[repr(C)] JitState (verified by const asserts in jit.rs).
const OFF_GPRS: u32 = 0; // [u64; 16] (128 bytes)
const OFF_XMMS: u32 = 128; // [V128Bits; 16] (256 bytes)
const OFF_RIP: u32 = 384;
const OFF_GS_BASE: u32 = 392;
const OFF_FLAGS: u32 = 400; // u8
const OFF_SMC_EXIT: u32 = 401; // u8
const OFF_EXIT_TARGET: u32 = 408;
const OFF_FAULT_RIP: u32 = 416;
const OFF_RETIRED: u32 = 424;
const OFF_BUDGET: u32 = 432;
const OFF_MEM_CTX: u32 = 440;
const OFF_CHAINED: u32 = 448;
const OFF_YMM_ZERO_MASK: u32 = 456; // u16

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
const X_CACHE: u32 = 25;
const X_DISPATCH: u32 = 26;
const X_EXIT: u32 = 27;
const X_CHAINED: u32 = 28;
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
const CC_GE: u32 = 0b1010;
const CC_LT: u32 = 0b1011;
const CC_GT: u32 = 0b1100;

pub(crate) struct TrampolineMeta {
    pub(crate) code_words: Vec<u32>,
    pub(crate) entry_offset: usize,
}

pub(crate) struct DirectExit {
    pub(crate) branch_word_idx: usize,
    pub(crate) target_rip: u64,
}

pub(crate) struct CompiledBlockMeta {
    pub(crate) code_words: Vec<u32>,
    pub(crate) direct_exits: Vec<DirectExit>,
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
    fn br(&mut self, rn: u32) {
        self.emit(0xd61f_0000 | (rn << 5));
    }
    fn adr(&mut self, rd: u32, word_off: i32) {
        let byte_off = word_off * 4;
        let immlo = (byte_off as u32) & 0x3;
        let immhi = ((byte_off >> 2) as u32) & 0x7_ffff;
        self.emit(0x1000_0000 | (immlo << 29) | (immhi << 5) | rd);
    }
    fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }
    fn cbnz_placeholder(&mut self, sf: u32, rt: u32) -> usize {
        let idx = self.pos();
        self.emit((sf << 31) | 0x3500_0000 | rt);
        idx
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
    fn cset(&mut self, sf: u32, rd: u32, cond: u32) {
        self.emit((sf << 31) | 0x1a9f_07e0 | ((cond ^ 1) << 12) | rd);
    }

    // --- Arithmetic / Logic (register) ---
    fn add_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x0b00_0000 | (rm << 16) | (rn << 5) | rd);
    }
    fn adds_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x2b00_0000 | (rm << 16) | (rn << 5) | rd);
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
    fn rbit(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5ac0_0000 | (rn << 5) | rd);
    }
    fn clz(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5ac0_1000 | (rn << 5) | rd);
    }
    fn ror_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_2c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9bc0_7c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn umull(&mut self, rd: u32, rn: u32, rm: u32) {
        // UMADDL rd, wn, wm, XZR
        self.emit(0x9ba0_7c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn udiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_0800 | (rm << 16) | (rn << 5) | rd);
    }
    fn sdiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1ac0_0c00 | (rm << 16) | (rn << 5) | rd);
    }
    fn ldp_base(&mut self, rt: u32, rt2: u32, rn: u32, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7f;
        self.emit(0xa940_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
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
    fn fneg(&mut self, is_f64: bool, vd: u32, vn: u32) {
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1e21_4000 | (ftype << 22) | (vn << 5) | vd);
    }
    fn fmadd(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32, va: u32) {
        // vd = va + vn * vm (fused, single rounding)
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1f00_0000 | (ftype << 22) | (vm << 16) | (va << 10) | (vn << 5) | vd);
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
    fn and_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e20_1c00 | (vm << 16) | (vn << 5) | vd);
    }
    fn bic_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        // vd = vn & ~vm
        self.emit(0x4e60_1c00 | (vm << 16) | (vn << 5) | vd);
    }
    fn orr_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4ea0_1c00 | (vm << 16) | (vn << 5) | vd);
    }
    fn fsqrt(&mut self, is_f64: bool, vd: u32, vn: u32) {
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1e21_c000 | (ftype << 22) | (vn << 5) | vd);
    }
    fn fcsel(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32, cond: u32) {
        let ftype = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x1e20_0c00 | (ftype << 22) | (vm << 16) | (cond << 12) | (vn << 5) | vd);
    }
    fn fcvtzs(&mut self, dst_64: bool, src_f64: bool, rd: u32, vn: u32) {
        let sf = if dst_64 { 1u32 } else { 0u32 };
        let ftype = if src_f64 { 1u32 } else { 0u32 };
        self.emit((sf << 31) | 0x1e38_0000 | (ftype << 22) | (vn << 5) | rd);
    }
    fn cnt_8b(&mut self, vd: u32, vn: u32) {
        self.emit(0x0e20_5800 | (vn << 5) | vd);
    }
    fn addv_8b(&mut self, vd: u32, vn: u32) {
        self.emit(0x0e31_b800 | (vn << 5) | vd);
    }
    fn umov_b0(&mut self, rd: u32, vn: u32) {
        // UMOV Wd, Vn.B[0]
        self.emit(0x0e01_3c00 | (vn << 5) | rd);
    }
    fn movi_zero_16b(&mut self, vd: u32) {
        self.emit(0x4f00_e400 | vd);
    }
    fn bsl_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        // Per bit: vd ? vn : vm
        self.emit(0x6e60_1c00 | (vm << 16) | (vn << 5) | vd);
    }
    fn fadd_v(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x4e20_d400 | (sz << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn fsub_v(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x4ea0_d400 | (sz << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn fmul_v(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x6e20_dc00 | (sz << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn fdiv_v(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x6e20_fc00 | (sz << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn fsqrt_v(&mut self, is_f64: bool, vd: u32, vn: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x6ea1_f800 | (sz << 22) | (vn << 5) | vd);
    }
    fn fcmgt_v(&mut self, is_f64: bool, vd: u32, vn: u32, vm: u32) {
        let sz = if is_f64 { 1u32 } else { 0u32 };
        self.emit(0x6ea0_e400 | (sz << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn fcmge_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20_e400 | (vm << 16) | (vn << 5) | vd);
    }
    fn scvtf_4s(&mut self, vd: u32, vn: u32) {
        self.emit(0x4e21_d800 | (vn << 5) | vd);
    }
    fn scvtf_2d(&mut self, vd: u32, vn: u32) {
        self.emit(0x4e61_d800 | (vn << 5) | vd);
    }
    fn fcvtzs_4s(&mut self, vd: u32, vn: u32) {
        self.emit(0x4ea1_b800 | (vn << 5) | vd);
    }
    fn fcvtl_2d(&mut self, vd: u32, vn: u32) {
        self.emit(0x0e21_7800 | (vn << 5) | vd);
    }
    fn fcvtn_2s(&mut self, vd: u32, vn: u32) {
        // Upper 64 bits of vd are zeroed by hardware.
        self.emit(0x0e21_6800 | (vn << 5) | vd);
    }
    fn sxtl_2d_2s(&mut self, vd: u32, vn: u32) {
        // SSHLL Vd.2D, Vn.2S, #0
        self.emit(0x0f20_a400 | (vn << 5) | vd);
    }
    fn dup_4s(&mut self, vd: u32, rn: u32) {
        self.emit(0x4e04_0c00 | (rn << 5) | vd);
    }
    fn add_v(&mut self, size: u32, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e20_8400 | (size << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn sub_v(&mut self, size: u32, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20_8400 | (size << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn cmeq_v(&mut self, size: u32, vd: u32, vn: u32, vm: u32) {
        self.emit(0x6e20_8c00 | (size << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn zip1_v(&mut self, size: u32, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e00_3800 | (size << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn zip2_v(&mut self, size: u32, vd: u32, vn: u32, vm: u32) {
        self.emit(0x4e00_7800 | (size << 22) | (vm << 16) | (vn << 5) | vd);
    }
    fn ext_16b(&mut self, vd: u32, vn: u32, vm: u32, imm4: u32) {
        debug_assert!(imm4 < 16);
        self.emit(0x6e00_0000 | (vm << 16) | (imm4 << 11) | (vn << 5) | vd);
    }
    fn ins_s(&mut self, vd: u32, dst_idx: u32, vn: u32, src_idx: u32) {
        let imm5 = (dst_idx << 3) | 0b00100;
        let imm4 = src_idx << 2;
        self.emit(0x6e00_0400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd);
    }
    fn ins_d(&mut self, vd: u32, dst_idx: u32, vn: u32, src_idx: u32) {
        let imm5 = (dst_idx << 4) | 0b01000;
        let imm4 = src_idx << 3;
        self.emit(0x6e00_0400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd);
    }
    fn shl_4s(&mut self, vd: u32, vn: u32, sh: u32) {
        debug_assert!(sh < 32);
        self.emit(0x4f00_5400 | ((32 + sh) << 16) | (vn << 5) | vd);
    }
    fn ushr_4s(&mut self, vd: u32, vn: u32, sh: u32) {
        debug_assert!((1..32).contains(&sh));
        self.emit(0x6f00_0400 | ((64 - sh) << 16) | (vn << 5) | vd);
    }
    fn sshr_4s(&mut self, vd: u32, vn: u32, sh: u32) {
        debug_assert!((1..=32).contains(&sh));
        let eff = sh.min(31);
        self.emit(0x4f00_0400 | ((64 - eff) << 16) | (vn << 5) | vd);
    }
    fn shl_2d(&mut self, vd: u32, vn: u32, sh: u32) {
        debug_assert!(sh < 64);
        self.emit(0x4f00_5400 | ((64 + sh) << 16) | (vn << 5) | vd);
    }
    fn ushr_2d(&mut self, vd: u32, vn: u32, sh: u32) {
        debug_assert!((1..64).contains(&sh));
        self.emit(0x6f00_0400 | ((128 - sh) << 16) | (vn << 5) | vd);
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
        M::Ucomiss | M::Ucomisd | M::Comiss | M::Comisd => (0, F_ALL),
        M::Rol | M::Ror => (F_ALL, F_ALL), // count==0 preserves flags
        M::Bt | M::Bts | M::Btr | M::Btc => (0, F_CF),
        M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt | M::Popcnt => (0, F_ALL),
        M::Cmpxchg | M::Xadd => (0, F_ALL),
        M::Mul => (0, F_ALL),
        M::Div | M::Idiv => (0, 0),
        M::Nop
        | M::Endbr64
        | M::Prefetchw
        | M::Prefetcht0
        | M::Prefetcht1
        | M::Prefetcht2
        | M::Prefetchnta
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
        | M::Xchg
        | M::Movss
        | M::Movsd
        | M::Movd
        | M::Movq
        | M::Movaps
        | M::Movups
        | M::Movdqa
        | M::Movdqu
        | M::Movlhps
        | M::Movhlps
        | M::Addss
        | M::Addsd
        | M::Addps
        | M::Addpd
        | M::Subss
        | M::Subsd
        | M::Subps
        | M::Subpd
        | M::Mulss
        | M::Mulsd
        | M::Mulps
        | M::Mulpd
        | M::Divss
        | M::Divsd
        | M::Divps
        | M::Divpd
        | M::Sqrtss
        | M::Sqrtsd
        | M::Sqrtps
        | M::Sqrtpd
        | M::Minss
        | M::Maxss
        | M::Minsd
        | M::Maxsd
        | M::Minps
        | M::Maxps
        | M::Minpd
        | M::Maxpd
        | M::Shufps
        | M::Shufpd
        | M::Pshufd
        | M::Unpcklps
        | M::Unpckhps
        | M::Unpcklpd
        | M::Unpckhpd
        | M::Punpcklbw
        | M::Punpcklwd
        | M::Punpckldq
        | M::Punpcklqdq
        | M::Punpckhbw
        | M::Punpckhwd
        | M::Punpckhdq
        | M::Punpckhqdq
        | M::Xorps
        | M::Xorpd
        | M::Orps
        | M::Orpd
        | M::Andps
        | M::Andpd
        | M::Andnps
        | M::Andnpd
        | M::Pxor
        | M::Por
        | M::Pand
        | M::Pandn
        | M::Paddb
        | M::Paddw
        | M::Paddd
        | M::Paddq
        | M::Psubb
        | M::Psubw
        | M::Psubd
        | M::Psubq
        | M::Pcmpeqb
        | M::Pcmpeqw
        | M::Pcmpeqd
        | M::Psrldq
        | M::Pslldq
        | M::Pslld
        | M::Psrld
        | M::Psrad
        | M::Psllq
        | M::Psrlq
        | M::Pmovmskb
        | M::Cvtsi2ss
        | M::Cvtsi2sd
        | M::Cvttss2si
        | M::Cvttsd2si
        | M::Cvtdq2ps
        | M::Cvttps2dq
        | M::Cvtps2pd
        | M::Cvtpd2ps
        | M::Cvtdq2pd
        | M::Cvtss2sd
        | M::Cvtsd2ss
        | M::Vmovdqu
        | M::Vmovdqa
        | M::Vmovups
        | M::Vmovaps
        | M::Vmovupd
        | M::Vmovapd
        | M::Vmovsd
        | M::Vmovss
        | M::Vmovq
        | M::Vmovd
        | M::Vaddsd
        | M::Vsubsd
        | M::Vmulsd
        | M::Vdivsd
        | M::Vaddss
        | M::Vsubss
        | M::Vmulss
        | M::Vdivss
        | M::Vxorps
        | M::Vxorpd
        | M::Vpxor
        | M::Vfmadd132sd
        | M::Vfmadd213sd
        | M::Vfmadd231sd
        | M::Vfmadd132ss
        | M::Vfmadd213ss
        | M::Vfmadd231ss
        | M::Vfmsub132sd
        | M::Vfmsub213sd
        | M::Vfmsub231sd
        | M::Vfmsub132ss
        | M::Vfmsub213ss
        | M::Vfmsub231ss => (0, 0),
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
    if i.has_rep_prefix() || i.has_repne_prefix() {
        return false;
    }
    // ProsceniaWIRE executes guest threads cooperatively on a single host thread,
    // so valid LOCK-prefixed memory RMW ops match `Cpu64::execute_decoded` exactly.
    if i.has_lock_prefix()
        && (i.op_count() == 0
            || i.op_kind(0) != OpKind::Memory
            || !matches!(
                m,
                M::Xchg
                    | M::Cmpxchg
                    | M::Xadd
                    | M::Bts
                    | M::Btr
                    | M::Btc
                    | M::Add
                    | M::Adc
                    | M::Sub
                    | M::Sbb
                    | M::And
                    | M::Or
                    | M::Xor
                    | M::Inc
                    | M::Dec
                    | M::Neg
                    | M::Not
            ))
    {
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
        M::Nop
        | M::Endbr64
        | M::Prefetchw
        | M::Prefetcht0
        | M::Prefetcht1
        | M::Prefetcht2
        | M::Prefetchnta
        | M::Cdq
        | M::Cqo
        | M::Cdqe
        | M::Cwde => true,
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
        M::Shl | M::Sal | M::Shr | M::Sar | M::Rol | M::Ror => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && if matches!(m, M::Rol | M::Ror) {
                    matches!(op_bits(i, 0), Some(32 | 64))
                } else {
                    matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
                }
                && (is_imm(i, 1) || (i.op_kind(1) == OpKind::Register && i.op1_register() == R::CL))
        }
        M::Bt | M::Bts | M::Btr | M::Btc => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(16 | 32 | 64))
                && (is_gp_reg(i, 1) || is_imm(i, 1))
        }
        M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt | M::Popcnt => {
            i.op_count() == 2
                && is_gp_reg(i, 0)
                && (is_gp_reg(i, 1) || i.op_kind(1) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(32 | 64))
        }
        M::Xchg => {
            i.op_count() == 2
                && ((is_gp_reg(i, 0) && is_gp_reg(i, 1))
                    || (i.op_kind(0) == OpKind::Memory && is_gp_reg(i, 1))
                    || (is_gp_reg(i, 0) && i.op_kind(1) == OpKind::Memory))
                && matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
        }
        M::Cmpxchg | M::Xadd => {
            i.op_count() == 2
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && is_gp_reg(i, 1)
                && matches!(op_bits(i, 0), Some(8 | 16 | 32 | 64))
        }
        M::Mul | M::Div | M::Idiv => {
            i.op_count() == 1
                && (is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(32 | 64))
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
        M::Movd | M::Movq => {
            i.op_count() == 2
                && ((is_xmm(i, 0)
                    && (is_gp_reg(i, 1) || is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory))
                    || ((is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory) && is_xmm(i, 1)))
        }
        M::Addss
        | M::Addsd
        | M::Addps
        | M::Addpd
        | M::Subss
        | M::Subsd
        | M::Subps
        | M::Subpd
        | M::Mulss
        | M::Mulsd
        | M::Mulps
        | M::Mulpd
        | M::Divss
        | M::Divsd
        | M::Divps
        | M::Divpd
        | M::Sqrtss
        | M::Sqrtsd
        | M::Sqrtps
        | M::Sqrtpd
        | M::Minss
        | M::Maxss
        | M::Minsd
        | M::Maxsd
        | M::Minps
        | M::Maxps
        | M::Minpd
        | M::Maxpd
        | M::Unpcklps
        | M::Unpckhps
        | M::Unpcklpd
        | M::Unpckhpd
        | M::Punpcklbw
        | M::Punpcklwd
        | M::Punpckldq
        | M::Punpcklqdq
        | M::Punpckhbw
        | M::Punpckhwd
        | M::Punpckhdq
        | M::Punpckhqdq
        | M::Xorps
        | M::Xorpd
        | M::Orps
        | M::Orpd
        | M::Andps
        | M::Andpd
        | M::Andnps
        | M::Andnpd
        | M::Pxor
        | M::Por
        | M::Pand
        | M::Pandn
        | M::Paddb
        | M::Paddw
        | M::Paddd
        | M::Paddq
        | M::Psubb
        | M::Psubw
        | M::Psubd
        | M::Psubq
        | M::Pcmpeqb
        | M::Pcmpeqw
        | M::Pcmpeqd
        | M::Cvtdq2ps
        | M::Cvttps2dq
        | M::Cvtps2pd
        | M::Cvtpd2ps
        | M::Cvtdq2pd
        | M::Cvtss2sd
        | M::Cvtsd2ss
        | M::Ucomiss
        | M::Ucomisd
        | M::Comiss
        | M::Comisd => {
            i.op_count() == 2 && is_xmm(i, 0) && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory)
        }
        M::Movlhps | M::Movhlps => i.op_count() == 2 && is_xmm(i, 0) && is_xmm(i, 1),
        M::Shufps | M::Shufpd | M::Pshufd => {
            i.op_count() == 3
                && is_xmm(i, 0)
                && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory)
                && is_imm(i, 2)
        }
        M::Psrldq | M::Pslldq | M::Pslld | M::Psrld | M::Psrad | M::Psllq | M::Psrlq => {
            i.op_count() == 2 && is_xmm(i, 0) && is_imm(i, 1)
        }
        M::Pmovmskb => {
            i.op_count() == 2
                && is_gp_reg(i, 0)
                && is_xmm(i, 1)
                && matches!(op_bits(i, 0), Some(32 | 64))
        }
        // 128-bit XMM-only VEX/AVX/FMA3 (any YMM operand falls back cleanly).
        M::Vmovdqu | M::Vmovdqa | M::Vmovups | M::Vmovaps | M::Vmovupd | M::Vmovapd => {
            i.op_count() == 2
                && ((is_xmm(i, 0) && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory))
                    || (i.op_kind(0) == OpKind::Memory && is_xmm(i, 1)))
        }
        M::Vmovsd | M::Vmovss => {
            (i.op_count() == 2
                && ((is_xmm(i, 0) && i.op_kind(1) == OpKind::Memory)
                    || (i.op_kind(0) == OpKind::Memory && is_xmm(i, 1))))
                || (i.op_count() == 3 && is_xmm(i, 0) && is_xmm(i, 1) && is_xmm(i, 2))
        }
        M::Vmovq | M::Vmovd => {
            i.op_count() == 2
                && ((is_xmm(i, 0)
                    && (is_gp_reg(i, 1) || is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory))
                    || ((is_gp_reg(i, 0) || i.op_kind(0) == OpKind::Memory) && is_xmm(i, 1)))
        }
        M::Vaddsd
        | M::Vsubsd
        | M::Vmulsd
        | M::Vdivsd
        | M::Vaddss
        | M::Vsubss
        | M::Vmulss
        | M::Vdivss
        | M::Vxorps
        | M::Vxorpd
        | M::Vpxor
        | M::Vfmadd132sd
        | M::Vfmadd213sd
        | M::Vfmadd231sd
        | M::Vfmadd132ss
        | M::Vfmadd213ss
        | M::Vfmadd231ss
        | M::Vfmsub132sd
        | M::Vfmsub213sd
        | M::Vfmsub231sd
        | M::Vfmsub132ss
        | M::Vfmsub213ss
        | M::Vfmsub231ss => {
            i.op_count() == 3
                && is_xmm(i, 0)
                && is_xmm(i, 1)
                && (is_xmm(i, 2) || i.op_kind(2) == OpKind::Memory)
        }
        M::Cvttss2si | M::Cvttsd2si => {
            i.op_count() == 2
                && is_gp_reg(i, 0)
                && (is_xmm(i, 1) || i.op_kind(1) == OpKind::Memory)
                && matches!(op_bits(i, 0), Some(32 | 64))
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

pub(crate) fn emit_trampoline() -> TrampolineMeta {
    let mut a = Asm::new();
    let entry_offset = a.pos();
    // Save callee-saved X19..X28 + X29/X30 (96-byte 16B-aligned frame).
    a.stp_pre(29, 30, -96);
    a.stp_off(19, 20, 16);
    a.stp_off(21, 22, 32);
    a.stp_off(23, 24, 48);
    a.stp_off(25, 26, 64);
    a.stp_off(27, 28, 80);
    a.mov_reg(1, X_STATE, 0);
    a.mov_reg(1, X_OPS, 1);
    a.mov_reg(1, X_CACHE, 2);
    a.ldr_uoff(3, X_RD_TLB, X_OPS, OFF_OPS_RD_TLB);
    a.ldr_uoff(3, X_WR_TLB, X_OPS, OFF_OPS_WR_TLB);
    a.ldr_uoff(3, X_RET, X_STATE, OFF_RETIRED);
    a.ldr_uoff(3, X_BUD, X_STATE, OFF_BUDGET);
    a.ldr_uoff(3, X_CHAINED, X_STATE, OFF_CHAINED);
    let adr_dispatch = a.pos();
    a.emit(0x1000_0000); // patched to ADR X_DISPATCH, dispatch_loop
    let adr_exit = a.pos();
    a.emit(0x1000_0000); // patched to ADR X_EXIT, exit_common
    a.br(3); // jump directly into first_block

    let dispatch_loop = a.pos();
    // Expects next_rip in T0 (X9).
    a.cmp_reg(1, X_RET, X_BUD);
    let b_budget = a.b_cond_placeholder(CC_CS);
    a.lsr_imm(1, T1, T0, 4);
    a.eor_reg(1, T1, T0, T1);
    a.and_imm_mask(1, T1, T1, ENTRY_CACHE_MASK.trailing_ones());
    a.lsl_imm(1, T1, T1, 4); // * sizeof(CacheSlot) == 16
    a.add_reg(1, T1, X_CACHE, T1);
    a.ldp_base(T2, T3, T1, 0);
    a.cmp_reg(1, T2, T0);
    let b_miss = a.b_cond_placeholder(CC_NE);
    a.add_imm(1, X_CHAINED, X_CHAINED, 1);
    a.br(T3);

    let exit_budget = a.pos();
    a.patch_b_cond(b_budget, exit_budget);
    a.mov_imm32(0, EXIT_BUDGET);
    let b_to_common = a.b_placeholder();

    let exit_chain = a.pos();
    a.patch_b_cond(b_miss, exit_chain);
    a.mov_imm32(0, EXIT_CHAIN);

    let exit_common = a.pos();
    a.patch_b(b_to_common, exit_common);
    // Expects rip/fault_rip in T0, exit code in W0.
    a.str_uoff(3, T0, X_STATE, OFF_EXIT_TARGET);
    a.str_uoff(3, T0, X_STATE, OFF_FAULT_RIP);
    a.str_uoff(3, T0, X_STATE, OFF_RIP);
    a.str_uoff(3, X_RET, X_STATE, OFF_RETIRED);
    a.str_uoff(3, X_CHAINED, X_STATE, OFF_CHAINED);
    a.ldp_off(27, 28, 80);
    a.ldp_off(25, 26, 64);
    a.ldp_off(23, 24, 48);
    a.ldp_off(21, 22, 32);
    a.ldp_off(19, 20, 16);
    a.ldp_post(29, 30, 96);
    a.ret();

    // Patch ADR X_DISPATCH and ADR X_EXIT.
    let mut patch_adr = |pos: usize, rd: u32, target: usize| {
        let mut tmp = Asm { code: Vec::new() };
        tmp.adr(rd, (target as i32) - (pos as i32));
        a.code[pos] = tmp.code[0];
    };
    patch_adr(adr_dispatch, X_DISPATCH, dispatch_loop);
    patch_adr(adr_exit, X_EXIT, exit_common);

    TrampolineMeta {
        code_words: a.code,
        entry_offset,
    }
}

pub(crate) fn compile_block(
    start_rip: u64,
    code_bytes: &[u8],
    is_boundary: impl Fn(u64) -> bool,
) -> Result<CompiledBlockMeta, Option<M>> {
    const MAX_BLOCK_INSNS: usize = 64;
    let page_end = (start_rip & !0xfff) + 4096;
    let avail = (page_end.saturating_sub(start_rip) as usize).min(code_bytes.len());
    if avail == 0 {
        return Err(None);
    }

    let mut decoder = Decoder::with_ip(64, &code_bytes[..avail], start_rip, DecoderOptions::NONE);
    let mut insns: Vec<Instruction> = Vec::with_capacity(16);
    let mut cur_rip = start_rip;
    let mut first_fail: Option<M> = None;
    while insns.len() < MAX_BLOCK_INSNS && decoder.can_decode() {
        if !insns.is_empty() && is_boundary(cur_rip) {
            break;
        }
        let mut insn = Instruction::default();
        decoder.decode_out(&mut insn);
        if insn.is_invalid() || insn.next_ip() > page_end {
            if insns.is_empty() {
                first_fail = Some(insn.mnemonic());
            }
            break;
        }
        if !is_supported(&insn) {
            if insns.is_empty() {
                first_fail = Some(insn.mnemonic());
            }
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
        return Err(first_fail);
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
    let mut fault_patches: Vec<(usize, u64, usize)> = Vec::new();
    let mut smc_patches: Vec<(usize, u64, usize)> = Vec::new();
    let mut direct_exits: Vec<DirectExit> = Vec::new();

    // Hoisted block-level budget check (zero per-instruction budget overhead!).
    // If remaining budget < insns.len(), exit cleanly at start_rip so the
    // interpreter executes the final <64 instructions with exact granularity.
    let block_len = insns.len() as u32;
    a.add_imm(1, T0, X_RET, block_len);
    a.cmp_reg(1, T0, X_BUD);
    let b_budget = a.b_cond_placeholder(CC_HI);

    let mut terminated = false;
    for (idx, insn) in insns.iter().enumerate() {
        let ip = insn.ip();
        let next_ip = insn.next_ip();
        let want_flags = live_after[idx];
        let is_term = emit_insn(
            &mut a,
            insn,
            want_flags,
            ip,
            next_ip,
            idx,
            &mut fault_patches,
            &mut direct_exits,
        );
        if is_term {
            terminated = true;
            break;
        }
        if insn_writes_memory(insn) {
            a.ldr_uoff(0, T5, X_STATE, OFF_SMC_EXIT);
            let b_smc = a.cbnz_placeholder(0, T5);
            smc_patches.push((b_smc, next_ip, idx + 1));
        }
    }

    if !terminated {
        // Fall-through exit to cur_rip -> patchable direct branch (falls back to X_DISPATCH).
        a.add_imm(1, X_RET, X_RET, block_len);
        let b_dir = a.b_placeholder();
        direct_exits.push(DirectExit {
            branch_word_idx: b_dir,
            target_rip: cur_rip,
        });
    }

    // Emit unpatched slow stubs for every patchable direct exit (`mov T0, target; br X_DISPATCH`).
    for ex in &direct_exits {
        let stub = a.pos();
        a.patch_b(ex.branch_word_idx, stub);
        a.mov_imm64(T0, ex.target_rip);
        a.br(X_DISPATCH);
    }

    // Block budget exit stub (exact start_rip, unchanged X_RET).
    let budget_tgt = a.pos();
    a.patch_b_cond(b_budget, budget_tgt);
    a.mov_imm64(T0, start_rip);
    a.mov_imm32(0, EXIT_BUDGET);
    a.br(X_EXIT);

    // SMC exit stubs (exact next_ip, retired += idx + 1).
    for (sp, next_ip, done) in smc_patches {
        let target = a.pos();
        a.patch_cb(sp, target);
        a.add_imm(1, X_RET, X_RET, done as u32);
        a.mov_imm64(T0, next_ip);
        a.mov_imm32(0, EXIT_CHAIN);
        a.br(X_EXIT);
    }

    // Fault exit stubs (exact fault_rip, retired += idx).
    for (fp, ip, done) in fault_patches {
        let target = a.pos();
        a.patch_b(fp, target);
        if done > 0 {
            a.add_imm(1, X_RET, X_RET, done as u32);
        }
        a.mov_imm64(T0, ip);
        a.mov_imm32(0, EXIT_FAULT);
        a.br(X_EXIT);
    }

    Ok(CompiledBlockMeta {
        code_words: a.code,
        direct_exits,
    })
}

fn insn_writes_memory(i: &Instruction) -> bool {
    let m = i.mnemonic();
    if matches!(m, M::Push | M::Call) {
        return true;
    }
    if matches!(m, M::Cmp | M::Test | M::Bt | M::Lea | M::Ret) {
        return false;
    }
    if matches!(m, M::Bts | M::Btr | M::Btc) {
        return i.op_count() > 0 && i.op_kind(0) == OpKind::Memory;
    }
    if matches!(m, M::Xchg) && i.op_kind(1) == OpKind::Memory {
        return true;
    }
    i.op_count() > 0 && i.op_kind(0) == OpKind::Memory
}

fn emit_chain_dispatch(a: &mut Asm, done_insns: u32) {
    a.add_imm(1, X_RET, X_RET, done_insns);
    a.br(X_DISPATCH);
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
    a.cmp_imm(0, 0, 1);
    let b_no_smc = a.b_cond_placeholder(CC_EQ);
    a.mov_imm32(T5, 1);
    a.str_uoff(0, T5, X_STATE, OFF_SMC_EXIT);
    let no_smc = a.pos();
    a.patch_b_cond(b_no_smc, no_smc);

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
    a.cmp_imm(0, 0, 1);
    let b_no_smc = a.b_cond_placeholder(CC_EQ);
    a.mov_imm32(T5, 1);
    a.str_uoff(0, T5, X_STATE, OFF_SMC_EXIT);
    let no_smc = a.pos();
    a.patch_b_cond(b_no_smc, no_smc);
    let done = a.pos();
    a.patch_b(b_done, done);
}

// --- Flag helpers ---
// Writes ZF, SF, PF (only when requested in `want_flags`) from `res` into `dst_flags` (clears CF/AF/OF).
// Uses `tmp` and `tmp2`.
fn emit_flags_logic(
    a: &mut Asm,
    res: u32,
    bits: u8,
    want_flags: u8,
    dst_flags: u32,
    tmp: u32,
    tmp2: u32,
) {
    let sf = if bits == 64 { 1 } else { 0 };
    a.movz(0, dst_flags, 0, 0);
    if bits == 8 {
        a.ubfx(0, tmp, res, 0, 8);
    } else if bits == 16 {
        a.ubfx(0, tmp, res, 0, 16);
    } else {
        a.mov_reg(sf, tmp, res);
    }
    if (want_flags & F_ZF) != 0 {
        a.cmp_imm(sf, tmp, 0);
        a.cset(0, tmp2, CC_EQ);
        a.lsl_imm(0, tmp2, tmp2, 3);
        a.orr_reg(0, dst_flags, dst_flags, tmp2);
    }
    if (want_flags & F_SF) != 0 {
        a.ubfx(sf, tmp2, tmp, (bits - 1) as u32, 1);
        a.lsl_imm(0, tmp2, tmp2, 4);
        a.orr_reg(0, dst_flags, dst_flags, tmp2);
    }
    if (want_flags & F_PF) != 0 {
        a.ubfx(0, tmp, res, 0, 8);
        a.eor_reg_lsr(0, tmp, tmp, tmp, 4);
        a.and_imm_mask(0, tmp, tmp, 4);
        a.mov_imm32(tmp2, 0x9669);
        a.lsr_reg(0, tmp2, tmp2, tmp);
        a.and_imm_mask(0, tmp2, tmp2, 1);
        a.lsl_imm(0, tmp2, tmp2, 1);
        a.orr_reg(0, dst_flags, dst_flags, tmp2);
    }
}

// Computes exact x86-64 arithmetic flags for ADD/SUB (and ADC/SBB with `carry_in`).
// Uses hardware AArch64 `ADDS`/`SUBS` NZCV fast path for 32/64-bit ops without carry-in,
// computing `PF`/`AF` only when live in `want_flags`.
fn emit_flags_arith(
    a: &mut Asm,
    a_reg: u32,
    b_reg: u32,
    res_reg: u32,
    bits: u8,
    sub: bool,
    keep_old_cf: bool,
    carry_in_reg: Option<u32>,
    want_flags: u8,
) {
    let sf = if bits == 64 { 1 } else { 0 };
    if (bits == 32 || bits == 64) && carry_in_reg.is_none() {
        // Hardware NZCV in 1 instruction!
        if sub {
            a.subs_reg(sf, X_ZR, a_reg, b_reg);
        } else {
            a.adds_reg(sf, X_ZR, a_reg, b_reg);
        }
        a.movz(0, T5, 0, 0);
        if (want_flags & F_CF) != 0 && !keep_old_cf {
            a.cset(0, T6, if sub { CC_CC } else { CC_CS });
            a.orr_reg(0, T5, T5, T6);
        }
        if (want_flags & F_ZF) != 0 {
            a.cset(0, T6, CC_EQ);
            a.lsl_imm(0, T6, T6, 3);
            a.orr_reg(0, T5, T5, T6);
        }
        if (want_flags & F_SF) != 0 {
            a.cset(0, T6, CC_MI);
            a.lsl_imm(0, T6, T6, 4);
            a.orr_reg(0, T5, T5, T6);
        }
        if (want_flags & F_OF) != 0 {
            a.cset(0, T6, CC_VS);
            a.lsl_imm(0, T6, T6, 5);
            a.orr_reg(0, T5, T5, T6);
        }
        if keep_old_cf && (want_flags & F_CF) != 0 {
            a.ldr_uoff(0, T6, X_STATE, OFF_FLAGS);
            a.and_imm_mask(0, T6, T6, 1);
            a.orr_reg(0, T5, T5, T6);
        }
        if (want_flags & F_AF) != 0 {
            a.eor_reg(0, T6, a_reg, b_reg);
            a.eor_reg(0, T6, T6, res_reg);
            a.ubfx(0, T6, T6, 4, 1);
            a.lsl_imm(0, T6, T6, 2);
            a.orr_reg(0, T5, T5, T6);
        }
        if (want_flags & F_PF) != 0 {
            a.ubfx(0, T2, res_reg, 0, 8);
            a.eor_reg_lsr(0, T2, T2, T2, 4);
            a.and_imm_mask(0, T2, T2, 4);
            a.mov_imm32(T3, 0x9669);
            a.lsr_reg(0, T3, T3, T2);
            a.and_imm_mask(0, T3, T3, 1);
            a.lsl_imm(0, T3, T3, 1);
            a.orr_reg(0, T5, T5, T3);
        }
        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
        return;
    }

    // Generic path for 8/16-bit and ADC/SBB.
    emit_flags_logic(a, res_reg, bits, want_flags, T5, T2, T3);

    let mask_val = |a: &mut Asm, dst: u32, src: u32| match bits {
        8 => a.ubfx(0, dst, src, 0, 8),
        16 => a.ubfx(0, dst, src, 0, 16),
        _ => a.mov_reg(sf, dst, src),
    };
    if (want_flags & (F_AF | F_OF | F_CF)) != 0 {
        mask_val(a, T2, a_reg);
        mask_val(a, T3, b_reg);
        mask_val(a, T4, res_reg);
    }

    if (want_flags & F_AF) != 0 {
        a.eor_reg(sf, T6, T2, T3);
        a.eor_reg(sf, T6, T6, T4);
        a.ubfx(sf, T6, T6, 4, 1);
        a.lsl_imm(0, T6, T6, 2);
        a.orr_reg(0, T5, T5, T6);
    }

    if (want_flags & F_OF) != 0 {
        a.eor_reg(sf, T6, T2, T3);
        if !sub {
            a.mvn_reg(sf, T6, T6);
        }
        a.eor_reg(sf, T2, T2, T4);
        a.and_reg(sf, T6, T6, T2);
        a.ubfx(sf, T6, T6, (bits - 1) as u32, 1);
        a.lsl_imm(0, T6, T6, 5);
        a.orr_reg(0, T5, T5, T6);
    }

    if (want_flags & F_CF) != 0 {
        if keep_old_cf {
            a.ldr_uoff(0, T6, X_STATE, OFF_FLAGS);
            a.and_imm_mask(0, T6, T6, 1);
            a.orr_reg(0, T5, T5, T6);
        } else {
            mask_val(a, T2, a_reg);
            if sub {
                a.cmp_reg(sf, T2, T3);
                a.cset(0, T6, CC_CC);
                if let Some(cin) = carry_in_reg {
                    a.cset(0, T2, CC_EQ);
                    a.and_reg(0, T2, T2, cin);
                    a.orr_reg(0, T6, T6, T2);
                }
            } else {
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
    }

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
fn mark_ymm_zeroed(a: &mut Asm, xmm_d: u8) {
    a.ldr_uoff(1, T5, X_STATE, OFF_YMM_ZERO_MASK);
    a.mov_imm32(T6, 1u32 << (xmm_d as u32));
    a.orr_reg(0, T5, T5, T6);
    a.str_uoff(1, T5, X_STATE, OFF_YMM_ZERO_MASK);
}

fn emit_insn(
    a: &mut Asm,
    insn: &Instruction,
    want_flags: u8,
    ip: u64,
    next_ip: u64,
    idx: usize,
    fault_patches: &mut Vec<(usize, u64, usize)>,
    direct_exits: &mut Vec<DirectExit>,
) -> bool {
    let m = insn.mnemonic();
    match m {
        M::Nop
        | M::Endbr64
        | M::Prefetchw
        | M::Prefetcht0
        | M::Prefetcht1
        | M::Prefetcht2
        | M::Prefetchnta => return false,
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
                    M::Add => emit_flags_arith(a, 0, 1, 2, bits, false, false, None, want_flags),
                    M::Adc => emit_flags_arith(a, 0, 1, 2, bits, false, false, cin_reg, want_flags),
                    M::Sub | M::Cmp => {
                        emit_flags_arith(a, 0, 1, 2, bits, true, false, None, want_flags)
                    }
                    M::Sbb => emit_flags_arith(a, 0, 1, 2, bits, true, false, cin_reg, want_flags),
                    M::And | M::Or | M::Xor | M::Test => {
                        emit_flags_logic(a, 2, bits, want_flags, T5, T2, T3);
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
                    M::Inc => emit_flags_arith(a, 0, 1, 2, bits, false, true, None, want_flags),
                    M::Dec => emit_flags_arith(a, 0, 1, 2, bits, true, true, None, want_flags),
                    M::Neg => emit_flags_arith(a, 0, 1, 2, bits, true, false, None, want_flags),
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
            if bits == 8 {
                a.ubfx(0, 0, 0, 0, 8);
            } else if bits == 16 {
                a.ubfx(0, 0, 0, 0, 16);
            }
            if insn.op_kind(1) == OpKind::Register {
                load_gpr64(a, 1, 1); // CL
                a.and_imm_mask(0, 1, 1, mask_bits);
            } else {
                let c = (read_imm(insn, 1) as u32) & ((1u32 << mask_bits) - 1);
                a.mov_imm32(1, c);
            }
            // Perform shift into X2 (for 8/16-bit SAR, sign-extend X0 to 32-bit first).
            match m {
                M::Shl | M::Sal => {
                    a.lsl_reg(sf, 2, 0, 1);
                    if bits == 8 {
                        a.ubfx(0, 2, 2, 0, 8);
                    } else if bits == 16 {
                        a.ubfx(0, 2, 2, 0, 16);
                    }
                }
                M::Shr => a.lsr_reg(sf, 2, 0, 1),
                M::Sar => {
                    if bits == 8 {
                        a.sbfx(0, T2, 0, 0, 8);
                        a.asr_reg(0, 2, T2, 1);
                        a.ubfx(0, 2, 2, 0, 8);
                    } else if bits == 16 {
                        a.sbfx(0, T2, 0, 0, 16);
                        a.asr_reg(0, 2, T2, 1);
                        a.ubfx(0, 2, 2, 0, 16);
                    } else {
                        a.asr_reg(sf, 2, 0, 1);
                    }
                }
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
                emit_flags_logic(a, 2, bits, want_flags, T5, T2, T3);
                // CF: last shifted-out bit -> bit 0 (for 8/16-bit with count > bits, exact via masked shift).
                match m {
                    M::Shl | M::Sal => {
                        a.mov_imm32(T2, bits as u32);
                        a.sub_reg(0, T2, T2, 1);
                        if bits < 32 {
                            a.cmp_imm(0, 1, bits as u32);
                            let b_oob = a.b_cond_placeholder(CC_HI);
                            a.lsr_reg(0, T3, 0, T2);
                            a.and_imm_mask(0, T3, T3, 1);
                            a.orr_reg(0, T5, T5, T3);
                            let l_oob = a.pos();
                            a.patch_b_cond(b_oob, l_oob);
                        } else {
                            a.lsr_reg(sf, T3, 0, T2);
                            a.and_imm_mask(0, T3, T3, 1);
                            a.orr_reg(0, T5, T5, T3);
                        }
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
                        a.sub_imm(0, T2, 1, 1);
                        if bits < 32 && m == M::Sar {
                            a.sbfx(0, T4, 0, 0, bits as u32);
                            a.asr_reg(0, T3, T4, T2);
                        } else {
                            a.lsr_reg(sf, T3, 0, T2);
                        }
                        a.and_imm_mask(0, T3, T3, 1);
                        a.orr_reg(0, T5, T5, T3);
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
                a.add_imm(1, X_RET, X_RET, (idx + 1) as u32);
                let b_dir = a.b_placeholder();
                direct_exits.push(DirectExit {
                    branch_word_idx: b_dir,
                    target_rip: insn.near_branch64(),
                });
            } else {
                load_op(a, insn, 0, T0, ip, idx, fault_patches);
                emit_chain_dispatch(a, (idx + 1) as u32);
            }
            return true;
        }
        M::Call => {
            let is_direct = insn.op_kind(0) == OpKind::NearBranch64;
            if is_direct {
                a.mov_imm64(1, insn.near_branch64());
            } else {
                load_op(a, insn, 0, 1, ip, idx, fault_patches);
            }
            a.sub_imm(1, X_SP, X_SP, 16);
            a.str_uoff(3, 1, X_SP, 0);
            a.mov_imm64(0, next_ip);
            load_gpr64(a, T2, 4); // RSP
            a.sub_imm(1, T2, T2, 8);
            emit_mem_write(a, T2, 8, 0, ip, idx, fault_patches);
            load_gpr64(a, T2, 4);
            a.sub_imm(1, T2, T2, 8);
            a.str_uoff(3, T2, X_STATE, OFF_GPRS + 4 * 8);
            a.ldr_uoff(3, T0, X_SP, 0);
            a.add_imm(1, X_SP, X_SP, 16);
            a.add_imm(1, X_RET, X_RET, (idx + 1) as u32);
            a.ldr_uoff(0, T5, X_STATE, OFF_SMC_EXIT);
            let b_no_smc = a.cbz_placeholder(0, T5);
            a.mov_imm32(0, EXIT_CHAIN);
            a.br(X_EXIT);
            let no_smc = a.pos();
            a.patch_cb(b_no_smc, no_smc);
            if is_direct {
                let b_dir = a.b_placeholder();
                direct_exits.push(DirectExit {
                    branch_word_idx: b_dir,
                    target_rip: insn.near_branch64(),
                });
            } else {
                a.br(X_DISPATCH);
            }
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
            emit_chain_dispatch(a, (idx + 1) as u32);
            return true;
        }
        M::Rol | M::Ror => {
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
            // AArch64 ROR rotates right by rm mod width.
            // ROL by c == ROR by (width - c) mod width (when c == 0, ROR by 0 leaves value intact).
            if m == M::Rol {
                a.mov_imm32(T2, bits as u32);
                a.sub_reg(0, T2, T2, 1);
                a.ror_reg(sf, 2, 0, T2);
            } else {
                a.ror_reg(sf, 2, 0, 1);
            }
            if insn.op_kind(0) == OpKind::Memory {
                if want_flags != 0 {
                    a.sub_imm(1, X_SP, X_SP, 16);
                    a.stp_off(1, 2, 0);
                }
                a.mov_reg(1, 0, 2);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                if want_flags != 0 {
                    a.ldp_off(1, 2, 0);
                    a.add_imm(1, X_SP, X_SP, 16);
                }
            } else {
                store_gpr(a, 2, reg_info(insn.op0_register()).unwrap(), T2);
            }
            if want_flags != 0 {
                // Masked count == 0 preserves all flags!
                let b_zero = a.cbz_placeholder(0, 1);
                a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                // Clear CF (bit 0) and (if count==1) OF (bit 5).
                a.mov_imm32(T2, !1u32);
                a.and_reg(0, T5, T5, T2);
                if m == M::Rol {
                    a.and_imm_mask(sf, T3, 2, 1); // CF = LSB(res)
                } else {
                    a.ubfx(sf, T3, 2, (bits - 1) as u32, 1); // CF = MSB(res)
                }
                a.orr_reg(0, T5, T5, T3);
                a.cmp_imm(0, 1, 1);
                let b_not1 = a.b_cond_placeholder(CC_NE);
                a.mov_imm32(T2, !(1u32 << 5));
                a.and_reg(0, T5, T5, T2);
                if m == M::Rol {
                    a.ubfx(sf, T2, 2, (bits - 1) as u32, 1);
                    a.eor_reg(0, T2, T2, T3);
                } else {
                    a.ubfx(sf, T2, 2, (bits - 1) as u32, 1);
                    a.ubfx(sf, T4, 2, (bits - 2) as u32, 1);
                    a.eor_reg(0, T2, T2, T4);
                }
                a.lsl_imm(0, T2, T2, 5);
                a.orr_reg(0, T5, T5, T2);
                let end1 = a.pos();
                a.patch_b_cond(b_not1, end1);
                a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                let after = a.pos();
                a.patch_cb(b_zero, after);
            }
            return false;
        }
        M::Bt | M::Bts | M::Btr | M::Btc => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            let mask_bits = match bits {
                64 => 6,
                32 => 5,
                _ => 4,
            };
            let is_mem = insn.op_kind(0) == OpKind::Memory;
            if is_mem {
                // Compute effective word address (with signed word offset when op1 is register).
                emit_calc_addr(a, insn, 0, T2, true);
                if insn.op_kind(1) == OpKind::Register {
                    load_gpr(a, 1, reg_info(insn.op1_register()).unwrap());
                    match bits {
                        16 => a.sbfx(1, T2, 1, 0, 16),
                        32 => a.sbfx(1, T2, 1, 0, 32),
                        _ => a.mov_reg(1, T2, 1),
                    }
                    // signed.div_euclid(bits) * (bits / 8) == (signed >> k) << (k - 3)
                    a.asr_imm(1, T2, T2, mask_bits);
                    a.lsl_imm(1, T2, T2, mask_bits - 3);
                    a.add_reg(1, 0, 0, T2);
                } else {
                    a.mov_imm64(1, read_imm(insn, 1));
                }
                // Preserve (eff_addr, bit_idx) on host stack across slow-path memory read/write.
                a.sub_imm(1, X_SP, X_SP, 16);
                a.stp_off(0, 1, 0);
                emit_mem_read(a, 0, (bits / 8) as u32, 0, ip, idx, fault_patches);
                a.ldr_uoff(3, 1, X_SP, 8);
                a.and_imm_mask(0, 1, 1, mask_bits);
                a.mov_imm64(2, 1);
                a.lsl_reg(sf, 2, 2, 1); // mask = 1 << bit
                // Compute bit_val into T4 before write (save X0/X1/X2 on stack if writing).
                if m != M::Bt {
                    match m {
                        M::Bts => a.orr_reg(sf, 3, 0, 2),
                        M::Btr => {
                            a.mvn_reg(sf, T3, 2);
                            a.and_reg(sf, 3, 0, T3);
                        }
                        M::Btc => a.eor_reg(sf, 3, 0, 2),
                        _ => unreachable!(),
                    }
                    // Save old_val (X0) & bit_idx (X1) while writing new_val (X3 -> X0).
                    a.ldr_uoff(3, T2, X_SP, 0); // eff_addr
                    a.stp_off(0, 1, 0);
                    a.mov_reg(1, 0, 3);
                    emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                    a.ldp_off(0, 1, 0);
                }
                a.add_imm(1, X_SP, X_SP, 16);
            } else {
                let dri = reg_info(insn.op0_register()).unwrap();
                load_gpr(a, 0, dri);
                if insn.op_kind(1) == OpKind::Register {
                    load_gpr(a, 1, reg_info(insn.op1_register()).unwrap());
                } else {
                    a.mov_imm64(1, read_imm(insn, 1));
                }
                a.and_imm_mask(0, 1, 1, mask_bits);
                if m != M::Bt {
                    a.mov_imm64(2, 1);
                    a.lsl_reg(sf, 2, 2, 1);
                    match m {
                        M::Bts => a.orr_reg(sf, 3, 0, 2),
                        M::Btr => {
                            a.mvn_reg(sf, T3, 2);
                            a.and_reg(sf, 3, 0, T3);
                        }
                        M::Btc => a.eor_reg(sf, 3, 0, 2),
                        _ => unreachable!(),
                    }
                    store_gpr(a, 3, dri, T2);
                }
            }
            if want_flags != 0 {
                a.lsr_reg(sf, T3, 0, 1);
                a.and_imm_mask(0, T3, T3, 1);
                a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                a.mov_imm32(T2, !1u32);
                a.and_reg(0, T5, T5, T2);
                a.orr_reg(0, T5, T5, T3);
                a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
            }
            return false;
        }
        M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt => {
            let dri = reg_info(insn.op0_register()).unwrap();
            let bits = dri.bits;
            let sf = if bits == 64 { 1 } else { 0 };
            load_op(a, insn, 1, 0, ip, idx, fault_patches);
            match m {
                M::Tzcnt => {
                    a.rbit(sf, 1, 0);
                    a.clz(sf, 1, 1);
                    store_gpr(a, 1, dri, T2);
                    if want_flags != 0 {
                        a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                        // Clear ZF (bit 3) and CF (bit 0).
                        a.mov_imm32(T2, !((F_ZF | F_CF) as u32));
                        a.and_reg(0, T5, T5, T2);
                        a.cmp_imm(sf, 0, 0);
                        a.cset(0, T3, CC_EQ); // CF = (src == 0)
                        a.orr_reg(0, T5, T5, T3);
                        a.cmp_imm(sf, 1, 0);
                        a.cset(0, T3, CC_EQ); // ZF = (res == 0)
                        a.lsl_imm(0, T3, T3, 3);
                        a.orr_reg(0, T5, T5, T3);
                        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                    }
                }
                M::Lzcnt => {
                    a.clz(sf, 1, 0);
                    store_gpr(a, 1, dri, T2);
                    if want_flags != 0 {
                        a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                        a.mov_imm32(T2, !((F_ZF | F_CF) as u32));
                        a.and_reg(0, T5, T5, T2);
                        a.cmp_imm(sf, 0, 0);
                        a.cset(0, T3, CC_EQ);
                        a.orr_reg(0, T5, T5, T3);
                        a.cmp_imm(sf, 1, 0);
                        a.cset(0, T3, CC_EQ);
                        a.lsl_imm(0, T3, T3, 3);
                        a.orr_reg(0, T5, T5, T3);
                        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                    }
                }
                M::Bsf | M::Bsr => {
                    a.cmp_imm(sf, 0, 0);
                    let b_zero = a.b_cond_placeholder(CC_EQ);
                    if m == M::Bsf {
                        a.rbit(sf, 1, 0);
                        a.clz(sf, 1, 1);
                    } else {
                        a.clz(sf, 1, 0);
                        a.mov_imm32(T2, (bits - 1) as u32);
                        a.sub_reg(sf, 1, T2, 1);
                    }
                    store_gpr(a, 1, dri, T2);
                    if want_flags != 0 {
                        a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                        a.mov_imm32(T2, !(F_ZF as u32));
                        a.and_reg(0, T5, T5, T2);
                        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                    }
                    let b_done = a.b_placeholder();
                    let l_zero = a.pos();
                    a.patch_b_cond(b_zero, l_zero);
                    if want_flags != 0 {
                        a.ldr_uoff(0, T5, X_STATE, OFF_FLAGS);
                        a.mov_imm32(T2, F_ZF as u32);
                        a.orr_reg(0, T5, T5, T2);
                        a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
                    }
                    let done = a.pos();
                    a.patch_b(b_done, done);
                }
                _ => unreachable!(),
            }
            return false;
        }
        M::Popcnt => {
            let dri = reg_info(insn.op0_register()).unwrap();
            let bits = dri.bits;
            load_op(a, insn, 1, 0, ip, idx, fault_patches);
            if bits == 32 {
                a.mov_reg(0, 0, 0);
            }
            a.fmov_x_to_d(0, 0);
            a.cnt_8b(0, 0);
            a.addv_8b(0, 0);
            a.umov_b0(1, 0);
            store_gpr(a, 1, dri, T2);
            if want_flags != 0 {
                a.cmp_imm(0, 1, 0);
                a.cset(0, T5, CC_EQ);
                a.lsl_imm(0, T5, T5, 3); // ZF only; CF/PF/AF/SF/OF = 0
                a.str_uoff(0, T5, X_STATE, OFF_FLAGS);
            }
            return false;
        }
        M::Xchg => {
            let bits = op_bits(insn, 0).unwrap();
            if insn.op_kind(0) == OpKind::Memory {
                let sri = reg_info(insn.op1_register()).unwrap();
                load_op(a, insn, 0, 0, ip, idx, fault_patches); // old mem -> X0
                load_gpr(a, 1, sri); // reg -> X1
                a.sub_imm(1, X_SP, X_SP, 16);
                a.str_uoff(3, 0, X_SP, 0);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 1, ip, idx, fault_patches);
                a.ldr_uoff(3, 0, X_SP, 0);
                a.add_imm(1, X_SP, X_SP, 16);
                store_gpr(a, 0, sri, T2);
            } else if insn.op_kind(1) == OpKind::Memory {
                let dri = reg_info(insn.op0_register()).unwrap();
                load_op(a, insn, 1, 0, ip, idx, fault_patches); // old mem -> X0
                load_gpr(a, 1, dri); // reg -> X1
                a.sub_imm(1, X_SP, X_SP, 16);
                a.str_uoff(3, 0, X_SP, 0);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 1, ip, idx, fault_patches);
                a.ldr_uoff(3, 0, X_SP, 0);
                a.add_imm(1, X_SP, X_SP, 16);
                store_gpr(a, 0, dri, T2);
            } else {
                let dri = reg_info(insn.op0_register()).unwrap();
                let sri = reg_info(insn.op1_register()).unwrap();
                load_gpr(a, 0, dri);
                load_gpr(a, 1, sri);
                store_gpr(a, 1, dri, T2);
                store_gpr(a, 0, sri, T2);
            }
            return false;
        }
        M::Xadd => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            let sri = reg_info(insn.op1_register()).unwrap();
            load_op(a, insn, 0, 0, ip, idx, fault_patches); // old dst -> X0
            load_gpr(a, 1, sri); // src -> X1
            a.add_reg(sf, 2, 0, 1); // sum -> X2
            if insn.op_kind(0) == OpKind::Memory {
                a.sub_imm(1, X_SP, X_SP, 32);
                a.stp_off(0, 1, 0);
                a.str_uoff(3, 2, X_SP, 16);
                a.mov_reg(1, 0, 2);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                a.ldp_off(0, 1, 0);
                a.ldr_uoff(3, 2, X_SP, 16);
                a.add_imm(1, X_SP, X_SP, 32);
            } else {
                store_gpr(a, 2, reg_info(insn.op0_register()).unwrap(), T2);
            }
            store_gpr(a, 0, sri, T2);
            if want_flags != 0 {
                emit_flags_arith(a, 0, 1, 2, bits, false, false, None, want_flags);
            }
            return false;
        }
        M::Cmpxchg => {
            let bits = op_bits(insn, 0).unwrap();
            let sf = if bits == 64 { 1 } else { 0 };
            let acc = RegInfo {
                idx: 0,
                bits,
                high_byte: false,
            };
            let sri = reg_info(insn.op1_register()).unwrap();
            load_op(a, insn, 0, 1, ip, idx, fault_patches); // dst -> X1
            load_gpr(a, 0, acc); // acc -> X0
            // Compare acc (X0) - dst (X1) -> X2
            a.sub_reg(sf, 2, 0, 1);
            // Zero-check masked difference for 8/16-bit safety.
            match bits {
                8 => a.ubfx(0, T4, 2, 0, 8),
                16 => a.ubfx(0, T4, 2, 0, 16),
                _ => a.mov_reg(sf, T4, 2),
            }
            a.cmp_imm(sf, T4, 0);
            let b_ne = a.b_cond_placeholder(CC_NE);
            // Equal: write src -> dst, commit flags after write succeeds.
            if insn.op_kind(0) == OpKind::Memory {
                a.sub_imm(1, X_SP, X_SP, 32);
                a.stp_off(0, 1, 0);
                a.str_uoff(3, 2, X_SP, 16);
                load_gpr(a, 0, sri);
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_write(a, T2, (bits / 8) as u32, 0, ip, idx, fault_patches);
                a.ldp_off(0, 1, 0);
                a.ldr_uoff(3, 2, X_SP, 16);
                a.add_imm(1, X_SP, X_SP, 32);
            } else {
                load_gpr(a, T3, sri);
                store_gpr(a, T3, reg_info(insn.op0_register()).unwrap(), T2);
            }
            let b_flags = a.b_placeholder();
            // Not equal: write dst -> acc (and still write dst -> dst per Intel SDM? Avoid redundant fault on RO check — already readable).
            let l_ne = a.pos();
            a.patch_b_cond(b_ne, l_ne);
            store_gpr(a, 1, acc, T2);
            let l_flags = a.pos();
            a.patch_b(b_flags, l_flags);
            if want_flags != 0 {
                emit_flags_arith(a, 0, 1, 2, bits, true, false, None, want_flags);
            }
            return false;
        }
        M::Mul => {
            let bits = op_bits(insn, 0).unwrap();
            load_op(a, insn, 0, 1, ip, idx, fault_patches);
            load_gpr64(a, 0, 0); // RAX
            if bits == 64 {
                a.mul_reg(1, 2, 0, 1);
                a.umulh(3, 0, 1);
                a.str_uoff(3, 2, X_STATE, OFF_GPRS);
                a.str_uoff(3, 3, X_STATE, OFF_GPRS + 2 * 8);
                if want_flags != 0 {
                    a.cmp_imm(1, 3, 0);
                    a.cset(0, T4, CC_NE);
                    a.lsl_imm(0, T5, T4, 5);
                    a.orr_reg(0, T4, T4, T5);
                    a.str_uoff(0, T4, X_STATE, OFF_FLAGS);
                }
            } else {
                a.umull(2, 0, 1);
                a.mov_reg(0, T2, 2);
                a.str_uoff(3, T2, X_STATE, OFF_GPRS);
                a.lsr_imm(1, 3, 2, 32);
                a.str_uoff(3, 3, X_STATE, OFF_GPRS + 2 * 8);
                if want_flags != 0 {
                    a.cmp_imm(0, 3, 0);
                    a.cset(0, T4, CC_NE);
                    a.lsl_imm(0, T5, T4, 5);
                    a.orr_reg(0, T4, T4, T5);
                    a.str_uoff(0, T4, X_STATE, OFF_FLAGS);
                }
            }
            return false;
        }
        M::Div | M::Idiv => {
            let bits = op_bits(insn, 0).unwrap();
            let signed = m == M::Idiv;
            load_op(a, insn, 0, 1, ip, idx, fault_patches); // divisor -> X1
            let sf = if bits == 64 { 1 } else { 0 };
            if bits == 32 {
                a.mov_reg(0, 1, 1);
            }
            // divisor == 0 -> fault to interpreter for exact #DE.
            a.cmp_imm(sf, 1, 0);
            let b_div0 = a.b_cond_placeholder(CC_NE);
            let f_div0 = a.b_placeholder();
            fault_patches.push((f_div0, ip, idx));
            let ok_nz = a.pos();
            a.patch_b_cond(b_div0, ok_nz);

            load_gpr64(a, 0, 0); // RAX
            load_gpr64(a, 2, 2); // RDX
            if bits == 64 {
                if !signed {
                    // Fast path when RDX == 0; otherwise fall back to interpreter for exact 128/64 divide.
                    a.cmp_imm(1, 2, 0);
                    let b_ok = a.b_cond_placeholder(CC_EQ);
                    let f_hi = a.b_placeholder();
                    fault_patches.push((f_hi, ip, idx));
                    let ok_hi = a.pos();
                    a.patch_b_cond(b_ok, ok_hi);
                    a.udiv(1, 3, 0, 1);
                    a.mul_reg(1, 4, 3, 1);
                    a.sub_reg(1, 4, 0, 4);
                    a.str_uoff(3, 3, X_STATE, OFF_GPRS);
                    a.str_uoff(3, 4, X_STATE, OFF_GPRS + 2 * 8);
                } else {
                    // Fast path when RDX == sign_ext(RAX) and not (RAX == i64::MIN && divisor == -1).
                    a.asr_imm(1, T2, 0, 63);
                    a.cmp_reg(1, 2, T2);
                    let b_ok1 = a.b_cond_placeholder(CC_EQ);
                    let f_hi = a.b_placeholder();
                    fault_patches.push((f_hi, ip, idx));
                    let ok1 = a.pos();
                    a.patch_b_cond(b_ok1, ok1);
                    a.mov_imm64(T2, i64::MIN as u64);
                    a.cmp_reg(1, 0, T2);
                    let b_not_min = a.b_cond_placeholder(CC_NE);
                    a.mov_imm64(T3, (-1i64) as u64);
                    a.cmp_reg(1, 1, T3);
                    let b_not_m1 = a.b_cond_placeholder(CC_NE);
                    let f_ov = a.b_placeholder();
                    fault_patches.push((f_ov, ip, idx));
                    let ok2 = a.pos();
                    a.patch_b_cond(b_not_min, ok2);
                    a.patch_b_cond(b_not_m1, ok2);
                    a.sdiv(1, 3, 0, 1);
                    a.mul_reg(1, 4, 3, 1);
                    a.sub_reg(1, 4, 0, 4);
                    a.str_uoff(3, 3, X_STATE, OFF_GPRS);
                    a.str_uoff(3, 4, X_STATE, OFF_GPRS + 2 * 8);
                }
            } else {
                // Combine (EDX << 32) | EAX into 64-bit X0.
                a.mov_reg(0, 0, 0);
                a.lsl_imm(1, 2, 2, 32);
                a.orr_reg(1, 0, 0, 2);
                if !signed {
                    a.mov_reg(0, 1, 1);
                    a.udiv(1, 3, 0, 1);
                    // Overflow if quotient > u32::MAX
                    a.lsr_imm(1, T2, 3, 32);
                    a.cmp_imm(1, T2, 0);
                    let b_ok = a.b_cond_placeholder(CC_EQ);
                    let f_ov = a.b_placeholder();
                    fault_patches.push((f_ov, ip, idx));
                    let ok = a.pos();
                    a.patch_b_cond(b_ok, ok);
                    a.mul_reg(1, 4, 3, 1);
                    a.sub_reg(1, 4, 0, 4);
                    a.mov_reg(0, 3, 3);
                    a.mov_reg(0, 4, 4);
                    a.str_uoff(3, 3, X_STATE, OFF_GPRS);
                    a.str_uoff(3, 4, X_STATE, OFF_GPRS + 2 * 8);
                } else {
                    a.sbfx(1, 1, 1, 0, 32);
                    // Guard i64::MIN / -1 (impossible for 32-bit, but guard quotient fit in i32!)
                    a.sdiv(1, 3, 0, 1);
                    a.sbfx(1, T2, 3, 0, 32);
                    a.cmp_reg(1, 3, T2);
                    let b_ok = a.b_cond_placeholder(CC_EQ);
                    let f_ov = a.b_placeholder();
                    fault_patches.push((f_ov, ip, idx));
                    let ok = a.pos();
                    a.patch_b_cond(b_ok, ok);
                    a.mul_reg(1, 4, 3, 1);
                    a.sub_reg(1, 4, 0, 4);
                    a.mov_reg(0, 3, 3);
                    a.mov_reg(0, 4, 4);
                    a.str_uoff(3, 3, X_STATE, OFF_GPRS);
                    a.str_uoff(3, 4, X_STATE, OFF_GPRS + 2 * 8);
                }
            }
            return false;
        }
        // --- 128-bit XMM-only VEX / AVX / FMA3 ---
        M::Vmovdqu | M::Vmovdqa | M::Vmovups | M::Vmovaps | M::Vmovupd | M::Vmovapd => {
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
                mark_ymm_zeroed(a, d);
            } else {
                let d = xmm_idx(insn.op0_register()).unwrap();
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
                mark_ymm_zeroed(a, d);
            }
            return false;
        }
        M::Vmovsd | M::Vmovss => {
            let is_f64 = m == M::Vmovsd;
            if insn.op_count() == 2 {
                if insn.op_kind(0) == OpKind::Memory {
                    let s = xmm_idx(insn.op1_register()).unwrap();
                    if is_f64 {
                        a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                        a.fmov_d_to_x(0, 0);
                    } else {
                        a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                        a.fmov_s_to_w(0, 0);
                    }
                    emit_calc_addr(a, insn, T2, T3, true);
                    emit_mem_write(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                } else {
                    let d = xmm_idx(insn.op0_register()).unwrap();
                    emit_calc_addr(a, insn, T2, T3, true);
                    emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                    a.movz(1, 1, 0, 0);
                    if is_f64 {
                        a.str_uoff(3, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                        a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
                    } else {
                        a.str_uoff(2, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                        a.str_uoff(2, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 4);
                        a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
                    }
                    mark_ymm_zeroed(a, d);
                }
            } else {
                let d = xmm_idx(insn.op0_register()).unwrap();
                let s1 = xmm_idx(insn.op1_register()).unwrap();
                let s2 = xmm_idx(insn.op2_register()).unwrap();
                a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s1 as u32) * 16);
                if is_f64 {
                    a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                    a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
                    a.str_d_uoff(1, X_STATE, OFF_XMMS + (d as u32) * 16);
                } else {
                    a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                    a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
                    a.str_s_uoff(1, X_STATE, OFF_XMMS + (d as u32) * 16);
                }
                mark_ymm_zeroed(a, d);
            }
            return false;
        }
        M::Vmovd | M::Vmovq => {
            let is_q = m == M::Vmovq;
            if is_xmm(insn, 0) {
                let d = xmm_idx(insn.op0_register()).unwrap();
                if is_xmm(insn, 1) {
                    let s = xmm_idx(insn.op1_register()).unwrap();
                    a.ldr_uoff(if is_q { 3 } else { 2 }, 0, X_STATE, OFF_XMMS + (s as u32) * 16);
                } else {
                    load_op(a, insn, 1, 0, ip, idx, fault_patches);
                }
                if !is_q {
                    a.mov_reg(0, 0, 0);
                }
                a.movz(1, 1, 0, 0);
                a.str_uoff(3, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
                mark_ymm_zeroed(a, d);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_uoff(if is_q { 3 } else { 2 }, 0, X_STATE, OFF_XMMS + (s as u32) * 16);
                if insn.op_kind(0) == OpKind::Memory {
                    emit_calc_addr(a, insn, T2, T3, true);
                    emit_mem_write(a, T2, if is_q { 8 } else { 4 }, 0, ip, idx, fault_patches);
                } else {
                    store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
                }
            }
            return false;
        }
        M::Vxorps | M::Vxorpd | M::Vpxor => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let s1 = xmm_idx(insn.op1_register()).unwrap();
            if insn.op_kind(2) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s2 = xmm_idx(insn.op2_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s2 as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s1 as u32) * 16);
            a.eor_16b(0, 0, 1);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            mark_ymm_zeroed(a, d);
            return false;
        }
        M::Vaddss
        | M::Vsubss
        | M::Vmulss
        | M::Vdivss
        | M::Vaddsd
        | M::Vsubsd
        | M::Vmulsd
        | M::Vdivsd => {
            let is_f64 = matches!(m, M::Vaddsd | M::Vsubsd | M::Vmulsd | M::Vdivsd);
            let d = xmm_idx(insn.op0_register()).unwrap();
            let s1 = xmm_idx(insn.op1_register()).unwrap();
            if insn.op_kind(2) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                if is_f64 {
                    a.fmov_x_to_d(1, 0);
                } else {
                    a.fmov_w_to_s(1, 0);
                }
            } else {
                let s2 = xmm_idx(insn.op2_register()).unwrap();
                if is_f64 {
                    a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                } else {
                    a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                }
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (s1 as u32) * 16);
            match m {
                M::Vaddss | M::Vaddsd => a.fadd(is_f64, 3, 0, 1),
                M::Vsubss | M::Vsubsd => a.fsub(is_f64, 3, 0, 1),
                M::Vmulss | M::Vmulsd => a.fmul(is_f64, 3, 0, 1),
                M::Vdivss | M::Vdivsd => a.fdiv(is_f64, 3, 0, 1),
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            if is_f64 {
                a.str_d_uoff(3, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(3, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            mark_ymm_zeroed(a, d);
            return false;
        }
        M::Vfmadd132sd
        | M::Vfmadd213sd
        | M::Vfmadd231sd
        | M::Vfmadd132ss
        | M::Vfmadd213ss
        | M::Vfmadd231ss
        | M::Vfmsub132sd
        | M::Vfmsub213sd
        | M::Vfmsub231sd
        | M::Vfmsub132ss
        | M::Vfmsub213ss
        | M::Vfmsub231ss => {
            let is_f64 = matches!(
                m,
                M::Vfmadd132sd
                    | M::Vfmadd213sd
                    | M::Vfmadd231sd
                    | M::Vfmsub132sd
                    | M::Vfmsub213sd
                    | M::Vfmsub231sd
            );
            let is_sub = matches!(
                m,
                M::Vfmsub132sd
                    | M::Vfmsub213sd
                    | M::Vfmsub231sd
                    | M::Vfmsub132ss
                    | M::Vfmsub213ss
                    | M::Vfmsub231ss
            );
            let d = xmm_idx(insn.op0_register()).unwrap();
            let s1 = xmm_idx(insn.op1_register()).unwrap();
            if insn.op_kind(2) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                if is_f64 {
                    a.fmov_x_to_d(2, 0);
                } else {
                    a.fmov_w_to_s(2, 0);
                }
            } else {
                let s2 = xmm_idx(insn.op2_register()).unwrap();
                if is_f64 {
                    a.ldr_d_uoff(2, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                } else {
                    a.ldr_s_uoff(2, X_STATE, OFF_XMMS + (s2 as u32) * 16);
                }
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            if is_f64 {
                a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s1 as u32) * 16);
            } else {
                a.ldr_s_uoff(1, X_STATE, OFF_XMMS + (s1 as u32) * 16);
            }
            // V0=op0(dst), V1=op1(src1), V2=op2(src2).
            let (ma, mb, mc) = match m {
                M::Vfmadd132sd | M::Vfmadd132ss | M::Vfmsub132sd | M::Vfmsub132ss => (0, 2, 1),
                M::Vfmadd213sd | M::Vfmadd213ss | M::Vfmsub213sd | M::Vfmsub213ss => (1, 0, 2),
                _ => (1, 2, 0),
            };
            let addend = if is_sub {
                a.fneg(is_f64, 4, mc);
                4
            } else {
                mc
            };
            // Exact single-rounding FMA: res = addend + ma * mb (for Vfmsub: (-c) + a*b = a*b - c).
            a.fmadd(is_f64, 3, ma, mb, addend);
            if is_f64 {
                a.str_d_uoff(3, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(3, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            mark_ymm_zeroed(a, d);
            return false;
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
        M::Movd | M::Movq => {
            let is_q = m == M::Movq;
            if is_xmm(insn, 0) {
                let d = xmm_idx(insn.op0_register()).unwrap();
                if is_xmm(insn, 1) {
                    let s = xmm_idx(insn.op1_register()).unwrap();
                    a.ldr_uoff(if is_q { 3 } else { 2 }, 0, X_STATE, OFF_XMMS + (s as u32) * 16);
                } else {
                    load_op(a, insn, 1, 0, ip, idx, fault_patches);
                }
                if !is_q {
                    a.mov_reg(0, 0, 0);
                }
                a.movz(1, 1, 0, 0);
                a.str_uoff(3, 0, X_STATE, OFF_XMMS + (d as u32) * 16);
                a.str_uoff(3, 1, X_STATE, OFF_XMMS + (d as u32) * 16 + 8);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_uoff(if is_q { 3 } else { 2 }, 0, X_STATE, OFF_XMMS + (s as u32) * 16);
                if insn.op_kind(0) == OpKind::Memory {
                    emit_calc_addr(a, insn, T2, T3, true);
                    emit_mem_write(a, T2, if is_q { 8 } else { 4 }, 0, ip, idx, fault_patches);
                } else {
                    store_gpr(a, 0, reg_info(insn.op0_register()).unwrap(), T2);
                }
            }
            return false;
        }
        M::Xorps
        | M::Xorpd
        | M::Pxor
        | M::Orps
        | M::Orpd
        | M::Por
        | M::Andps
        | M::Andpd
        | M::Pand
        | M::Andnps
        | M::Andnpd
        | M::Pandn => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            match m {
                M::Xorps | M::Xorpd | M::Pxor => a.eor_16b(0, 0, 1),
                M::Orps | M::Orpd | M::Por => a.orr_16b(0, 0, 1),
                M::Andps | M::Andpd | M::Pand => a.and_16b(0, 0, 1),
                M::Andnps | M::Andnpd | M::Pandn => a.bic_16b(0, 1, 0), // (~dst) & src
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Addps
        | M::Subps
        | M::Mulps
        | M::Divps
        | M::Minps
        | M::Maxps
        | M::Addpd
        | M::Subpd
        | M::Mulpd
        | M::Divpd
        | M::Minpd
        | M::Maxpd => {
            let is_f64 = matches!(
                m,
                M::Addpd | M::Subpd | M::Mulpd | M::Divpd | M::Minpd | M::Maxpd
            );
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            match m {
                M::Addps | M::Addpd => a.fadd_v(is_f64, 0, 0, 1),
                M::Subps | M::Subpd => a.fsub_v(is_f64, 0, 0, 1),
                M::Mulps | M::Mulpd => a.fmul_v(is_f64, 0, 0, 1),
                M::Divps | M::Divpd => a.fdiv_v(is_f64, 0, 0, 1),
                M::Minps | M::Minpd => {
                    // Exact x86: (dst < src) ? dst : src -> mask = (src > dst)
                    a.fcmgt_v(is_f64, 2, 1, 0);
                    a.bsl_16b(2, 0, 1);
                    a.orr_16b(0, 2, 2);
                }
                M::Maxps | M::Maxpd => {
                    // Exact x86: (dst > src) ? dst : src -> mask = (dst > src)
                    a.fcmgt_v(is_f64, 2, 0, 1);
                    a.bsl_16b(2, 0, 1);
                    a.orr_16b(0, 2, 2);
                }
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Sqrtps | M::Sqrtpd => {
            let is_f64 = m == M::Sqrtpd;
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.fsqrt_v(is_f64, 0, 1);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Shufps => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let imm = insn.immediate8() as u32;
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            a.ins_s(2, 0, 0, imm & 3);
            a.ins_s(2, 1, 0, (imm >> 2) & 3);
            a.ins_s(2, 2, 1, (imm >> 4) & 3);
            a.ins_s(2, 3, 1, (imm >> 6) & 3);
            a.str_q_uoff(2, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Shufpd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let imm = insn.immediate8() as u32;
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            a.ins_d(2, 0, 0, imm & 1);
            a.ins_d(2, 1, 1, (imm >> 1) & 1);
            a.str_q_uoff(2, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Pshufd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let imm = insn.immediate8() as u32;
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ins_s(2, 0, 1, imm & 3);
            a.ins_s(2, 1, 1, (imm >> 2) & 3);
            a.ins_s(2, 2, 1, (imm >> 4) & 3);
            a.ins_s(2, 3, 1, (imm >> 6) & 3);
            a.str_q_uoff(2, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Unpcklps
        | M::Unpckhps
        | M::Unpcklpd
        | M::Unpckhpd
        | M::Punpcklbw
        | M::Punpcklwd
        | M::Punpckldq
        | M::Punpcklqdq
        | M::Punpckhbw
        | M::Punpckhwd
        | M::Punpckhdq
        | M::Punpckhqdq => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            match m {
                M::Punpcklbw => a.zip1_v(0, 0, 0, 1),
                M::Punpckhbw => a.zip2_v(0, 0, 0, 1),
                M::Punpcklwd => a.zip1_v(1, 0, 0, 1),
                M::Punpckhwd => a.zip2_v(1, 0, 0, 1),
                M::Unpcklps | M::Punpckldq => a.zip1_v(2, 0, 0, 1),
                M::Unpckhps | M::Punpckhdq => a.zip2_v(2, 0, 0, 1),
                M::Unpcklpd | M::Punpcklqdq => a.zip1_v(3, 0, 0, 1),
                M::Unpckhpd | M::Punpckhqdq => a.zip2_v(3, 0, 0, 1),
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Movlhps | M::Movhlps => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let s = xmm_idx(insn.op1_register()).unwrap();
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            if m == M::Movlhps {
                a.ins_d(0, 1, 1, 0);
            } else {
                a.ins_d(0, 0, 1, 1);
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvtdq2ps => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.scvtf_4s(0, 1);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvttps2dq => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            // Branchless exact x86 indefinite integer (0x8000_0000) for NaN / out-of-range lanes.
            a.mov_imm32(T2, (-2147483648.0f32).to_bits());
            a.dup_4s(2, T2);
            a.mov_imm32(T2, (2147483648.0f32).to_bits());
            a.dup_4s(3, T2);
            a.fcmge_4s(4, 1, 2); // lane >= -2^31 (false on NaN)
            a.fcmgt_v(false, 5, 3, 1); // 2^31 > lane (false on NaN)
            a.and_16b(4, 4, 5);
            a.fcvtzs_4s(0, 1);
            a.mov_imm32(T2, 0x8000_0000);
            a.dup_4s(2, T2);
            a.bsl_16b(4, 0, 2);
            a.str_q_uoff(4, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvtps2pd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 8, 0, ip, idx, fault_patches);
                a.fmov_x_to_d(1, 0);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.fcvtl_2d(0, 1);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvtpd2ps => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.fcvtn_2s(0, 1); // zeroes upper 64 bits
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Cvtdq2pd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, 8, 0, ip, idx, fault_patches);
                a.fmov_x_to_d(1, 0);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_d_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.sxtl_2d_2s(0, 1);
            a.scvtf_2d(0, 0);
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Paddb
        | M::Paddw
        | M::Paddd
        | M::Paddq
        | M::Psubb
        | M::Psubw
        | M::Psubd
        | M::Psubq
        | M::Pcmpeqb
        | M::Pcmpeqw
        | M::Pcmpeqd => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read128(a, T2, 1, ip, idx, fault_patches);
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                a.ldr_q_uoff(1, X_STATE, OFF_XMMS + (s as u32) * 16);
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            match m {
                M::Paddb => a.add_v(0, 0, 0, 1),
                M::Paddw => a.add_v(1, 0, 0, 1),
                M::Paddd => a.add_v(2, 0, 0, 1),
                M::Paddq => a.add_v(3, 0, 0, 1),
                M::Psubb => a.sub_v(0, 0, 0, 1),
                M::Psubw => a.sub_v(1, 0, 0, 1),
                M::Psubd => a.sub_v(2, 0, 0, 1),
                M::Psubq => a.sub_v(3, 0, 0, 1),
                M::Pcmpeqb => a.cmeq_v(0, 0, 0, 1),
                M::Pcmpeqw => a.cmeq_v(1, 0, 0, 1),
                M::Pcmpeqd => a.cmeq_v(2, 0, 0, 1),
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Psrldq | M::Pslldq => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let imm = read_imm(insn, 1) as u32;
            if imm >= 16 {
                a.movi_zero_16b(0);
            } else if imm == 0 {
                return false;
            } else {
                a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
                a.movi_zero_16b(1);
                if m == M::Psrldq {
                    a.ext_16b(0, 0, 1, imm);
                } else {
                    a.ext_16b(0, 1, 0, 16 - imm);
                }
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Pslld | M::Psrld | M::Psrad | M::Psllq | M::Psrlq => {
            let d = xmm_idx(insn.op0_register()).unwrap();
            let imm = read_imm(insn, 1) as u32;
            if imm == 0 {
                return false;
            }
            a.ldr_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            match m {
                M::Pslld => {
                    if imm >= 32 {
                        a.movi_zero_16b(0);
                    } else {
                        a.shl_4s(0, 0, imm);
                    }
                }
                M::Psrld => {
                    if imm >= 32 {
                        a.movi_zero_16b(0);
                    } else {
                        a.ushr_4s(0, 0, imm);
                    }
                }
                M::Psrad => {
                    a.sshr_4s(0, 0, imm.min(31));
                }
                M::Psllq => {
                    if imm >= 64 {
                        a.movi_zero_16b(0);
                    } else {
                        a.shl_2d(0, 0, imm);
                    }
                }
                M::Psrlq => {
                    if imm >= 64 {
                        a.movi_zero_16b(0);
                    } else {
                        a.ushr_2d(0, 0, imm);
                    }
                }
                _ => unreachable!(),
            }
            a.str_q_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            return false;
        }
        M::Pmovmskb => {
            let dri = reg_info(insn.op0_register()).unwrap();
            let s = xmm_idx(insn.op1_register()).unwrap();
            // Gather MSB of each byte in low/high 64-bit lanes into a 16-bit integer:
            // (((lane >> 7) & 0x0101010101010101) * 0x0102040810204080) >> 56
            a.mov_imm64(T2, 0x0101_0101_0101_0101);
            a.mov_imm64(T3, 0x0102_0408_1020_4080);
            a.ldr_uoff(3, 0, X_STATE, OFF_XMMS + (s as u32) * 16);
            a.lsr_imm(1, 0, 0, 7);
            a.and_reg(1, 0, 0, T2);
            a.mul_reg(1, 0, 0, T3);
            a.lsr_imm(1, 0, 0, 56);
            a.ldr_uoff(3, 1, X_STATE, OFF_XMMS + (s as u32) * 16 + 8);
            a.lsr_imm(1, 1, 1, 7);
            a.and_reg(1, 1, 1, T2);
            a.mul_reg(1, 1, 1, T3);
            a.lsr_imm(1, 1, 1, 56);
            a.lsl_imm(0, 1, 1, 8);
            a.orr_reg(0, 0, 0, 1);
            store_gpr(a, 0, dri, T2);
            return false;
        }
        M::Sqrtss | M::Sqrtsd => {
            let is_f64 = m == M::Sqrtsd;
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
            a.fsqrt(is_f64, 0, 1);
            if is_f64 {
                a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Minss | M::Maxss | M::Minsd | M::Maxsd => {
            let is_f64 = matches!(m, M::Minsd | M::Maxsd);
            let is_min = matches!(m, M::Minss | M::Minsd);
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
            // Exact x86 semantics: MIN(a,b)=(a<b)?a:b; MAX(a,b)=(a>b)?a:b (returns b on NaN or equal ±0.0).
            a.fcmp(is_f64, 0, 1);
            a.fcsel(is_f64, 0, 0, 1, if is_min { CC_MI } else { CC_GT });
            if is_f64 {
                a.str_d_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            } else {
                a.str_s_uoff(0, X_STATE, OFF_XMMS + (d as u32) * 16);
            }
            return false;
        }
        M::Cvttss2si | M::Cvttsd2si => {
            let is_f64 = m == M::Cvttsd2si;
            let dri = reg_info(insn.op0_register()).unwrap();
            let dst_64 = dri.bits == 64;
            if insn.op_kind(1) == OpKind::Memory {
                emit_calc_addr(a, insn, T2, T3, true);
                emit_mem_read(a, T2, if is_f64 { 8 } else { 4 }, 0, ip, idx, fault_patches);
                if is_f64 {
                    a.fmov_x_to_d(0, 0);
                } else {
                    a.fmov_w_to_s(0, 0);
                }
            } else {
                let s = xmm_idx(insn.op1_register()).unwrap();
                if is_f64 {
                    a.ldr_d_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                } else {
                    a.ldr_s_uoff(0, X_STATE, OFF_XMMS + (s as u32) * 16);
                }
            }
            // Exact bounds match Intel SDM integer indefinite on NaN, ±Inf, or out-of-range.
            if is_f64 {
                let (lo, hi) = if dst_64 {
                    ((-9223372036854775808.0f64).to_bits(), (9223372036854775808.0f64).to_bits())
                } else {
                    ((-2147483648.0f64).to_bits(), (2147483648.0f64).to_bits())
                };
                a.mov_imm64(T2, lo);
                a.fmov_x_to_d(1, T2);
                a.fcmp(true, 0, 1);
                let b_lo = a.b_cond_placeholder(CC_LT); // catches < lo and NaN
                a.mov_imm64(T2, hi);
                a.fmov_x_to_d(1, T2);
                a.fcmp(true, 0, 1);
                let b_hi = a.b_cond_placeholder(CC_GE);
                a.fcvtzs(dst_64, true, 0, 0);
                let b_done = a.b_placeholder();
                let l_indef = a.pos();
                a.patch_b_cond(b_lo, l_indef);
                a.patch_b_cond(b_hi, l_indef);
                if dst_64 {
                    a.mov_imm64(0, 0x8000_0000_0000_0000);
                } else {
                    a.mov_imm32(0, 0x8000_0000);
                }
                let l_done = a.pos();
                a.patch_b(b_done, l_done);
            } else {
                let (lo, hi) = if dst_64 {
                    ((-9223372036854775808.0f32).to_bits(), (9223372036854775808.0f32).to_bits())
                } else {
                    ((-2147483648.0f32).to_bits(), (2147483648.0f32).to_bits())
                };
                a.mov_imm32(T2, lo);
                a.fmov_w_to_s(1, T2);
                a.fcmp(false, 0, 1);
                let b_lo = a.b_cond_placeholder(CC_LT);
                a.mov_imm32(T2, hi);
                a.fmov_w_to_s(1, T2);
                a.fcmp(false, 0, 1);
                let b_hi = a.b_cond_placeholder(CC_GE);
                a.fcvtzs(dst_64, false, 0, 0);
                let b_done = a.b_placeholder();
                let l_indef = a.pos();
                a.patch_b_cond(b_lo, l_indef);
                a.patch_b_cond(b_hi, l_indef);
                if dst_64 {
                    a.mov_imm64(0, 0x8000_0000_0000_0000);
                } else {
                    a.mov_imm32(0, 0x8000_0000);
                }
                let l_done = a.pos();
                a.patch_b(b_done, l_done);
            }
            store_gpr(a, 0, dri, T2);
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
        M::Ucomiss | M::Ucomisd | M::Comiss | M::Comisd => {
            let is_f64 = matches!(m, M::Ucomisd | M::Comisd);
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
                a.add_imm(1, X_RET, X_RET, (idx + 1) as u32);
                let b_nt = a.cbz_placeholder(0, T0);
                let b_taken = a.b_placeholder();
                direct_exits.push(DirectExit {
                    branch_word_idx: b_taken,
                    target_rip: insn.near_branch64(),
                });
                let l_nt = a.pos();
                a.patch_cb(b_nt, l_nt);
                let b_fall = a.b_placeholder();
                direct_exits.push(DirectExit {
                    branch_word_idx: b_fall,
                    target_rip: next_ip,
                });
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
