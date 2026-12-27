//! Same-page, four to sixteen register operations. Decode ahead cannot execute,
//! touch another page, consume a guard, or report a future guest fault.
use super::*;
use crate::x64::memory::{NoncodeStoreResult, TlbEntry, BUILD_DIAGNOSTICS_V2, TLB_MASK};
use iced_x86::{Decoder, DecoderOptions};
use std::cell::Cell;

const ARITHMETIC: u64 =
    CF | super::super::PF | super::super::AF | super::super::ZF | super::super::SF | OF;

// Lazy EFLAGS opcodes for deferred flag materialization inside & across CheckedSegments.
pub(crate) const LF_NONE: u8 = 0;
const LF_ADD64: u8 = 1;
const LF_ADD32: u8 = 2;
const LF_ADD16: u8 = 3;
const LF_ADD8: u8 = 4;
const LF_SUB64: u8 = 5;
const LF_SUB32: u8 = 6;
const LF_SUB16: u8 = 7;
const LF_SUB8: u8 = 8;
const LF_LOGIC64: u8 = 9;
const LF_LOGIC32: u8 = 10;
const LF_LOGIC16: u8 = 11;
const LF_LOGIC8: u8 = 12;
const LF_INC64_C0: u8 = 13;
const LF_INC64_C1: u8 = 14;
const LF_INC32_C0: u8 = 15;
const LF_INC32_C1: u8 = 16;
const LF_DEC64_C0: u8 = 17;
const LF_DEC64_C1: u8 = 18;
const LF_DEC32_C0: u8 = 19;
const LF_DEC32_C1: u8 = 20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct LazyFlags {
    pub(crate) op: u8,
    pub(crate) a: u64,
    pub(crate) b: u64,
    pub(crate) res: u64,
}

impl LazyFlags {
    pub(crate) const NONE: Self = Self {
        op: LF_NONE,
        a: 0,
        b: 0,
        res: 0,
    };

    #[inline(always)]
    fn set(&mut self, op: u8, a: u64, b: u64, res: u64) {
        self.op = op;
        self.a = a;
        self.b = b;
        self.res = res;
    }

    #[inline(always)]
    pub(crate) fn materialize(&mut self, cpu: &mut Cpu64) {
        if self.op != LF_NONE {
            self.materialize_slow(cpu);
        }
    }

    #[inline(never)]
    fn materialize_slow(&mut self, cpu: &mut Cpu64) {
        let op = self.op;
        self.op = LF_NONE;
        let a = self.a;
        let b = self.b;
        let r = self.res;
        match op {
            LF_ADD64 => cpu.flags(a, b, r, 64, false, false),
            LF_ADD32 => cpu.flags(a, b, r, 32, false, false),
            LF_ADD16 => cpu.flags(a, b, r, 16, false, false),
            LF_ADD8 => cpu.flags(a, b, r, 8, false, false),
            LF_SUB64 => cpu.flags(a, b, r, 64, true, false),
            LF_SUB32 => cpu.flags(a, b, r, 32, true, false),
            LF_SUB16 => cpu.flags(a, b, r, 16, true, false),
            LF_SUB8 => cpu.flags(a, b, r, 8, true, false),
            LF_LOGIC64 | LF_LOGIC32 | LF_LOGIC16 | LF_LOGIC8 => {
                let sign = match op {
                    LF_LOGIC64 => 1u64 << 63,
                    LF_LOGIC32 => 1u64 << 31,
                    LF_LOGIC16 => 1u64 << 15,
                    _ => 1u64 << 7,
                };
                let rb = r as u8;
                let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                cpu.rflags = (cpu.rflags & !ARITHMETIC)
                    | pf
                    | if r == 0 { super::super::ZF } else { 0 }
                    | if r & sign != 0 { super::super::SF } else { 0 };
            }
            LF_INC64_C0 | LF_INC64_C1 | LF_INC32_C0 | LF_INC32_C1 => {
                let bits = if matches!(op, LF_INC64_C0 | LF_INC64_C1) { 64 } else { 32 };
                let cf = if matches!(op, LF_INC64_C1 | LF_INC32_C1) { CF } else { 0 };
                cpu.flags(a, 1, r, bits, false, false);
                cpu.rflags = (cpu.rflags & !CF) | cf;
            }
            LF_DEC64_C0 | LF_DEC64_C1 | LF_DEC32_C0 | LF_DEC32_C1 => {
                let bits = if matches!(op, LF_DEC64_C0 | LF_DEC64_C1) { 64 } else { 32 };
                let cf = if matches!(op, LF_DEC64_C1 | LF_DEC32_C1) { CF } else { 0 };
                cpu.flags(a, 1, r, bits, true, false);
                cpu.rflags = (cpu.rflags & !CF) | cf;
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn get_cf(&self, cpu: &Cpu64) -> u64 {
        match self.op {
            LF_NONE => cpu.rflags & CF,
            LF_LOGIC64..=LF_LOGIC8 => 0,
            LF_ADD64..=LF_ADD8 => u64::from(self.res < self.a),
            LF_SUB64..=LF_SUB8 => u64::from(self.a < self.b),
            LF_INC64_C0 | LF_INC32_C0 | LF_DEC64_C0 | LF_DEC32_C0 => 0,
            _ => 1,
        }
    }

    #[inline(always)]
    fn eval_rflags(flags: u64, cc: u8) -> bool {
        let o = (flags >> 11) & 1;
        let c = flags & 1;
        let z = (flags >> 6) & 1;
        let s = (flags >> 7) & 1;
        let p = (flags >> 2) & 1;
        let so = s ^ o;
        let bits = o
            | (c << 1)
            | (z << 2)
            | ((c | z) << 3)
            | (s << 4)
            | (p << 5)
            | (so << 6)
            | ((z | so) << 7);
        (((bits >> (cc >> 1)) ^ (cc as u64)) & 1) != 0
    }

    #[inline(always)]
    fn eval_sub64(a: u64, b: u64, res: u64, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => (((a ^ b) & (a ^ res)) as i64) < 0,
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => (res as i64) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => (a as i64) < (b as i64),
            _ => (a as i64) <= (b as i64),
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_sub32(a: u32, b: u32, res: u32, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => (((a ^ b) & (a ^ res)) as i32) < 0,
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => (res as i32) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => (a as i32) < (b as i32),
            _ => (a as i32) <= (b as i32),
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_sub16(a: u16, b: u16, res: u16, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => (((a ^ b) & (a ^ res)) as i16) < 0,
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => (res as i16) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => (a as i16) < (b as i16),
            _ => (a as i16) <= (b as i16),
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_sub8(a: u8, b: u8, res: u8, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => (((a ^ b) & (a ^ res)) as i8) < 0,
            1 => a < b,
            2 => a == b,
            3 => a <= b,
            4 => (res as i8) < 0,
            5 => ((0x9669u32 >> ((res ^ (res >> 4)) & 0x0f)) & 1) != 0,
            6 => (a as i8) < (b as i8),
            _ => (a as i8) <= (b as i8),
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_logic64(res: u64, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 | 1 => false,
            2 | 3 => res == 0,
            4 | 6 => (res as i64) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            _ => (res as i64) <= 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_logic32(res: u32, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 | 1 => false,
            2 | 3 => res == 0,
            4 | 6 => (res as i32) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            _ => (res as i32) <= 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_logic16(res: u16, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 | 1 => false,
            2 | 3 => res == 0,
            4 | 6 => (res as i16) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            _ => (res as i16) <= 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_logic8(res: u8, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 | 1 => false,
            2 | 3 => res == 0,
            4 | 6 => (res as i8) < 0,
            5 => ((0x9669u32 >> ((res ^ (res >> 4)) & 0x0f)) & 1) != 0,
            _ => (res as i8) <= 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_add64(a: u64, b: u64, res: u64, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => ((!(a ^ b) & (a ^ res)) as i64) < 0,
            1 => res < a,
            2 => res == 0,
            3 => res < a || res == 0,
            4 => (res as i64) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => ((res ^ (!(a ^ b) & (a ^ res))) as i64) < 0,
            _ => res == 0 || ((res ^ (!(a ^ b) & (a ^ res))) as i64) < 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_add32(a: u32, b: u32, res: u32, cc: u8) -> bool {
        let cond = match cc >> 1 {
            0 => ((!(a ^ b) & (a ^ res)) as i32) < 0,
            1 => res < a,
            2 => res == 0,
            3 => res < a || res == 0,
            4 => (res as i32) < 0,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => ((res ^ (!(a ^ b) & (a ^ res))) as i32) < 0,
            _ => res == 0 || ((res ^ (!(a ^ b) & (a ^ res))) as i32) < 0,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_incdec64(res: u64, of: bool, cf: bool, cc: u8) -> bool {
        let sf = (res as i64) < 0;
        let cond = match cc >> 1 {
            0 => of,
            1 => cf,
            2 => res == 0,
            3 => cf || res == 0,
            4 => sf,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => sf != of,
            _ => res == 0 || sf != of,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_incdec32(res: u32, of: bool, cf: bool, cc: u8) -> bool {
        let sf = (res as i32) < 0;
        let cond = match cc >> 1 {
            0 => of,
            1 => cf,
            2 => res == 0,
            3 => cf || res == 0,
            4 => sf,
            5 => {
                let rb = res as u8;
                ((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) != 0
            }
            6 => sf != of,
            _ => res == 0 || sf != of,
        };
        cond ^ ((cc & 1) != 0)
    }

    #[inline(always)]
    fn eval_cc(&mut self, cpu: &mut Cpu64, cc: u8) -> bool {
        match self.op {
            LF_NONE => Self::eval_rflags(cpu.rflags, cc),
            LF_SUB64 => Self::eval_sub64(self.a, self.b, self.res, cc),
            LF_SUB32 => Self::eval_sub32(self.a as u32, self.b as u32, self.res as u32, cc),
            LF_LOGIC64 => Self::eval_logic64(self.res, cc),
            LF_LOGIC32 => Self::eval_logic32(self.res as u32, cc),
            LF_LOGIC8 => Self::eval_logic8(self.res as u8, cc),
            LF_ADD64 => Self::eval_add64(self.a, self.b, self.res, cc),
            LF_ADD32 => Self::eval_add32(self.a as u32, self.b as u32, self.res as u32, cc),
            LF_SUB8 => Self::eval_sub8(self.a as u8, self.b as u8, self.res as u8, cc),
            LF_SUB16 => Self::eval_sub16(self.a as u16, self.b as u16, self.res as u16, cc),
            LF_LOGIC16 => Self::eval_logic16(self.res as u16, cc),
            LF_INC64_C0 | LF_INC64_C1 => {
                Self::eval_incdec64(self.res, self.res == (1u64 << 63), self.op == LF_INC64_C1, cc)
            }
            LF_DEC64_C0 | LF_DEC64_C1 => {
                Self::eval_incdec64(self.res, self.a == (1u64 << 63), self.op == LF_DEC64_C1, cc)
            }
            LF_INC32_C0 | LF_INC32_C1 => {
                let r = self.res as u32;
                Self::eval_incdec32(r, r == (1u32 << 31), self.op == LF_INC32_C1, cc)
            }
            LF_DEC32_C0 | LF_DEC32_C1 => {
                Self::eval_incdec32(self.res as u32, (self.a as u32) == (1u32 << 31), self.op == LF_DEC32_C1, cc)
            }
            _ => {
                self.materialize_slow(cpu);
                Self::eval_rflags(cpu.rflags, cc)
            }
        }
    }
}

pub(crate) struct RegisterSegment {
    instructions: Box<[ScalarIr]>,
    update_flags: u16,
    mixed: bool,
    pub(crate) bytes: u64,
}
struct RegisterMemory;
impl IrMemory for RegisterMemory {
    const REGISTER_ONLY: bool = true;
    fn read_int(&self, _: u64, _: usize) -> Result<u64, String> {
        unreachable!("register segment memory read")
    }
    fn write_int(&mut self, _: u64, _: usize, _: u64) -> Result<(), String> {
        unreachable!("register segment memory write")
    }
}
impl RegisterSegment {
    pub(crate) fn lower(bytes: &[u8], pc: u64) -> Option<Self> {
        let mut decoder = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE);
        let mut instructions = Vec::with_capacity(16);
        while instructions.len() < 16 && decoder.can_decode() {
            let instruction = decoder.decode();
            if instruction.is_invalid() {
                break;
            }
            let Some(ir) = ScalarIr::lower(&instruction).filter(ScalarIr::register_only) else {
                break;
            };
            let terminal = matches!(ir.opcode >> 2, JUMP | BRANCH);
            instructions.push(ir);
            if terminal {
                break;
            }
        }
        // Tiny segments cost more to enter than their saved cache lookups.
        if instructions.len() < 4 {
            return None;
        }
        let mut needed = ARITHMETIC;
        let mut update_flags = 0;
        for (n, ir) in instructions.iter().enumerate().rev() {
            let (reads, writes) = ir.flag_dependencies();
            if writes & needed != 0 || (ir.opcode >> 2 == SHIFT && needed != 0) {
                update_flags |= 1 << n;
            }
            needed = (needed & !writes) | reads;
        }
        let bytes = instructions.iter().map(|ir| ir.len as u64).sum();
        let mixed = instructions.iter().any(|ir| !ir.is_scalar());
        Some(Self {
            instructions: instructions.into(),
            update_flags,
            mixed,
            bytes,
        })
    }
    pub(crate) fn instructions(&self) -> &[ScalarIr] {
        &self.instructions
    }
    pub(crate) fn work(&self) -> u64 {
        self.instructions.len() as u64
    }
    // Mach-O places this loop in a separately aligned section: unrelated API
    // refactors must not shift every dispatch target within an instruction line.
    #[cfg_attr(
        target_os = "macos",
        link_section = "__TEXT,__wire_ir,regular,pure_instructions"
    )]
    pub(crate) fn execute(&self, cpu: &mut Cpu64) {
        // Verifier: no admitted operation reads RIP, and only the final
        // instruction can branch. Absolute RIP-relative operands were fixed
        // during lowering. A split budget uses single-instruction execution.
        cpu.rip = cpu.rip.wrapping_add(self.bytes);
        if self.mixed {
            self.execute_mixed(cpu);
        } else {
            // Cold lowering proves this loop contains only scalar operations.
            // Keep vector dispatch out of ordinary integer/shift throughput.
            for (n, ir) in self.instructions.iter().enumerate() {
                let result = if self.update_flags & (1 << n) != 0 {
                    ir.execute::<_, true>(cpu, &mut RegisterMemory)
                } else {
                    ir.execute::<_, false>(cpu, &mut RegisterMemory)
                };
                result.expect("verified register instruction cannot fault");
            }
        }
        cpu.retired += self.work();
        cpu.work += self.work();
    }
    fn execute_mixed(&self, cpu: &mut Cpu64) {
        for (n, ir) in self.instructions.iter().enumerate() {
            let result = if ir.opcode >> 2 >= avx_ir::FIRST {
                ir.execute_avx_ir(cpu, &mut RegisterMemory)
            } else if !ir.is_scalar() {
                ir.execute_vector(cpu, &mut RegisterMemory)
            } else if self.update_flags & (1 << n) != 0 {
                ir.execute::<_, true>(cpu, &mut RegisterMemory)
            } else {
                ir.execute::<_, false>(cpu, &mut RegisterMemory)
            };
            // Same verified handlers and FLAGS masks as the scalar loop.
            result.expect("verified register instruction cannot fault");
        }
    }
}
pub(crate) const SEG_KIND_NORMAL: u8 = 0;
pub(crate) const SEG_KIND_CALL: u8 = 1;
pub(crate) const SEG_KIND_RET: u8 = 2;
pub(crate) const SEG_KIND_MIXED: u8 = 3;

const OP_NOP: u8 = 0;
const OP_MOV64_RR: u8 = 1;
const OP_MOV32_RR: u8 = 2;
const OP_MOV64_IMM: u8 = 3;
const OP_ZERO_REG: u8 = 4;
const OP_MOVZX8_RR: u8 = 5;
const OP_MOVZX16_RR: u8 = 6;
const OP_MOVSXD_RR: u8 = 7;
const OP_LEA64_DISP: u8 = 8;
const OP_LEA64_IDX: u8 = 9;
const OP_LOAD64: u8 = 10;
const OP_LOAD32: u8 = 11;
const OP_LOAD16Z: u8 = 12;
const OP_LOAD8Z: u8 = 13;
const OP_LOAD32S: u8 = 14;
const OP_LOAD64_GS: u8 = 15;
const OP_LOAD64_ABS: u8 = 16;
const OP_LOAD32_ABS: u8 = 17;
const OP_LOAD64_IDX: u8 = 18;
const OP_LOAD32_IDX: u8 = 19;
const OP_STORE64: u8 = 20;
const OP_STORE32: u8 = 21;
const OP_STORE16: u8 = 22;
const OP_STORE8: u8 = 23;
const OP_STORE64_IMM: u8 = 24;
const OP_STORE32_IMM: u8 = 25;
const OP_STORE8_IMM: u8 = 26;
const OP_STORE64_ABS: u8 = 27;
const OP_STORE32_ABS: u8 = 28;
const OP_STORE64_IDX: u8 = 29;
const OP_STORE32_IDX: u8 = 30;
const OP_ADD64_RR: u8 = 31;
const OP_ADD64_RI: u8 = 32;
const OP_ADD32_RR: u8 = 33;
const OP_ADD32_RI: u8 = 34;
const OP_SUB64_RR: u8 = 35;
const OP_SUB64_RI: u8 = 36;
const OP_SUB32_RR: u8 = 37;
const OP_SUB32_RI: u8 = 38;
const OP_AND64_RR: u8 = 39;
const OP_AND64_RI: u8 = 40;
const OP_AND32_RR: u8 = 41;
const OP_AND32_RI: u8 = 42;
const OP_OR64_RR: u8 = 43;
const OP_OR64_RI: u8 = 44;
const OP_OR32_RR: u8 = 45;
const OP_OR32_RI: u8 = 46;
const OP_XOR64_RR: u8 = 47;
const OP_XOR64_RI: u8 = 48;
const OP_XOR32_RR: u8 = 49;
const OP_XOR32_RI: u8 = 50;
const OP_INC64: u8 = 51;
const OP_DEC64: u8 = 52;
const OP_INC32: u8 = 53;
const OP_DEC32: u8 = 54;
const OP_SHL64_RI: u8 = 55;
const OP_SHR64_RI: u8 = 56;
const OP_SAR64_RI: u8 = 57;
const OP_SHL32_RI: u8 = 58;
const OP_SHR32_RI: u8 = 59;
const OP_SAR32_RI: u8 = 60;
const OP_CMP64_RR: u8 = 61;
const OP_CMP64_RI: u8 = 62;
const OP_CMP32_RR: u8 = 63;
const OP_CMP32_RI: u8 = 64;
const OP_CMP8_RI: u8 = 65;
const OP_TEST64_RR: u8 = 66;
const OP_TEST64_RI: u8 = 67;
const OP_TEST32_RR: u8 = 68;
const OP_TEST32_RI: u8 = 69;
const OP_TEST8_RI: u8 = 70;
const OP_CMP64_RM: u8 = 71;
const OP_CMP32_RM: u8 = 72;
const OP_CMP64_MI: u8 = 73;
const OP_CMP32_MI: u8 = 74;
const OP_CMP8_MI: u8 = 75;
const OP_TEST8_MI: u8 = 76;
const OP_TEST32_MI: u8 = 77;
const OP_SETCC8: u8 = 78;
const OP_CMOV64_RR: u8 = 79;
const OP_CMOV32_RR: u8 = 80;
const OP_PUSH64_R: u8 = 81;
const OP_PUSH64_IMM: u8 = 82;
const OP_POP64_R: u8 = 83;
const OP_CALL_REL: u8 = 84;
const OP_CALL_REG: u8 = 85;
const OP_CALL_MEM: u8 = 86;
const OP_CALL_ABS: u8 = 87;
const OP_RET: u8 = 88;
const OP_JMP_REL: u8 = 89;
const OP_JMP_REG: u8 = 90;
const OP_JMP_ABS: u8 = 91;
const OP_BRANCH: u8 = 92;
const OP_FUSED_CMP64_RR_JCC: u8 = 93;
const OP_FUSED_CMP64_RI_JCC: u8 = 94;
const OP_FUSED_CMP32_RR_JCC: u8 = 95;
const OP_FUSED_CMP32_RI_JCC: u8 = 96;
const OP_FUSED_CMP8_RI_JCC: u8 = 97;
const OP_FUSED_TEST64_RR_JCC: u8 = 98;
const OP_FUSED_TEST64_RI_JCC: u8 = 99;
const OP_FUSED_TEST32_RR_JCC: u8 = 100;
const OP_FUSED_TEST32_RI_JCC: u8 = 101;
const OP_FUSED_TEST8_RI_JCC: u8 = 102;
const OP_FUSED_CMP64_M0_JCC: u8 = 103;
const OP_FUSED_CMP32_M0_JCC: u8 = 104;
const OP_FUSED_CMP8_M0_JCC: u8 = 105;
const OP_FUSED_TEST8_MI_JCC: u8 = 106;
const OP_FUSED_TEST32_MI_JCC: u8 = 107;
// Wave 2: hot ALU-mem + sign-ext loads + scalar FP & legacy 128-bit SSE ops:
const OP_ADD64_RM: u8 = 108;
const OP_ADD32_RM: u8 = 109;
const OP_SUB64_RM: u8 = 110;
const OP_SUB32_RM: u8 = 111;
const OP_LOAD8S64: u8 = 112;
const OP_LOAD16S64: u8 = 113;
const OP_MOVSS_RR: u8 = 114;
const OP_MOVSS_RM: u8 = 115;
const OP_MOVSS_MR: u8 = 116;
const OP_MOVSD_RR: u8 = 117;
const OP_MOVSD_RM: u8 = 118;
const OP_MOVSD_MR: u8 = 119;
const OP_MOV128_RR: u8 = 120;
const OP_MOV128_RM: u8 = 121;
const OP_MOV128_MR: u8 = 122;
const OP_XOR128_RR: u8 = 123;
const OP_AND128_RR: u8 = 124;
const OP_OR128_RR: u8 = 125;
const OP_MOVD_XR: u8 = 126;
const OP_MOVD_RX: u8 = 127;
const OP_MOVQ_XR: u8 = 128;
const OP_MOVQ_RX: u8 = 129;
const OP_MOVQ_XX: u8 = 130;
const OP_FP_BIN_SS_RR: u8 = 131;
const OP_FP_BIN_SS_RM: u8 = 132;
const OP_FP_BIN_SD_RR: u8 = 133;
const OP_FP_BIN_SD_RM: u8 = 134;
const OP_FP_UCOMI_RR: u8 = 135;
const OP_FP_CVT_RR: u8 = 136;
const OP_EXT: u8 = 137;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct FastOp {
    op: u8,
    regs: u8,
    aux: u8,
    len: u8,
    d32: i32,
    val: u64,
}

const _: () = assert!(std::mem::size_of::<FastOp>() == 16);

#[derive(Clone, Copy)]
enum FastExit {
    Ok,
    Bail(usize),
    Fault(usize),
}

#[inline(always)]
fn fits_i32(v: u64) -> bool {
    (v as i32 as i64 as u64) == v
}

#[inline(always)]
fn is_plain_mem(ir: &ScalarIr) -> bool {
    (ir.addressing & (ADDRESS32 | GS)) == 0
}

#[inline(always)]
fn is_base_disp(ir: &ScalarIr) -> bool {
    is_plain_mem(ir) && ir.base < 16 && ir.index == NO_REGISTER && fits_i32(ir.displacement)
}

#[inline(always)]
fn is_abs_mem(ir: &ScalarIr) -> bool {
    is_plain_mem(ir) && ir.base == NO_REGISTER && ir.index == NO_REGISTER
}

#[inline(always)]
fn is_idx_mem(ir: &ScalarIr) -> bool {
    is_plain_mem(ir) && ir.base < 16 && ir.index < 16 && fits_i32(ir.displacement)
}

fn compile_fast_op(ir: &ScalarIr, fallbacks: &mut Vec<ScalarIr>) -> FastOp {
    let mut make_ext = || {
        let idx = fallbacks.len() as u8;
        fallbacks.push(*ir);
        FastOp {
            op: OP_EXT,
            regs: 0,
            aux: idx,
            len: ir.len,
            d32: 0,
            val: 0,
        }
    };
    if BUILD_DIAGNOSTICS_V2 {
        return make_ext();
    }
    let op = ir.opcode >> 2;
    let tc = ir.opcode & 3; // 0=8, 1=16, 2=32, 3=64
    let len = ir.len;
    if !ir.is_scalar() {
        let vop = ir.opcode >> 2;
        let tc = ir.opcode & 3;
        let is_xmm = |r: u8| (32..48).contains(&r);
        match vop {
            vector::MOVE => {
                if is_xmm(ir.dst) && is_xmm(ir.src) {
                    return FastOp { op: OP_MOV128_RR, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: 0, len, d32: 0, val: 0 };
                } else if is_xmm(ir.dst) && ir.src == MEMORY && is_base_disp(ir) {
                    return FastOp { op: OP_MOV128_RM, regs: (ir.dst - 32) | (ir.base << 4), aux: ir.aux & vector::ALIGNED, len, d32: ir.displacement as i32, val: 0 };
                } else if is_xmm(ir.dst) && ir.src == MEMORY && is_abs_mem(ir) {
                    return FastOp { op: OP_MOV128_RM, regs: ir.dst - 32, aux: (ir.aux & vector::ALIGNED) | 4, len, d32: 0, val: ir.displacement };
                } else if ir.dst == MEMORY && is_xmm(ir.src) && is_base_disp(ir) {
                    return FastOp { op: OP_MOV128_MR, regs: ir.base | ((ir.src - 32) << 4), aux: ir.aux & vector::ALIGNED, len, d32: ir.displacement as i32, val: 0 };
                }
            }
            vector::SCALAR_MOVE => {
                let is_sd = tc == 3;
                if is_xmm(ir.dst) && is_xmm(ir.src) {
                    let fop = if is_sd { OP_MOVSD_RR } else { OP_MOVSS_RR };
                    return FastOp { op: fop, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: 0, len, d32: 0, val: 0 };
                } else if is_xmm(ir.dst) && ir.src == MEMORY && is_base_disp(ir) {
                    let fop = if is_sd { OP_MOVSD_RM } else { OP_MOVSS_RM };
                    return FastOp { op: fop, regs: (ir.dst - 32) | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if is_xmm(ir.dst) && ir.src == MEMORY && is_abs_mem(ir) {
                    let fop = if is_sd { OP_MOVSD_RM } else { OP_MOVSS_RM };
                    return FastOp { op: fop, regs: ir.dst - 32, aux: 4, len, d32: 0, val: ir.displacement };
                } else if ir.dst == MEMORY && is_xmm(ir.src) && is_base_disp(ir) {
                    let fop = if is_sd { OP_MOVSD_MR } else { OP_MOVSS_MR };
                    return FastOp { op: fop, regs: ir.base | ((ir.src - 32) << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            }
            vector::TRANSFER => {
                let is_q = tc == 3;
                if is_xmm(ir.dst) && ir.src < 16 {
                    let fop = if is_q { OP_MOVQ_XR } else { OP_MOVD_XR };
                    return FastOp { op: fop, regs: (ir.dst - 32) | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.dst < 16 && is_xmm(ir.src) {
                    let fop = if is_q { OP_MOVQ_RX } else { OP_MOVD_RX };
                    return FastOp { op: fop, regs: ir.dst | ((ir.src - 32) << 4), aux: 0, len, d32: 0, val: 0 };
                } else if is_q && is_xmm(ir.dst) && is_xmm(ir.src) {
                    return FastOp { op: OP_MOVQ_XX, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: 0, len, d32: 0, val: 0 };
                } else if is_xmm(ir.dst) && ir.src == MEMORY && is_base_disp(ir) {
                    let fop = if is_q { OP_MOVSD_RM } else { OP_MOVSS_RM };
                    return FastOp { op: fop, regs: (ir.dst - 32) | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if ir.dst == MEMORY && is_xmm(ir.src) && is_base_disp(ir) {
                    let fop = if is_q { OP_MOVSD_MR } else { OP_MOVSS_MR };
                    return FastOp { op: fop, regs: ir.base | ((ir.src - 32) << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            }
            vector::VXOR | vector::VAND | vector::VOR if is_xmm(ir.dst) && is_xmm(ir.src) => {
                let fop = match vop {
                    vector::VXOR => OP_XOR128_RR,
                    vector::VAND => OP_AND128_RR,
                    _ => OP_OR128_RR,
                };
                return FastOp { op: fop, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: 0, len, d32: 0, val: 0 };
            }
            fp::ARITHMETIC if ir.aux < 4 && is_xmm(ir.dst) => {
                let is_sd = tc == 3;
                if is_xmm(ir.src) {
                    let fop = if is_sd { OP_FP_BIN_SD_RR } else { OP_FP_BIN_SS_RR };
                    return FastOp { op: fop, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: ir.aux, len, d32: 0, val: 0 };
                } else if ir.src == MEMORY && is_base_disp(ir) {
                    let fop = if is_sd { OP_FP_BIN_SD_RM } else { OP_FP_BIN_SS_RM };
                    return FastOp { op: fop, regs: (ir.dst - 32) | (ir.base << 4), aux: ir.aux, len, d32: ir.displacement as i32, val: 0 };
                } else if ir.src == MEMORY && is_abs_mem(ir) {
                    let fop = if is_sd { OP_FP_BIN_SD_RM } else { OP_FP_BIN_SS_RM };
                    return FastOp { op: fop, regs: ir.dst - 32, aux: ir.aux | 4, len, d32: 0, val: ir.displacement };
                }
            }
            fp::COMPARE if is_xmm(ir.dst) && is_xmm(ir.src) => {
                let is_sd = tc == 3;
                let aux = ((is_sd as u8) << 1) | (ir.aux & 1);
                return FastOp { op: OP_FP_UCOMI_RR, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux, len, d32: 0, val: 0 };
            }
            fp::CONVERT if is_xmm(ir.dst) && is_xmm(ir.src) => {
                let is_sd = tc == 3; // tc==3 means Cvtsd2ss (double src -> single dst)
                return FastOp { op: OP_FP_CVT_RR, regs: (ir.dst - 32) | ((ir.src - 32) << 4), aux: is_sd as u8, len, d32: 0, val: 0 };
            }
            fp::FROM_INTEGER if is_xmm(ir.dst) && ir.src < 16 => {
                let src_64 = tc == 3;
                let dst_sd = ir.aux != 0;
                let aux = 2 + ((src_64 as u8) << 1) + (dst_sd as u8);
                return FastOp { op: OP_FP_CVT_RR, regs: (ir.dst - 32) | (ir.src << 4), aux, len, d32: 0, val: 0 };
            }
            _ => {}
        }
        return make_ext();
    }
    match op {
        NOP => FastOp { op: OP_NOP, regs: 0, aux: 0, len, d32: 0, val: 0 },
        MOV => {
            if ir.dst < 16 {
                if ir.src < 16 {
                    if tc == 3 {
                        return FastOp { op: OP_MOV64_RR, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                    } else if tc == 2 {
                        return FastOp { op: OP_MOV32_RR, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                    }
                } else if ir.src == CONSTANT {
                    if tc == 3 {
                        return FastOp { op: OP_MOV64_IMM, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate };
                    } else if tc == 2 {
                        return FastOp { op: OP_MOV64_IMM, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate as u32 as u64 };
                    }
                } else if ir.src == MEMORY {
                    if tc == 3 && (ir.addressing & (ADDRESS32 | GS)) == GS && ir.base == NO_REGISTER && ir.index == NO_REGISTER {
                        return FastOp { op: OP_LOAD64_GS, regs: ir.dst, aux: 0, len, d32: 0, val: ir.displacement };
                    }
                    if tc == 3 {
                        if is_base_disp(ir) {
                            return FastOp { op: OP_LOAD64, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                        } else if is_abs_mem(ir) {
                            return FastOp { op: OP_LOAD64_ABS, regs: ir.dst, aux: 0, len, d32: 0, val: ir.displacement };
                        } else if is_idx_mem(ir) {
                            return FastOp { op: OP_LOAD64_IDX, regs: ir.dst | (ir.base << 4), aux: ir.index | ((ir.addressing & 3) << 4), len, d32: ir.displacement as i32, val: 0 };
                        }
                    } else if tc == 2 {
                        if is_base_disp(ir) {
                            return FastOp { op: OP_LOAD32, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                        } else if is_abs_mem(ir) {
                            return FastOp { op: OP_LOAD32_ABS, regs: ir.dst, aux: 0, len, d32: 0, val: ir.displacement };
                        } else if is_idx_mem(ir) {
                            return FastOp { op: OP_LOAD32_IDX, regs: ir.dst | (ir.base << 4), aux: ir.index | ((ir.addressing & 3) << 4), len, d32: ir.displacement as i32, val: 0 };
                        }
                    }
                }
            } else if ir.dst == MEMORY {
                if ir.src < 16 {
                    if is_base_disp(ir) {
                        let fop = match tc {
                            3 => OP_STORE64,
                            2 => OP_STORE32,
                            1 => OP_STORE16,
                            _ => OP_STORE8,
                        };
                        return FastOp { op: fop, regs: ir.base | (ir.src << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                    } else if is_abs_mem(ir) && (tc == 3 || tc == 2) {
                        let fop = if tc == 3 { OP_STORE64_ABS } else { OP_STORE32_ABS };
                        return FastOp { op: fop, regs: ir.src, aux: 0, len, d32: 0, val: ir.displacement };
                    } else if is_idx_mem(ir) && (tc == 3 || tc == 2) {
                        let fop = if tc == 3 { OP_STORE64_IDX } else { OP_STORE32_IDX };
                        return FastOp { op: fop, regs: ir.base | (ir.src << 4), aux: ir.index | ((ir.addressing & 3) << 4), len, d32: ir.displacement as i32, val: 0 };
                    }
                } else if ir.src == CONSTANT && is_base_disp(ir) {
                    if tc == 3 {
                        return FastOp { op: OP_STORE64_IMM, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate };
                    } else if tc == 2 {
                        return FastOp { op: OP_STORE32_IMM, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate as u32 as u64 };
                    } else if tc == 0 {
                        return FastOp { op: OP_STORE8_IMM, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate & 0xff };
                    }
                }
            }
            make_ext()
        }
        ZERO_EXTEND => {
            if ir.dst < 16 && tc >= 2 {
                if ir.src == MEMORY && is_base_disp(ir) {
                    if ir.aux == 0 {
                        return FastOp { op: OP_LOAD8Z, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                    } else if ir.aux == 1 {
                        return FastOp { op: OP_LOAD16Z, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                    }
                } else if ir.src < 16 {
                    if ir.aux == 0 {
                        return FastOp { op: OP_MOVZX8_RR, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                    } else if ir.aux == 1 {
                        return FastOp { op: OP_MOVZX16_RR, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                    }
                }
            }
            make_ext()
        }
        SIGN_EXTEND => {
            if ir.dst < 16 && ir.src == MEMORY && is_base_disp(ir) && tc == 3 {
                if ir.aux == 2 {
                    return FastOp { op: OP_LOAD32S, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if ir.aux == 1 {
                    return FastOp { op: OP_LOAD16S64, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if ir.aux == 0 {
                    return FastOp { op: OP_LOAD8S64, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            } else if ir.dst < 16 && tc == 3 && ir.aux == 2 && ir.src < 16 {
                return FastOp { op: OP_MOVSXD_RR, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        LEA => {
            if ir.dst < 16 && tc == 3 {
                if is_abs_mem(ir) {
                    return FastOp { op: OP_MOV64_IMM, regs: ir.dst, aux: 0, len, d32: 0, val: ir.displacement };
                } else if is_base_disp(ir) {
                    return FastOp { op: OP_LEA64_DISP, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if is_idx_mem(ir) {
                    return FastOp { op: OP_LEA64_IDX, regs: ir.dst | (ir.base << 4), aux: ir.index | ((ir.addressing & 3) << 4), len, d32: ir.displacement as i32, val: 0 };
                }
            }
            make_ext()
        }
        ADD => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                if ir.src < 16 {
                    let fop = if tc == 3 { OP_ADD64_RR } else { OP_ADD32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    let fop = if tc == 3 { OP_ADD64_RI } else { OP_ADD32_RI };
                    let v = if tc == 3 { ir.immediate } else { ir.immediate as u32 as u64 };
                    return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: v };
                } else if ir.src == MEMORY && is_base_disp(ir) {
                    let fop = if tc == 3 { OP_ADD64_RM } else { OP_ADD32_RM };
                    return FastOp { op: fop, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            }
            make_ext()
        }
        SUB => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                if ir.src < 16 {
                    let fop = if tc == 3 { OP_SUB64_RR } else { OP_SUB32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    let fop = if tc == 3 { OP_SUB64_RI } else { OP_SUB32_RI };
                    let v = if tc == 3 { ir.immediate } else { ir.immediate as u32 as u64 };
                    return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: v };
                } else if ir.src == MEMORY && is_base_disp(ir) {
                    let fop = if tc == 3 { OP_SUB64_RM } else { OP_SUB32_RM };
                    return FastOp { op: fop, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            }
            make_ext()
        }
        AND => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                if ir.src < 16 {
                    let fop = if tc == 3 { OP_AND64_RR } else { OP_AND32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    let fop = if tc == 3 { OP_AND64_RI } else { OP_AND32_RI };
                    let v = if tc == 3 { ir.immediate } else { ir.immediate as u32 as u64 };
                    return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: v };
                }
            }
            make_ext()
        }
        OR => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                if ir.src < 16 {
                    let fop = if tc == 3 { OP_OR64_RR } else { OP_OR32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    let fop = if tc == 3 { OP_OR64_RI } else { OP_OR32_RI };
                    let v = if tc == 3 { ir.immediate } else { ir.immediate as u32 as u64 };
                    return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: v };
                }
            }
            make_ext()
        }
        XOR => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                if ir.src == ir.dst {
                    return FastOp { op: OP_ZERO_REG, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
                } else if ir.src < 16 {
                    let fop = if tc == 3 { OP_XOR64_RR } else { OP_XOR32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    let fop = if tc == 3 { OP_XOR64_RI } else { OP_XOR32_RI };
                    let v = if tc == 3 { ir.immediate } else { ir.immediate as u32 as u64 };
                    return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: v };
                }
            }
            make_ext()
        }
        INC => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                let fop = if tc == 3 { OP_INC64 } else { OP_INC32 };
                return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        DEC => {
            if ir.dst < 16 && (tc == 3 || tc == 2) {
                let fop = if tc == 3 { OP_DEC64 } else { OP_DEC32 };
                return FastOp { op: fop, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        SHIFT => {
            if ir.dst < 16 && ir.src == CONSTANT && ir.aux < 3 && (tc == 3 || tc == 2) {
                let mask = if tc == 3 { 63 } else { 31 };
                let count = (ir.immediate & mask) as u8;
                if count == 0 {
                    return if tc == 3 {
                        FastOp { op: OP_NOP, regs: 0, aux: 0, len, d32: 0, val: 0 }
                    } else {
                        FastOp { op: OP_MOV32_RR, regs: ir.dst | (ir.dst << 4), aux: 0, len, d32: 0, val: 0 }
                    };
                }
                let fop = match (tc, ir.aux) {
                    (3, 0) => OP_SHL64_RI,
                    (3, 1) => OP_SHR64_RI,
                    (3, _) => OP_SAR64_RI,
                    (2, 0) => OP_SHL32_RI,
                    (2, 1) => OP_SHR32_RI,
                    _ => OP_SAR32_RI,
                };
                return FastOp { op: fop, regs: ir.dst, aux: count, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        CMP => {
            if ir.dst < 16 {
                if ir.src < 16 && (tc == 3 || tc == 2) {
                    let fop = if tc == 3 { OP_CMP64_RR } else { OP_CMP32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    if tc == 3 {
                        return FastOp { op: OP_CMP64_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate };
                    } else if tc == 2 {
                        return FastOp { op: OP_CMP32_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate as u32 as u64 };
                    } else if tc == 0 {
                        return FastOp { op: OP_CMP8_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate & 0xff };
                    }
                } else if ir.src == MEMORY && is_base_disp(ir) && (tc == 3 || tc == 2) {
                    let fop = if tc == 3 { OP_CMP64_RM } else { OP_CMP32_RM };
                    return FastOp { op: fop, regs: ir.dst | (ir.base << 4), aux: 0, len, d32: ir.displacement as i32, val: 0 };
                }
            } else if ir.dst == MEMORY && ir.src == CONSTANT && is_base_disp(ir) {
                if tc == 3 {
                    return FastOp { op: OP_CMP64_MI, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate };
                } else if tc == 2 {
                    return FastOp { op: OP_CMP32_MI, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate as u32 as u64 };
                } else if tc == 0 {
                    return FastOp { op: OP_CMP8_MI, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate & 0xff };
                }
            }
            make_ext()
        }
        TEST => {
            if ir.dst < 16 {
                if ir.src < 16 && (tc == 3 || tc == 2) {
                    let fop = if tc == 3 { OP_TEST64_RR } else { OP_TEST32_RR };
                    return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: 0, len, d32: 0, val: 0 };
                } else if ir.src == CONSTANT {
                    if tc == 3 {
                        return FastOp { op: OP_TEST64_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate };
                    } else if tc == 2 {
                        return FastOp { op: OP_TEST32_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate as u32 as u64 };
                    } else if tc == 0 {
                        return FastOp { op: OP_TEST8_RI, regs: ir.dst, aux: 0, len, d32: 0, val: ir.immediate & 0xff };
                    }
                }
            } else if ir.dst == MEMORY && ir.src == CONSTANT && is_base_disp(ir) {
                if tc == 0 {
                    return FastOp { op: OP_TEST8_MI, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate & 0xff };
                } else if tc == 2 {
                    return FastOp { op: OP_TEST32_MI, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: ir.immediate as u32 as u64 };
                }
            }
            make_ext()
        }
        SET => {
            if ir.dst < 16 && tc == 0 {
                return FastOp { op: OP_SETCC8, regs: ir.dst, aux: ir.aux, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        CMOV => {
            if ir.dst < 16 && ir.src < 16 && (tc == 3 || tc == 2) {
                let fop = if tc == 3 { OP_CMOV64_RR } else { OP_CMOV32_RR };
                return FastOp { op: fop, regs: ir.dst | (ir.src << 4), aux: ir.aux, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        PUSH => {
            if tc == 3 {
                if ir.dst < 16 {
                    return FastOp { op: OP_PUSH64_R, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
                } else if ir.dst == CONSTANT {
                    return FastOp { op: OP_PUSH64_IMM, regs: 0, aux: 0, len, d32: 0, val: ir.immediate };
                }
            }
            make_ext()
        }
        POP => {
            if tc == 3 && ir.dst < 16 {
                return FastOp { op: OP_POP64_R, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
            }
            make_ext()
        }
        CALL => {
            if ir.dst == CONSTANT {
                return FastOp { op: OP_CALL_REL, regs: 0, aux: 0, len, d32: 0, val: ir.immediate };
            } else if ir.dst < 16 {
                return FastOp { op: OP_CALL_REG, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
            } else if ir.dst == MEMORY {
                if is_base_disp(ir) {
                    return FastOp { op: OP_CALL_MEM, regs: ir.base, aux: 0, len, d32: ir.displacement as i32, val: 0 };
                } else if is_abs_mem(ir) {
                    return FastOp { op: OP_CALL_ABS, regs: 0, aux: 0, len, d32: 0, val: ir.displacement };
                }
            }
            make_ext()
        }
        RETURN => FastOp { op: OP_RET, regs: 0, aux: 0, len, d32: 0, val: ir.immediate },
        JUMP => {
            if ir.dst == CONSTANT {
                return FastOp { op: OP_JMP_REL, regs: 0, aux: 0, len, d32: 0, val: ir.immediate };
            } else if ir.dst < 16 {
                return FastOp { op: OP_JMP_REG, regs: ir.dst, aux: 0, len, d32: 0, val: 0 };
            } else if ir.dst == MEMORY && is_abs_mem(ir) {
                return FastOp { op: OP_JMP_ABS, regs: 0, aux: 0, len, d32: 0, val: ir.displacement };
            }
            make_ext()
        }
        BRANCH => FastOp { op: OP_BRANCH, regs: 0, aux: ir.aux, len, d32: 0, val: ir.immediate },
        _ => make_ext(),
    }
}

fn try_fuse_branch(prev: &FastOp, br: &FastOp) -> Option<FastOp> {
    debug_assert_eq!(br.op, OP_BRANCH);
    if prev.len > 15 {
        return None;
    }
    let cc = br.aux;
    let aux = cc | (prev.len << 4);
    let len = prev.len + br.len;
    let val = br.val;
    match prev.op {
        OP_CMP64_RR => Some(FastOp { op: OP_FUSED_CMP64_RR_JCC, regs: prev.regs, aux, len, d32: 0, val }),
        OP_CMP64_RI if fits_i32(prev.val) => Some(FastOp { op: OP_FUSED_CMP64_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as i32, val }),
        OP_CMP32_RR => Some(FastOp { op: OP_FUSED_CMP32_RR_JCC, regs: prev.regs, aux, len, d32: 0, val }),
        OP_CMP32_RI => Some(FastOp { op: OP_FUSED_CMP32_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as u32 as i32, val }),
        OP_CMP8_RI => Some(FastOp { op: OP_FUSED_CMP8_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as u8 as i32, val }),
        OP_TEST64_RR => Some(FastOp { op: OP_FUSED_TEST64_RR_JCC, regs: prev.regs, aux, len, d32: 0, val }),
        OP_TEST64_RI if fits_i32(prev.val) => Some(FastOp { op: OP_FUSED_TEST64_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as i32, val }),
        OP_TEST32_RR => Some(FastOp { op: OP_FUSED_TEST32_RR_JCC, regs: prev.regs, aux, len, d32: 0, val }),
        OP_TEST32_RI => Some(FastOp { op: OP_FUSED_TEST32_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as u32 as i32, val }),
        OP_TEST8_RI => Some(FastOp { op: OP_FUSED_TEST8_RI_JCC, regs: prev.regs, aux, len, d32: prev.val as u8 as i32, val }),
        OP_CMP64_MI if prev.val == 0 => Some(FastOp { op: OP_FUSED_CMP64_M0_JCC, regs: prev.regs, aux, len, d32: prev.d32, val }),
        OP_CMP32_MI if prev.val == 0 => Some(FastOp { op: OP_FUSED_CMP32_M0_JCC, regs: prev.regs, aux, len, d32: prev.d32, val }),
        OP_CMP8_MI if prev.val == 0 => Some(FastOp { op: OP_FUSED_CMP8_M0_JCC, regs: prev.regs, aux, len, d32: prev.d32, val }),
        OP_TEST8_MI if fits_i32(prev.val) && fits_i32(prev.d32 as i64 as u64) => {
            // Pack 8-bit imm into upper byte of aux only when not conflicting; skip if needed.
            if prev.val == 0xff {
                Some(FastOp { op: OP_FUSED_TEST8_MI_JCC, regs: prev.regs, aux, len, d32: prev.d32, val })
            } else {
                None
            }
        }
        OP_TEST32_MI if prev.val == 0xffffffff => {
            Some(FastOp { op: OP_FUSED_TEST32_MI_JCC, regs: prev.regs, aux, len, d32: prev.d32, val })
        }
        _ => None,
    }
}

#[inline(always)]
unsafe fn tlb_read(read_tlb: *const Cell<TlbEntry>, addr: u64, size: usize) -> Option<u64> {
    if BUILD_DIAGNOSTICS_V2 {
        return None;
    }
    let base = addr & !4095;
    let off = (addr & 4095) as usize;
    if off <= 4096 - size {
        let e = (*read_tlb.add(((base >> 12) as usize) & TLB_MASK)).get();
        if e.base == base {
            let p = e.ptr.add(off);
            return Some(match size {
                1 => *p as u64,
                2 => (p as *const u16).read_unaligned().to_le() as u64,
                4 => (p as *const u32).read_unaligned().to_le() as u64,
                _ => (p as *const u64).read_unaligned().to_le(),
            });
        }
    }
    None
}

#[inline(always)]
unsafe fn tlb_write(write_tlb: *const Cell<TlbEntry>, addr: u64, size: usize, val: u64) -> bool {
    if BUILD_DIAGNOSTICS_V2 {
        return false;
    }
    let base = addr & !4095;
    let off = (addr & 4095) as usize;
    if off <= 4096 - size {
        let e = (*write_tlb.add(((base >> 12) as usize) & TLB_MASK)).get();
        if e.base == base {
            let p = e.ptr.add(off);
            match size {
                1 => *p = val as u8,
                2 => (p as *mut u16).write_unaligned((val as u16).to_le()),
                4 => (p as *mut u32).write_unaligned((val as u32).to_le()),
                _ => (p as *mut u64).write_unaligned(val.to_le()),
            }
            return true;
        }
    }
    false
}

#[inline(always)]
unsafe fn tlb_read16(read_tlb: *const Cell<TlbEntry>, addr: u64) -> Option<[u8; 16]> {
    if BUILD_DIAGNOSTICS_V2 {
        return None;
    }
    let base = addr & !4095;
    let off = (addr & 4095) as usize;
    if off <= 4096 - 16 {
        let e = (*read_tlb.add(((base >> 12) as usize) & TLB_MASK)).get();
        if e.base == base {
            return Some((e.ptr.add(off) as *const [u8; 16]).read_unaligned());
        }
    }
    None
}

#[inline(always)]
unsafe fn tlb_write16(write_tlb: *const Cell<TlbEntry>, addr: u64, val: &[u8; 16]) -> bool {
    if BUILD_DIAGNOSTICS_V2 {
        return false;
    }
    let base = addr & !4095;
    let off = (addr & 4095) as usize;
    if off <= 4096 - 16 {
        let e = (*write_tlb.add(((base >> 12) as usize) & TLB_MASK)).get();
        if e.base == base {
            (e.ptr.add(off) as *mut [u8; 16]).write_unaligned(*val);
            return true;
        }
    }
    false
}

#[inline(always)]
fn fast_load16(
    mem: &Memory,
    read_tlb: *const Cell<TlbEntry>,
    addr: u64,
    err_out: &mut Option<String>,
) -> Option<[u8; 16]> {
    if let Some(v) = unsafe { tlb_read16(read_tlb, addr) } {
        return Some(v);
    }
    fast_load16_slow(mem, addr, err_out)
}

#[cold]
#[inline(never)]
fn fast_load16_slow(
    mem: &Memory,
    addr: u64,
    err_out: &mut Option<String>,
) -> Option<[u8; 16]> {
    match mem.read16_checked_slow(addr) {
        Ok(v) => Some(v),
        Err(e) => {
            *err_out = Some(e);
            None
        }
    }
}

#[inline(always)]
fn fast_store16(
    mem: &mut Memory,
    write_tlb: *const Cell<TlbEntry>,
    addr: u64,
    val: &[u8; 16],
    index: usize,
    err_out: &mut Option<String>,
) -> FastExit {
    if unsafe { tlb_write16(write_tlb, addr, val) } {
        return FastExit::Ok;
    }
    fast_store16_slow(mem, addr, val, index, err_out)
}

#[cold]
#[inline(never)]
fn fast_store16_slow(
    mem: &mut Memory,
    addr: u64,
    val: &[u8; 16],
    index: usize,
    err_out: &mut Option<String>,
) -> FastExit {
    match mem.write16_noncode_slow(addr, val) {
        NoncodeStoreResult::Ok => FastExit::Ok,
        NoncodeStoreResult::Bail => FastExit::Bail(index),
        NoncodeStoreResult::Fault(e) => {
            *err_out = Some(e);
            FastExit::Fault(index)
        }
    }
}

#[inline(always)]
fn fast_load(
    mem: &Memory,
    read_tlb: *const Cell<TlbEntry>,
    addr: u64,
    size: usize,
    err_out: &mut Option<String>,
) -> Option<u64> {
    if let Some(v) = unsafe { tlb_read(read_tlb, addr, size) } {
        return Some(v);
    }
    fast_load_slow(mem, addr, size, err_out)
}

#[cold]
#[inline(never)]
fn fast_load_slow(
    mem: &Memory,
    addr: u64,
    size: usize,
    err_out: &mut Option<String>,
) -> Option<u64> {
    match mem.read_int_checked_slow(addr, size) {
        Ok(v) => Some(v),
        Err(e) => {
            *err_out = Some(e);
            None
        }
    }
}

#[inline(always)]
fn fast_store(
    mem: &mut Memory,
    write_tlb: *const Cell<TlbEntry>,
    addr: u64,
    size: usize,
    val: u64,
    index: usize,
    err_out: &mut Option<String>,
) -> FastExit {
    if unsafe { tlb_write(write_tlb, addr, size, val) } {
        return FastExit::Ok;
    }
    fast_store_slow(mem, addr, size, val, index, err_out)
}

#[cold]
#[inline(never)]
fn fast_store_slow(
    mem: &mut Memory,
    addr: u64,
    size: usize,
    val: u64,
    index: usize,
    err_out: &mut Option<String>,
) -> FastExit {
    match mem.write_int_noncode_slow(addr, size, val) {
        NoncodeStoreResult::Ok => FastExit::Ok,
        NoncodeStoreResult::Bail => FastExit::Bail(index),
        NoncodeStoreResult::Fault(e) => {
            *err_out = Some(e);
            FastExit::Fault(index)
        }
    }
}

/// A short checked sequence commits each original instruction independently.
/// No FLAGS deletion is allowed across a possible data fault.
pub(crate) struct CheckedSegment {
    // Hot chaining header:
    pub(crate) pc: u64,
    pub(crate) bytes: u64,
    pub(crate) link_epoch: Cell<u64>,
    pub(crate) link0_pc: Cell<u64>,
    pub(crate) link0_seg: Cell<*const CheckedSegment>,
    pub(crate) link1_pc: Cell<u64>,
    pub(crate) link1_seg: Cell<*const CheckedSegment>,
    store_mask: u32,
    update_flags: u32,
    pub(crate) num_insns: u8,
    pub(crate) kind: u8,
    pub(crate) has_fused_tail: bool,
    pub(crate) mixed: bool,
    // Compact compiled micro-ops (16 bytes each) for scalar segments:
    ops: Box<[FastOp]>,
    // Only non-empty when an op uses OP_EXT:
    fallbacks: Box<[ScalarIr]>,
    // Only populated for mixed segments or when diagnostics are active:
    instructions: Box<[ScalarIr]>,
}
const CHECKED_LIMIT: usize = 32;
impl CheckedSegment {
    pub(crate) fn instructions(&self) -> &[ScalarIr] {
        &self.instructions
    }
    #[inline(always)]
    pub(crate) fn set_link(&self, epoch: u64, target_pc: u64, target_seg: *const CheckedSegment) {
        if self.link_epoch.get() != epoch {
            self.link_epoch.set(epoch);
            self.link0_pc.set(target_pc);
            self.link0_seg.set(target_seg);
            self.link1_pc.set(u64::MAX);
            self.link1_seg.set(std::ptr::null());
        } else if self.link0_pc.get() == target_pc {
            self.link0_seg.set(target_seg);
        } else if self.link1_pc.get() == u64::MAX || self.link1_pc.get() == target_pc {
            self.link1_pc.set(target_pc);
            self.link1_seg.set(target_seg);
        } else {
            self.link0_pc.set(target_pc);
            self.link0_seg.set(target_seg);
        }
    }
    #[inline(always)]
    pub(crate) fn set_call_target(
        &self,
        epoch: u64,
        target_pc: u64,
        target_seg: *const CheckedSegment,
    ) {
        if self.link_epoch.get() != epoch {
            self.link_epoch.set(epoch);
            self.link1_pc.set(u64::MAX);
            self.link1_seg.set(std::ptr::null());
        }
        self.link0_pc.set(target_pc);
        self.link0_seg.set(target_seg);
    }
    #[inline(always)]
    pub(crate) fn set_call_return_site(
        &self,
        epoch: u64,
        ret_pc: u64,
        ret_seg: *const CheckedSegment,
    ) {
        if self.link_epoch.get() != epoch {
            self.link_epoch.set(epoch);
            self.link0_pc.set(u64::MAX);
            self.link0_seg.set(std::ptr::null());
        }
        self.link1_pc.set(ret_pc);
        self.link1_seg.set(ret_seg);
    }
    pub(crate) fn lower(bytes: &[u8], pc: u64, keep_ir: bool) -> Option<Self> {
        let mut decoder = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE);
        let mut instructions = Vec::with_capacity(CHECKED_LIMIT);
        while instructions.len() < CHECKED_LIMIT && decoder.can_decode() {
            let i = decoder.decode();
            if i.is_invalid() {
                break;
            }
            let Some(ir) = ScalarIr::lower(&i).filter(ScalarIr::checked_member) else {
                break;
            };
            let terminal = matches!(ir.opcode >> 2, JUMP | BRANCH | CALL | RETURN);
            instructions.push(ir);
            if terminal {
                break;
            }
        }
        if instructions.is_empty() {
            return None;
        }
        if instructions.len() == 1 {
            let ir = &instructions[0];
            if !ir.is_scalar() || !matches!(ir.opcode >> 2, JUMP | BRANCH | CALL | RETURN) {
                return None;
            }
        }
        let mut store_mask = 0u32;
        for (n, ir) in instructions.iter().enumerate() {
            let op = ir.opcode >> 2;
            if matches!(op, PUSH | CALL)
                || (ir.dst == MEMORY && !matches!(op, LEA | CMP | TEST | JUMP | RETURN))
            {
                store_mask |= 1u32 << n;
            }
        }
        // Fault-safe dead-flags liveness (used for SHIFT / EXT ops):
        let mut needed = ARITHMETIC;
        let mut update_flags = 0u32;
        for (n, ir) in instructions.iter().enumerate().rev() {
            let op = ir.opcode >> 2;
            let (reads, writes) = ir.flag_dependencies();
            if writes & needed != 0 || (op == SHIFT && needed != 0) {
                update_flags |= 1u32 << n;
            }
            needed = (needed & !writes) | reads;
            let can_fault = !ir.is_scalar()
                || ir.dst == MEMORY
                || (ir.src == MEMORY && op != LEA)
                || matches!(op, PUSH | POP | CALL | RETURN);
            if can_fault {
                needed = ARITHMETIC;
            }
        }
        let num_insns = instructions.len() as u8;
        let seg_bytes: u64 = instructions.iter().map(|ir| ir.len as u64).sum();
        let mixed = instructions.iter().any(|ir| !ir.is_scalar());
        let last_op = instructions.last().unwrap().opcode >> 2;
        let kind = if mixed && BUILD_DIAGNOSTICS_V2 {
            SEG_KIND_MIXED
        } else if last_op == CALL {
            SEG_KIND_CALL
        } else if last_op == RETURN {
            SEG_KIND_RET
        } else {
            SEG_KIND_NORMAL
        };
        if mixed && BUILD_DIAGNOSTICS_V2 {
            return Some(Self {
                pc,
                bytes: seg_bytes,
                link_epoch: Cell::new(0),
                link0_pc: Cell::new(u64::MAX),
                link0_seg: Cell::new(std::ptr::null()),
                link1_pc: Cell::new(u64::MAX),
                link1_seg: Cell::new(std::ptr::null()),
                store_mask,
                update_flags,
                num_insns,
                kind,
                has_fused_tail: false,
                mixed: true,
                ops: Box::default(),
                fallbacks: Box::default(),
                instructions: instructions.into(),
            });
        }
        let mut ops = Vec::with_capacity(instructions.len());
        let mut fallbacks = Vec::new();
        for ir in &instructions {
            ops.push(compile_fast_op(ir, &mut fallbacks));
        }
        let mut has_fused_tail = false;
        if ops.len() >= 2 && ops.last().unwrap().op == OP_BRANCH {
            let n = ops.len();
            if let Some(fused) = try_fuse_branch(&ops[n - 2], &ops[n - 1]) {
                ops.pop();
                ops[n - 2] = fused;
                has_fused_tail = true;
            }
        }
        Some(Self {
            pc,
            bytes: seg_bytes,
            link_epoch: Cell::new(0),
            link0_pc: Cell::new(u64::MAX),
            link0_seg: Cell::new(std::ptr::null()),
            link1_pc: Cell::new(u64::MAX),
            link1_seg: Cell::new(std::ptr::null()),
            store_mask,
            update_flags,
            num_insns,
            kind,
            has_fused_tail,
            mixed: false,
            ops: ops.into(),
            fallbacks: fallbacks.into(),
            instructions: if keep_ir { instructions.into() } else { Box::default() },
        })
    }
    /// Standalone entry point (used by `try_checked_segment` / tests).
    pub(crate) fn execute(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
    ) -> Result<(), String> {
        let mut lf = LazyFlags::NONE;
        let res = self.execute_with_lazy(cpu, mem, remaining, &mut lf);
        lf.materialize(cpu);
        res
    }
    #[inline(always)]
    pub(crate) fn execute_with_lazy(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
        lf: &mut LazyFlags,
    ) -> Result<(), String> {
        if self.mixed {
            lf.materialize(cpu);
            return self.execute_mixed(cpu, mem, remaining);
        }
        if remaining >= self.num_insns as u64 {
            let mut err_out = None;
            let read_tlb = mem.read_tlb_ptr();
            let write_tlb = mem.write_tlb_ptr();
            let exit = self.execute_fast_full(cpu, mem, read_tlb, write_tlb, lf, &mut err_out);
            if matches!(exit, FastExit::Ok) {
                cpu.retired += self.num_insns as u64;
                cpu.work += self.num_insns as u64;
                Ok(())
            } else {
                self.finish_fast_exit(cpu, exit, lf, err_out)
            }
        } else {
            self.execute_fast_partial(cpu, mem, remaining as usize, lf)
        }
    }
    /// Flattened register-pinned block-chaining loop: keeps `read_tlb`,
    /// `write_tlb`, `LazyFlags`, `seg_epoch`, `ras`, and `chain_work` pinned
    /// in hardware registers across chained `CheckedSegment` transitions.
    #[cfg_attr(
        target_os = "macos",
        link_section = "__TEXT,__wire_irchk,regular,pure_instructions"
    )]
    pub(crate) fn execute_chain(
        first_seg: *const CheckedSegment,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        until: u64,
        sentinel_floor: u64,
        links_enabled: bool,
    ) -> Result<(), String> {
        const RAS_SIZE: usize = 16;
        const RAS_MASK: usize = RAS_SIZE - 1;
        let mut ras: [(u64, *const CheckedSegment, *const CheckedSegment); RAS_SIZE] =
            [(u64::MAX, std::ptr::null(), std::ptr::null()); RAS_SIZE];
        let mut ras_top: usize = 0;
        let mut seg_epoch = mem.segment_epoch();
        let mut ras_epoch = seg_epoch;
        let mut lf = LazyFlags::NONE;
        let mut cur_ptr = first_seg;
        let read_tlb = mem.read_tlb_ptr();
        let write_tlb = mem.write_tlb_ptr();
        let mut remaining = until - cpu.work;
        let mut chain_work: u64 = 0;
        let mut err_out: Option<String> = None;

        loop {
            let cur_seg = unsafe { &*cur_ptr };
            let n = cur_seg.num_insns as u64;
            if !cur_seg.mixed && remaining >= n {
                let exit = cur_seg.execute_fast_full(cpu, mem, read_tlb, write_tlb, &mut lf, &mut err_out);
                if matches!(exit, FastExit::Ok) {
                    chain_work += n;
                    remaining -= n;
                } else {
                    cpu.work += chain_work;
                    cpu.retired += chain_work;
                    return cur_seg.finish_fast_exit(cpu, exit, &mut lf, err_out);
                }
            } else {
                cpu.work += chain_work;
                cpu.retired += chain_work;
                chain_work = 0;
                let before = cpu.work;
                if let Err(e) = cur_seg.execute_with_lazy(cpu, mem, remaining, &mut lf) {
                    lf.materialize(cpu);
                    return Err(e);
                }
                let done = cpu.work - before;
                remaining = remaining.saturating_sub(done);
                if done < n {
                    break;
                }
            }
            if remaining == 0 {
                break;
            }
            let next = cpu.rip;
            if next >= sentinel_floor || !links_enabled {
                break;
            }
            let kind = cur_seg.kind;
            let next_ptr = if kind == SEG_KIND_CALL {
                let ret_pc = cur_seg.pc.wrapping_add(cur_seg.bytes);
                let ret_seg = if cur_seg.link_epoch.get() == seg_epoch
                    && cur_seg.link1_pc.get() == ret_pc
                {
                    cur_seg.link1_seg.get()
                } else {
                    std::ptr::null()
                };
                ras[ras_top] = (ret_pc, ret_seg, cur_ptr);
                ras_top = (ras_top + 1) & RAS_MASK;
                if cur_seg.link_epoch.get() == seg_epoch && cur_seg.link0_pc.get() == next {
                    let t = cur_seg.link0_seg.get();
                    if !t.is_null() {
                        t
                    } else {
                        match Self::resolve_and_link_call(mem, cur_ptr, next, &mut seg_epoch, &mut ras, &mut ras_epoch) {
                            Ok(Some(t)) => t,
                            Ok(None) => break,
                            Err(e) => {
                                cpu.work += chain_work;
                                cpu.retired += chain_work;
                                lf.materialize(cpu);
                                return Err(e);
                            }
                        }
                    }
                } else {
                    match Self::resolve_and_link_call(mem, cur_ptr, next, &mut seg_epoch, &mut ras, &mut ras_epoch) {
                        Ok(Some(t)) => t,
                        Ok(None) => break,
                        Err(e) => {
                            cpu.work += chain_work;
                            cpu.retired += chain_work;
                            lf.materialize(cpu);
                            return Err(e);
                        }
                    }
                }
            } else if kind == SEG_KIND_RET {
                ras_top = ras_top.wrapping_sub(1) & RAS_MASK;
                let (ras_pc, ras_seg, call_site_ptr) = ras[ras_top];
                if ras_pc == next && ras_epoch == seg_epoch {
                    if !ras_seg.is_null() {
                        ras_seg
                    } else {
                        match Self::resolve_and_link_ret(mem, call_site_ptr, next, &mut seg_epoch, &mut ras, &mut ras_epoch) {
                            Ok(Some(t)) => t,
                            Ok(None) => break,
                            Err(e) => {
                                cpu.work += chain_work;
                                cpu.retired += chain_work;
                                lf.materialize(cpu);
                                return Err(e);
                            }
                        }
                    }
                } else if cur_seg.link_epoch.get() == seg_epoch && cur_seg.link0_pc.get() == next {
                    cur_seg.link0_seg.get()
                } else if cur_seg.link_epoch.get() == seg_epoch && cur_seg.link1_pc.get() == next {
                    cur_seg.link1_seg.get()
                } else {
                    match Self::resolve_and_link(mem, cur_ptr, next, &mut seg_epoch, &mut ras, &mut ras_epoch) {
                        Ok(Some(t)) => t,
                        Ok(None) => break,
                        Err(e) => {
                            cpu.work += chain_work;
                            cpu.retired += chain_work;
                            lf.materialize(cpu);
                            return Err(e);
                        }
                    }
                }
            } else if cur_seg.link_epoch.get() == seg_epoch && cur_seg.link0_pc.get() == next {
                cur_seg.link0_seg.get()
            } else if cur_seg.link_epoch.get() == seg_epoch && cur_seg.link1_pc.get() == next {
                cur_seg.link1_seg.get()
            } else {
                match Self::resolve_and_link(mem, cur_ptr, next, &mut seg_epoch, &mut ras, &mut ras_epoch) {
                    Ok(Some(t)) => t,
                    Ok(None) => break,
                    Err(e) => {
                        cpu.work += chain_work;
                        cpu.retired += chain_work;
                        lf.materialize(cpu);
                        return Err(e);
                    }
                }
            };
            if next_ptr.is_null() {
                break;
            }
            let tseg = unsafe { &*next_ptr };
            if next.wrapping_add(tseg.bytes) <= sentinel_floor {
                cur_ptr = next_ptr;
                continue;
            }
            break;
        }
        cpu.work += chain_work;
        cpu.retired += chain_work;
        lf.materialize(cpu);
        Ok(())
    }
    #[cold]
    #[inline(never)]
    fn resolve_and_link(
        mem: &Memory,
        cur_ptr: *const CheckedSegment,
        next: u64,
        seg_epoch: &mut u64,
        ras: &mut [(u64, *const CheckedSegment, *const CheckedSegment); 16],
        ras_epoch: &mut u64,
    ) -> Result<Option<*const CheckedSegment>, String> {
        let resolved = mem.resolve_checked_target(next)?;
        let new_epoch = mem.segment_epoch();
        let Some(target_ptr) = resolved else {
            return Ok(None);
        };
        if new_epoch == *seg_epoch {
            unsafe { &*cur_ptr }.set_link(*seg_epoch, next, target_ptr);
        } else {
            *seg_epoch = new_epoch;
            *ras = [(u64::MAX, std::ptr::null(), std::ptr::null()); 16];
            *ras_epoch = new_epoch;
        }
        Ok(Some(target_ptr))
    }
    #[cold]
    #[inline(never)]
    fn resolve_and_link_call(
        mem: &Memory,
        cur_ptr: *const CheckedSegment,
        next: u64,
        seg_epoch: &mut u64,
        ras: &mut [(u64, *const CheckedSegment, *const CheckedSegment); 16],
        ras_epoch: &mut u64,
    ) -> Result<Option<*const CheckedSegment>, String> {
        let resolved = mem.resolve_checked_target(next)?;
        let new_epoch = mem.segment_epoch();
        let Some(target_ptr) = resolved else {
            return Ok(None);
        };
        if new_epoch == *seg_epoch {
            unsafe { &*cur_ptr }.set_call_target(*seg_epoch, next, target_ptr);
        } else {
            *seg_epoch = new_epoch;
            *ras = [(u64::MAX, std::ptr::null(), std::ptr::null()); 16];
            *ras_epoch = new_epoch;
        }
        Ok(Some(target_ptr))
    }
    #[cold]
    #[inline(never)]
    fn resolve_and_link_ret(
        mem: &Memory,
        call_site_ptr: *const CheckedSegment,
        next: u64,
        seg_epoch: &mut u64,
        ras: &mut [(u64, *const CheckedSegment, *const CheckedSegment); 16],
        ras_epoch: &mut u64,
    ) -> Result<Option<*const CheckedSegment>, String> {
        let resolved = mem.resolve_checked_target(next)?;
        let new_epoch = mem.segment_epoch();
        let Some(target_ptr) = resolved else {
            return Ok(None);
        };
        if new_epoch == *seg_epoch && !call_site_ptr.is_null() {
            unsafe { &*call_site_ptr }.set_call_return_site(*seg_epoch, next, target_ptr);
        } else if new_epoch != *seg_epoch {
            *seg_epoch = new_epoch;
            *ras = [(u64::MAX, std::ptr::null(), std::ptr::null()); 16];
            *ras_epoch = new_epoch;
        }
        Ok(Some(target_ptr))
    }
    #[cold]
    #[inline(never)]
    fn finish_fast_exit(
        &self,
        cpu: &mut Cpu64,
        exit: FastExit,
        lf: &mut LazyFlags,
        err_out: Option<String>,
    ) -> Result<(), String> {
        let (completed, is_fault) = match exit {
            FastExit::Ok => return Ok(()),
            FastExit::Bail(i) => (i, false),
            FastExit::Fault(i) => (i, true),
        };
        lf.materialize(cpu);
        let skipped: u64 = self.ops[completed..].iter().map(|o| u64::from(o.len)).sum();
        cpu.rip = cpu.rip.wrapping_sub(skipped);
        cpu.retired += completed as u64;
        cpu.work += completed as u64;
        if is_fault {
            Err(format!(
                "{:#x} checked fast IR: {}",
                cpu.rip,
                err_out.unwrap_or_default()
            ))
        } else {
            Ok(())
        }
    }
    // Ultra-compact scalar fast loop: zero String/Result drop glue, single-TLB
    // loads & noncode stores, dead-flag-elided LazyFlags, fused CMP/TEST+Jcc.
    #[inline(always)]
    fn execute_fast_full(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        read_tlb: *const Cell<TlbEntry>,
        write_tlb: *const Cell<TlbEntry>,
        lf: &mut LazyFlags,
        err_out: &mut Option<String>,
    ) -> FastExit {
        cpu.rip = cpu.rip.wrapping_add(self.bytes);
        let ops = &self.ops;
        let flags_live = self.update_flags;
        for (index, op) in ops.iter().enumerate() {
            let r0 = (op.regs & 15) as usize;
            let r1 = (op.regs >> 4) as usize;
            match op.op {
                OP_NOP => {}
                OP_MOV64_RR => cpu.regs[r0] = cpu.regs[r1],
                OP_MOV32_RR => cpu.regs[r0] = cpu.regs[r1] as u32 as u64,
                OP_MOV64_IMM => cpu.regs[r0] = op.val,
                OP_ZERO_REG => {
                    cpu.regs[r0] = 0;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, 0, 0, 0);
                    }
                }
                OP_MOVZX8_RR => cpu.regs[r0] = cpu.regs[r1] as u8 as u64,
                OP_MOVZX16_RR => cpu.regs[r0] = cpu.regs[r1] as u16 as u64,
                OP_MOVSXD_RR => cpu.regs[r0] = cpu.regs[r1] as i32 as i64 as u64,
                OP_LEA64_DISP => cpu.regs[r0] = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64),
                OP_LEA64_IDX => {
                    let idx = (op.aux & 15) as usize;
                    let scale = op.aux >> 4;
                    cpu.regs[r0] = cpu.regs[r1]
                        .wrapping_add(cpu.regs[idx] << scale)
                        .wrapping_add(op.d32 as i64 as u64);
                }
                OP_LOAD64 => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD32 => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD16Z => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 2, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD8Z => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD32S => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v as i32 as i64 as u64;
                }
                OP_LOAD64_GS => {
                    let addr = cpu.gs_base.wrapping_add(op.val);
                    let Some(v) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD64_ABS => {
                    let Some(v) = fast_load(mem, read_tlb, op.val, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD32_ABS => {
                    let Some(v) = fast_load(mem, read_tlb, op.val, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD64_IDX => {
                    let idx = (op.aux & 15) as usize;
                    let scale = op.aux >> 4;
                    let addr = cpu.regs[r1]
                        .wrapping_add(cpu.regs[idx] << scale)
                        .wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_LOAD32_IDX => {
                    let idx = (op.aux & 15) as usize;
                    let scale = op.aux >> 4;
                    let addr = cpu.regs[r1]
                        .wrapping_add(cpu.regs[idx] << scale)
                        .wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v;
                }
                OP_STORE64 => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 8, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE32 => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 4, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE16 => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 2, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE8 => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 1, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE64_IMM => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 8, op.val, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE32_IMM => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 4, op.val, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE8_IMM => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 1, op.val, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE64_ABS => {
                    let e = fast_store(mem, write_tlb, op.val, 8, cpu.regs[r0], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE32_ABS => {
                    let e = fast_store(mem, write_tlb, op.val, 4, cpu.regs[r0], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE64_IDX => {
                    let idx = (op.aux & 15) as usize;
                    let scale = op.aux >> 4;
                    let addr = cpu.regs[r0]
                        .wrapping_add(cpu.regs[idx] << scale)
                        .wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 8, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_STORE32_IDX => {
                    let idx = (op.aux & 15) as usize;
                    let scale = op.aux >> 4;
                    let addr = cpu.regs[r0]
                        .wrapping_add(cpu.regs[idx] << scale)
                        .wrapping_add(op.d32 as i64 as u64);
                    let e = fast_store(mem, write_tlb, addr, 4, cpu.regs[r1], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_ADD64_RR => {
                    let a = cpu.regs[r0];
                    let b = cpu.regs[r1];
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD64, a, b, res);
                    }
                }
                OP_ADD64_RI => {
                    let a = cpu.regs[r0];
                    let b = op.val;
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD64, a, b, res);
                    }
                }
                OP_ADD32_RR => {
                    let a = cpu.regs[r0] as u32;
                    let b = cpu.regs[r1] as u32;
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD32, a as u64, b as u64, res as u64);
                    }
                }
                OP_ADD32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let b = op.val as u32;
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD32, a as u64, b as u64, res as u64);
                    }
                }
                OP_SUB64_RR => {
                    let a = cpu.regs[r0];
                    let b = cpu.regs[r1];
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB64, a, b, res);
                    }
                }
                OP_SUB64_RI => {
                    let a = cpu.regs[r0];
                    let b = op.val;
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB64, a, b, res);
                    }
                }
                OP_SUB32_RR => {
                    let a = cpu.regs[r0] as u32;
                    let b = cpu.regs[r1] as u32;
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB32, a as u64, b as u64, res as u64);
                    }
                }
                OP_SUB32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let b = op.val as u32;
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB32, a as u64, b as u64, res as u64);
                    }
                }
                OP_AND64_RR => {
                    let res = cpu.regs[r0] & cpu.regs[r1];
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_AND64_RI => {
                    let res = cpu.regs[r0] & op.val;
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_AND32_RR => {
                    let res = (cpu.regs[r0] as u32) & (cpu.regs[r1] as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_AND32_RI => {
                    let res = (cpu.regs[r0] as u32) & (op.val as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_OR64_RR => {
                    let res = cpu.regs[r0] | cpu.regs[r1];
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_OR64_RI => {
                    let res = cpu.regs[r0] | op.val;
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_OR32_RR => {
                    let res = (cpu.regs[r0] as u32) | (cpu.regs[r1] as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_OR32_RI => {
                    let res = (cpu.regs[r0] as u32) | (op.val as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_XOR64_RR => {
                    let res = cpu.regs[r0] ^ cpu.regs[r1];
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_XOR64_RI => {
                    let res = cpu.regs[r0] ^ op.val;
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC64, res, 0, res);
                    }
                }
                OP_XOR32_RR => {
                    let res = (cpu.regs[r0] as u32) ^ (cpu.regs[r1] as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_XOR32_RI => {
                    let res = (cpu.regs[r0] as u32) ^ (op.val as u32);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    }
                }
                OP_INC64 => {
                    let a = cpu.regs[r0];
                    let res = a.wrapping_add(1);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        let cf = lf.get_cf(cpu);
                        lf.set(if cf != 0 { LF_INC64_C1 } else { LF_INC64_C0 }, a, 1, res);
                    }
                }
                OP_DEC64 => {
                    let a = cpu.regs[r0];
                    let res = a.wrapping_sub(1);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        let cf = lf.get_cf(cpu);
                        lf.set(if cf != 0 { LF_DEC64_C1 } else { LF_DEC64_C0 }, a, 1, res);
                    }
                }
                OP_INC32 => {
                    let a = cpu.regs[r0] as u32;
                    let res = a.wrapping_add(1);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        let cf = lf.get_cf(cpu);
                        lf.set(if cf != 0 { LF_INC32_C1 } else { LF_INC32_C0 }, a as u64, 1, res as u64);
                    }
                }
                OP_DEC32 => {
                    let a = cpu.regs[r0] as u32;
                    let res = a.wrapping_sub(1);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        let cf = lf.get_cf(cpu);
                        lf.set(if cf != 0 { LF_DEC32_C1 } else { LF_DEC32_C0 }, a as u64, 1, res as u64);
                    }
                }
                OP_SHL64_RI => {
                    let a = cpu.regs[r0];
                    let c = op.aux as u32;
                    let res = a << c;
                    cpu.regs[r0] = res;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = (a >> (64 - c)) & 1;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i64) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            let of = ((res >> 63) ^ cf) & 1;
                            f = (f & !OF) | if of != 0 { OF } else { 0 };
                        }
                        cpu.rflags = f;
                    }
                }
                OP_SHR64_RI => {
                    let a = cpu.regs[r0];
                    let c = op.aux as u32;
                    let res = a >> c;
                    cpu.regs[r0] = res;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = (a >> (c - 1)) & 1;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i64) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            f = (f & !OF) | if (a as i64) < 0 { OF } else { 0 };
                        }
                        cpu.rflags = f;
                    }
                }
                OP_SAR64_RI => {
                    let a = cpu.regs[r0];
                    let c = op.aux as u32;
                    let res = ((a as i64) >> c) as u64;
                    cpu.regs[r0] = res;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = (a >> (c - 1)) & 1;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i64) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            f &= !OF;
                        }
                        cpu.rflags = f;
                    }
                }
                OP_SHL32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let c = op.aux as u32;
                    let res = a << c;
                    cpu.regs[r0] = res as u64;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = ((a >> (32 - c)) & 1) as u64;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i32) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            let of = (((res >> 31) as u64) ^ cf) & 1;
                            f = (f & !OF) | if of != 0 { OF } else { 0 };
                        }
                        cpu.rflags = f;
                    }
                }
                OP_SHR32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let c = op.aux as u32;
                    let res = a >> c;
                    cpu.regs[r0] = res as u64;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = ((a >> (c - 1)) & 1) as u64;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i32) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            f = (f & !OF) | if (a as i32) < 0 { OF } else { 0 };
                        }
                        cpu.rflags = f;
                    }
                }
                OP_SAR32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let c = op.aux as u32;
                    let res = ((a as i32) >> c) as u32;
                    cpu.regs[r0] = res as u64;
                    if (self.update_flags & (1u32 << index)) != 0 {
                        lf.materialize(cpu);
                        let cf = ((a >> (c - 1)) & 1) as u64;
                        let rb = res as u8;
                        let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
                        let mut f = (cpu.rflags & !(CF | super::super::SF | super::super::ZF | super::super::PF))
                            | cf
                            | if (res as i32) < 0 { super::super::SF } else { 0 }
                            | if res == 0 { super::super::ZF } else { 0 }
                            | pf;
                        if c == 1 {
                            f &= !OF;
                        }
                        cpu.rflags = f;
                    }
                }
                OP_CMP64_RR => {
                    let a = cpu.regs[r0];
                    let b = cpu.regs[r1];
                    lf.set(LF_SUB64, a, b, a.wrapping_sub(b));
                }
                OP_CMP64_RI => {
                    let a = cpu.regs[r0];
                    let b = op.val;
                    lf.set(LF_SUB64, a, b, a.wrapping_sub(b));
                }
                OP_CMP32_RR => {
                    let a = cpu.regs[r0] as u32;
                    let b = cpu.regs[r1] as u32;
                    lf.set(LF_SUB32, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_CMP32_RI => {
                    let a = cpu.regs[r0] as u32;
                    let b = op.val as u32;
                    lf.set(LF_SUB32, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_CMP8_RI => {
                    let a = cpu.regs[r0] as u8;
                    let b = op.val as u8;
                    lf.set(LF_SUB8, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_TEST64_RR => {
                    let res = cpu.regs[r0] & cpu.regs[r1];
                    lf.set(LF_LOGIC64, res, 0, res);
                }
                OP_TEST64_RI => {
                    let res = cpu.regs[r0] & op.val;
                    lf.set(LF_LOGIC64, res, 0, res);
                }
                OP_TEST32_RR => {
                    let res = (cpu.regs[r0] as u32) & (cpu.regs[r1] as u32);
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                }
                OP_TEST32_RI => {
                    let res = (cpu.regs[r0] as u32) & (op.val as u32);
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                }
                OP_TEST8_RI => {
                    let res = (cpu.regs[r0] as u8) & (op.val as u8);
                    lf.set(LF_LOGIC8, res as u64, 0, res as u64);
                }
                OP_CMP64_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0];
                    lf.set(LF_SUB64, a, b, a.wrapping_sub(b));
                }
                OP_CMP32_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0] as u32;
                    let b = b as u32;
                    lf.set(LF_SUB32, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_CMP64_MI => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    lf.set(LF_SUB64, a, op.val, a.wrapping_sub(op.val));
                }
                OP_CMP32_MI => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = a as u32;
                    let b = op.val as u32;
                    lf.set(LF_SUB32, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_CMP8_MI => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = a as u8;
                    let b = op.val as u8;
                    lf.set(LF_SUB8, a as u64, b as u64, a.wrapping_sub(b) as u64);
                }
                OP_TEST8_MI => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let res = (a as u8) & (op.val as u8);
                    lf.set(LF_LOGIC8, res as u64, 0, res as u64);
                }
                OP_TEST32_MI => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let res = (a as u32) & (op.val as u32);
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                }
                OP_SETCC8 => {
                    let b = lf.eval_cc(cpu, op.aux) as u64;
                    cpu.regs[r0] = (cpu.regs[r0] & !0xff) | b;
                }
                OP_CMOV64_RR => {
                    if lf.eval_cc(cpu, op.aux) {
                        cpu.regs[r0] = cpu.regs[r1];
                    }
                }
                OP_CMOV32_RR => {
                    let v = if lf.eval_cc(cpu, op.aux) { cpu.regs[r1] } else { cpu.regs[r0] };
                    cpu.regs[r0] = v as u32 as u64;
                }
                OP_PUSH64_R => {
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, cpu.regs[r0], index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                }
                OP_PUSH64_IMM => {
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, op.val, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                }
                OP_POP64_R => {
                    let rsp = cpu.regs[4];
                    let Some(v) = fast_load(mem, read_tlb, rsp, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let Some(new_rsp) = rsp.checked_add(8) else {
                        *err_out = Some("AMD64 stack overflow".into());
                        return FastExit::Fault(index);
                    };
                    cpu.regs[4] = new_rsp;
                    cpu.regs[r0] = v;
                }
                OP_CALL_REL => {
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, cpu.rip, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                    cpu.rip = op.val;
                }
                OP_CALL_REG => {
                    let target = cpu.regs[r0];
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, cpu.rip, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                    cpu.rip = target;
                }
                OP_CALL_MEM => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let Some(target) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, cpu.rip, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                    cpu.rip = target;
                }
                OP_CALL_ABS => {
                    let Some(rsp) = cpu.regs[4].checked_sub(8) else {
                        return FastExit::Bail(index);
                    };
                    let Some(target) = fast_load(mem, read_tlb, op.val, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let e = fast_store(mem, write_tlb, rsp, 8, cpu.rip, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                    cpu.regs[4] = rsp;
                    cpu.rip = target;
                }
                OP_RET => {
                    let rsp = cpu.regs[4];
                    let Some(target) = fast_load(mem, read_tlb, rsp, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let Some(new_rsp) = rsp.checked_add(8 + op.val) else {
                        *err_out = Some("AMD64 stack overflow".into());
                        return FastExit::Fault(index);
                    };
                    cpu.regs[4] = new_rsp;
                    cpu.rip = target;
                }
                OP_JMP_REL => cpu.rip = op.val,
                OP_JMP_REG => cpu.rip = cpu.regs[r0],
                OP_JMP_ABS => {
                    let Some(target) = fast_load(mem, read_tlb, op.val, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.rip = target;
                }
                OP_BRANCH => {
                    if lf.eval_cc(cpu, op.aux) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP64_RR_JCC => {
                    let a = cpu.regs[r0];
                    let b = cpu.regs[r1];
                    let res = a.wrapping_sub(b);
                    lf.set(LF_SUB64, a, b, res);
                    if LazyFlags::eval_sub64(a, b, res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP64_RI_JCC => {
                    let a = cpu.regs[r0];
                    let b = op.d32 as i64 as u64;
                    let res = a.wrapping_sub(b);
                    lf.set(LF_SUB64, a, b, res);
                    if LazyFlags::eval_sub64(a, b, res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP32_RR_JCC => {
                    let a = cpu.regs[r0] as u32;
                    let b = cpu.regs[r1] as u32;
                    let res = a.wrapping_sub(b);
                    lf.set(LF_SUB32, a as u64, b as u64, res as u64);
                    if LazyFlags::eval_sub32(a, b, res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP32_RI_JCC => {
                    let a = cpu.regs[r0] as u32;
                    let b = op.d32 as u32;
                    let res = a.wrapping_sub(b);
                    lf.set(LF_SUB32, a as u64, b as u64, res as u64);
                    if LazyFlags::eval_sub32(a, b, res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP8_RI_JCC => {
                    let a = cpu.regs[r0] as u8;
                    let b = op.d32 as u8;
                    let res = a.wrapping_sub(b);
                    lf.set(LF_SUB8, a as u64, b as u64, res as u64);
                    if LazyFlags::eval_sub8(a, b, res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST64_RR_JCC => {
                    let res = cpu.regs[r0] & cpu.regs[r1];
                    lf.set(LF_LOGIC64, res, 0, res);
                    if LazyFlags::eval_logic64(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST64_RI_JCC => {
                    let res = cpu.regs[r0] & (op.d32 as i64 as u64);
                    lf.set(LF_LOGIC64, res, 0, res);
                    if LazyFlags::eval_logic64(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST32_RR_JCC => {
                    let res = (cpu.regs[r0] as u32) & (cpu.regs[r1] as u32);
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    if LazyFlags::eval_logic32(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST32_RI_JCC => {
                    let res = (cpu.regs[r0] as u32) & (op.d32 as u32);
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    if LazyFlags::eval_logic32(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST8_RI_JCC => {
                    let res = (cpu.regs[r0] as u8) & (op.d32 as u8);
                    lf.set(LF_LOGIC8, res as u64, 0, res as u64);
                    if LazyFlags::eval_logic8(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP64_M0_JCC => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    lf.set(LF_SUB64, a, 0, a);
                    if LazyFlags::eval_sub64(a, 0, a, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP32_M0_JCC => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = a as u32;
                    lf.set(LF_SUB32, a as u64, 0, a as u64);
                    if LazyFlags::eval_sub32(a, 0, a, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_CMP8_M0_JCC => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = a as u8;
                    lf.set(LF_SUB8, a as u64, 0, a as u64);
                    if LazyFlags::eval_sub8(a, 0, a, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST8_MI_JCC => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let res = a as u8;
                    lf.set(LF_LOGIC8, res as u64, 0, res as u64);
                    if LazyFlags::eval_logic8(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_FUSED_TEST32_MI_JCC => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let Some(a) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let res = a as u32;
                    lf.set(LF_LOGIC32, res as u64, 0, res as u64);
                    if LazyFlags::eval_logic32(res, op.aux & 15) {
                        cpu.rip = op.val;
                    }
                }
                OP_ADD64_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0];
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD64, a, b, res);
                    }
                }
                OP_ADD32_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0] as u32;
                    let b = b as u32;
                    let res = a.wrapping_add(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_ADD32, a as u64, b as u64, res as u64);
                    }
                }
                OP_SUB64_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0];
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB64, a, b, res);
                    }
                }
                OP_SUB32_RM => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(b) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let a = cpu.regs[r0] as u32;
                    let b = b as u32;
                    let res = a.wrapping_sub(b);
                    cpu.regs[r0] = res as u64;
                    if (flags_live & (1u32 << index)) != 0 {
                        lf.set(LF_SUB32, a as u64, b as u64, res as u64);
                    }
                }
                OP_LOAD8S64 => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 1, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v as i8 as i64 as u64;
                }
                OP_LOAD16S64 => {
                    let addr = cpu.regs[r1].wrapping_add(op.d32 as i64 as u64);
                    let Some(v) = fast_load(mem, read_tlb, addr, 2, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.regs[r0] = v as i16 as i64 as u64;
                }
                OP_MOVSS_RR => {
                    let src = cpu.xmm[r1];
                    cpu.xmm[r0][..4].copy_from_slice(&src[..4]);
                }
                OP_MOVSS_RM => {
                    let addr = if op.aux & 4 != 0 { op.val } else { cpu.regs[r1].wrapping_add(op.d32 as i64 as u64) };
                    let Some(v) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let mut x = [0u8; 16];
                    x[..4].copy_from_slice(&(v as u32).to_le_bytes());
                    cpu.xmm[r0] = x;
                }
                OP_MOVSS_MR => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let v = u32::from_le_bytes(cpu.xmm[r1][..4].try_into().unwrap()) as u64;
                    let e = fast_store(mem, write_tlb, addr, 4, v, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_MOVSD_RR => {
                    let src = cpu.xmm[r1];
                    cpu.xmm[r0][..8].copy_from_slice(&src[..8]);
                }
                OP_MOVSD_RM => {
                    let addr = if op.aux & 4 != 0 { op.val } else { cpu.regs[r1].wrapping_add(op.d32 as i64 as u64) };
                    let Some(v) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                        return FastExit::Fault(index);
                    };
                    let mut x = [0u8; 16];
                    x[..8].copy_from_slice(&v.to_le_bytes());
                    cpu.xmm[r0] = x;
                }
                OP_MOVSD_MR => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    let v = u64::from_le_bytes(cpu.xmm[r1][..8].try_into().unwrap());
                    let e = fast_store(mem, write_tlb, addr, 8, v, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_MOV128_RR => {
                    cpu.xmm[r0] = cpu.xmm[r1];
                }
                OP_MOV128_RM => {
                    let addr = if op.aux & 4 != 0 { op.val } else { cpu.regs[r1].wrapping_add(op.d32 as i64 as u64) };
                    if (op.aux & 1) != 0 && (addr & 15) != 0 {
                        *err_out = Some("unaligned AMD64 aligned vector access".into());
                        return FastExit::Fault(index);
                    }
                    let Some(v) = fast_load16(mem, read_tlb, addr, err_out) else {
                        return FastExit::Fault(index);
                    };
                    cpu.xmm[r0] = v;
                }
                OP_MOV128_MR => {
                    let addr = cpu.regs[r0].wrapping_add(op.d32 as i64 as u64);
                    if op.aux != 0 && (addr & 15) != 0 {
                        *err_out = Some("unaligned AMD64 aligned vector access".into());
                        return FastExit::Fault(index);
                    }
                    let val = cpu.xmm[r1];
                    let e = fast_store16(mem, write_tlb, addr, &val, index, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
                OP_XOR128_RR => {
                    let a = u128::from_ne_bytes(cpu.xmm[r0]);
                    let b = u128::from_ne_bytes(cpu.xmm[r1]);
                    cpu.xmm[r0] = (a ^ b).to_ne_bytes();
                }
                OP_AND128_RR => {
                    let a = u128::from_ne_bytes(cpu.xmm[r0]);
                    let b = u128::from_ne_bytes(cpu.xmm[r1]);
                    cpu.xmm[r0] = (a & b).to_ne_bytes();
                }
                OP_OR128_RR => {
                    let a = u128::from_ne_bytes(cpu.xmm[r0]);
                    let b = u128::from_ne_bytes(cpu.xmm[r1]);
                    cpu.xmm[r0] = (a | b).to_ne_bytes();
                }
                OP_MOVD_XR => {
                    let mut x = [0u8; 16];
                    x[..4].copy_from_slice(&(cpu.regs[r1] as u32).to_le_bytes());
                    cpu.xmm[r0] = x;
                }
                OP_MOVD_RX => {
                    cpu.regs[r0] = u32::from_le_bytes(cpu.xmm[r1][..4].try_into().unwrap()) as u64;
                }
                OP_MOVQ_XR => {
                    let mut x = [0u8; 16];
                    x[..8].copy_from_slice(&cpu.regs[r1].to_le_bytes());
                    cpu.xmm[r0] = x;
                }
                OP_MOVQ_RX => {
                    cpu.regs[r0] = u64::from_le_bytes(cpu.xmm[r1][..8].try_into().unwrap());
                }
                OP_MOVQ_XX => {
                    let mut x = [0u8; 16];
                    x[..8].copy_from_slice(&cpu.xmm[r1][..8]);
                    cpu.xmm[r0] = x;
                }
                OP_FP_BIN_SS_RR | OP_FP_BIN_SS_RM => {
                    let b = if op.op == OP_FP_BIN_SS_RR {
                        u32::from_le_bytes(cpu.xmm[r1][..4].try_into().unwrap()) as u64
                    } else {
                        let addr = if op.aux & 4 != 0 { op.val } else { cpu.regs[r1].wrapping_add(op.d32 as i64 as u64) };
                        let Some(v) = fast_load(mem, read_tlb, addr, 4, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    };
                    if crate::simd::host::active() == 0 || (cpu.mxcsr & 0x1f80) != 0x1f80 {
                        return FastExit::Bail(index);
                    }
                    let a = u32::from_le_bytes(cpu.xmm[r0][..4].try_into().unwrap()) as u64;
                    let m = match op.aux & 3 {
                        0 => M::Addss,
                        1 => M::Subss,
                        2 => M::Mulss,
                        _ => M::Divss,
                    };
                    let Some(r) = crate::simd::host::try_arithmetic_f32(cpu.mxcsr, m, a, b) else {
                        return FastExit::Bail(index);
                    };
                    cpu.xmm[r0][..4].copy_from_slice(&(r as u32).to_le_bytes());
                }
                OP_FP_BIN_SD_RR | OP_FP_BIN_SD_RM => {
                    let b = if op.op == OP_FP_BIN_SD_RR {
                        u64::from_le_bytes(cpu.xmm[r1][..8].try_into().unwrap())
                    } else {
                        let addr = if op.aux & 4 != 0 { op.val } else { cpu.regs[r1].wrapping_add(op.d32 as i64 as u64) };
                        let Some(v) = fast_load(mem, read_tlb, addr, 8, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    };
                    if crate::simd::host::active() == 0 || (cpu.mxcsr & 0x1f80) != 0x1f80 {
                        return FastExit::Bail(index);
                    }
                    let a = u64::from_le_bytes(cpu.xmm[r0][..8].try_into().unwrap());
                    let m = match op.aux & 3 {
                        0 => M::Addss,
                        1 => M::Subss,
                        2 => M::Mulss,
                        _ => M::Divss,
                    };
                    let Some(r) = crate::simd::host::try_arithmetic_f64(cpu.mxcsr, m, a, b) else {
                        return FastExit::Bail(index);
                    };
                    cpu.xmm[r0][..8].copy_from_slice(&r.to_le_bytes());
                }
                OP_FP_UCOMI_RR => {
                    if crate::simd::host::active() == 0 || (cpu.mxcsr & 0x1f80) != 0x1f80 {
                        return FastExit::Bail(index);
                    }
                    let double = (op.aux & 2) != 0;
                    let comi = (op.aux & 1) != 0;
                    let ok = if double {
                        let a = u64::from_le_bytes(cpu.xmm[r0][..8].try_into().unwrap());
                        let b = u64::from_le_bytes(cpu.xmm[r1][..8].try_into().unwrap());
                        let m = if comi { M::Comisd } else { M::Ucomisd };
                        crate::simd::host::try_compare_f64(cpu.mxcsr, &mut cpu.rflags, m, a, b)
                    } else {
                        let a = u32::from_le_bytes(cpu.xmm[r0][..4].try_into().unwrap()) as u64;
                        let b = u32::from_le_bytes(cpu.xmm[r1][..4].try_into().unwrap()) as u64;
                        let m = if comi { M::Comiss } else { M::Ucomiss };
                        crate::simd::host::try_compare_f32(cpu.mxcsr, &mut cpu.rflags, m, a, b)
                    };
                    if !ok {
                        return FastExit::Bail(index);
                    }
                    lf.op = LF_NONE;
                }
                OP_FP_CVT_RR => {
                    if crate::simd::host::active() == 0 || (cpu.mxcsr & 0x1f80) != 0x1f80 {
                        return FastExit::Bail(index);
                    }
                    match op.aux {
                        0 => {
                            let s = u32::from_le_bytes(cpu.xmm[r1][..4].try_into().unwrap()) as u64;
                            let Some(r) = crate::simd::host::try_cvt_f32_to_f64(cpu.mxcsr, s) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..8].copy_from_slice(&r.to_le_bytes());
                        }
                        1 => {
                            let s = u64::from_le_bytes(cpu.xmm[r1][..8].try_into().unwrap());
                            let Some(r) = crate::simd::host::try_cvt_f64_to_f32(cpu.mxcsr, s) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..4].copy_from_slice(&(r as u32).to_le_bytes());
                        }
                        2 => {
                            let v = i64::from(cpu.regs[r1] as i32);
                            let Some(r) = crate::simd::host::try_from_int_f32(cpu.mxcsr, v, false) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..4].copy_from_slice(&(r as u32).to_le_bytes());
                        }
                        3 => {
                            let v = i64::from(cpu.regs[r1] as i32);
                            let Some(r) = crate::simd::host::try_from_int_f64(cpu.mxcsr, v, false) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..8].copy_from_slice(&r.to_le_bytes());
                        }
                        4 => {
                            let v = cpu.regs[r1] as i64;
                            let Some(r) = crate::simd::host::try_from_int_f32(cpu.mxcsr, v, true) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..4].copy_from_slice(&(r as u32).to_le_bytes());
                        }
                        _ => {
                            let v = cpu.regs[r1] as i64;
                            let Some(r) = crate::simd::host::try_from_int_f64(cpu.mxcsr, v, true) else {
                                return FastExit::Bail(index);
                            };
                            cpu.xmm[r0][..8].copy_from_slice(&r.to_le_bytes());
                        }
                    }
                }
                _ => {
                    let e = self.execute_ext_op(cpu, mem, read_tlb, write_tlb, index, op.aux, lf, err_out);
                    if !matches!(e, FastExit::Ok) {
                        return e;
                    }
                }
            }
        }
        let n = self.num_insns as u64;
        let _ = n;
        FastExit::Ok
    }
    /// Handles all remaining admitted scalar instructions with single-TLB
    /// read/write/RMW and lazy-flag awareness (no double TLB `checked_access`,
    /// no unnecessary `materialize_slow` when flags are overwritten or dead).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_ext_op(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        read_tlb: *const Cell<TlbEntry>,
        write_tlb: *const Cell<TlbEntry>,
        index: usize,
        fb_idx: u8,
        lf: &mut LazyFlags,
        err_out: &mut Option<String>,
    ) -> FastExit {
        let ir = &self.fallbacks[fb_idx as usize];
        let ir_op = ir.opcode >> 2;
        if !ir.is_scalar() {
            lf.materialize(cpu);
            let is_store = ir.dst == MEMORY && !matches!(ir_op, LEA | CMP | TEST | JUMP | RETURN);
            if is_store && !ir.checked_access(cpu, mem) {
                return FastExit::Bail(index);
            }
            if BUILD_DIAGNOSTICS_V2 {
                mem.diagnostic_operands(
                    ir.dst == MEMORY
                        || ir.src == MEMORY
                        || (ir_op >= avx_ir::FIRST && avx_ir::has_memory(ir)),
                );
            }
            let result = if ir_op >= avx_ir::FIRST {
                ir.execute_avx_ir(cpu, mem)
            } else if ir_op >= fp::FIRST {
                ir.execute_fp_inline(cpu, mem)
            } else {
                ir.execute_vector_checked(cpu, mem)
            };
            if let Err(error) = result {
                *err_out = Some(error);
                return FastExit::Fault(index);
            }
            return FastExit::Ok;
        }
        let bits = 8 << (ir.opcode & 3);
        let size = (bits / 8) as usize;
        let live_flags = (self.update_flags & (1u32 << index)) != 0;
        if !BUILD_DIAGNOSTICS_V2 {
            // Fast single-TLB, lazy-flags paths for common extended scalar ops:
            match ir_op {
                ADD | SUB | AND | OR | XOR | CMP | TEST => {
                    if ir.dst == MEMORY && !matches!(ir_op, CMP | TEST) {
                        let addr = ir.address(cpu);
                        let b = if ir.src == CONSTANT {
                            ir.immediate
                        } else {
                            let r = ir.src;
                            (cpu.regs[(r & 15) as usize] >> if r & 16 != 0 { 8 } else { 0 }) & mask(bits)
                        };
                        let base = addr & !4095;
                        let off = (addr & 4095) as usize;
                        let mut a_out = 0u64;
                        let mut r_out = 0u64;
                        let mut apply = |a: u64| -> u64 {
                            a_out = a;
                            r_out = match ir_op {
                                ADD => a.wrapping_add(b),
                                SUB => a.wrapping_sub(b),
                                AND => a & b,
                                OR => a | b,
                                _ => a ^ b,
                            } & mask(bits);
                            r_out
                        };
                        let done = if off <= 4096 - size {
                            let idx = ((base >> 12) as usize) & TLB_MASK;
                            let we = unsafe { (*write_tlb.add(idx)).get() };
                            if we.base == base && unsafe { (*read_tlb.add(idx)).get().base == base } {
                                let p = unsafe { we.ptr.add(off) };
                                let old = unsafe {
                                    match size {
                                        1 => *p as u64,
                                        2 => (p as *const u16).read_unaligned().to_le() as u64,
                                        4 => (p as *const u32).read_unaligned().to_le() as u64,
                                        _ => (p as *const u64).read_unaligned().to_le(),
                                    }
                                };
                                let res = apply(old);
                                unsafe {
                                    match size {
                                        1 => *p = res as u8,
                                        2 => (p as *mut u16).write_unaligned((res as u16).to_le()),
                                        4 => (p as *mut u32).write_unaligned((res as u32).to_le()),
                                        _ => (p as *mut u64).write_unaligned(res.to_le()),
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !done {
                            match mem.modify_int_noncode_slow(addr, size, apply) {
                                NoncodeStoreResult::Ok => {}
                                NoncodeStoreResult::Bail => return FastExit::Bail(index),
                                NoncodeStoreResult::Fault(e) => {
                                    *err_out = Some(e);
                                    return FastExit::Fault(index);
                                }
                            }
                        }
                        if live_flags {
                            let lfo = match (ir_op, bits) {
                                (ADD, 64) => LF_ADD64,
                                (ADD, 32) => LF_ADD32,
                                (ADD, 16) => LF_ADD16,
                                (ADD, _) => LF_ADD8,
                                (SUB, 64) => LF_SUB64,
                                (SUB, 32) => LF_SUB32,
                                (SUB, 16) => LF_SUB16,
                                (SUB, _) => LF_SUB8,
                                (_, 64) => LF_LOGIC64,
                                (_, 32) => LF_LOGIC32,
                                (_, 16) => LF_LOGIC16,
                                _ => LF_LOGIC8,
                            };
                            lf.set(lfo, a_out & mask(bits), b & mask(bits), r_out);
                        }
                        return FastExit::Ok;
                    }
                    let a = if ir.dst == MEMORY {
                        let Some(v) = fast_load(mem, read_tlb, ir.address(cpu), size, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    } else {
                        let r = ir.dst;
                        (cpu.regs[(r & 15) as usize] >> if r & 16 != 0 { 8 } else { 0 }) & mask(bits)
                    };
                    let b = if ir.src == MEMORY {
                        let Some(v) = fast_load(mem, read_tlb, ir.address(cpu), size, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    } else if ir.src == CONSTANT {
                        ir.immediate & mask(bits)
                    } else {
                        let r = ir.src;
                        (cpu.regs[(r & 15) as usize] >> if r & 16 != 0 { 8 } else { 0 }) & mask(bits)
                    };
                    let res = match ir_op {
                        ADD => a.wrapping_add(b),
                        SUB | CMP => a.wrapping_sub(b),
                        AND | TEST => a & b,
                        OR => a | b,
                        _ => a ^ b,
                    } & mask(bits);
                    if !matches!(ir_op, CMP | TEST) {
                        let r = ir.dst;
                        let dst = &mut cpu.regs[(r & 15) as usize];
                        if bits >= 32 {
                            *dst = res;
                        } else {
                            let shift = if r & 16 != 0 { 8 } else { 0 };
                            *dst = (*dst & !(mask(bits) << shift)) | (res << shift);
                        }
                    }
                    if live_flags {
                        let lfo = match (ir_op, bits) {
                            (ADD, 64) => LF_ADD64,
                            (ADD, 32) => LF_ADD32,
                            (ADD, 16) => LF_ADD16,
                            (ADD, _) => LF_ADD8,
                            (SUB | CMP, 64) => LF_SUB64,
                            (SUB | CMP, 32) => LF_SUB32,
                            (SUB | CMP, 16) => LF_SUB16,
                            (SUB | CMP, _) => LF_SUB8,
                            (_, 64) => LF_LOGIC64,
                            (_, 32) => LF_LOGIC32,
                            (_, 16) => LF_LOGIC16,
                            _ => LF_LOGIC8,
                        };
                        lf.set(lfo, a, b, res);
                    }
                    return FastExit::Ok;
                }
                ADC | SBB if ir.dst < 16 && (bits == 64 || bits == 32) => {
                    let cf = lf.get_cf(cpu);
                    let a = cpu.regs[ir.dst as usize] & mask(bits);
                    let b = if ir.src == MEMORY {
                        let Some(v) = fast_load(mem, read_tlb, ir.address(cpu), size, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    } else if ir.src == CONSTANT {
                        ir.immediate & mask(bits)
                    } else {
                        cpu.regs[(ir.src & 15) as usize] & mask(bits)
                    };
                    let sub = ir_op == SBB;
                    let res = (if sub {
                        a.wrapping_sub(b).wrapping_sub(cf)
                    } else {
                        a.wrapping_add(b).wrapping_add(cf)
                    }) & mask(bits);
                    cpu.regs[ir.dst as usize] = res;
                    if live_flags {
                        lf.op = LF_NONE;
                        cpu.flags(a, b, res, bits, sub, cf != 0);
                    }
                    return FastExit::Ok;
                }
                NEG | NOT if ir.dst < 16 => {
                    let a = cpu.regs[ir.dst as usize] & mask(bits);
                    let res = if ir_op == NEG { 0u64.wrapping_sub(a) } else { !a } & mask(bits);
                    if bits >= 32 {
                        cpu.regs[ir.dst as usize] = res;
                    } else {
                        cpu.regs[ir.dst as usize] = (cpu.regs[ir.dst as usize] & !mask(bits)) | res;
                    }
                    if live_flags && ir_op == NEG {
                        let lfo = match bits {
                            64 => LF_SUB64,
                            32 => LF_SUB32,
                            16 => LF_SUB16,
                            _ => LF_SUB8,
                        };
                        lf.set(lfo, 0, a, res);
                    }
                    return FastExit::Ok;
                }
                MOV | ZERO_EXTEND | SIGN_EXTEND => {
                    let sbits = if ir_op == MOV { bits } else { 8 << ir.aux };
                    let ssize = (sbits / 8) as usize;
                    let raw = if ir.src == MEMORY {
                        let Some(v) = fast_load(mem, read_tlb, ir.address(cpu), ssize, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    } else if ir.src == CONSTANT {
                        ir.immediate
                    } else {
                        let r = ir.src;
                        (cpu.regs[(r & 15) as usize] >> if r & 16 != 0 { 8 } else { 0 }) & mask(sbits)
                    };
                    let val = if ir_op == SIGN_EXTEND {
                        super::super::signed(raw, sbits) as u64 & mask(bits)
                    } else {
                        raw & mask(bits)
                    };
                    if ir.dst == MEMORY {
                        return fast_store(mem, write_tlb, ir.address(cpu), size, val, index, err_out);
                    }
                    let r = ir.dst;
                    let dst = &mut cpu.regs[(r & 15) as usize];
                    if bits >= 32 {
                        *dst = val;
                    } else {
                        let shift = if r & 16 != 0 { 8 } else { 0 };
                        *dst = (*dst & !(mask(bits) << shift)) | (val << shift);
                    }
                    return FastExit::Ok;
                }
                LEA => {
                    let val = ir.address(cpu) & mask(bits);
                    cpu.regs[(ir.dst & 15) as usize] = val;
                    return FastExit::Ok;
                }
                CMOV | SET => {
                    let take = lf.eval_cc(cpu, ir.aux);
                    if ir_op == SET {
                        let val = take as u64;
                        if ir.dst == MEMORY {
                            return fast_store(mem, write_tlb, ir.address(cpu), size, val, index, err_out);
                        }
                        let r = ir.dst;
                        let shift = if r & 16 != 0 { 8 } else { 0 };
                        cpu.regs[(r & 15) as usize] =
                            (cpu.regs[(r & 15) as usize] & !(0xffu64 << shift)) | (val << shift);
                        return FastExit::Ok;
                    }
                    let src_val = if ir.src == MEMORY {
                        let Some(v) = fast_load(mem, read_tlb, ir.address(cpu), size, err_out) else {
                            return FastExit::Fault(index);
                        };
                        v
                    } else {
                        let r = ir.src;
                        (cpu.regs[(r & 15) as usize] >> if r & 16 != 0 { 8 } else { 0 }) & mask(bits)
                    };
                    let val = if take {
                        src_val
                    } else {
                        cpu.regs[(ir.dst & 15) as usize] & mask(bits)
                    };
                    if bits >= 32 {
                        cpu.regs[(ir.dst & 15) as usize] = val;
                    } else {
                        cpu.regs[(ir.dst & 15) as usize] =
                            (cpu.regs[(ir.dst & 15) as usize] & !mask(bits)) | val;
                    }
                    return FastExit::Ok;
                }
                INC | DEC if ir.dst == MEMORY => {
                    let addr = ir.address(cpu);
                    let mut a_out = 0u64;
                    let mut r_out = 0u64;
                    let apply = |a: u64| -> u64 {
                        a_out = a;
                        r_out = (if ir_op == INC { a.wrapping_add(1) } else { a.wrapping_sub(1) }) & mask(bits);
                        r_out
                    };
                    match mem.modify_int_noncode_slow(addr, size, apply) {
                        NoncodeStoreResult::Ok => {}
                        NoncodeStoreResult::Bail => return FastExit::Bail(index),
                        NoncodeStoreResult::Fault(e) => {
                            *err_out = Some(e);
                            return FastExit::Fault(index);
                        }
                    }
                    if live_flags {
                        let cf = lf.get_cf(cpu);
                        lf.op = LF_NONE;
                        cpu.flags(a_out, 1, r_out, bits, ir_op == DEC, false);
                        cpu.rflags = (cpu.rflags & !CF) | cf;
                    }
                    return FastExit::Ok;
                }
                _ => {}
            }
        }
        // Remaining rare scalar ops (SHIFT by CL/mem, IMUL, EXTEND_ACC, BSWAP,
        // BIT_SCAN, BIT_TEST, 16-bit PUSH/POP, diagnostics):
        if live_flags {
            lf.materialize(cpu);
        }
        let is_store = matches!(ir_op, PUSH | CALL)
            || (ir.dst == MEMORY && !matches!(ir_op, LEA | CMP | TEST | JUMP | RETURN));
        if is_store && !ir.checked_access(cpu, mem) {
            return FastExit::Bail(index);
        }
        if BUILD_DIAGNOSTICS_V2 {
            mem.diagnostic_operands(ir.dst == MEMORY || ir.src == MEMORY);
        }
        let res = if live_flags {
            ir.execute_checked_scalar::<true>(cpu, mem)
        } else {
            ir.execute_checked_scalar::<false>(cpu, mem)
        };
        if let Err(error) = res {
            *err_out = Some(error);
            return FastExit::Fault(index);
        }
        FastExit::Ok
    }
    #[cold]
    #[inline(never)]
    fn execute_fast_partial(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        count: usize,
        lf: &mut LazyFlags,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        // Use the exact single-instruction IR path for rare split-budget tails:
        // zero code duplication and keeps execute_fast_full small & L1i-hot.
        lf.materialize(cpu);
        let split_fused = self.has_fused_tail && count == (self.num_insns as usize - 1);
        let prefix_len = if split_fused {
            self.ops.len() - 1
        } else {
            count
        };
        let mut bytes: u64 = self.ops[..prefix_len].iter().map(|o| u64::from(o.len)).sum();
        if split_fused {
            bytes += u64::from(self.ops[prefix_len].aux >> 4);
        }
        let start_rip = cpu.rip;
        // Re-decode only the tiny prefix on the cold partial-budget path.
        let mut raw = [0u8; CHECKED_LIMIT * 15];
        let to_read = (bytes as usize).min(raw.len());
        mem.fetch(start_rip, &mut raw[..to_read])?;
        let mut decoder = Decoder::with_ip(64, &raw[..to_read], start_rip, DecoderOptions::NONE);
        cpu.rip = start_rip.wrapping_add(bytes);
        for index in 0..count {
            let i = decoder.decode();
            let Some(ir) = ScalarIr::lower(&i).filter(ScalarIr::checked_member) else {
                let skipped: u64 = bytes - (i.ip() - start_rip);
                cpu.rip = cpu.rip.wrapping_sub(skipped);
                cpu.retired += index as u64;
                cpu.work += index as u64;
                return Ok(());
            };
            let op = ir.opcode >> 2;
            let is_store = matches!(op, PUSH | CALL)
                || (ir.dst == MEMORY && !matches!(op, LEA | CMP | TEST | JUMP | RETURN));
            if is_store && !ir.checked_access(cpu, mem) {
                let skipped: u64 = bytes - (i.ip() - start_rip);
                cpu.rip = cpu.rip.wrapping_sub(skipped);
                cpu.retired += index as u64;
                cpu.work += index as u64;
                return Ok(());
            }
            let result = if ir.is_scalar() {
                ir.execute_checked_scalar::<true>(cpu, mem)
            } else if op >= avx_ir::FIRST {
                ir.execute_avx_ir(cpu, mem)
            } else if op >= fp::FIRST {
                ir.execute_fp_inline(cpu, mem)
            } else {
                ir.execute_vector_checked(cpu, mem)
            };
            if let Err(error) = result {
                let skipped: u64 = bytes - (i.ip() - start_rip);
                cpu.rip = cpu.rip.wrapping_sub(skipped);
                cpu.retired += index as u64;
                cpu.work += index as u64;
                return Err(if ir.is_scalar() {
                    format!("{:#x} scalar IR opcode {}: {error}", cpu.rip, ir.opcode)
                } else if op >= avx_ir::FIRST {
                    format!("{:#x} avx IR opcode {}: {error}", cpu.rip, ir.opcode)
                } else if op >= fp::FIRST {
                    error
                } else {
                    format!("{:#x} vector IR opcode {}: {error}", cpu.rip, ir.opcode)
                });
            }
        }
        cpu.retired += count as u64;
        cpu.work += count as u64;
        Ok(())
    }
    // Keep mixed-loop changes out of the scalar dispatch's stack frame and text.
    #[inline(never)]
    #[cfg_attr(
        target_os = "macos",
        link_section = "__TEXT,__wire_irmix,regular,pure_instructions"
    )]
    fn execute_mixed(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
    ) -> Result<(), String> {
        let count = (remaining.min(CHECKED_LIMIT as u64) as usize).min(self.instructions.len());
        if count == 0 {
            return Ok(());
        }
        let bytes = if count == self.instructions.len() {
            self.bytes
        } else {
            self.instructions[..count]
                .iter()
                .map(|ir| u64::from(ir.len))
                .sum()
        };
        cpu.rip = cpu.rip.wrapping_add(bytes);
        let store_mask = self.store_mask;
        for (index, ir) in self.instructions[..count].iter().enumerate() {
            if (store_mask & (1u32 << index)) != 0 && !ir.checked_access(cpu, mem) {
                self.finish_prefix(cpu, count, index);
                return Ok(());
            }
            if BUILD_DIAGNOSTICS_V2 {
                mem.diagnostic_operands(
                    ir.dst == MEMORY
                        || ir.src == MEMORY
                        || (ir.opcode >> 2 >= avx_ir::FIRST && avx_ir::has_memory(ir)),
                );
            }
            let result = if ir.is_scalar() {
                ir.execute_checked_scalar::<true>(cpu, mem)
            } else if ir.opcode >> 2 >= avx_ir::FIRST {
                ir.execute_avx_ir(cpu, mem)
            } else if ir.opcode >> 2 >= fp::FIRST {
                ir.execute_fp_inline(cpu, mem)
            } else {
                ir.execute_vector_checked(cpu, mem)
            };
            if let Err(error) = result {
                self.finish_prefix(cpu, count, index);
                return Err(if ir.is_scalar() {
                    format!("{:#x} scalar IR opcode {}: {error}", cpu.rip, ir.opcode)
                } else if ir.opcode >> 2 >= avx_ir::FIRST {
                    format!("{:#x} avx IR opcode {}: {error}", cpu.rip, ir.opcode)
                } else if ir.opcode >> 2 >= fp::FIRST {
                    error
                } else {
                    format!("{:#x} vector IR opcode {}: {error}", cpu.rip, ir.opcode)
                });
            }
        }
        cpu.retired += count as u64;
        cpu.work += count as u64;
        Ok(())
    }
    #[cold]
    fn finish_prefix(&self, cpu: &mut Cpu64, count: usize, completed: usize) {
        // A failed admitted handler has not branched. Reconstruct its PC from
        // the unchanged fallthrough address without keeping a second hot PC.
        let skipped: u64 = self.instructions[completed..count]
            .iter()
            .map(|ir| u64::from(ir.len))
            .sum();
        cpu.rip = cpu.rip.wrapping_sub(skipped);
        cpu.retired += completed as u64;
        cpu.work += completed as u64;
    }
}
impl ScalarIr {
    fn flag_dependencies(&self) -> (u64, u64) {
        let op = self.opcode >> 2;
        let reads = match op {
            ADC | SBB => CF,
            BRANCH | CMOV | SET => match self.aux >> 1 {
                0 => OF,
                1 => CF,
                2 => super::super::ZF,
                3 => CF | super::super::ZF,
                4 => super::super::SF,
                5 => super::super::PF,
                6 => super::super::SF | OF,
                7 => super::super::ZF | super::super::SF | OF,
                _ => unreachable!("verified condition"),
            },
            // Count zero and multi-bit shifts preserve some flags. Keep their
            // whole prior recipe live rather than guessing at a runtime count.
            SHIFT => ARITHMETIC,
            _ => 0,
        };
        let writes = match op {
            ADD | ADC | SUB | SBB | CMP | AND | OR | XOR | TEST | NEG => ARITHMETIC,
            INC | DEC => ARITHMETIC & !CF,
            IMUL => CF | OF,
            BIT_SCAN => super::super::ZF,
            BIT_TEST => CF,
            _ => 0,
        };
        (reads, writes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, PAGE, READ, WRITE};
    #[test]
    fn checked_prefixes_preserve_rip_relative_reads_branches_and_existing_counts() {
        const PC: u64 = 0x140000000;
        let mut code = vec![0x48, 0x8b, 0x05];
        code.extend_from_slice(&(PAGE as i32 - 7).to_le_bytes());
        code.extend_from_slice(&[0x48, 0x01, 0xc8, 0x48, 0x8b, 0x15]);
        code.extend_from_slice(&(PAGE as i32 * 2 - 17).to_le_bytes());
        code.extend_from_slice(&[0x66, 0x0f, 0xef, 0xc0]);
        code.extend_from_slice(&[0x48, 0x0f, 0xaf, 0xc2, 0x48, 0x39, 0xc8]);
        code.extend_from_slice(&[0x0f, 0x84, 16, 0, 0, 0]);
        let mut decoder = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE);
        let mut entries = Vec::new();
        while decoder.can_decode() {
            entries.push(decoder.decode().ip());
        }
        for protection in [0x04, 0x104, 0x01] {
            for seed in [0, 1] {
                for entry in &entries {
                    for budget in 0..=7 {
                        let setup = || {
                            let mut mem = Memory::default();
                            mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                            mem.write(PC, &code).unwrap();
                            mem.write(PC + code.len() as u64, &[0x0f, 0x0b]).unwrap();
                            mem.map(PC + PAGE, PAGE * 2, READ | WRITE).unwrap();
                            mem.write_int(PC + PAGE, 8, seed * 4).unwrap();
                            mem.write_int(PC + PAGE * 2, 8, 3).unwrap();
                            mem.virtual_protect(PC + PAGE * 2, PAGE, protection)
                                .unwrap();
                            let mut cpu = Cpu64::new(*entry, 0);
                            cpu.work = 123;
                            cpu.retired = 99;
                            cpu.regs[0] = 7;
                            cpu.regs[1] = seed * 2;
                            cpu.regs[2] = 31;
                            cpu.rflags = 0xad7;
                            cpu.decode(&mem).unwrap();
                            (cpu, mem)
                        };
                        let (mut fast, mut fm) = setup();
                        let (mut slow, mut sm) = setup();
                        let mut left = budget;
                        while left != 0 {
                            let before = fast.work;
                            let result = fast.step_bounded(&mut fm, left);
                            let work = fast.work - before;
                            assert!(work <= left);
                            for _ in 0..work {
                                slow.step_reference(&mut sm).unwrap();
                            }
                            if result.is_err() {
                                assert!(slow.step_reference(&mut sm).is_err());
                            }
                            assert_eq!(fast, slow, "entry={entry:x} protection={protection:x} seed={seed} budget={budget}");
                            if result.is_err() {
                                break;
                            }
                            assert!(work > 0);
                            left -= work;
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn checked_scalar_faults_preserve_registers_flags_and_committed_prefix() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        for suffix in [
            &[0x48, 0xff, 0x06][..],       // INC [RSI]
            &[0x48, 0xf7, 0x1e][..],       // NEG [RSI]
            &[0x48, 0xd1, 0x26][..],       // SHL [RSI], 1
            &[0x48, 0x11, 0x0e][..],       // ADC [RSI], RCX
            &[0x48, 0x89, 0x26][..],       // MOV [RSI], RSP
            &[0x48, 0x8b, 0x26][..],       // MOV RSP, [RSI]
            &[0x48, 0x0f, 0xaf, 0x26][..], // IMUL RSP, [RSI]
            &[0x48, 0x0f, 0xbc, 0x26][..], // BSF RSP, [RSI]
        ] {
            let mut code = vec![0x48, 0x8b, 0x07, 0x48, 0x01, 0xc8, 0x48, 0x89, 0x47, 8];
            code.extend_from_slice(suffix);
            code.push(0x90);
            for protection in [0x04, 0x02, 0x104, 0x01] {
                for budget in 0..=4 {
                    let setup = || {
                        let mut mem = Memory::default();
                        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                        mem.write(PC, &code).unwrap();
                        mem.map(DATA, PAGE * 2, READ | WRITE).unwrap();
                        mem.write_int(DATA, 8, u64::MAX).unwrap();
                        mem.write_int(DATA + PAGE, 8, 0x8000000000000001).unwrap();
                        mem.virtual_protect(DATA + PAGE, PAGE, protection).unwrap();
                        let mut cpu = Cpu64::new(PC, 0x12345678);
                        cpu.rflags = 0xad7;
                        cpu.regs[1] = 1;
                        cpu.regs[7] = DATA;
                        cpu.regs[6] = DATA + PAGE;
                        cpu.decode(&mem).unwrap();
                        (cpu, mem)
                    };
                    let (mut fast, mut fm) = setup();
                    let (mut slow, mut sm) = setup();
                    let result = fast.step_bounded(&mut fm, budget);
                    for _ in 0..fast.work {
                        slow.step_reference(&mut sm).unwrap();
                    }
                    if result.is_err() {
                        assert!(slow.step_reference(&mut sm).is_err());
                    }
                    assert_eq!(
                        fast, slow,
                        "suffix={suffix:x?} protection={protection:x} budget={budget}"
                    );
                    assert_eq!(fm.read_int(DATA + 8, 8), sm.read_int(DATA + 8, 8));
                    assert_eq!(fm.read_int(DATA + PAGE, 8), sm.read_int(DATA + PAGE, 8));
                    if crate::x64::memory::BUILD_CHECKED_SEGMENTS && budget == 4 {
                        assert_eq!(fast.work, if result.is_err() { 3 } else { 4 });
                    }
                }
            }
        }
    }
    #[test]
    fn checked_blocks_preserve_call_stack_faults_and_observed_guarded_entries() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        const STACK: u64 = 0x30000;
        let mut code = vec![0x48, 0x8b, 0x07, 0x48, 0x83, 0xc0, 1, 0x53, 0xe8];
        code.extend_from_slice(&(64i32 - 13).to_le_bytes());
        code.extend_from_slice(&[0x5b, 0x48, 0x89, 0x47, 8, 0x48, 0xff, 0xc2, 0xe9]);
        code.extend_from_slice(&(128i32 - 26).to_le_bytes());
        code.resize(64, 0x90);
        code.extend_from_slice(&[
            0x48, 0x8b, 0x0f, 0x48, 0x31, 0xc1, 0x48, 0x01, 0xc8, 0x48, 0x89, 0x4f, 16, 0xc3,
        ]);
        code.resize(128, 0x90);
        code.extend_from_slice(&[0x0f, 0x0b]);
        let mut longest = 0;
        for stack_protection in [0x04, 0x02, 0x104] {
            for budget in 0..=24 {
                let setup = || {
                    let mut m = Memory::default();
                    m.map(PC, PAGE * 2, READ | WRITE | EXECUTE).unwrap();
                    m.write(PC, &code).unwrap();
                    m.map(DATA, PAGE, READ | WRITE).unwrap();
                    m.map(STACK, PAGE, READ | WRITE).unwrap();
                    m.write_int(DATA, 8, 7).unwrap();
                    let mut cpu = Cpu64::new(PC, STACK + PAGE - 16);
                    cpu.regs[7] = DATA;
                    cpu.regs[3] = 19;
                    for at in [PC, PC + 13, PC + 64] {
                        cpu.rip = at;
                        cpu.decode(&m).unwrap();
                    }
                    cpu.rip = PC;
                    m.virtual_protect(STACK, PAGE, stack_protection).unwrap();
                    (cpu, m)
                };
                let (mut fast, mut fm) = setup();
                let (mut slow, mut sm) = setup();
                let mut left = budget;
                while left != 0 {
                    let before = fast.work;
                    let result = fast.step_bounded(&mut fm, left);
                    let work = fast.work - before;
                    longest = longest.max(work);
                    assert!(work <= left);
                    for _ in 0..work {
                        slow.step_reference(&mut sm).unwrap();
                    }
                    if result.is_err() {
                        assert!(slow.step_reference(&mut sm).is_err());
                    }
                    assert_eq!(
                        fast, slow,
                        "budget={budget} protection={stack_protection:x}"
                    );
                    let mut a = [0; 32];
                    let mut b = [0; 32];
                    fm.read(DATA, &mut a).unwrap();
                    sm.read(DATA, &mut b).unwrap();
                    assert_eq!(a, b);
                    if result.is_err() {
                        break;
                    }
                    left -= work;
                    assert!(work > 0);
                }
            }
        }
        if crate::x64::memory::BUILD_CHECKED_SEGMENTS {
            assert!(longest > 1);
        }
        let mut m = Memory::default();
        m.map(PC, PAGE * 2, READ | WRITE | EXECUTE).unwrap();
        m.map(DATA, PAGE, READ | WRITE).unwrap();
        let mut jump = vec![
            0x48, 0x8b, 0x07, 0x48, 0x83, 0xc0, 1, 0x48, 0x89, 0x47, 8, 0xe9,
        ];
        jump.extend_from_slice(&(PAGE as i32 - 16).to_le_bytes());
        m.write(PC, &jump).unwrap();
        m.write(PC + PAGE, &[0x48, 0x8b, 0x07]).unwrap();
        let mut cpu = Cpu64::new(PC + PAGE, STACK);
        cpu.regs[7] = DATA;
        cpu.decode(&m).unwrap();
        cpu.rip = PC;
        cpu.decode(&m).unwrap();
        m.virtual_protect(PC + PAGE, PAGE, 0x140).unwrap();
        while cpu.rip != PC + PAGE {
            cpu.step_with_budget_guarded(&mut m, 16, |start, end| {
                !(start <= PC + PAGE && PC + PAGE < end)
            })
            .unwrap();
        }
        assert_eq!(cpu.work, 4);
        assert!(m.fetch(PC + PAGE, &mut [0]).unwrap_err().contains("guard"));
    }
    #[test]
    fn mixed_checked_sequences_match_reference_at_every_entry_budget_and_fault() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        let code = [
            0xf3, 0x0f, 0x10, 0x07, 0xf3, 0x0f, 0x59, 0x47, 4, 0xf3, 0x0f, 0x58, 0xc1, 0xf3, 0x0f,
            0x11, 0x47, 8, 0x0f, 0x10, 0x17, 0x0f, 0x57, 0xd1, 0x0f, 0x11, 0x57, 16, 0xf2, 0x48,
            0x0f, 0x2c, 0x06, 0xf3, 0x4c, 0x0f, 0x2c, 0x06, 0x0f, 0xb6, 0x0e, 0x48, 0xc1, 0xe8, 3,
            0x48, 0x0f, 0xaf, 0xc1, 0x48, 0xff, 0xc2, 0x48, 0x39, 0xc8,
        ];
        let mut decoder = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE);
        let mut entries = Vec::new();
        while decoder.can_decode() {
            entries.push(decoder.decode().ip());
        }
        let mut longest = 0;
        for protection in [0x04, 0x02, 0x104] {
            for control in [0x1f80, 0x0f80, 0xffc0] {
                for entry in &entries {
                    for budget in 0..=CHECKED_LIMIT as u64 {
                        let setup = || {
                            let mut m = Memory::default();
                            m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                            m.write(PC, &code).unwrap();
                            m.write(PC + code.len() as u64, &[0x0f, 0x0b]).unwrap();
                            m.map(DATA, PAGE * 2, READ | WRITE).unwrap();
                            m.write_int(DATA, 4, 1.1f32.to_bits() as u64).unwrap();
                            m.write_int(DATA + 4, 4, 0.3f32.to_bits() as u64).unwrap();
                            let source = DATA + PAGE - if protection == 0x04 { 16 } else { 4 };
                            m.write_int(source, 8, 3.5f64.to_bits()).unwrap();
                            m.virtual_protect(DATA + PAGE, PAGE, protection).unwrap();
                            let mut cpu = Cpu64::new(*entry, 0);
                            cpu.regs[7] = DATA;
                            cpu.regs[6] = source;
                            cpu.mxcsr = control;
                            cpu.xmm[1][..4].copy_from_slice(&0.25f32.to_le_bytes());
                            cpu.decode(&m).unwrap();
                            (cpu, m)
                        };
                        let (mut fast, mut fm) = setup();
                        let (mut slow, mut sm) = setup();
                        let mut left = budget;
                        while left != 0 {
                            let before = fast.work;
                            let result = fast.step_bounded(&mut fm, left);
                            let work = fast.work - before;
                            longest = longest.max(work);
                            assert!(work <= left);
                            for _ in 0..work {
                                slow.step_reference(&mut sm).unwrap();
                            }
                            if result.is_err() {
                                assert!(slow.step_reference(&mut sm).is_err());
                            }
                            assert_eq!(fast, slow, "entry={entry:x} budget={budget} control={control:x} protection={protection:x}");
                            let mut a = [0; 32];
                            let mut b = [0; 32];
                            fm.read(DATA, &mut a).unwrap();
                            sm.read(DATA, &mut b).unwrap();
                            assert_eq!(a, b);
                            if result.is_err() {
                                break;
                            }
                            assert!(work > 0);
                            left -= work;
                        }
                    }
                }
            }
        }
        if crate::x64::memory::BUILD_CHECKED_SEGMENTS {
            assert!(longest > 8);
        }
    }
    #[test]
    fn every_budget_entry_and_flag_dependency_matches_single_transactional_execution() {
        const PC: u64 = 0x140000000;
        let mut programs: Vec<Vec<u8>> = vec![
            // Mixed high-XMM, fixed lanes, scalar transfers and FLAGS readers.
            vec![
                0x66, 0x45, 0x0f, 0xd4, 0xc1, 0x48, 0x01, 0xd8, 0x66, 0x45, 0x0f, 0x64, 0xd1, 0x66,
                0x49, 0x0f, 0x7e, 0xc2, 0x49, 0xff, 0xc1, 0x0f, 0x92, 0xc0, 0x66, 0x45, 0x0f, 0xef,
                0xc0, 0x66, 0x4d, 0x0f, 0x6e, 0xd2, 0x48, 0x11, 0xd9,
            ],
            vec![
                0x66, 0x0f, 0x6f, 0xc1, 0x66, 0x0f, 0xfb, 0xc0, 0x0f, 0x28, 0xc8, 0x48, 0x85, 0xc0,
                0x75, 0xf0,
            ],
            // ADC consumes ADD's carry; later CMP overwrites XOR/ADC flags.
            vec![
                0x48, 0x01, 0xd8, 0x48, 0x11, 0xd9, 0x49, 0x89, 0xc2, 0x4c, 0x31, 0xd1, 0x48, 0x8d,
                0x49, 3, 0x48, 0x39, 0xd8, 0x48, 0x0f, 0x42, 0xd0,
            ],
            // Partial writers preserve CF, then SETB observes it.
            vec![
                0x48, 0x29, 0xd8, 0x48, 0xff, 0xc1, 0x48, 0xff, 0xca, 0x0f, 0x92, 0xc0, 0x48, 0x11,
                0xd9,
            ],
            // IMUL writes only CF/OF; BSF writes only ZF; count-zero shift
            // preserves flags and its I32 write still clears the upper half.
            vec![
                0x4d, 0x0f, 0xaf, 0xc1, 0x48, 0x0f, 0xbc, 0xd3, 0xd3, 0xe0, 0x0f, 0x95, 0xc2, 0x48,
                0x98, 0x48, 0x99,
            ],
            // High-byte partial registers, extensions and 32-bit zeroing.
            vec![
                0xb4, 0x80, 0x66, 0x98, 0x98, 0x48, 0x98, 0x41, 0x0f, 0xc8, 0x45, 0x6b, 0xc1, 0x81,
            ],
            // A branch is the terminal instruction, with its flags live.
            vec![0x48, 0x31, 0xc0, 0x48, 0x85, 0xc0, 0x75, 0xf8],
            // Keep the flags writer and reader above mask bit seven and run
            // through the sixteen-instruction boundary at every budget.
            {
                let mut code = [0x48, 0x01, 0xd8].repeat(14);
                code.extend_from_slice(&[0x48, 0x39, 0xc8, 0x0f, 0x92, 0xc2, 0x48, 0x11, 0xd9]);
                code
            },
        ];
        for cc in 0..16 {
            // All condition masks, partial writers and subsequent carry reads.
            programs.push(vec![
                0x48,
                0x39,
                0xd8,
                0x0f,
                0x90 + cc,
                0xc2,
                0x48,
                0xff,
                0xc1,
                0x48,
                0x0f,
                0x40 + cc,
                0xc3,
                0x48,
                0x11,
                0xd9,
                0x48,
                0x85,
                0xc0,
            ]);
        }
        for code in programs {
            // These programs only mutate registers. Reuse the checked memory
            // across seeds/budgets so large-cache builds do not repeatedly
            // allocate the whole translation table for identical code bytes.
            let setup = || {
                let mut m = Memory::default();
                m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                m.write(PC, &code).unwrap();
                m.write(PC + code.len() as u64, &[0x0f, 0x0b]).unwrap();
                m
            };
            let mut fast_mem = setup();
            let mut slow_mem = setup();
            let mut decoder = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE);
            let mut entries = vec![];
            while decoder.can_decode() {
                entries.push(decoder.decode().ip());
            }
            for entry in entries {
                for budget in 0..=20 {
                    for seed in 0..16u64 {
                        let mut fast = Cpu64::new(entry, 0);
                        fast.rflags = 0xad7;
                        for (n, value) in fast.regs.iter_mut().enumerate() {
                            *value = seed
                                .wrapping_mul(0x123456789abcdef)
                                .rotate_left(n as u32 * 3);
                        }
                        fast.regs[1] = seed;
                        for (n, value) in fast.xmm.iter_mut().enumerate() {
                            *value = seed
                                .wrapping_mul(0x123456789abcdef)
                                .rotate_left(n as u32)
                                .to_le_bytes()
                                .repeat(2)
                                .try_into()
                                .unwrap();
                        }
                        let mut slow = fast.clone();
                        let mut left = budget;
                        // Install the entry without executing it; lowering ahead
                        // must not surface the terminal UD2 early.
                        fast.decode(&fast_mem).unwrap();
                        while left != 0 {
                            let before = fast.clone();
                            let result = fast.step_bounded(&mut fast_mem, left);
                            let work = match result {
                                Ok(work) => work,
                                Err(_) => {
                                    let i = slow.decode(&slow_mem).unwrap();
                                    let mut next = slow.clone();
                                    next.rip = i.next_ip();
                                    assert!(next.execute(&i, &mut slow_mem, &mut false).is_err());
                                    assert_eq!(fast, before);
                                    break;
                                }
                            };
                            assert!(work > 0 && work <= left);
                            for _ in 0..work {
                                let i = slow.decode(&slow_mem).unwrap();
                                let mut next = slow.clone();
                                next.rip = i.next_ip();
                                next.execute(&i, &mut slow_mem, &mut false).unwrap();
                                next.retired += 1;
                                next.work += 1;
                                slow = next;
                            }
                            assert_eq!(fast, slow, "entry={entry:x} budget={budget} seed={seed}");
                            left -= work;
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn checked_sequences_preserve_prefix_faults_and_every_budget() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        // A false CMOV must still read its source after the successful prefix.
        let code = [
            0x48, 0x8b, 0x07, 0x48, 0x83, 0xc0, 3, 0x48, 0x89, 0x47, 8, 0x48, 0x39, 0x47, 16, 0x48,
            0x0f, 0x45, 0x0e, 0x48, 0x89, 0x4f, 24, 0x48, 0xff, 0xc2, 0x48, 0x39, 0xc1,
        ];
        let mut decoder = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE);
        let mut entries = Vec::new();
        while decoder.can_decode() {
            entries.push(decoder.decode().ip());
        }
        for protection in [0x04u32, 0x02, 0x01, 0x104] {
            for entry in &entries {
                for budget in 0..=12 {
                    let setup = || {
                        let mut m = Memory::default();
                        m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                        m.write(PC, &code).unwrap();
                        m.write(PC + code.len() as u64, &[0x0f, 0x0b]).unwrap();
                        m.map(DATA, PAGE * 2, READ | WRITE).unwrap();
                        m.write_int(DATA, 8, 4).unwrap();
                        m.write_int(DATA + 16, 8, 7).unwrap();
                        m.virtual_protect(DATA + PAGE, PAGE, protection).unwrap();
                        let mut cpu = Cpu64::new(*entry, 0);
                        cpu.regs[7] = DATA;
                        cpu.regs[6] = DATA + PAGE;
                        cpu.regs[0] = 7;
                        cpu.rflags = 0xad7;
                        cpu.decode(&m).unwrap();
                        (cpu, m)
                    };
                    let (mut fast, mut fm) = setup();
                    let (mut slow, mut sm) = setup();
                    let mut left = budget;
                    while left != 0 {
                        let before = fast.work;
                        let result = fast.step_bounded(&mut fm, left);
                        let work = fast.work - before;
                        assert!(work <= left);
                        for _ in 0..work {
                            slow.step(&mut sm).unwrap();
                        }
                        if result.is_err() {
                            assert!(slow.step(&mut sm).is_err());
                        }
                        assert_eq!(
                            fast, slow,
                            "protection={protection:x} entry={entry:x} budget={budget}"
                        );
                        let mut a = [0; 32];
                        let mut b = [0; 32];
                        fm.read(DATA, &mut a).unwrap();
                        sm.read(DATA, &mut b).unwrap();
                        assert_eq!(a, b);
                        if result.is_err() {
                            break;
                        }
                        assert!(work > 0);
                        left -= work;
                    }
                }
            }
        }
    }
    #[test]
    fn checked_sequences_exit_before_code_crossings_and_observed_pcs() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        let code = [
            0x48, 0x8b, 0x07, 0x48, 0x83, 0xc0, 1, 0x48, 0x89, 0x06, 0x48, 0x8b, 0x1e, 0x48, 0x39,
            0xd8,
        ];
        for destination in [DATA + 8, DATA + PAGE - 4, PC + 10] {
            let setup = || {
                let mut m = Memory::default();
                m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
                m.write(PC, &code).unwrap();
                m.map(DATA, PAGE * 2, READ | WRITE).unwrap();
                m.write_int(DATA, 8, 7).unwrap();
                let mut cpu = Cpu64::new(PC, 0);
                cpu.regs[7] = DATA;
                cpu.regs[6] = destination;
                cpu.decode(&m).unwrap();
                (cpu, m)
            };
            let (mut fast, mut fm) = setup();
            let (mut slow, mut sm) = setup();
            fast.step_bounded(&mut fm, 5).unwrap();
            for _ in 0..fast.work {
                slow.step(&mut sm).unwrap();
            }
            assert_eq!(fast, slow);
            if destination != DATA + 8 {
                let grouped = crate::x64::memory::BUILD_CHECKED_SEGMENTS;
                assert_eq!(fast.work, if grouped { 2 } else { 1 });
                assert_eq!(fast.rip, PC + if grouped { 7 } else { 3 });
            }
        }
        let mut m = Memory::default();
        m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        m.write(PC, &code).unwrap();
        m.map(DATA, PAGE, READ | WRITE).unwrap();
        let mut cpu = Cpu64::new(PC, 0);
        cpu.regs[7] = DATA;
        cpu.regs[6] = DATA + 8;
        cpu.decode(&m).unwrap();
        cpu.step_with_budget_guarded(&mut m, 5, |start, end| !(start <= PC + 7 && PC + 7 < end))
            .unwrap();
        assert_eq!(cpu.work, 1);
        assert_eq!(cpu.rip, PC + 3);
    }
    #[test]
    fn warmed_checked_sequence_revalidates_code_guard_and_interior_patch() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x20000;
        let code = [
            0x48, 0x8b, 0x07, 0x48, 0x83, 0xc0, 1, 0x48, 0x89, 0x47, 8, 0x48, 0x39, 0xc3,
        ];
        let mut m = Memory::default();
        m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        m.write(PC, &code).unwrap();
        m.map(DATA, PAGE, READ | WRITE).unwrap();
        m.write_int(DATA, 8, 3).unwrap();
        let mut cpu = Cpu64::new(PC, 0);
        cpu.regs[7] = DATA;
        cpu.decode(&m).unwrap();
        let run_four = |cpu: &mut Cpu64, m: &mut Memory| {
            let end = cpu.work + 4;
            while cpu.work < end {
                cpu.step_bounded(m, end - cpu.work).unwrap();
            }
        };
        run_four(&mut cpu, &mut m);
        assert_eq!(cpu.work, 4);
        cpu.rip = PC;
        m.virtual_protect(PC, PAGE, 0x140).unwrap();
        let before = cpu.clone();
        assert!(cpu.step_bounded(&mut m, 4).unwrap_err().contains("guard"));
        assert_eq!(cpu, before);
        run_four(&mut cpu, &mut m);
        assert_eq!(cpu.work, 8);
        m.write(PC + 3, &[0x0f, 0x0b]).unwrap();
        cpu.rip = PC;
        cpu.step_bounded(&mut m, 4).unwrap();
        assert_eq!(cpu.rip, PC + 3);
        assert_eq!(cpu.work, 9);
        let before = cpu.clone();
        assert!(cpu.step_bounded(&mut m, 4).is_err());
        assert_eq!(cpu, before);
        m.virtual_protect(DATA, PAGE, 0x40).unwrap();
        m.virtual_protect(DATA, PAGE, 0x04).unwrap();
        assert!(!m.owned_noncode_access(DATA, 8));
    }
    #[test]
    fn fast_op_eval_cond_and_sequence_match_reference() {
        for aux in 0u8..16u8 {
            for bits in 0u32..32u32 {
                let mut flags = 0u64;
                if bits & 1 != 0 {
                    flags |= CF;
                }
                if bits & 2 != 0 {
                    flags |= crate::x64::cpu::PF;
                }
                if bits & 4 != 0 {
                    flags |= crate::x64::cpu::ZF;
                }
                if bits & 8 != 0 {
                    flags |= crate::x64::cpu::SF;
                }
                if bits & 16 != 0 {
                    flags |= OF;
                }
                let mut cpu = Cpu64::new(0, 0);
                cpu.rflags = flags;
                let ir = ScalarIr {
                    immediate: 0,
                    displacement: 0,
                    opcode: (BRANCH << 2) | 3,
                    len: 2,
                    dst: CONSTANT,
                    src: CONSTANT,
                    base: NO_REGISTER,
                    index: NO_REGISTER,
                    addressing: 0,
                    aux,
                };
                let c = (flags & CF) != 0;
                let z = (flags & crate::x64::cpu::ZF) != 0;
                let s = (flags & crate::x64::cpu::SF) != 0;
                let o = (flags & OF) != 0;
                let p = (flags & crate::x64::cpu::PF) != 0;
                let expected = match aux >> 1 {
                    0 => o,
                    1 => c,
                    2 => z,
                    3 => c || z,
                    4 => s,
                    5 => p,
                    6 => s != o,
                    7 => z || s != o,
                    _ => unreachable!(),
                } ^ ((aux & 1) != 0);
                assert_eq!(ir.taken(&cpu), expected);
            }
        }
        // Push/Pop/Call/Ret/Load/Store/Mov/Lea/AddImm/Jmp/Branch sequence equivalence.
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x200000000;
        const STACK: u64 = 0x300000000;
        let code = [
            0x53, // push rbx
            0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
            0x48, 0x8b, 0x07, // mov rax, [rdi]
            0x8b, 0x57, 0x08, // mov edx, [rdi+8]
            0x48, 0x89, 0xc3, // mov rbx, rax
            0x89, 0xd1, // mov ecx, edx
            0x48, 0x8d, 0x70, 0x10, // lea rsi, [rax+0x10]
            0x48, 0x89, 0x77, 0x10, // mov [rdi+0x10], rsi
            0x89, 0x4f, 0x18, // mov [rdi+0x18], ecx
            0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
            0x5b, // pop rbx
            0x48, 0x39, 0xc0, // cmp rax, rax
            0x74, 0x02, // je +2
            0x90, 0x90, // nop; nop
            0xc3, // ret
        ];
        let setup = || {
            let mut m = Memory::default();
            m.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
            m.write(PC, &code).unwrap();
            m.map(DATA, PAGE, READ | WRITE).unwrap();
            m.write_int(DATA, 8, 0x1122_3344_5566_7788).unwrap();
            m.write_int(DATA + 8, 4, 0xdead_beef).unwrap();
            m.map(STACK, PAGE, READ | WRITE).unwrap();
            m.write_int(STACK + 0x800, 8, PC + 0x100).unwrap();
            let mut c = Cpu64::new(PC, STACK + 0x800);
            c.regs[7] = DATA;
            c.regs[3] = 0xfeed_face;
            (c, m)
        };
        let (mut fast, mut fm) = setup();
        let (mut slow, mut sm) = setup();
        while fast.rip != PC + 0x100 {
            assert!(fast.work < 100);
            fast.step_bounded(&mut fm, 32).unwrap();
        }
        while slow.rip != PC + 0x100 {
            assert!(slow.work < 100);
            slow.step_reference(&mut sm).unwrap();
        }
        assert_eq!(fast, slow);
        assert_eq!(fm.read_int(DATA + 0x10, 8).unwrap(), 0x1122_3344_5566_7798);
        assert_eq!(fm.read_int(DATA + 0x18, 4).unwrap(), 0xdead_beef);
    }
}
