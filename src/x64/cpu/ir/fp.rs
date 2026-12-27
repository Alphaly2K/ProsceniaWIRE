//! Scalar and packed SSE FP use APFloat and a two-field transaction. A source
//! fault (or 16-byte alignment check on packed m128 operands) occurs before
//! arithmetic; #XM accrues every lane's sticky MXCSR, never committing the
//! destination or RIP.
use super::*;
use crate::simd::SimdState;
use rustc_apfloat::ieee::{Double, Single};
use rustc_apfloat::{Float, Round};

pub(super) const FIRST: u8 = 45;
pub(super) const ARITHMETIC: u8 = FIRST;
pub(super) const CONVERT: u8 = FIRST + 1;
const TO_INTEGER: u8 = FIRST + 2;
pub(super) const FROM_INTEGER: u8 = FIRST + 3;
pub(super) const COMPARE: u8 = FIRST + 4;
const SQRT: u8 = FIRST + 5;
const PREDICATE: u8 = FIRST + 6;
pub(super) const PACKED_FIRST: u8 = FIRST + 7;
const PACKED_ARITHMETIC: u8 = PACKED_FIRST;
const PACKED_CONVERT: u8 = PACKED_FIRST + 1;
pub(super) const XMM: u8 = 32;

pub(super) fn supports(m: M) -> bool {
    matches!(
        m,
        M::Addss
            | M::Addsd
            | M::Subss
            | M::Subsd
            | M::Mulss
            | M::Mulsd
            | M::Divss
            | M::Divsd
            | M::Minss
            | M::Minsd
            | M::Maxss
            | M::Maxsd
            | M::Cvtss2sd
            | M::Cvtsd2ss
            | M::Cvtss2si
            | M::Cvttss2si
            | M::Cvtsd2si
            | M::Cvttsd2si
            | M::Cvtsi2ss
            | M::Cvtsi2sd
            | M::Comiss
            | M::Comisd
            | M::Ucomiss
            | M::Ucomisd
            | M::Sqrtss
            | M::Sqrtsd
            | M::Cmpss
            | M::Cmpsd
            | M::Addps
            | M::Addpd
            | M::Subps
            | M::Subpd
            | M::Mulps
            | M::Mulpd
            | M::Divps
            | M::Divpd
            | M::Cvtdq2ps
            | M::Cvtdq2pd
            | M::Cvtpd2ps
    )
}
pub(super) fn lower(i: &Instruction, mut ir: ScalarIr) -> Option<ScalarIr> {
    // F2/F3 are mandatory opcode prefixes, already validated by iced.
    if i.has_lock_prefix() {
        return None;
    }
    let m = i.mnemonic();
    let double = matches!(
        m,
        M::Addsd
            | M::Subsd
            | M::Mulsd
            | M::Divsd
            | M::Minsd
            | M::Maxsd
            | M::Addpd
            | M::Subpd
            | M::Mulpd
            | M::Divpd
            | M::Cvtsd2ss
            | M::Cvtpd2ps
            | M::Cvtdq2pd
            | M::Cvtsd2si
            | M::Cvttsd2si
            | M::Comisd
            | M::Ucomisd
            | M::Sqrtsd
            | M::Cmpsd
    );
    let mut bits = if double { 64 } else { 32 };
    let op = match m {
        M::Cvtss2sd | M::Cvtsd2ss => CONVERT,
        M::Cvtss2si | M::Cvttss2si | M::Cvtsd2si | M::Cvttsd2si => {
            ir.aux = double as u8 | ((matches!(m, M::Cvttss2si | M::Cvttsd2si) as u8) << 1);
            bits = Cpu64::width(i, 0).ok()?;
            TO_INTEGER
        }
        M::Cvtsi2ss | M::Cvtsi2sd => {
            ir.aux = (m == M::Cvtsi2sd) as u8;
            bits = Cpu64::width(i, 1).ok()?;
            FROM_INTEGER
        }
        M::Comiss | M::Comisd | M::Ucomiss | M::Ucomisd => {
            ir.aux = matches!(m, M::Comiss | M::Comisd) as u8;
            COMPARE
        }
        M::Sqrtss | M::Sqrtsd => SQRT,
        M::Cmpss | M::Cmpsd => {
            ir.aux = i.immediate8();
            PREDICATE
        }
        M::Addps | M::Addpd | M::Subps | M::Subpd | M::Mulps | M::Mulpd | M::Divps | M::Divpd => {
            ir.aux = match m {
                M::Addps | M::Addpd => 0,
                M::Subps | M::Subpd => 1,
                M::Mulps | M::Mulpd => 2,
                _ => 3,
            };
            PACKED_ARITHMETIC
        }
        M::Cvtdq2ps | M::Cvtdq2pd | M::Cvtpd2ps => {
            ir.aux = match m {
                M::Cvtdq2ps => 0,
                M::Cvtdq2pd => 1,
                _ => 2,
            };
            PACKED_CONVERT
        }
        _ => {
            ir.aux = match m {
                M::Addss | M::Addsd => 0,
                M::Subss | M::Subsd => 1,
                M::Mulss | M::Mulsd => 2,
                M::Divss | M::Divsd => 3,
                M::Minss | M::Minsd => 4,
                _ => 5,
            };
            ARITHMETIC
        }
    };
    if !matches!(bits, 32 | 64) {
        return None;
    }
    ir.dst = ir.vector_operand(i, 0)?;
    ir.src = ir.vector_operand(i, 1)?;
    if op == TO_INTEGER {
        if ir.dst >= 16 || !(matches!(ir.src, 32..=47) | (ir.src == MEMORY)) {
            return None;
        }
    } else {
        if !(32..=47).contains(&ir.dst) {
            return None;
        }
        if op == FROM_INTEGER {
            if !(ir.src < 16 || ir.src == MEMORY) {
                return None;
            }
        } else if !((32..=47).contains(&ir.src) || ir.src == MEMORY) {
            return None;
        }
    }
    ir.opcode = (op << 2) | ScalarIr::type_code(bits)?;
    ir.addressing |= CHECKED_SEGMENT;
    Some(ir)
}
#[inline(always)]
fn arith_mnemonic(aux: u8) -> M {
    match aux {
        0 => M::Addss,
        1 => M::Subss,
        2 => M::Mulss,
        3 => M::Divss,
        4 => M::Minss,
        _ => M::Maxss,
    }
}

impl ScalarIr {
    #[inline(never)]
    pub(super) fn execute_fp(&self, cpu: &mut Cpu64, mem: &Memory) -> Result<(), String> {
        self.execute_fp_inline(cpu, mem)
    }

    #[inline(always)]
    pub(super) fn execute_fp_inline(&self, cpu: &mut Cpu64, mem: &Memory) -> Result<(), String> {
        let op = self.opcode >> 2;
        if op == PACKED_CONVERT && self.aux == 1 {
            // Cvtdq2pd reads 8 bytes (unaligned m64 allowed) and every i32 is
            // exact in binary64 under all MXCSR controls without exceptions.
            let b = self.read_packed_checked(cpu, mem, op)?;
            let l0 = i32::from_le_bytes(b[0..4].try_into().unwrap());
            let l1 = i32::from_le_bytes(b[4..8].try_into().unwrap());
            let mut value = [0u8; 16];
            value[0..8].copy_from_slice(&f64::from(l0).to_bits().to_le_bytes());
            value[8..16].copy_from_slice(&f64::from(l1).to_bits().to_le_bytes());
            cpu.xmm[(self.dst - XMM) as usize] = value;
            return Ok(());
        }
        if crate::simd::host::active() != 0 && cpu.mxcsr & 0x1f80 == 0x1f80 {
            self.execute_fp_host_or_exact(cpu, mem, op)
        } else {
            self.execute_fp_exact(cpu, mem)
        }
    }

    #[inline(always)]
    fn read_scalar_source(
        &self,
        cpu: &Cpu64,
        mem: &Memory,
        op: u8,
        double: bool,
    ) -> Result<u64, String> {
        if op == FROM_INTEGER {
            return self.read(cpu, self.src, if double { 64 } else { 32 }, mem);
        }
        let source_double = if op == TO_INTEGER {
            self.aux & 1 != 0
        } else {
            double
        };
        if self.src == MEMORY {
            if source_double {
                let mut bytes = [0u8; 8];
                mem.read_bytes(self.address(cpu), &mut bytes)?;
                Ok(u64::from_le_bytes(bytes))
            } else {
                let mut bytes = [0u8; 4];
                mem.read_bytes(self.address(cpu), &mut bytes)?;
                Ok(u64::from(u32::from_le_bytes(bytes)))
            }
        } else {
            let xmm = &cpu.xmm[(self.src - XMM) as usize];
            if source_double {
                Ok(u64::from_le_bytes(xmm[..8].try_into().unwrap()))
            } else {
                Ok(u64::from(u32::from_le_bytes(xmm[..4].try_into().unwrap())))
            }
        }
    }

    #[inline(always)]
    fn read_packed_checked(&self, cpu: &Cpu64, mem: &Memory, op: u8) -> Result<[u8; 16], String> {
        if self.src == MEMORY {
            let addr = self.address(cpu);
            if op == PACKED_ARITHMETIC {
                if !addr.is_multiple_of(16) {
                    return Err("unaligned AMD64 packed floating-point access".into());
                }
            } else if self.aux != 1 && !addr.is_multiple_of(16) {
                return Err(if self.aux == 0 {
                    "unaligned AMD64 packed integer conversion access"
                } else {
                    "unaligned AMD64 packed floating-point conversion"
                }
                .into());
            }
            let mut bytes = [0u8; 16];
            let size = if op == PACKED_CONVERT && self.aux == 1 {
                8
            } else {
                16
            };
            mem.read_bytes(addr, &mut bytes[..size])?;
            Ok(bytes)
        } else {
            Ok(cpu.xmm[(self.src - XMM) as usize])
        }
    }

    #[inline(always)]
    fn execute_fp_host_or_exact(
        &self,
        cpu: &mut Cpu64,
        mem: &Memory,
        op: u8,
    ) -> Result<(), String> {
        if op >= PACKED_FIRST {
            let b = self.read_packed_checked(cpu, mem, op)?;
            if op == PACKED_ARITHMETIC {
                let double = self.opcode & 3 == 3;
                let m = arith_mnemonic(self.aux);
                let a = cpu.xmm[(self.dst - XMM) as usize];
                let mut value = [0u8; 16];
                if double {
                    let a0 = u64::from_le_bytes(a[0..8].try_into().unwrap());
                    let a1 = u64::from_le_bytes(a[8..16].try_into().unwrap());
                    let b0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
                    let b1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
                    if let (Some(r0), Some(r1)) = (
                        crate::simd::host::try_arithmetic_f64(cpu.mxcsr, m, a0, b0),
                        crate::simd::host::try_arithmetic_f64(cpu.mxcsr, m, a1, b1),
                    ) {
                        value[0..8].copy_from_slice(&r0.to_le_bytes());
                        value[8..16].copy_from_slice(&r1.to_le_bytes());
                        cpu.xmm[(self.dst - XMM) as usize] = value;
                        return Ok(());
                    }
                } else {
                    let mut ok = true;
                    for lane in 0..4 {
                        let off = lane * 4;
                        let av = u64::from(u32::from_le_bytes(a[off..off + 4].try_into().unwrap()));
                        let bv = u64::from(u32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                        let Some(r) = crate::simd::host::try_arithmetic_f32(cpu.mxcsr, m, av, bv)
                        else {
                            ok = false;
                            break;
                        };
                        value[off..off + 4].copy_from_slice(&(r as u32).to_le_bytes());
                    }
                    if ok {
                        cpu.xmm[(self.dst - XMM) as usize] = value;
                        return Ok(());
                    }
                }
                return self.execute_fp_packed_exact(cpu, op, b);
            }
            // PACKED_CONVERT: aux == 0 (Cvtdq2ps) or aux == 2 (Cvtpd2ps).
            let mut value = [0u8; 16];
            let mut ok = true;
            if self.aux == 0 {
                for lane in 0..4 {
                    let off = lane * 4;
                    let v = i64::from(i32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                    let Some(r) = crate::simd::host::try_from_int_f32(cpu.mxcsr, v, false) else {
                        ok = false;
                        break;
                    };
                    value[off..off + 4].copy_from_slice(&(r as u32).to_le_bytes());
                }
            } else {
                for lane in 0..2 {
                    let off = lane * 8;
                    let bits = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                    let Some(r) = crate::simd::host::try_cvt_f64_to_f32(cpu.mxcsr, bits) else {
                        ok = false;
                        break;
                    };
                    value[lane * 4..lane * 4 + 4].copy_from_slice(&(r as u32).to_le_bytes());
                }
            }
            if ok {
                cpu.xmm[(self.dst - XMM) as usize] = value;
                return Ok(());
            }
            return self.execute_fp_packed_exact(cpu, op, b);
        }
        let double = self.opcode & 3 == 3;
        let source = self.read_scalar_source(cpu, mem, op, double)?;
        let value = match op {
            ARITHMETIC | COMPARE | PREDICATE => {
                let a = if double {
                    u64::from_le_bytes(cpu.xmm[(self.dst - XMM) as usize][..8].try_into().unwrap())
                } else {
                    u64::from(u32::from_le_bytes(
                        cpu.xmm[(self.dst - XMM) as usize][..4].try_into().unwrap(),
                    ))
                };
                if op == COMPARE {
                    let m = match (double, self.aux != 0) {
                        (true, true) => M::Comisd,
                        (true, false) => M::Ucomisd,
                        (false, true) => M::Comiss,
                        (false, false) => M::Ucomiss,
                    };
                    let ok = if double {
                        crate::simd::host::try_compare_f64(cpu.mxcsr, &mut cpu.rflags, m, a, source)
                    } else {
                        crate::simd::host::try_compare_f32(cpu.mxcsr, &mut cpu.rflags, m, a, source)
                    };
                    if ok {
                        return Ok(());
                    }
                    None
                } else if op == PREDICATE {
                    let p = if double {
                        crate::simd::host::try_predicate_f64(cpu.mxcsr, a, source, self.aux)
                    } else {
                        crate::simd::host::try_predicate_f32(cpu.mxcsr, a, source, self.aux)
                    };
                    p.map(|b| if b { u64::MAX } else { 0 })
                } else {
                    let m = arith_mnemonic(self.aux);
                    if double {
                        crate::simd::host::try_arithmetic_f64(cpu.mxcsr, m, a, source)
                    } else {
                        crate::simd::host::try_arithmetic_f32(cpu.mxcsr, m, a, source)
                    }
                }
            }
            CONVERT => {
                if double {
                    crate::simd::host::try_cvt_f64_to_f32(cpu.mxcsr, source)
                } else {
                    crate::simd::host::try_cvt_f32_to_f64(cpu.mxcsr, source)
                }
            }
            TO_INTEGER => {
                let width = if double { 64 } else { 32 };
                let trunc = self.aux & 2 != 0;
                if self.aux & 1 != 0 {
                    crate::simd::host::try_to_int_f64(cpu.mxcsr, source, width, trunc)
                } else {
                    crate::simd::host::try_to_int_f32(cpu.mxcsr, source, width, trunc)
                }
            }
            FROM_INTEGER => {
                let v = if double {
                    source as i64
                } else {
                    i64::from(source as i32)
                };
                if self.aux != 0 {
                    crate::simd::host::try_from_int_f64(cpu.mxcsr, v, double)
                } else {
                    crate::simd::host::try_from_int_f32(cpu.mxcsr, v, double)
                }
            }
            SQRT => {
                if double {
                    crate::simd::host::try_sqrt_f64(cpu.mxcsr, source)
                } else {
                    crate::simd::host::try_sqrt_f32(cpu.mxcsr, source)
                }
            }
            _ => None,
        };
        if let Some(value) = value {
            if op == TO_INTEGER {
                cpu.regs[self.dst as usize] = if double {
                    value
                } else {
                    u64::from(value as u32)
                };
            } else {
                let output_double = if op == CONVERT {
                    !double
                } else if op == FROM_INTEGER {
                    self.aux != 0
                } else {
                    double
                };
                if output_double {
                    cpu.xmm[(self.dst - XMM) as usize][..8].copy_from_slice(&value.to_le_bytes());
                } else {
                    cpu.xmm[(self.dst - XMM) as usize][..4]
                        .copy_from_slice(&(value as u32).to_le_bytes());
                }
            }
            return Ok(());
        }
        self.execute_fp_scalar_exact(cpu, op, double, source)
    }

    #[inline(never)]
    fn execute_fp_exact(&self, cpu: &mut Cpu64, mem: &Memory) -> Result<(), String> {
        let op = self.opcode >> 2;
        if op >= PACKED_FIRST {
            let b = self.read_packed_checked(cpu, mem, op)?;
            self.execute_fp_packed_exact(cpu, op, b)
        } else {
            let double = self.opcode & 3 == 3;
            let source = self.read_scalar_source(cpu, mem, op, double)?;
            self.execute_fp_scalar_exact(cpu, op, double, source)
        }
    }

    #[inline(never)]
    fn execute_fp_packed_exact(&self, cpu: &mut Cpu64, op: u8, b: [u8; 16]) -> Result<(), String> {
        let mut state = SimdState {
            mxcsr: cpu.mxcsr,
            rflags: cpu.rflags,
        };
        let mut exception = false;
        let mut value = [0u8; 16];
        if op == PACKED_ARITHMETIC {
            let double = self.opcode & 3 == 3;
            let m = arith_mnemonic(self.aux);
            let a = cpu.xmm[(self.dst - XMM) as usize];
            value = a;
            if double {
                for lane in 0..2 {
                    let off = lane * 8;
                    let av = u64::from_le_bytes(a[off..off + 8].try_into().unwrap());
                    let bv = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                    match state.simd_arithmetic::<Double>(m, av, bv, &mut exception) {
                        Ok(r) => value[off..off + 8].copy_from_slice(&r.to_le_bytes()),
                        Err(e) if !exception => return Err(e),
                        Err(_) => {}
                    }
                }
            } else {
                for lane in 0..4 {
                    let off = lane * 4;
                    let av = u64::from(u32::from_le_bytes(a[off..off + 4].try_into().unwrap()));
                    let bv = u64::from(u32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                    match state.simd_arithmetic::<Single>(m, av, bv, &mut exception) {
                        Ok(r) => value[off..off + 4].copy_from_slice(&(r as u32).to_le_bytes()),
                        Err(e) if !exception => return Err(e),
                        Err(_) => {}
                    }
                }
            }
        } else if self.aux == 0 {
            // Cvtdq2ps
            let round = state.simd_round();
            for lane in 0..4 {
                let off = lane * 4;
                let integer = i128::from(i32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                match state.simd_accept(Single::from_i128_r(integer, round), 0, &mut exception) {
                    Ok(r) => {
                        value[off..off + 4].copy_from_slice(&(r.to_bits() as u32).to_le_bytes())
                    }
                    Err(e) if !exception => return Err(e),
                    Err(_) => {}
                }
            }
        } else {
            // Cvtpd2ps (high 8 bytes remain zeroed)
            for lane in 0..2 {
                let off = lane * 8;
                let bits = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                match state.simd_convert::<Double, Single>(bits, &mut exception) {
                    Ok(r) => {
                        value[lane * 4..lane * 4 + 4].copy_from_slice(&(r as u32).to_le_bytes())
                    }
                    Err(e) if !exception => return Err(e),
                    Err(_) => {}
                }
            }
        }
        cpu.mxcsr = state.mxcsr;
        if exception {
            return Err("unmasked SIMD floating-point exception (#XM)".into());
        }
        cpu.xmm[(self.dst - XMM) as usize] = value;
        Ok(())
    }

    #[inline(never)]
    fn execute_fp_scalar_exact(
        &self,
        cpu: &mut Cpu64,
        op: u8,
        double: bool,
        source: u64,
    ) -> Result<(), String> {
        let source_double = if op == TO_INTEGER {
            self.aux & 1 != 0
        } else {
            double
        };
        let mut state = SimdState {
            mxcsr: cpu.mxcsr,
            rflags: cpu.rflags,
        };
        let mut exception = false;
        let result = match op {
            ARITHMETIC | PREDICATE | COMPARE => {
                let a = if source_double {
                    u64::from_le_bytes(cpu.xmm[(self.dst - XMM) as usize][..8].try_into().unwrap())
                } else {
                    u64::from(u32::from_le_bytes(
                        cpu.xmm[(self.dst - XMM) as usize][..4].try_into().unwrap(),
                    ))
                };
                if op == COMPARE {
                    let m = if self.aux != 0 { M::Comiss } else { M::Ucomiss };
                    if double {
                        state.simd_compare::<Double>(m, a, source, &mut exception)
                    } else {
                        state.simd_compare::<Single>(m, a, source, &mut exception)
                    }
                    .map(|()| 0)
                } else if op == PREDICATE {
                    if double {
                        state.simd_predicate::<Double>(a, source, self.aux, &mut exception)
                    } else {
                        state.simd_predicate::<Single>(a, source, self.aux, &mut exception)
                    }
                    .map(|p| if p { u64::MAX } else { 0 })
                } else {
                    let m = arith_mnemonic(self.aux);
                    if double {
                        state.simd_arithmetic::<Double>(m, a, source, &mut exception)
                    } else {
                        state.simd_arithmetic::<Single>(m, a, source, &mut exception)
                    }
                }
            }
            CONVERT => {
                if double {
                    state.simd_convert::<Double, Single>(source, &mut exception)
                } else {
                    state.simd_convert::<Single, Double>(source, &mut exception)
                }
            }
            TO_INTEGER => {
                let round = if self.aux & 2 != 0 {
                    Round::TowardZero
                } else {
                    state.simd_round()
                };
                if source_double {
                    state.simd_to_integer::<Double>(
                        source,
                        if double { 64 } else { 32 },
                        round,
                        &mut exception,
                    )
                } else {
                    state.simd_to_integer::<Single>(
                        source,
                        if double { 64 } else { 32 },
                        round,
                        &mut exception,
                    )
                }
            }
            FROM_INTEGER => {
                let value = if double {
                    source as i64 as i128
                } else {
                    source as i32 as i128
                };
                let round = state.simd_round();
                if self.aux != 0 {
                    state
                        .simd_accept(Double::from_i128_r(value, round), 0, &mut exception)
                        .map(|v| v.to_bits() as u64)
                } else {
                    state
                        .simd_accept(Single::from_i128_r(value, round), 0, &mut exception)
                        .map(|v| v.to_bits() as u64)
                }
            }
            SQRT => {
                if double {
                    state.simd_sqrt::<Double>(source, 52, 1023, &mut exception)
                } else {
                    state.simd_sqrt::<Single>(source, 23, 127, &mut exception)
                }
            }
            _ => unreachable!(),
        };
        cpu.mxcsr = state.mxcsr;
        let value = result?;
        if op == COMPARE {
            cpu.rflags = state.rflags;
        } else if op == TO_INTEGER {
            cpu.regs[self.dst as usize] = if double {
                value
            } else {
                u64::from(value as u32)
            };
        } else {
            let output_double = if op == CONVERT {
                !double
            } else if op == FROM_INTEGER {
                self.aux != 0
            } else {
                double
            };
            if output_double {
                cpu.xmm[(self.dst - XMM) as usize][..8].copy_from_slice(&value.to_le_bytes());
            } else {
                cpu.xmm[(self.dst - XMM) as usize][..4]
                    .copy_from_slice(&(value as u32).to_le_bytes());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, PAGE, READ, WRITE};
    use iced_x86::{Decoder, DecoderOptions};

    // (encoding, double source lanes, is Cvtdq2pd, integer source, unaligned-m128 error)
    type PackedForm = (Vec<u8>, bool, bool, bool, Option<&'static str>);
    #[test]
    fn scalar_fp_descriptors_match_checked_fallback_at_all_commit_boundaries() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x200000000;
        let mut codes = Vec::new();
        for prefix in [0xf2, 0xf3] {
            for op in [
                0x58, 0x59, 0x5c, 0x5e, 0x5d, 0x5f, 0x5a, 0x51, 0x2c, 0x2d, 0x2a,
            ] {
                for operand in [0xc1, 0x03] {
                    codes.push(vec![prefix, 0x0f, op, operand]);
                    if matches!(op, 0x2a | 0x2c | 0x2d) {
                        codes.push(vec![prefix, 0x48, 0x0f, op, operand]);
                    }
                }
            }
            for operand in [0xc1, 0x03] {
                for pred in 0..8 {
                    codes.push(vec![prefix, 0x0f, 0xc2, operand, pred]);
                }
            }
        }
        for prefix in [None, Some(0x66)] {
            for op in [0x2e, 0x2f] {
                for operand in [0xc1, 0x03] {
                    let mut code = prefix.into_iter().collect::<Vec<_>>();
                    code.extend([0x0f, op, operand]);
                    codes.push(code);
                }
            }
        }
        let singles: [u64; 14] = [
            0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x3f800000, 0xbf800000,
            0x3f800001, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345,
        ];
        let doubles: [u64; 14] = [
            0,
            0x8000000000000000,
            1,
            0x8000000000000001,
            0x000fffffffffffff,
            0x0010000000000000,
            0x3ff0000000000000,
            0xbff0000000000000,
            0x3ff0000000000001,
            0x7fefffffffffffff,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff8123456789abc,
            0x7ff0123456789abc,
        ];
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.map(DATA, PAGE, READ | WRITE).unwrap();
        for code in codes {
            let i = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE).decode();
            let ir = ScalarIr::lower(&i).expect("every scalar FP form is lowered");
            let double = matches!(
                i.mnemonic(),
                M::Addsd
                    | M::Subsd
                    | M::Mulsd
                    | M::Divsd
                    | M::Minsd
                    | M::Maxsd
                    | M::Cvtsd2ss
                    | M::Cvttsd2si
                    | M::Cvtsd2si
                    | M::Sqrtsd
                    | M::Comisd
                    | M::Ucomisd
                    | M::Cmpsd
            );
            for round in 0..4 {
                for mode in [0, 0x40, 0x8000, 0x8040] {
                    for masks in [0x1f80, 0] {
                        for seed in 0..singles.len() {
                            let a = if double { doubles[seed] } else { singles[seed] };
                            let b = if double {
                                doubles[(seed + 3) % doubles.len()]
                            } else {
                                singles[(seed + 3) % singles.len()]
                            };
                            let mut cpu = Cpu64::new(PC, DATA + PAGE);
                            cpu.mxcsr = masks | mode | (round << 13) | 0x20;
                            cpu.rflags = 0xad7;
                            cpu.regs[1] = b;
                            cpu.regs[3] = DATA + PAGE - 8;
                            cpu.xmm[0] = [0xa5; 16];
                            cpu.xmm[0][..8].copy_from_slice(&a.to_le_bytes());
                            cpu.xmm[1] = [0x5a; 16];
                            cpu.xmm[1][..8].copy_from_slice(&b.to_le_bytes());
                            mem.write_int(DATA + PAGE - 8, 8, b).unwrap();
                            let before = cpu.clone();
                            let mut slow = cpu.clone();
                            slow.rip = i.next_ip();
                            let mut xm = false;
                            let reference = slow.execute(&i, &mut mem, &mut xm);
                            if reference.is_err() {
                                let mxcsr = slow.mxcsr;
                                slow = before.clone();
                                if xm {
                                    slow.mxcsr = mxcsr;
                                }
                            } else {
                                slow.retired += 1;
                                slow.work += 1;
                            }
                            let actual = ir.step(&mut cpu, &mut mem);
                            assert_eq!(
                                actual.is_ok(),
                                reference.is_ok(),
                                "{i:?} seed={seed} MXCSR={:x}",
                                before.mxcsr
                            );
                            assert_eq!(cpu, slow, "{i:?} seed={seed} MXCSR={:x}", before.mxcsr);
                        }
                    }
                }
            }
            if i.op1_kind() == OpKind::Memory {
                let mut cpu = Cpu64::new(PC, 0);
                cpu.mxcsr = 0;
                cpu.regs[3] = DATA + PAGE - 1;
                let before = cpu.clone();
                assert!(ir.step(&mut cpu, &mut mem).is_err());
                assert_eq!(cpu, before);
                cpu.regs[3] = DATA;
                mem.virtual_protect(DATA, PAGE, 0x104).unwrap();
                let before = cpu.clone();
                assert!(ir.step(&mut cpu, &mut mem).unwrap_err().contains("guard"));
                assert_eq!(cpu, before);
                mem.virtual_protect(DATA, PAGE, 0x04).unwrap();
            }
        }
    }

    #[test]
    fn packed_fp_and_convert_descriptors_match_reference_in_exact_and_host_fp_modes() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x200000000;
        let forms: Vec<PackedForm> = vec![
            // Addps/Subps/Mulps/Divps reg-reg, aliased (xmm0,xmm0), reg-mem ([rbx])
            (
                vec![0x0f, 0x58, 0xc1],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x58, 0xc0],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x58, 0x03],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x5c, 0xc1],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x5c, 0x03],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x59, 0xc1],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x59, 0x03],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x5e, 0xc1],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x0f, 0x5e, 0x03],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            // Addpd/Subpd/Mulpd/Divpd reg-reg, reg-mem
            (
                vec![0x66, 0x0f, 0x58, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x58, 0x03],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x5c, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x5c, 0x03],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x59, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x59, 0x03],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x5e, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x0f, 0x5e, 0x03],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            // Cvtdq2ps reg-reg, aliased, reg-mem
            (
                vec![0x0f, 0x5b, 0xc1],
                false,
                false,
                true,
                Some("unaligned AMD64 packed integer conversion access"),
            ),
            (
                vec![0x0f, 0x5b, 0xc0],
                false,
                false,
                true,
                Some("unaligned AMD64 packed integer conversion access"),
            ),
            (
                vec![0x0f, 0x5b, 0x03],
                false,
                false,
                true,
                Some("unaligned AMD64 packed integer conversion access"),
            ),
            // Cvtdq2pd reg-reg, aliased, reg-mem (m64 unaligned allowed)
            (vec![0xf3, 0x0f, 0xe6, 0xc1], false, true, true, None),
            (vec![0xf3, 0x0f, 0xe6, 0xc0], false, true, true, None),
            (vec![0xf3, 0x0f, 0xe6, 0x03], false, true, true, None),
            // Cvtpd2ps reg-reg, aliased, reg-mem
            (
                vec![0x66, 0x0f, 0x5a, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point conversion"),
            ),
            (
                vec![0x66, 0x0f, 0x5a, 0xc0],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point conversion"),
            ),
            (
                vec![0x66, 0x0f, 0x5a, 0x03],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point conversion"),
            ),
            // High XMM registers (xmm8..xmm15)
            (
                vec![0x45, 0x0f, 0x59, 0xc1],
                false,
                false,
                false,
                Some("unaligned AMD64 packed floating-point access"),
            ),
            (
                vec![0x66, 0x45, 0x0f, 0x5a, 0xc1],
                true,
                false,
                false,
                Some("unaligned AMD64 packed floating-point conversion"),
            ),
            (vec![0xf3, 0x45, 0x0f, 0xe6, 0xc1], false, true, true, None),
            (
                vec![0x45, 0x0f, 0x5b, 0xc1],
                false,
                false,
                true,
                Some("unaligned AMD64 packed integer conversion access"),
            ),
        ];
        let singles: [u32; 12] = [
            0, 0x80000000, 1, 0x00800000, 0x3f800000, 0xbf800000, 0x3fc00001, 0x7f7fffff,
            0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345,
        ];
        let doubles: [u64; 12] = [
            0,
            0x8000000000000000,
            1,
            0x0010000000000000,
            0x3ff0000000000000,
            0xbff0000000000000,
            0x3ff8000000000001,
            0x7fefffffffffffff,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff8123456789abc,
            0x7ff0123456789abc,
        ];
        let ints: [i32; 12] = [
            0,
            1,
            -1,
            16_777_216,
            16_777_217,
            -16_777_217,
            i32::MAX,
            i32::MIN,
            123_456_789,
            -123_456_789,
            0x0100_0001,
            -0x0100_0001,
        ];
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.map(DATA, PAGE * 2, READ | WRITE).unwrap();
        mem.enable_execution_stats();
        for (code, double_src, is_cvtdq2pd, int_src, unaligned_err) in forms {
            mem.write(PC, &code).unwrap();
            let i = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE).decode();
            let ir = ScalarIr::lower(&i)
                .unwrap_or_else(|| panic!("packed FP/convert form must lower: {i:?} {code:02x?}"));
            assert!(ir.checked_segment());
            assert!(!ir.register_only());
            let dst = (ir.dst - XMM) as usize;
            let src_reg = if ir.src != MEMORY {
                Some((ir.src - XMM) as usize)
            } else {
                None
            };
            let is_cvtpd2ps = i.mnemonic() == M::Cvtpd2ps;
            for round in 0..4u32 {
                for mode in [0u32, 0x40, 0x8000, 0x8040] {
                    for masks in [0x1f80u32, 0x1f00, 0x0f80, 0] {
                        for seed in 0..4usize {
                            let mut a_bytes = [0u8; 16];
                            let mut b_bytes = [0u8; 16];
                            if double_src {
                                for lane in 0..2 {
                                    let av = doubles[(seed * 3 + lane * 5) % doubles.len()];
                                    let bv = doubles[(seed * 2 + lane * 7 + 1) % doubles.len()];
                                    a_bytes[lane * 8..lane * 8 + 8]
                                        .copy_from_slice(&av.to_le_bytes());
                                    b_bytes[lane * 8..lane * 8 + 8]
                                        .copy_from_slice(&bv.to_le_bytes());
                                }
                            } else if int_src {
                                a_bytes = [0xa5; 16];
                                for lane in 0..4 {
                                    let v = ints[(seed * 3 + lane * 2 + 1) % ints.len()];
                                    b_bytes[lane * 4..lane * 4 + 4]
                                        .copy_from_slice(&v.to_le_bytes());
                                }
                            } else {
                                for lane in 0..4 {
                                    let av = singles[(seed * 3 + lane * 2) % singles.len()];
                                    let bv = singles[(seed * 2 + lane * 3 + 1) % singles.len()];
                                    a_bytes[lane * 4..lane * 4 + 4]
                                        .copy_from_slice(&av.to_le_bytes());
                                    b_bytes[lane * 4..lane * 4 + 4]
                                        .copy_from_slice(&bv.to_le_bytes());
                                }
                            }
                            let mut cpu = Cpu64::new(PC, DATA + PAGE);
                            cpu.mxcsr = masks | mode | (round << 13);
                            cpu.rflags = 0xad7;
                            let addr = if is_cvtdq2pd {
                                DATA + PAGE - 8
                            } else {
                                DATA + PAGE - 16
                            };
                            cpu.regs[3] = addr;
                            cpu.xmm[dst] = a_bytes;
                            if let Some(sr) = src_reg {
                                if sr != dst {
                                    cpu.xmm[sr] = b_bytes;
                                }
                            }
                            mem.write(addr, &b_bytes[..if is_cvtdq2pd { 8 } else { 16 }])
                                .unwrap();
                            let before = cpu.clone();
                            let mut slow = cpu.clone();
                            let ref_res = slow.step_reference(&mut mem);
                            let ir_res = ir.step(&mut cpu, &mut mem);
                            assert_eq!(
                                ir_res.is_ok(),
                                ref_res.is_ok(),
                                "{i:?} seed={seed} mxcsr={:x}",
                                before.mxcsr
                            );
                            if let Err(e) = &ir_res {
                                assert!(
                                    ref_res.as_ref().unwrap_err().ends_with(e),
                                    "{i:?} ir={e:?} ref={:?}",
                                    ref_res.as_ref().unwrap_err()
                                );
                            }
                            assert_eq!(cpu, slow, "{i:?} seed={seed} mxcsr={:x}", before.mxcsr);
                            if is_cvtpd2ps && ir_res.is_ok() {
                                assert_eq!(&cpu.xmm[dst][8..], &[0u8; 8]);
                            }
                            // Verify host_fp scope matches exact reference when all masked.
                            if masks == 0x1f80 {
                                let mut hcpu = before.clone();
                                let scope = crate::simd::host::HostFpScope::enter(hcpu.mxcsr);
                                if crate::simd::host::active() != 0 {
                                    let hres = ir.step(&mut hcpu, &mut mem);
                                    scope.exit(&mut hcpu.mxcsr);
                                    assert!(hres.is_ok(), "{i:?} host_fp failed");
                                    assert_eq!(
                                        hcpu.xmm, slow.xmm,
                                        "{i:?} host_fp xmm seed={seed} mxcsr={:x}",
                                        before.mxcsr
                                    );
                                    assert_eq!(hcpu.rip, slow.rip);
                                    assert_eq!(hcpu.rflags, slow.rflags);
                                } else {
                                    scope.exit(&mut hcpu.mxcsr);
                                }
                            }
                        }
                    }
                }
            }
            // Memory operand alignment, unmapped page-end fault, and guard page.
            if i.op1_kind() == OpKind::Memory {
                let mut cpu = Cpu64::new(PC, 0);
                cpu.mxcsr = 0;
                cpu.xmm[dst] = [0x5a; 16];
                cpu.regs[3] = DATA + 3;
                mem.write(DATA + 3, &[1u8; 16]).unwrap();
                let before = cpu.clone();
                let mut slow = cpu.clone();
                let ir_res = ir.step(&mut cpu, &mut mem);
                let ref_res = slow.step_reference(&mut mem);
                assert_eq!(ir_res.is_ok(), ref_res.is_ok(), "{i:?} unaligned");
                if let Some(msg) = unaligned_err {
                    assert!(ir_res.unwrap_err().contains(msg), "{i:?}");
                    assert_eq!(cpu, before, "{i:?}");
                }
                assert_eq!(cpu, slow, "{i:?} unaligned");

                let mut cpu = Cpu64::new(PC, 0);
                cpu.mxcsr = 0;
                cpu.xmm[dst] = [0x5a; 16];
                cpu.regs[3] = DATA + PAGE * 2 - 1;
                let before = cpu.clone();
                let mut slow = cpu.clone();
                let ir_res = ir.step(&mut cpu, &mut mem);
                let ref_res = slow.step_reference(&mut mem);
                assert!(ir_res.is_err() && ref_res.is_err(), "{i:?}");
                assert_eq!(cpu, before);
                assert_eq!(cpu, slow);

                // Guard page check (must preserve MXCSR/XMM and report guard).
                let mut cpu = Cpu64::new(PC, 0);
                cpu.mxcsr = 0;
                cpu.xmm[dst] = [0x5a; 16];
                cpu.regs[3] = DATA + PAGE;
                mem.virtual_protect(DATA + PAGE, PAGE, 0x104).unwrap();
                let before = cpu.clone();
                assert!(ir.step(&mut cpu, &mut mem).unwrap_err().contains("guard"));
                assert_eq!(cpu, before);
                mem.virtual_protect(DATA + PAGE, PAGE, 0x04).unwrap();
            }
        }
        // Verify CheckedSegment::execute_mixed executes a packed FP + convert loop
        // with zero fallback steps in both exact and host_fp modes.
        let loop_code = [
            0x0f, 0x5b, 0xc1, // cvtdq2ps xmm0, xmm1
            0x0f, 0x59, 0xc2, // mulps xmm0, xmm2
            0x0f, 0x58, 0xc3, // addps xmm0, xmm3
            0x0f, 0x5c, 0xc2, // subps xmm0, xmm2
            0xf3, 0x0f, 0xe6, 0xe1, // cvtdq2pd xmm4, xmm1
            0x66, 0x0f, 0x5a, 0xe4, // cvtpd2ps xmm4, xmm4
            0x0f, 0x58, 0x03, // addps xmm0, [rbx]
            0x48, 0xff, 0xc8, // dec rax
        ];
        mem.write(PC, &loop_code).unwrap();
        let mem_vals: [f32; 4] = [1.5, -2.25, 3.0, 0.5];
        for (lane, v) in mem_vals.into_iter().enumerate() {
            mem.write_int(DATA + lane as u64 * 4, 4, v.to_bits() as u64)
                .unwrap();
        }
        for use_host_fp in [false, true] {
            let mut fm = Memory::default();
            fm.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
            fm.map(DATA, PAGE * 2, READ | WRITE).unwrap();
            fm.write(PC, &loop_code).unwrap();
            for (lane, v) in mem_vals.into_iter().enumerate() {
                fm.write_int(DATA + lane as u64 * 4, 4, v.to_bits() as u64)
                    .unwrap();
            }
            fm.enable_execution_stats();
            let mut fast = Cpu64::new(PC, 0);
            fast.regs[0] = 10;
            fast.regs[3] = DATA;
            for lane in 0..4i32 {
                fast.xmm[1][lane as usize * 4..lane as usize * 4 + 4]
                    .copy_from_slice(&(lane * 3 - 5).to_le_bytes());
                fast.xmm[2][lane as usize * 4..lane as usize * 4 + 4]
                    .copy_from_slice(&(lane as f32 + 1.25).to_le_bytes());
                fast.xmm[3][lane as usize * 4..lane as usize * 4 + 4]
                    .copy_from_slice(&(lane as f32 - 0.5).to_le_bytes());
            }
            let mut slow = fast.clone();
            // Warm the cache so step_bounded enters CheckedSegment::execute_mixed.
            fast.decode(&fm).unwrap();
            let scope = use_host_fp.then(|| crate::simd::host::HostFpScope::enter(fast.mxcsr));
            let res = fast.step_bounded(&mut fm, 8);
            if let Some(s) = scope {
                s.exit(&mut fast.mxcsr);
            }
            res.unwrap();
            assert_eq!(fast.work, 8);
            let stats_before_ref = fm.execution_stats().unwrap();
            assert_eq!(stats_before_ref.fallback_steps, 0);
            assert_eq!(stats_before_ref.ir_steps, 8);
            for _ in 0..8 {
                slow.step_reference(&mut fm).unwrap();
            }
            assert_eq!(fast.xmm, slow.xmm, "host_fp={use_host_fp}");
            assert_eq!(fast.regs, slow.regs);
            assert_eq!(fast.rip, slow.rip);
            assert_eq!(fast.rflags, slow.rflags);
        }
    }
}
