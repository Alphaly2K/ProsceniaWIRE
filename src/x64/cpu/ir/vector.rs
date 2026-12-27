//! Legacy, non-FP SSE only. Compute every source before committing the single
//! checked store/GPR/XMM destination. FLAGS, MXCSR and x87 remain untouched.
use super::*;

pub(super) const XMM: u8 = 32;
pub(super) const MOVE: u8 = VECTOR_FIRST;
pub(super) const SCALAR_MOVE: u8 = MOVE + 1;
pub(super) const TRANSFER: u8 = MOVE + 2;
pub(super) const VAND: u8 = MOVE + 3;
const VANDN: u8 = MOVE + 4;
pub(super) const VOR: u8 = MOVE + 5;
pub(super) const VXOR: u8 = MOVE + 6;
const PADD: u8 = MOVE + 7;
const PSUB: u8 = MOVE + 8;
const EQUAL: u8 = MOVE + 9;
const GREATER: u8 = MOVE + 10;
const SHUFFLE: u8 = MOVE + 11;
pub(super) const ALIGNED: u8 = 1;
pub(super) const PRESERVE_HIGH: u8 = 2;

pub(super) fn supports(m: M) -> bool {
    matches!(
        m,
        M::Movups
            | M::Movaps
            | M::Movupd
            | M::Movapd
            | M::Movdqu
            | M::Movdqa
            | M::Movss
            | M::Movsd
            | M::Movd
            | M::Movq
            | M::Pand
            | M::Andps
            | M::Andpd
            | M::Pandn
            | M::Andnps
            | M::Andnpd
            | M::Por
            | M::Orps
            | M::Orpd
            | M::Pxor
            | M::Xorps
            | M::Xorpd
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
            | M::Pcmpgtb
            | M::Pcmpgtw
            | M::Pcmpgtd
            | M::Pshufd
            | M::Shufps
    )
}

pub(super) fn lower(i: &Instruction, mut ir: ScalarIr) -> Option<ScalarIr> {
    if i.has_lock_prefix() || i.has_rep_prefix() || i.has_repne_prefix() {
        return None;
    }
    let m = i.mnemonic();
    let op = match m {
        M::Movups | M::Movaps | M::Movupd | M::Movapd | M::Movdqu | M::Movdqa => MOVE,
        M::Movss | M::Movsd => SCALAR_MOVE,
        M::Movd | M::Movq => TRANSFER,
        M::Pand | M::Andps | M::Andpd => VAND,
        M::Pandn | M::Andnps | M::Andnpd => VANDN,
        M::Por | M::Orps | M::Orpd => VOR,
        M::Pxor | M::Xorps | M::Xorpd => VXOR,
        M::Paddb | M::Paddw | M::Paddd | M::Paddq => PADD,
        M::Psubb | M::Psubw | M::Psubd | M::Psubq => PSUB,
        M::Pcmpeqb | M::Pcmpeqw | M::Pcmpeqd => EQUAL,
        M::Pcmpgtb | M::Pcmpgtw | M::Pcmpgtd => GREATER,
        M::Pshufd | M::Shufps => SHUFFLE,
        _ => return None,
    };
    ir.dst = ir.vector_operand(i, 0)?;
    ir.src = ir.vector_operand(i, 1)?;
    let vector = |r| (XMM..XMM + 16).contains(&r);
    if op == TRANSFER {
        if !vector(ir.dst) && !vector(ir.src) {
            return None;
        }
        // MOVD/Q never have two memory operands or a scalar constant source.
        if ir.dst == CONSTANT || ir.src == CONSTANT {
            return None;
        }
    } else if op <= SCALAR_MOVE {
        if !(vector(ir.dst) || ir.dst == MEMORY)
            || !(vector(ir.src) || ir.src == MEMORY)
            || ir.dst == MEMORY && ir.src == MEMORY
        {
            return None;
        }
    } else if !vector(ir.dst) || !(vector(ir.src) || ir.src == MEMORY) {
        return None;
    }
    if op == SHUFFLE {
        if i.op_count() != 3 || i.op2_kind() != OpKind::Immediate8 {
            return None;
        }
        ir.immediate = u64::from(i.immediate8());
        ir.opcode = (SHUFFLE << 2) | u8::from(m == M::Shufps);
    } else {
        let bits = match m {
            M::Paddb | M::Psubb | M::Pcmpeqb | M::Pcmpgtb => 8,
            M::Paddw | M::Psubw | M::Pcmpeqw | M::Pcmpgtw => 16,
            M::Paddd | M::Psubd | M::Pcmpeqd | M::Pcmpgtd | M::Movd | M::Movss => 32,
            _ => 64,
        };
        ir.opcode = (op << 2) | ScalarIr::type_code(bits)?;
    }
    if matches!(m, M::Movaps | M::Movapd | M::Movdqa) || op > TRANSFER {
        ir.aux |= ALIGNED;
    }
    if op == SCALAR_MOVE && vector(ir.dst) && vector(ir.src) {
        ir.aux |= PRESERVE_HIGH;
    }
    if ir.register_safe() {
        ir.addressing |= REGISTER_ONLY;
    }
    ir.addressing |= CHECKED_SEGMENT;
    Some(ir)
}
pub(super) fn memory_size(ir: &ScalarIr) -> usize {
    if matches!(ir.opcode >> 2, SCALAR_MOVE | TRANSFER) {
        1usize << (ir.opcode & 3)
    } else {
        16
    }
}

impl ScalarIr {
    pub(super) fn vector_operand(&mut self, i: &Instruction, op: u32) -> Option<u8> {
        if i.op_kind(op) == OpKind::Register && (R::XMM0..=R::XMM15).contains(&i.op_register(op)) {
            Some(XMM + (i.op_register(op) as u32 - R::XMM0 as u32) as u8)
        } else {
            self.operand(i, op)
        }
    }

    pub(super) fn vector_read_typed<const SIZE: usize>(
        &self,
        cpu: &Cpu64,
        r: u8,
        mem: &impl IrMemory,
    ) -> Result<[u8; 16], String> {
        let mut value = [0; 16];
        if r == MEMORY {
            mem.read_bytes(self.address(cpu), &mut value[..SIZE])?;
        } else if r >= XMM {
            value[..SIZE].copy_from_slice(&cpu.xmm[(r - XMM) as usize][..SIZE]);
        } else {
            value[..SIZE]
                .copy_from_slice(&self.read(cpu, r, (SIZE * 8) as u32, mem)?.to_le_bytes()[..SIZE]);
        }
        Ok(value)
    }

    // Shuffles are outlined entirely: the inlined PADD/PSUB/MOVE dispatch below
    // keeps its original body (plus one opcode compare) and code layout.
    #[inline(never)]
    fn execute_shuffle(&self, cpu: &mut Cpu64, mem: &mut impl IrMemory) -> Result<(), String> {
        if self.src == MEMORY && !self.address(cpu).is_multiple_of(16) {
            return Err("unaligned AMD64 vector shuffle access".into());
        }
        let b = self.vector_read_typed::<16>(cpu, self.src, mem)?;
        let shufps = self.opcode & 1 != 0;
        let dst = (self.dst - XMM) as usize;
        let a = if shufps { cpu.xmm[dst] } else { b };
        let imm = self.immediate as usize;
        let mut value = [0u8; 16];
        for n in 0..4 {
            let source = if shufps && n < 2 { &a } else { &b };
            let selected = (imm >> (n * 2)) & 3;
            value[n * 4..n * 4 + 4].copy_from_slice(&source[selected * 4..selected * 4 + 4]);
        }
        cpu.xmm[dst] = value;
        Ok(())
    }

    #[inline(never)]
    pub(super) fn execute_vector_checked(
        &self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
    ) -> Result<(), String> {
        self.execute_vector(cpu, mem)
    }
    #[inline(always)]
    pub(super) fn execute_vector(
        &self,
        cpu: &mut Cpu64,
        mem: &mut impl IrMemory,
    ) -> Result<(), String> {
        let op = self.opcode >> 2;
        if op == SHUFFLE {
            return self.execute_shuffle(cpu, mem);
        }
        let width = 1usize << (self.opcode & 3);
        if self.aux & ALIGNED != 0
            && (self.dst == MEMORY || self.src == MEMORY)
            && !self.address(cpu).is_multiple_of(16)
        {
            return Err(if op == MOVE {
                "unaligned AMD64 aligned vector access"
            } else if op >= PADD {
                "unaligned AMD64 packed integer access"
            } else {
                "unaligned AMD64 legacy vector ALU access"
            }
            .into());
        }
        let size = if matches!(op, SCALAR_MOVE | TRANSFER) {
            width
        } else {
            16
        };
        let b = match size {
            4 => self.vector_read_typed::<4>(cpu, self.src, mem)?,
            8 => self.vector_read_typed::<8>(cpu, self.src, mem)?,
            16 => self.vector_read_typed::<16>(cpu, self.src, mem)?,
            _ => unreachable!(),
        };
        let value = match op {
            MOVE | TRANSFER => b,
            SCALAR_MOVE => {
                let mut value = b;
                if self.aux & PRESERVE_HIGH != 0 {
                    let old = &cpu.xmm[(self.dst - XMM) as usize];
                    if size == 4 {
                        value[4..].copy_from_slice(&old[4..]);
                    } else {
                        value[8..].copy_from_slice(&old[8..]);
                    }
                }
                value
            }
            VAND | VANDN | VOR | VXOR => {
                let a = cpu.xmm[(self.dst - XMM) as usize];
                std::array::from_fn(|n| match op {
                    VAND => a[n] & b[n],
                    VANDN => !a[n] & b[n],
                    VOR => a[n] | b[n],
                    _ => a[n] ^ b[n],
                })
            }
            PADD => crate::simd::packed::<0>(cpu.xmm[(self.dst - XMM) as usize], b, width),
            PSUB => crate::simd::packed::<1>(cpu.xmm[(self.dst - XMM) as usize], b, width),
            EQUAL => crate::simd::packed::<2>(cpu.xmm[(self.dst - XMM) as usize], b, width),
            GREATER => crate::simd::packed::<3>(cpu.xmm[(self.dst - XMM) as usize], b, width),
            _ => unreachable!(),
        };
        // This is the only write and the last fallible action.
        if self.dst == MEMORY {
            mem.write_bytes(self.address(cpu), &value[..size])?;
        } else if self.dst >= XMM {
            cpu.xmm[(self.dst - XMM) as usize] = value;
        } else {
            self.write(
                cpu,
                u64::from_le_bytes(value[..8].try_into().unwrap()),
                (width * 8) as u32,
                mem,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, PAGE, READ, WRITE};
    use iced_x86::{Decoder, DecoderOptions};

    #[test]
    fn shuffle_descriptors_match_reference_for_all_selectors_aliasing_and_faults() {
        const PC: u64 = 0x140000000;
        const DATA: u64 = 0x200000000;
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.map(DATA, PAGE * 2, READ | WRITE).unwrap();
        mem.enable_execution_stats();
        let src_bytes: [u8; 16] =
            std::array::from_fn(|n| (n as u8).wrapping_mul(17).wrapping_add(3));
        let dst_bytes: [u8; 16] =
            std::array::from_fn(|n| (n as u8).wrapping_mul(29).wrapping_add(7));
        mem.write(DATA, &src_bytes).unwrap();
        // Pshufd / Shufps: reg-reg, aliased (dst==src), high XMM, reg-mem.
        let prefixes: &[(&[u8], bool, bool)] = &[
            (&[0x66, 0x0f, 0x70, 0xc1], false, false),
            (&[0x66, 0x0f, 0x70, 0xc0], false, true),
            (&[0x66, 0x45, 0x0f, 0x70, 0xc1], false, false),
            (&[0x66, 0x0f, 0x70, 0x03], true, false),
            (&[0x0f, 0xc6, 0xc1], false, false),
            (&[0x0f, 0xc6, 0xc0], false, true),
            (&[0x45, 0x0f, 0xc6, 0xc1], false, false),
            (&[0x0f, 0xc6, 0x03], true, false),
        ];
        for &(head, is_mem, aliased) in prefixes {
            for imm in 0..=255u8 {
                let mut code = head.to_vec();
                code.push(imm);
                mem.write(PC, &code).unwrap();
                let i = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE).decode();
                let ir = ScalarIr::lower(&i).expect("shuffle form must lower");
                assert!(ir.checked_segment());
                assert_eq!(ir.register_only(), !is_mem);
                let dst = (ir.dst - XMM) as usize;
                let mut cpu = Cpu64::new(PC, DATA + PAGE);
                cpu.rflags = 0xad7;
                cpu.mxcsr = 0x1f80;
                cpu.regs[3] = DATA;
                cpu.xmm[dst] = dst_bytes;
                if !is_mem && !aliased {
                    cpu.xmm[(ir.src - XMM) as usize] = src_bytes;
                }
                let mut slow = cpu.clone();
                ir.step(&mut cpu, &mut mem).unwrap();
                slow.step_reference(&mut mem).unwrap();
                assert_eq!(cpu, slow, "{i:?} imm={imm:#x}");
            }
            if is_mem {
                let mut code = head.to_vec();
                code.push(0x39);
                mem.write(PC, &code).unwrap();
                let i = Decoder::with_ip(64, &code, PC, DecoderOptions::NONE).decode();
                let ir = ScalarIr::lower(&i).unwrap();
                let dst = (ir.dst - XMM) as usize;
                // Unaligned m128 fault
                let mut cpu = Cpu64::new(PC, 0);
                cpu.xmm[dst] = dst_bytes;
                cpu.regs[3] = DATA + 4;
                let before = cpu.clone();
                let mut slow = cpu.clone();
                let ir_res = ir.step(&mut cpu, &mut mem);
                let ref_res = slow.step_reference(&mut mem);
                assert!(ir_res.is_err() && ref_res.is_err());
                assert!(
                    ir_res
                        .unwrap_err()
                        .contains("unaligned AMD64 vector shuffle access"),
                    "{i:?}"
                );
                assert_eq!(cpu, before);
                assert_eq!(cpu, slow);
                // Guard page fault
                cpu.regs[3] = DATA + PAGE;
                mem.virtual_protect(DATA + PAGE, PAGE, 0x104).unwrap();
                let before = cpu.clone();
                assert!(ir.step(&mut cpu, &mut mem).unwrap_err().contains("guard"));
                assert_eq!(cpu, before);
                mem.virtual_protect(DATA + PAGE, PAGE, 0x04).unwrap();
            }
        }
        // Verify RegisterSegment mixed execution covers Pshufd and Shufps with 0 fallbacks.
        let seg = [
            0x66, 0x0f, 0x70, 0xc1, 0x39, // pshufd xmm0, xmm1, 0x39
            0x0f, 0xc6, 0xc2, 0xe4, // shufps xmm0, xmm2, 0xe4
            0x66, 0x0f, 0xef, 0xc3, // pxor xmm0, xmm3
            0x48, 0xff, 0xc8, // dec rax
        ];
        mem.write(PC, &seg).unwrap();
        let mut fm = Memory::default();
        fm.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        fm.write(PC, &seg).unwrap();
        fm.enable_execution_stats();
        let mut fast = Cpu64::new(PC, 0);
        fast.regs[0] = 5;
        fast.xmm[1] = src_bytes;
        fast.xmm[2] = dst_bytes;
        fast.xmm[3] = [0x5a; 16];
        let mut slow = fast.clone();
        // Warm the cache so step_bounded enters RegisterSegment::execute_mixed.
        fast.decode(&fm).unwrap();
        fast.step_bounded(&mut fm, 4).unwrap();
        assert_eq!(fast.work, 4);
        let stats_before_ref = fm.execution_stats().unwrap();
        assert_eq!(stats_before_ref.fallback_steps, 0);
        assert_eq!(stats_before_ref.ir_steps, 4);
        for _ in 0..4 {
            slow.step_reference(&mut fm).unwrap();
        }
        assert_eq!(fast, slow);
    }
}
