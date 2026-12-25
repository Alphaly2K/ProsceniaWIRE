//! Lowered VEX AVX1/AVX2 execution IR using opcode slots 54..=62 (slot 63 remains free).
//! Covers all non-flag-writing VEX instructions used by Unity Burst DLLs (~96.4% of VEX ops);
//! flag-writing ops (`vtest*`, `vucomi*`) and `vldmxcsr`/`vstmxcsr` remain in `cpu/avx.rs`.
//! Reuses pure lane helpers from `super::super::avx` and zeroes `ymm_hi` on every
//! VEX-128 register write per Intel SDM Vol. 1 Section 14.3.
use super::super::avx::{
    cmp_f32, cmp_f64, f32_at, f64_at, is_ymm, pshufd_128, round_f32, round_f32_mxcsr, round_f64,
    round_f64_mxcsr, set_f32_at, set_f64_at, set_u32_at, set_u64_at, shuffle_pd, shuffle_ps,
    u32_at, u64_at, vec_idx, x86_max_f32, x86_max_f64, x86_min_f32, x86_min_f64,
};
use super::*;

pub(super) const FIRST: u8 = 54;
const AVX_MOVE: u8 = FIRST; // 54
const AVX_FP_BIN: u8 = FIRST + 1; // 55
const AVX_INT_BIN: u8 = FIRST + 2; // 56
const AVX_SHUF: u8 = FIRST + 3; // 57
const AVX_EXT_INS: u8 = FIRST + 4; // 58
const AVX_SCALAR_MOV: u8 = FIRST + 5; // 59
const AVX_PACK_PERM: u8 = FIRST + 6; // 60
const AVX_SHIFT: u8 = FIRST + 7; // 61
const AVX_CMP_CVT: u8 = FIRST + 8; // 62

/// Packed into `ScalarIr::addressing` bit 4 (disjoint from scale, ADDRESS32, GS, CHECKED_SEGMENT, REGISTER_ONLY).
const SRC2_MEM: u8 = 16;

pub(super) fn supports(m: M) -> bool {
    matches!(
        m,
        M::Vmovaps
            | M::Vmovups
            | M::Vmovapd
            | M::Vmovupd
            | M::Vmovdqa
            | M::Vmovdqu
            | M::Vmovntdq
            | M::Vmovss
            | M::Vmovsd
            | M::Vmovd
            | M::Vmovq
            | M::Vmovlps
            | M::Vmovlpd
            | M::Vmovhps
            | M::Vmovhpd
            | M::Vmovlhps
            | M::Vmovhlps
            | M::Vaddps
            | M::Vsubps
            | M::Vmulps
            | M::Vdivps
            | M::Vminps
            | M::Vmaxps
            | M::Vsqrtps
            | M::Vhaddps
            | M::Vaddpd
            | M::Vsubpd
            | M::Vmulpd
            | M::Vdivpd
            | M::Vminpd
            | M::Vmaxpd
            | M::Vsqrtpd
            | M::Vaddss
            | M::Vsubss
            | M::Vmulss
            | M::Vdivss
            | M::Vminss
            | M::Vmaxss
            | M::Vsqrtss
            | M::Vaddsd
            | M::Vsubsd
            | M::Vmulsd
            | M::Vdivsd
            | M::Vminsd
            | M::Vmaxsd
            | M::Vsqrtsd
            | M::Vxorps
            | M::Vxorpd
            | M::Vpxor
            | M::Vandps
            | M::Vandpd
            | M::Vpand
            | M::Vandnps
            | M::Vandnpd
            | M::Vpandn
            | M::Vorps
            | M::Vorpd
            | M::Vpor
            | M::Vpaddb
            | M::Vpaddw
            | M::Vpaddd
            | M::Vpaddq
            | M::Vpsubb
            | M::Vpsubw
            | M::Vpsubd
            | M::Vpsubq
            | M::Vpmuludq
            | M::Vpcmpeqb
            | M::Vpcmpeqw
            | M::Vpcmpeqd
            | M::Vpcmpeqq
            | M::Vpcmpgtd
            | M::Vmovshdup
            | M::Vmovsldup
            | M::Vmovddup
            | M::Vpshufd
            | M::Vshufps
            | M::Vshufpd
            | M::Vbroadcastss
            | M::Vbroadcastsd
            | M::Vpbroadcastb
            | M::Vpbroadcastw
            | M::Vpbroadcastd
            | M::Vpbroadcastq
            | M::Vextracti128
            | M::Vextractf128
            | M::Vinserti128
            | M::Vinsertf128
            | M::Vzeroupper
            | M::Vpinsrd
            | M::Vpextrb
            | M::Vpextrw
            | M::Vpextrd
            | M::Vpextrq
            | M::Vextractps
            | M::Vinsertps
            | M::Vblendps
            | M::Vblendpd
            | M::Vpblendd
            | M::Vblendvps
            | M::Vblendvpd
            | M::Vunpcklps
            | M::Vunpckhps
            | M::Vunpcklpd
            | M::Vunpckhpd
            | M::Vpunpcklqdq
            | M::Vpunpckhqdq
            | M::Vpunpckldq
            | M::Vpunpckhdq
            | M::Vpackssdw
            | M::Vpacksswb
            | M::Vpmovsxbd
            | M::Vpmovsxdq
            | M::Vpermilps
            | M::Vpermd
            | M::Vpsrlq
            | M::Vpsllq
            | M::Vpsrld
            | M::Vpslld
            | M::Vpsrad
            | M::Vpsrldq
            | M::Vpslldq
            | M::Vcmpps
            | M::Vcmpss
            | M::Vcmppd
            | M::Vcmpsd
            | M::Vcvttps2dq
            | M::Vcvtps2dq
            | M::Vcvtdq2ps
            | M::Vcvtdq2pd
            | M::Vcvttpd2dq
            | M::Vcvtpd2dq
            | M::Vcvttss2si
            | M::Vcvtss2si
            | M::Vcvtsi2ss
            | M::Vcvttsd2si
            | M::Vcvtsd2si
            | M::Vcvtsi2sd
            | M::Vcvtps2pd
            | M::Vcvtpd2ps
            | M::Vcvtss2sd
            | M::Vcvtsd2ss
            | M::Vroundss
            | M::Vroundsd
            | M::Vmovmskps
            | M::Vmovmskpd
            | M::Vpmovmskb
    )
}

#[inline(always)]
pub(super) fn is_register_only(ir: &ScalarIr) -> bool {
    ir.dst != MEMORY && ir.src != MEMORY && (ir.addressing & SRC2_MEM) == 0
}

#[inline(always)]
pub(super) fn has_memory(ir: &ScalarIr) -> bool {
    ir.dst == MEMORY || ir.src == MEMORY || (ir.addressing & SRC2_MEM) != 0
}

pub(super) fn memory_size(ir: &ScalarIr) -> usize {
    match ir.opcode >> 2 {
        AVX_MOVE => {
            if (ir.opcode & 1) != 0 {
                32
            } else {
                16
            }
        }
        AVX_EXT_INS if ir.aux == 0 => 16,
        AVX_SCALAR_MOV => match ir.aux {
            0 | 4 => 4,          // vmovss store, vmovd store
            1 | 6 | 7 | 8 => 8,  // vmovsd store, vmovq store, vmovlps/lpd/hps/hpd store
            _ => 0,
        },
        AVX_PACK_PERM => match ir.aux {
            1 => 1,     // vpextrb store
            2 => 2,     // vpextrw store
            3 => 4,     // vpextrd/vextractps store
            4 => 8,     // vpextrq store
            _ => 0,
        },
        _ => 0,
    }
}

fn any_ymm(i: &Instruction) -> bool {
    for op in 0..i.op_count() {
        if i.op_kind(op) == OpKind::Register && is_ymm(i.op_register(op)) {
            return true;
        }
    }
    false
}

fn encode_src2(ir: &mut ScalarIr, i: &Instruction, op: u32) -> Option<()> {
    match i.op_kind(op) {
        OpKind::Register => {
            let (idx, _) = vec_idx(i.op_register(op)).ok()?;
            ir.base = idx as u8;
            Some(())
        }
        OpKind::Memory => {
            if ir.operand(i, op)? != MEMORY {
                return None;
            }
            ir.addressing |= SRC2_MEM;
            Some(())
        }
        _ => None,
    }
}

fn encode_gpr_or_mem(ir: &mut ScalarIr, i: &Instruction, op: u32) -> Option<(u8, bool)> {
    match i.op_kind(op) {
        OpKind::Register => {
            let (idx, bits, shift) = reg(i.op_register(op)).ok()?;
            if shift != 0 {
                return None;
            }
            Some((idx as u8, bits == 64))
        }
        OpKind::Memory => {
            let v = ir.operand(i, op)?;
            Some((v, i.memory_size().size() == 8))
        }
        _ => None,
    }
}

fn encode_src1_or_mem(ir: &mut ScalarIr, i: &Instruction, op: u32) -> Option<u8> {
    match i.op_kind(op) {
        OpKind::Register => {
            let (idx, _) = vec_idx(i.op_register(op)).ok()?;
            Some(idx as u8)
        }
        OpKind::Memory => ir.operand(i, op),
        _ => None,
    }
}

#[inline]
fn is_xmm_reg(r: R) -> bool {
    (R::XMM0..=R::XMM15).contains(&r)
}

pub(super) fn lower(i: &Instruction, mut ir: ScalarIr) -> Option<ScalarIr> {
    if i.has_lock_prefix() || i.has_rep_prefix() || i.has_repne_prefix() {
        return None;
    }
    let m = i.mnemonic();
    let wide = any_ymm(i);
    match m {
        M::Vzeroupper => {
            ir.opcode = AVX_EXT_INS << 2;
            ir.dst = 0;
            ir.src = 0;
            ir.aux = 2;
        }
        M::Vmovaps | M::Vmovups | M::Vmovapd | M::Vmovupd | M::Vmovdqa | M::Vmovdqu | M::Vmovntdq => {
            if i.op_count() != 2 {
                return None;
            }
            ir.dst = encode_src1_or_mem(&mut ir, i, 0)?;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            if ir.dst == MEMORY && ir.src == MEMORY {
                return None;
            }
            ir.opcode = (AVX_MOVE << 2) | u8::from(wide);
            ir.aux = 0;
        }
        M::Vmovss | M::Vmovsd => {
            let is_sd = m == M::Vmovsd;
            if i.op_count() == 3 {
                if i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                    return None;
                }
                ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                encode_src2(&mut ir, i, 2)?;
                ir.aux = if is_sd { 3 } else { 2 };
            } else if i.op_count() == 2 {
                ir.dst = encode_src1_or_mem(&mut ir, i, 0)?;
                ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
                if ir.dst == MEMORY && ir.src == MEMORY {
                    return None;
                }
                ir.aux = if is_sd { 1 } else { 0 };
            } else {
                return None;
            }
            ir.opcode = AVX_SCALAR_MOV << 2;
        }
        M::Vmovd => {
            if i.op_count() != 2 {
                return None;
            }
            if i.op0_kind() == OpKind::Register && is_xmm_reg(i.op0_register()) {
                ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
                ir.src = encode_gpr_or_mem(&mut ir, i, 1)?.0;
                ir.aux = 5; // xmm <- r32/m32
            } else {
                ir.dst = encode_gpr_or_mem(&mut ir, i, 0)?.0;
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                ir.aux = 4; // r32/m32 <- xmm
            }
            ir.opcode = AVX_SCALAR_MOV << 2;
        }
        M::Vmovq => {
            if i.op_count() != 2 {
                return None;
            }
            if i.op0_kind() == OpKind::Register && is_xmm_reg(i.op0_register()) {
                ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
                if i.op1_kind() == OpKind::Register && is_xmm_reg(i.op1_register()) {
                    ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                    ir.aux = 1; // low 8B copy + zero upper 24B (same as vmovsd xmm, xmm)
                } else {
                    ir.src = encode_gpr_or_mem(&mut ir, i, 1)?.0;
                    ir.aux = 7; // xmm <- r64/m64
                }
            } else {
                ir.dst = encode_gpr_or_mem(&mut ir, i, 0)?.0;
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                ir.aux = 6; // r64/m64 <- xmm
            }
            ir.opcode = AVX_SCALAR_MOV << 2;
        }
        M::Vmovlps | M::Vmovlpd | M::Vmovhps | M::Vmovhpd => {
            let hi = matches!(m, M::Vmovhps | M::Vmovhpd);
            if i.op_count() == 2 && i.op0_kind() == OpKind::Memory && i.op1_kind() == OpKind::Register {
                ir.dst = ir.operand(i, 0)?;
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                ir.aux = if hi { 8 } else { 6 }; // store hi/lo 8B
            } else if i.op_count() == 3 && i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register {
                ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                encode_src2(&mut ir, i, 2)?;
                ir.aux = if hi { 10 } else { 9 }; // merge lo 8B of src2 into hi/lo half of src1
            } else {
                return None;
            }
            ir.opcode = AVX_SCALAR_MOV << 2;
        }
        M::Vmovlhps | M::Vmovhlps => {
            if i.op_count() != 3
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op2_kind() != OpKind::Register
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            ir.base = vec_idx(i.op2_register()).ok()?.0 as u8;
            ir.aux = if m == M::Vmovlhps { 11 } else { 12 };
            ir.opcode = AVX_SCALAR_MOV << 2;
        }
        M::Vaddps
        | M::Vsubps
        | M::Vmulps
        | M::Vdivps
        | M::Vminps
        | M::Vmaxps
        | M::Vaddpd
        | M::Vsubpd
        | M::Vmulpd
        | M::Vdivpd
        | M::Vminpd
        | M::Vmaxpd
        | M::Vaddss
        | M::Vsubss
        | M::Vmulss
        | M::Vdivss
        | M::Vminss
        | M::Vmaxss
        | M::Vsqrtss
        | M::Vaddsd
        | M::Vsubsd
        | M::Vmulsd
        | M::Vdivsd
        | M::Vminsd
        | M::Vmaxsd
        | M::Vsqrtsd
        | M::Vhaddps => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.aux = match m {
                M::Vaddps => 0,
                M::Vsubps => 1,
                M::Vmulps => 2,
                M::Vdivps => 3,
                M::Vminps => 4,
                M::Vmaxps => 5,
                M::Vaddpd => 8,
                M::Vsubpd => 9,
                M::Vmulpd => 10,
                M::Vdivpd => 11,
                M::Vminpd => 12,
                M::Vmaxpd => 13,
                M::Vaddss => 16,
                M::Vsubss => 17,
                M::Vmulss => 18,
                M::Vdivss => 19,
                M::Vminss => 20,
                M::Vmaxss => 21,
                M::Vsqrtss => 22,
                M::Vaddsd => 24,
                M::Vsubsd => 25,
                M::Vmulsd => 26,
                M::Vdivsd => 27,
                M::Vminsd => 28,
                M::Vmaxsd => 29,
                M::Vsqrtsd => 30,
                M::Vhaddps => 34,
                _ => unreachable!(),
            };
            let is_scalar = matches!(ir.aux, 16..=30);
            ir.opcode = (AVX_FP_BIN << 2) | u8::from(wide && !is_scalar);
        }
        M::Vsqrtps | M::Vsqrtpd => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.aux = if m == M::Vsqrtps { 32 } else { 33 };
            ir.opcode = (AVX_FP_BIN << 2) | u8::from(wide);
        }
        M::Vxorps
        | M::Vxorpd
        | M::Vpxor
        | M::Vandps
        | M::Vandpd
        | M::Vpand
        | M::Vandnps
        | M::Vandnpd
        | M::Vpandn
        | M::Vorps
        | M::Vorpd
        | M::Vpor
        | M::Vpaddb
        | M::Vpaddw
        | M::Vpaddd
        | M::Vpaddq
        | M::Vpsubb
        | M::Vpsubw
        | M::Vpsubd
        | M::Vpsubq
        | M::Vpmuludq
        | M::Vpcmpeqb
        | M::Vpcmpeqw
        | M::Vpcmpeqd
        | M::Vpcmpeqq
        | M::Vpcmpgtd => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.aux = match m {
                M::Vxorps | M::Vxorpd | M::Vpxor => 0,
                M::Vandps | M::Vandpd | M::Vpand => 1,
                M::Vandnps | M::Vandnpd | M::Vpandn => 2,
                M::Vorps | M::Vorpd | M::Vpor => 3,
                M::Vpaddb => 4,
                M::Vpsubb => 5,
                M::Vpaddw => 6,
                M::Vpsubw => 7,
                M::Vpaddd => 8,
                M::Vpsubd => 9,
                M::Vpaddq => 10,
                M::Vpsubq => 11,
                M::Vpmuludq => 12,
                M::Vpcmpeqb => 13,
                M::Vpcmpeqw => 14,
                M::Vpcmpeqd => 15,
                M::Vpcmpeqq => 16,
                M::Vpcmpgtd => 17,
                _ => unreachable!(),
            };
            ir.opcode = (AVX_INT_BIN << 2) | u8::from(wide);
        }
        M::Vmovshdup
        | M::Vmovsldup
        | M::Vmovddup
        | M::Vbroadcastss
        | M::Vbroadcastsd
        | M::Vpbroadcastb
        | M::Vpbroadcastw
        | M::Vpbroadcastd
        | M::Vpbroadcastq => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.aux = match m {
                M::Vmovshdup => 0,
                M::Vmovsldup => 1,
                M::Vmovddup => 2,
                M::Vbroadcastss | M::Vpbroadcastd => 6,
                M::Vbroadcastsd | M::Vpbroadcastq => 7,
                M::Vpbroadcastb => 8,
                M::Vpbroadcastw => 9,
                _ => unreachable!(),
            };
            ir.opcode = (AVX_SHUF << 2) | u8::from(wide);
        }
        M::Vpshufd => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op2_kind() != OpKind::Immediate8 {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = 3;
            ir.opcode = (AVX_SHUF << 2) | u8::from(wide);
        }
        M::Vshufps | M::Vshufpd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = if m == M::Vshufps { 4 } else { 5 };
            ir.opcode = (AVX_SHUF << 2) | u8::from(wide);
        }
        M::Vextracti128 | M::Vextractf128 => {
            if i.op_count() != 3 || i.op1_kind() != OpKind::Register || i.op2_kind() != OpKind::Immediate8 {
                return None;
            }
            ir.dst = encode_src1_or_mem(&mut ir, i, 0)?;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            ir.immediate = u64::from(i.immediate8() & 1);
            ir.aux = 0;
            ir.opcode = AVX_EXT_INS << 2;
        }
        M::Vinserti128 | M::Vinsertf128 => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8() & 1);
            ir.aux = 1;
            ir.opcode = (AVX_EXT_INS << 2) | 1;
        }
        M::Vpinsrd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            if i.op2_kind() == OpKind::Memory {
                ir.operand(i, 2)?;
                ir.addressing |= SRC2_MEM;
            } else {
                ir.base = encode_gpr_or_mem(&mut ir, i, 2)?.0;
            }
            ir.immediate = u64::from(i.immediate8() & 3);
            ir.aux = 0;
            ir.opcode = AVX_PACK_PERM << 2;
        }
        M::Vpextrb | M::Vpextrw | M::Vpextrd | M::Vextractps | M::Vpextrq => {
            if i.op_count() != 3 || i.op1_kind() != OpKind::Register || i.op2_kind() != OpKind::Immediate8 {
                return None;
            }
            ir.dst = encode_gpr_or_mem(&mut ir, i, 0)?.0;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = match m {
                M::Vpextrb => 1,
                M::Vpextrw => 2,
                M::Vpextrd | M::Vextractps => 3,
                _ => 4,
            };
            ir.opcode = AVX_PACK_PERM << 2;
        }
        M::Vinsertps => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = 5;
            ir.opcode = AVX_PACK_PERM << 2;
        }
        M::Vblendps | M::Vpblendd | M::Vblendpd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = if m == M::Vblendpd { 7 } else { 6 };
            ir.opcode = (AVX_PACK_PERM << 2) | u8::from(wide);
        }
        M::Vblendvps | M::Vblendvpd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Register
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = vec_idx(i.op3_register()).ok()?.0 as u64;
            ir.aux = if m == M::Vblendvps { 8 } else { 9 };
            ir.opcode = (AVX_PACK_PERM << 2) | u8::from(wide);
        }
        M::Vunpcklps
        | M::Vunpckhps
        | M::Vpunpckldq
        | M::Vpunpckhdq
        | M::Vunpcklpd
        | M::Vunpckhpd
        | M::Vpunpcklqdq
        | M::Vpunpckhqdq
        | M::Vpackssdw
        | M::Vpacksswb
        | M::Vpermd => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.aux = match m {
                M::Vunpcklps | M::Vpunpckldq => 10,
                M::Vunpckhps | M::Vpunpckhdq => 11,
                M::Vunpcklpd | M::Vpunpcklqdq => 12,
                M::Vunpckhpd | M::Vpunpckhqdq => 13,
                M::Vpackssdw => 14,
                M::Vpacksswb => 15,
                _ => 19, // vpermd (always wide)
            };
            ir.opcode = (AVX_PACK_PERM << 2) | u8::from(wide || m == M::Vpermd);
        }
        M::Vpmovsxbd | M::Vpmovsxdq => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.aux = if m == M::Vpmovsxbd { 16 } else { 17 };
            ir.opcode = (AVX_PACK_PERM << 2) | u8::from(wide);
        }
        M::Vpermilps => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            if i.op2_kind() == OpKind::Immediate8 {
                ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
                ir.immediate = u64::from(i.immediate8());
                ir.aux = 3; // identical to vpshufd
                ir.opcode = (AVX_SHUF << 2) | u8::from(wide);
            } else if i.op1_kind() == OpKind::Register {
                ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
                encode_src2(&mut ir, i, 2)?;
                ir.aux = 18;
                ir.opcode = (AVX_PACK_PERM << 2) | u8::from(wide);
            } else {
                return None;
            }
        }
        M::Vpsrlq | M::Vpsllq | M::Vpsrld | M::Vpslld | M::Vpsrad => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            let imm_cnt = i.op2_kind() == OpKind::Immediate8;
            if imm_cnt {
                ir.base = NO_REGISTER;
                ir.immediate = u64::from(i.immediate8());
            } else {
                encode_src2(&mut ir, i, 2)?;
            }
            ir.aux = match m {
                M::Vpsrlq => 0,
                M::Vpsllq => 1,
                M::Vpsrld => 2,
                M::Vpslld => 3,
                _ => 4,
            } | if imm_cnt { 0x80 } else { 0 };
            ir.opcode = (AVX_SHIFT << 2) | u8::from(wide);
        }
        M::Vpsrldq | M::Vpslldq => {
            if i.op_count() != 3
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op2_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = if m == M::Vpsrldq { 5 } else { 6 };
            ir.opcode = (AVX_SHIFT << 2) | u8::from(wide);
        }
        M::Vcmpps | M::Vcmpss | M::Vcmppd | M::Vcmpsd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = match m {
                M::Vcmpps => 0,
                M::Vcmpss => 1,
                M::Vcmppd => 2,
                _ => 3,
            };
            let scalar = matches!(m, M::Vcmpss | M::Vcmpsd);
            ir.opcode = (AVX_CMP_CVT << 2) | u8::from(wide && !scalar);
        }
        M::Vcvttps2dq
        | M::Vcvtps2dq
        | M::Vcvtdq2ps
        | M::Vcvtdq2pd
        | M::Vcvttpd2dq
        | M::Vcvtpd2dq
        | M::Vcvtps2pd
        | M::Vcvtpd2ps => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.aux = match m {
                M::Vcvttps2dq => 4,
                M::Vcvtdq2ps => 5,
                M::Vcvtps2pd => 6,
                M::Vcvtpd2ps => 7,
                M::Vcvtps2dq => 21,
                M::Vcvtdq2pd => 22,
                M::Vcvttpd2dq => 23,
                _ => 24,
            };
            ir.opcode = (AVX_CMP_CVT << 2) | u8::from(wide);
        }
        M::Vcvttss2si | M::Vcvtss2si | M::Vcvttsd2si | M::Vcvtsd2si => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register {
                return None;
            }
            let (dst, is64) = encode_gpr_or_mem(&mut ir, i, 0)?;
            ir.dst = dst;
            ir.src = encode_src1_or_mem(&mut ir, i, 1)?;
            ir.aux = match m {
                M::Vcvttss2si => 8,
                M::Vcvtss2si => 15,
                M::Vcvttsd2si => 16,
                _ => 17,
            };
            ir.opcode = (AVX_CMP_CVT << 2) | u8::from(is64);
        }
        M::Vcvtsi2ss | M::Vcvtsi2sd => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            let (s2, is64) = encode_gpr_or_mem(&mut ir, i, 2)?;
            if s2 == MEMORY {
                ir.addressing |= SRC2_MEM;
            } else {
                ir.base = s2;
            }
            ir.aux = if m == M::Vcvtsi2ss { 9 } else { 18 };
            ir.opcode = (AVX_CMP_CVT << 2) | u8::from(is64);
        }
        M::Vcvtss2sd | M::Vcvtsd2ss => {
            if i.op_count() != 3 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.aux = if m == M::Vcvtss2sd { 19 } else { 20 };
            ir.opcode = AVX_CMP_CVT << 2;
        }
        M::Vroundss | M::Vroundsd => {
            if i.op_count() != 4
                || i.op0_kind() != OpKind::Register
                || i.op1_kind() != OpKind::Register
                || i.op3_kind() != OpKind::Immediate8
            {
                return None;
            }
            ir.dst = vec_idx(i.op0_register()).ok()?.0 as u8;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            encode_src2(&mut ir, i, 2)?;
            ir.immediate = u64::from(i.immediate8());
            ir.aux = if m == M::Vroundss { 10 } else { 11 };
            ir.opcode = AVX_CMP_CVT << 2;
        }
        M::Vmovmskps | M::Vmovmskpd | M::Vpmovmskb => {
            if i.op_count() != 2 || i.op0_kind() != OpKind::Register || i.op1_kind() != OpKind::Register {
                return None;
            }
            ir.dst = encode_gpr_or_mem(&mut ir, i, 0)?.0;
            ir.src = vec_idx(i.op1_register()).ok()?.0 as u8;
            ir.aux = match m {
                M::Vmovmskps => 12,
                M::Vmovmskpd => 13,
                _ => 14,
            };
            ir.opcode = (AVX_CMP_CVT << 2) | u8::from(wide);
        }
        _ => return None,
    }
    if is_register_only(&ir) {
        ir.addressing |= REGISTER_ONLY;
    }
    ir.addressing |= CHECKED_SEGMENT;
    Some(ir)
}

#[inline(always)]
fn read_vec_reg(cpu: &Cpu64, idx: usize, wide: bool) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..16].copy_from_slice(&cpu.xmm[idx]);
    if wide {
        out[16..].copy_from_slice(&cpu.ymm_hi[idx]);
    }
    out
}

#[inline(always)]
fn write_vec_reg(cpu: &mut Cpu64, idx: usize, wide: bool, val: &[u8; 32]) {
    cpu.xmm[idx].copy_from_slice(&val[..16]);
    if wide {
        cpu.ymm_hi[idx].copy_from_slice(&val[16..]);
    } else {
        cpu.ymm_hi[idx] = [0u8; 16];
    }
}

impl ScalarIr {
    #[inline(always)]
    fn avx_read_src1(&self, cpu: &Cpu64, mem: &impl IrMemory, size: usize) -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        if self.src == MEMORY {
            mem.read_bytes(self.address(cpu), &mut out[..size])?;
        } else {
            let idx = self.src as usize;
            let lo = size.min(16);
            out[..lo].copy_from_slice(&cpu.xmm[idx][..lo]);
            if size > 16 {
                out[16..size].copy_from_slice(&cpu.ymm_hi[idx][..size - 16]);
            }
        }
        Ok(out)
    }

    #[inline(always)]
    fn avx_read_src2(&self, cpu: &Cpu64, mem: &impl IrMemory, size: usize) -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        if (self.addressing & SRC2_MEM) != 0 {
            mem.read_bytes(self.address(cpu), &mut out[..size])?;
        } else {
            let idx = self.base as usize;
            let lo = size.min(16);
            out[..lo].copy_from_slice(&cpu.xmm[idx][..lo]);
            if size > 16 {
                out[16..size].copy_from_slice(&cpu.ymm_hi[idx][..size - 16]);
            }
        }
        Ok(out)
    }

    #[inline(always)]
    pub(super) fn execute_avx_ir(
        &self,
        cpu: &mut Cpu64,
        mem: &mut impl IrMemory,
    ) -> Result<(), String> {
        let op = self.opcode >> 2;
        let wide = (self.opcode & 1) != 0;
        let w = if wide { 32 } else { 16 };
        let f32_lanes = w / 4;
        let f64_lanes = w / 8;

        match op {
            AVX_MOVE => {
                let v = self.avx_read_src1(cpu, mem, w)?;
                if self.dst == MEMORY {
                    mem.write_bytes(self.address(cpu), &v[..w])?;
                } else {
                    write_vec_reg(cpu, self.dst as usize, wide, &v);
                }
            }
            AVX_SCALAR_MOV => match self.aux {
                0 => {
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &cpu.xmm[self.src as usize][..4])?;
                    } else {
                        let b = self.avx_read_src1(cpu, mem, 4)?;
                        let mut out = [0u8; 32];
                        out[..4].copy_from_slice(&b[..4]);
                        write_vec_reg(cpu, self.dst as usize, false, &out);
                    }
                }
                1 => {
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &cpu.xmm[self.src as usize][..8])?;
                    } else {
                        let b = self.avx_read_src1(cpu, mem, 8)?;
                        let mut out = [0u8; 32];
                        out[..8].copy_from_slice(&b[..8]);
                        write_vec_reg(cpu, self.dst as usize, false, &out);
                    }
                }
                2 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 4)?;
                    a[..4].copy_from_slice(&b[..4]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                3 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    a[..8].copy_from_slice(&b[..8]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                4 => {
                    let val = u32::from_le_bytes(cpu.xmm[self.src as usize][..4].try_into().unwrap());
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &val.to_le_bytes())?;
                    } else {
                        cpu.regs[self.dst as usize] = val as u64;
                    }
                }
                5 => {
                    let val = if self.src == MEMORY {
                        mem.read_int(self.address(cpu), 4)? as u32
                    } else {
                        cpu.regs[self.src as usize] as u32
                    };
                    let mut out = [0u8; 32];
                    out[..4].copy_from_slice(&val.to_le_bytes());
                    write_vec_reg(cpu, self.dst as usize, false, &out);
                }
                6 => {
                    let bytes: [u8; 8] = cpu.xmm[self.src as usize][..8].try_into().unwrap();
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &bytes)?;
                    } else {
                        cpu.regs[self.dst as usize] = u64::from_le_bytes(bytes);
                    }
                }
                7 => {
                    let val = if self.src == MEMORY {
                        mem.read_int(self.address(cpu), 8)?
                    } else {
                        cpu.regs[self.src as usize]
                    };
                    let mut out = [0u8; 32];
                    out[..8].copy_from_slice(&val.to_le_bytes());
                    write_vec_reg(cpu, self.dst as usize, false, &out);
                }
                8 => {
                    mem.write_bytes(self.address(cpu), &cpu.xmm[self.src as usize][8..16])?;
                }
                9 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    a[..8].copy_from_slice(&b[..8]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                10 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    a[8..16].copy_from_slice(&b[..8]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                11 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = cpu.xmm[self.base as usize];
                    a[8..16].copy_from_slice(&b[..8]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                _ => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = cpu.xmm[self.base as usize];
                    a[..8].copy_from_slice(&b[8..16]);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
            },
            AVX_FP_BIN => {
                let aux = self.aux;
                if aux == 32 || aux == 33 {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    if aux == 32 {
                        for lane in 0..f32_lanes {
                            set_f32_at(&mut out, lane, f32_at(&s, lane).sqrt());
                        }
                    } else {
                        for lane in 0..f64_lanes {
                            set_f64_at(&mut out, lane, f64_at(&s, lane).sqrt());
                        }
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                } else if (16..=22).contains(&aux) {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 4)?;
                    let x = f32_at(&a, 0);
                    let y = f32_at(&b, 0);
                    let r = match aux {
                        16 => x + y,
                        17 => x - y,
                        18 => x * y,
                        19 => x / y,
                        20 => x86_min_f32(x, y),
                        21 => x86_max_f32(x, y),
                        _ => y.sqrt(),
                    };
                    set_f32_at(&mut a, 0, r);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                } else if (24..=30).contains(&aux) {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    let x = f64_at(&a, 0);
                    let y = f64_at(&b, 0);
                    let r = match aux {
                        24 => x + y,
                        25 => x - y,
                        26 => x * y,
                        27 => x / y,
                        28 => x86_min_f64(x, y),
                        29 => x86_max_f64(x, y),
                        _ => y.sqrt(),
                    };
                    set_f64_at(&mut a, 0, r);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                } else if aux == 34 {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        let base = h * 4;
                        set_f32_at(&mut out, base, f32_at(&a, base) + f32_at(&a, base + 1));
                        set_f32_at(&mut out, base + 1, f32_at(&a, base + 2) + f32_at(&a, base + 3));
                        set_f32_at(&mut out, base + 2, f32_at(&b, base) + f32_at(&b, base + 1));
                        set_f32_at(&mut out, base + 3, f32_at(&b, base + 2) + f32_at(&b, base + 3));
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                } else if aux < 8 {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for lane in 0..f32_lanes {
                        let x = f32_at(&a, lane);
                        let y = f32_at(&b, lane);
                        let r = match aux {
                            0 => x + y,
                            1 => x - y,
                            2 => x * y,
                            3 => x / y,
                            4 => x86_min_f32(x, y),
                            _ => x86_max_f32(x, y),
                        };
                        set_f32_at(&mut out, lane, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                } else {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for lane in 0..f64_lanes {
                        let x = f64_at(&a, lane);
                        let y = f64_at(&b, lane);
                        let r = match aux {
                            8 => x + y,
                            9 => x - y,
                            10 => x * y,
                            11 => x / y,
                            12 => x86_min_f64(x, y),
                            _ => x86_max_f64(x, y),
                        };
                        set_f64_at(&mut out, lane, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
            }
            AVX_INT_BIN => {
                let a = read_vec_reg(cpu, self.src as usize, wide);
                let b = self.avx_read_src2(cpu, mem, w)?;
                let mut out = [0u8; 32];
                match self.aux {
                    0 => {
                        for k in 0..w {
                            out[k] = a[k] ^ b[k];
                        }
                    }
                    1 => {
                        for k in 0..w {
                            out[k] = a[k] & b[k];
                        }
                    }
                    2 => {
                        for k in 0..w {
                            out[k] = (!a[k]) & b[k];
                        }
                    }
                    3 => {
                        for k in 0..w {
                            out[k] = a[k] | b[k];
                        }
                    }
                    4 => {
                        for k in 0..w {
                            out[k] = a[k].wrapping_add(b[k]);
                        }
                    }
                    5 => {
                        for k in 0..w {
                            out[k] = a[k].wrapping_sub(b[k]);
                        }
                    }
                    6 => {
                        for k in 0..(w / 2) {
                            let x = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                            let y = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                            out[k * 2..k * 2 + 2].copy_from_slice(&x.wrapping_add(y).to_le_bytes());
                        }
                    }
                    7 => {
                        for k in 0..(w / 2) {
                            let x = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                            let y = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                            out[k * 2..k * 2 + 2].copy_from_slice(&x.wrapping_sub(y).to_le_bytes());
                        }
                    }
                    8 => {
                        for k in 0..f32_lanes {
                            set_u32_at(&mut out, k, u32_at(&a, k).wrapping_add(u32_at(&b, k)));
                        }
                    }
                    9 => {
                        for k in 0..f32_lanes {
                            set_u32_at(&mut out, k, u32_at(&a, k).wrapping_sub(u32_at(&b, k)));
                        }
                    }
                    10 => {
                        for k in 0..f64_lanes {
                            set_u64_at(&mut out, k, u64_at(&a, k).wrapping_add(u64_at(&b, k)));
                        }
                    }
                    11 => {
                        for k in 0..f64_lanes {
                            set_u64_at(&mut out, k, u64_at(&a, k).wrapping_sub(u64_at(&b, k)));
                        }
                    }
                    12 => {
                        for k in 0..f64_lanes {
                            let x = u32_at(&a, k * 2) as u64;
                            let y = u32_at(&b, k * 2) as u64;
                            set_u64_at(&mut out, k, x.wrapping_mul(y));
                        }
                    }
                    13 => {
                        for k in 0..w {
                            out[k] = if a[k] == b[k] { 0xFF } else { 0 };
                        }
                    }
                    14 => {
                        for k in 0..(w / 2) {
                            let fill = if a[k * 2..k * 2 + 2] == b[k * 2..k * 2 + 2] {
                                0xFF
                            } else {
                                0
                            };
                            out[k * 2] = fill;
                            out[k * 2 + 1] = fill;
                        }
                    }
                    15 => {
                        for k in 0..f32_lanes {
                            let v = if u32_at(&a, k) == u32_at(&b, k) {
                                u32::MAX
                            } else {
                                0
                            };
                            set_u32_at(&mut out, k, v);
                        }
                    }
                    16 => {
                        for k in 0..f64_lanes {
                            let v = if u64_at(&a, k) == u64_at(&b, k) {
                                u64::MAX
                            } else {
                                0
                            };
                            set_u64_at(&mut out, k, v);
                        }
                    }
                    _ => {
                        for k in 0..f32_lanes {
                            let v = if (u32_at(&a, k) as i32) > (u32_at(&b, k) as i32) {
                                u32::MAX
                            } else {
                                0
                            };
                            set_u32_at(&mut out, k, v);
                        }
                    }
                }
                write_vec_reg(cpu, self.dst as usize, wide, &out);
            }
            AVX_SHUF => {
                let mut out = [0u8; 32];
                match self.aux {
                    0 => {
                        let s = self.avx_read_src1(cpu, mem, w)?;
                        for lane in (0..f32_lanes).step_by(2) {
                            let v = u32_at(&s, lane + 1);
                            set_u32_at(&mut out, lane, v);
                            set_u32_at(&mut out, lane + 1, v);
                        }
                    }
                    1 => {
                        let s = self.avx_read_src1(cpu, mem, w)?;
                        for lane in (0..f32_lanes).step_by(2) {
                            let v = u32_at(&s, lane);
                            set_u32_at(&mut out, lane, v);
                            set_u32_at(&mut out, lane + 1, v);
                        }
                    }
                    2 => {
                        let s = self.avx_read_src1(cpu, mem, if wide { 32 } else { 8 })?;
                        for half in 0..(w / 16) {
                            let v = u64_at(&s, half * 2);
                            set_u64_at(&mut out, half * 2, v);
                            set_u64_at(&mut out, half * 2 + 1, v);
                        }
                    }
                    3 => {
                        let s = self.avx_read_src1(cpu, mem, w)?;
                        let imm = self.immediate as u8;
                        out[..16].copy_from_slice(&pshufd_128(s[..16].try_into().unwrap(), imm));
                        if wide {
                            out[16..].copy_from_slice(&pshufd_128(s[16..].try_into().unwrap(), imm));
                        }
                    }
                    4 => {
                        let a = read_vec_reg(cpu, self.src as usize, wide);
                        let b = self.avx_read_src2(cpu, mem, w)?;
                        let imm = self.immediate as u8;
                        out[..16].copy_from_slice(&shuffle_ps(
                            a[..16].try_into().unwrap(),
                            b[..16].try_into().unwrap(),
                            imm,
                        ));
                        if wide {
                            out[16..].copy_from_slice(&shuffle_ps(
                                a[16..].try_into().unwrap(),
                                b[16..].try_into().unwrap(),
                                imm,
                            ));
                        }
                    }
                    5 => {
                        let a = read_vec_reg(cpu, self.src as usize, wide);
                        let b = self.avx_read_src2(cpu, mem, w)?;
                        let imm = self.immediate as u8;
                        out[..16].copy_from_slice(&shuffle_pd(
                            a[..16].try_into().unwrap(),
                            b[..16].try_into().unwrap(),
                            imm,
                        ));
                        if wide {
                            out[16..].copy_from_slice(&shuffle_pd(
                                a[16..].try_into().unwrap(),
                                b[16..].try_into().unwrap(),
                                imm >> 2,
                            ));
                        }
                    }
                    6 => {
                        let s = self.avx_read_src1(cpu, mem, 4)?;
                        let val = u32_at(&s, 0);
                        for lane in 0..f32_lanes {
                            set_u32_at(&mut out, lane, val);
                        }
                    }
                    7 => {
                        let s = self.avx_read_src1(cpu, mem, 8)?;
                        let val = u64_at(&s, 0);
                        for lane in 0..f64_lanes {
                            set_u64_at(&mut out, lane, val);
                        }
                    }
                    8 => {
                        let s = self.avx_read_src1(cpu, mem, 1)?;
                        out = [s[0]; 32];
                    }
                    _ => {
                        let s = self.avx_read_src1(cpu, mem, 2)?;
                        for lane in 0..(w / 2) {
                            out[lane * 2..lane * 2 + 2].copy_from_slice(&s[..2]);
                        }
                    }
                }
                write_vec_reg(cpu, self.dst as usize, wide, &out);
            }
            AVX_EXT_INS => match self.aux {
                0 => {
                    let s = read_vec_reg(cpu, self.src as usize, true);
                    let mut out = [0u8; 32];
                    if (self.immediate & 1) != 0 {
                        out[..16].copy_from_slice(&s[16..]);
                    } else {
                        out[..16].copy_from_slice(&s[..16]);
                    }
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &out[..16])?;
                    } else {
                        write_vec_reg(cpu, self.dst as usize, false, &out);
                    }
                }
                1 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, true);
                    let b = self.avx_read_src2(cpu, mem, 16)?;
                    if (self.immediate & 1) != 0 {
                        a[16..].copy_from_slice(&b[..16]);
                    } else {
                        a[..16].copy_from_slice(&b[..16]);
                    }
                    write_vec_reg(cpu, self.dst as usize, true, &a);
                }
                _ => {
                    cpu.ymm_hi = [[0u8; 16]; 16];
                }
            },
            AVX_PACK_PERM => match self.aux {
                0 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let val = if (self.addressing & SRC2_MEM) != 0 {
                        mem.read_int(self.address(cpu), 4)? as u32
                    } else {
                        cpu.regs[self.base as usize] as u32
                    };
                    set_u32_at(&mut a, (self.immediate & 3) as usize, val);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                1 => {
                    let lane = (self.immediate & 15) as usize;
                    let val = cpu.xmm[self.src as usize][lane];
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &[val])?;
                    } else {
                        cpu.regs[self.dst as usize] = val as u64;
                    }
                }
                2 => {
                    let lane = (self.immediate & 7) as usize;
                    let s = &cpu.xmm[self.src as usize];
                    let bytes = [s[lane * 2], s[lane * 2 + 1]];
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &bytes)?;
                    } else {
                        cpu.regs[self.dst as usize] = u16::from_le_bytes(bytes) as u64;
                    }
                }
                3 => {
                    let lane = (self.immediate & 3) as usize;
                    let s = &cpu.xmm[self.src as usize];
                    let bytes: [u8; 4] = s[lane * 4..lane * 4 + 4].try_into().unwrap();
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &bytes)?;
                    } else {
                        cpu.regs[self.dst as usize] = u32::from_le_bytes(bytes) as u64;
                    }
                }
                4 => {
                    let lane = (self.immediate & 1) as usize;
                    let s = &cpu.xmm[self.src as usize];
                    let bytes: [u8; 8] = s[lane * 8..lane * 8 + 8].try_into().unwrap();
                    if self.dst == MEMORY {
                        mem.write_bytes(self.address(cpu), &bytes)?;
                    } else {
                        cpu.regs[self.dst as usize] = u64::from_le_bytes(bytes);
                    }
                }
                5 => {
                    let mut out = read_vec_reg(cpu, self.src as usize, false);
                    let src2_mem = (self.addressing & SRC2_MEM) != 0;
                    let b = self.avx_read_src2(cpu, mem, if src2_mem { 4 } else { 16 })?;
                    let imm = self.immediate as u8;
                    let count_s = if src2_mem {
                        0
                    } else {
                        ((imm >> 6) & 3) as usize
                    };
                    let count_d = ((imm >> 4) & 3) as usize;
                    let zmask = imm & 0x0F;
                    set_u32_at(&mut out, count_d, u32_at(&b, count_s));
                    for l in 0..4 {
                        if (zmask & (1 << l)) != 0 {
                            set_u32_at(&mut out, l, 0);
                        }
                    }
                    write_vec_reg(cpu, self.dst as usize, false, &out);
                }
                6 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let imm = self.immediate as u8;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        let v = if (imm & (1 << l)) != 0 {
                            u32_at(&b, l)
                        } else {
                            u32_at(&a, l)
                        };
                        set_u32_at(&mut out, l, v);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                7 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let imm = self.immediate as u8;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        let v = if (imm & (1 << l)) != 0 {
                            u64_at(&b, l)
                        } else {
                            u64_at(&a, l)
                        };
                        set_u64_at(&mut out, l, v);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                8 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mask = read_vec_reg(cpu, self.immediate as usize, wide);
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        let take_b = (u32_at(&mask, l) & 0x8000_0000) != 0;
                        set_u32_at(&mut out, l, if take_b { u32_at(&b, l) } else { u32_at(&a, l) });
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                9 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mask = read_vec_reg(cpu, self.immediate as usize, wide);
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        let take_b = (u64_at(&mask, l) & (1u64 << 63)) != 0;
                        set_u64_at(&mut out, l, if take_b { u64_at(&b, l) } else { u64_at(&a, l) });
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                10 | 11 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let off = if self.aux == 10 { 0 } else { 2 };
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        let base = h * 4;
                        set_u32_at(&mut out, base, u32_at(&a, base + off));
                        set_u32_at(&mut out, base + 1, u32_at(&b, base + off));
                        set_u32_at(&mut out, base + 2, u32_at(&a, base + off + 1));
                        set_u32_at(&mut out, base + 3, u32_at(&b, base + off + 1));
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                12 | 13 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let off = if self.aux == 12 { 0 } else { 1 };
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        let base = h * 2;
                        set_u64_at(&mut out, base, u64_at(&a, base + off));
                        set_u64_at(&mut out, base + 1, u64_at(&b, base + off));
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                14 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        for l in 0..4 {
                            let va = (u32_at(&a, h * 4 + l) as i32)
                                .clamp(i16::MIN as i32, i16::MAX as i32)
                                as i16;
                            let vb = (u32_at(&b, h * 4 + l) as i32)
                                .clamp(i16::MIN as i32, i16::MAX as i32)
                                as i16;
                            let oa = h * 16 + l * 2;
                            out[oa..oa + 2].copy_from_slice(&va.to_le_bytes());
                            out[oa + 8..oa + 10].copy_from_slice(&vb.to_le_bytes());
                        }
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                15 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        for l in 0..8 {
                            let oa = h * 16 + l * 2;
                            let va = (i16::from_le_bytes([a[oa], a[oa + 1]]) as i32)
                                .clamp(i8::MIN as i32, i8::MAX as i32)
                                as i8 as u8;
                            let vb = (i16::from_le_bytes([b[oa], b[oa + 1]]) as i32)
                                .clamp(i8::MIN as i32, i8::MAX as i32)
                                as i8 as u8;
                            out[h * 16 + l] = va;
                            out[h * 16 + 8 + l] = vb;
                        }
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                16 => {
                    let s = self.avx_read_src1(cpu, mem, if wide { 8 } else { 4 })?;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        set_u32_at(&mut out, l, (s[l] as i8 as i32) as u32);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                17 => {
                    let s = self.avx_read_src1(cpu, mem, if wide { 16 } else { 8 })?;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        set_u64_at(&mut out, l, (u32_at(&s, l) as i32 as i64) as u64);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                18 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let sel = self.avx_read_src2(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for h in 0..(w / 16) {
                        for l in 0..4 {
                            let s = (u32_at(&sel, h * 4 + l) & 3) as usize;
                            set_u32_at(&mut out, h * 4 + l, u32_at(&a, h * 4 + s));
                        }
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                _ => {
                    let idx = read_vec_reg(cpu, self.src as usize, true);
                    let src = self.avx_read_src2(cpu, mem, 32)?;
                    let mut out = [0u8; 32];
                    for l in 0..8 {
                        let s = (u32_at(&idx, l) & 7) as usize;
                        set_u32_at(&mut out, l, u32_at(&src, s));
                    }
                    write_vec_reg(cpu, self.dst as usize, true, &out);
                }
            },
            AVX_SHIFT => {
                let kind = self.aux & 0x7F;
                let imm_cnt = (self.aux & 0x80) != 0;
                let a = read_vec_reg(cpu, self.src as usize, wide);
                let mut out = [0u8; 32];
                match kind {
                    0 | 1 => {
                        let cnt = if imm_cnt {
                            self.immediate
                        } else {
                            u64_at(&self.avx_read_src2(cpu, mem, 16)?, 0)
                        };
                        for k in 0..f64_lanes {
                            let r = if cnt >= 64 {
                                0
                            } else if kind == 0 {
                                u64_at(&a, k) >> cnt
                            } else {
                                u64_at(&a, k) << cnt
                            };
                            set_u64_at(&mut out, k, r);
                        }
                    }
                    2 | 3 | 4 => {
                        let cnt = if imm_cnt {
                            self.immediate
                        } else {
                            u64_at(&self.avx_read_src2(cpu, mem, 16)?, 0)
                        };
                        for k in 0..f32_lanes {
                            let v = u32_at(&a, k);
                            let r = match kind {
                                2 => {
                                    if cnt >= 32 {
                                        0
                                    } else {
                                        v >> cnt
                                    }
                                }
                                3 => {
                                    if cnt >= 32 {
                                        0
                                    } else {
                                        v << cnt
                                    }
                                }
                                _ => ((v as i32) >> cnt.min(31)) as u32,
                            };
                            set_u32_at(&mut out, k, r);
                        }
                    }
                    5 | 6 => {
                        let shift = (self.immediate as usize).min(16);
                        if shift < 16 {
                            for h in 0..(w / 16) {
                                let base = h * 16;
                                if kind == 5 {
                                    out[base..base + 16 - shift]
                                        .copy_from_slice(&a[base + shift..base + 16]);
                                } else {
                                    out[base + shift..base + 16]
                                        .copy_from_slice(&a[base..base + 16 - shift]);
                                }
                            }
                        }
                    }
                    _ => return Err(format!("unhandled AVX shift aux {}", self.aux)),
                }
                write_vec_reg(cpu, self.dst as usize, wide, &out);
            }
            AVX_CMP_CVT => match self.aux {
                0 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let imm = self.immediate as u8;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        let r = if cmp_f32(f32_at(&a, l), f32_at(&b, l), imm) {
                            u32::MAX
                        } else {
                            0
                        };
                        set_u32_at(&mut out, l, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                1 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 4)?;
                    let res = if cmp_f32(f32_at(&a, 0), f32_at(&b, 0), self.immediate as u8) {
                        u32::MAX
                    } else {
                        0
                    };
                    set_u32_at(&mut a, 0, res);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                2 => {
                    let a = read_vec_reg(cpu, self.src as usize, wide);
                    let b = self.avx_read_src2(cpu, mem, w)?;
                    let imm = self.immediate as u8;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        let r = if cmp_f64(f64_at(&a, l), f64_at(&b, l), imm) {
                            u64::MAX
                        } else {
                            0
                        };
                        set_u64_at(&mut out, l, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                3 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    let res = if cmp_f64(f64_at(&a, 0), f64_at(&b, 0), self.immediate as u8) {
                        u64::MAX
                    } else {
                        0
                    };
                    set_u64_at(&mut a, 0, res);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                4 => {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        let x = f32_at(&s, l);
                        let r = if !x.is_finite() || x >= 2147483648.0 || x < -2147483648.0 {
                            i32::MIN as u32
                        } else {
                            (x.trunc() as i32) as u32
                        };
                        set_u32_at(&mut out, l, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                5 => {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        set_f32_at(&mut out, l, (u32_at(&s, l) as i32) as f32);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                6 => {
                    let s = self.avx_read_src1(cpu, mem, if wide { 16 } else { 8 })?;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        set_f64_at(&mut out, l, f32_at(&s, l) as f64);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                7 => {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        set_f32_at(&mut out, l, f64_at(&s, l) as f32);
                    }
                    write_vec_reg(cpu, self.dst as usize, false, &out);
                }
                8 => {
                    let s = f32_at(&self.avx_read_src1(cpu, mem, 4)?, 0);
                    let v = if wide {
                        if !s.is_finite()
                            || s >= 9223372036854775808.0
                            || s < -9223372036854775808.0
                        {
                            i64::MIN as u64
                        } else {
                            (s.trunc() as i64) as u64
                        }
                    } else if !s.is_finite() || s >= 2147483648.0 || s < -2147483648.0 {
                        i32::MIN as u32 as u64
                    } else {
                        (s.trunc() as i32) as u32 as u64
                    };
                    cpu.regs[self.dst as usize] = v;
                }
                9 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let raw = if (self.addressing & SRC2_MEM) != 0 {
                        mem.read_int(self.address(cpu), if wide { 8 } else { 4 })?
                    } else {
                        cpu.regs[self.base as usize]
                    };
                    let val = if wide {
                        raw as i64 as f32
                    } else {
                        raw as i32 as f32
                    };
                    set_f32_at(&mut a, 0, val);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                10 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 4)?;
                    set_f32_at(&mut a, 0, round_f32(f32_at(&b, 0), self.immediate as u8));
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                11 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    set_f64_at(&mut a, 0, round_f64(f64_at(&b, 0), self.immediate as u8));
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                12 => {
                    let s = read_vec_reg(cpu, self.src as usize, wide);
                    let mut mask = 0u64;
                    for l in 0..f32_lanes {
                        if (u32_at(&s, l) & 0x8000_0000) != 0 {
                            mask |= 1u64 << l;
                        }
                    }
                    cpu.regs[self.dst as usize] = mask;
                }
                13 => {
                    let s = read_vec_reg(cpu, self.src as usize, wide);
                    let mut mask = 0u64;
                    for l in 0..f64_lanes {
                        if (u64_at(&s, l) & (1u64 << 63)) != 0 {
                            mask |= 1u64 << l;
                        }
                    }
                    cpu.regs[self.dst as usize] = mask;
                }
                14 => {
                    let s = read_vec_reg(cpu, self.src as usize, wide);
                    let mut mask = 0u64;
                    for k in 0..w {
                        if (s[k] & 0x80) != 0 {
                            mask |= 1u64 << k;
                        }
                    }
                    cpu.regs[self.dst as usize] = mask;
                }
                15 => {
                    let s = f32_at(&self.avx_read_src1(cpu, mem, 4)?, 0);
                    let r = round_f32_mxcsr(s, cpu.mxcsr);
                    let v = if wide {
                        if !r.is_finite()
                            || r >= 9223372036854775808.0
                            || r < -9223372036854775808.0
                        {
                            i64::MIN as u64
                        } else {
                            (r as i64) as u64
                        }
                    } else if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                        i32::MIN as u32 as u64
                    } else {
                        (r as i32) as u32 as u64
                    };
                    cpu.regs[self.dst as usize] = v;
                }
                16 | 17 => {
                    let s = f64_at(&self.avx_read_src1(cpu, mem, 8)?, 0);
                    let r = if self.aux == 16 {
                        s.trunc()
                    } else {
                        round_f64_mxcsr(s, cpu.mxcsr)
                    };
                    let v = if wide {
                        if !r.is_finite()
                            || r >= 9223372036854775808.0
                            || r < -9223372036854775808.0
                        {
                            i64::MIN as u64
                        } else {
                            (r as i64) as u64
                        }
                    } else if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                        i32::MIN as u32 as u64
                    } else {
                        (r as i32) as u32 as u64
                    };
                    cpu.regs[self.dst as usize] = v;
                }
                18 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let raw = if (self.addressing & SRC2_MEM) != 0 {
                        mem.read_int(self.address(cpu), if wide { 8 } else { 4 })?
                    } else {
                        cpu.regs[self.base as usize]
                    };
                    let val = if wide {
                        raw as i64 as f64
                    } else {
                        raw as i32 as f64
                    };
                    set_f64_at(&mut a, 0, val);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                19 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 4)?;
                    set_f64_at(&mut a, 0, f32_at(&b, 0) as f64);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                20 => {
                    let mut a = read_vec_reg(cpu, self.src as usize, false);
                    let b = self.avx_read_src2(cpu, mem, 8)?;
                    set_f32_at(&mut a, 0, f64_at(&b, 0) as f32);
                    write_vec_reg(cpu, self.dst as usize, false, &a);
                }
                21 => {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for l in 0..f32_lanes {
                        let x = round_f32_mxcsr(f32_at(&s, l), cpu.mxcsr);
                        let r = if !x.is_finite() || x >= 2147483648.0 || x < -2147483648.0 {
                            i32::MIN as u32
                        } else {
                            (x as i32) as u32
                        };
                        set_u32_at(&mut out, l, r);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                22 => {
                    let s = self.avx_read_src1(cpu, mem, if wide { 16 } else { 8 })?;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        set_f64_at(&mut out, l, (u32_at(&s, l) as i32) as f64);
                    }
                    write_vec_reg(cpu, self.dst as usize, wide, &out);
                }
                23 | 24 => {
                    let s = self.avx_read_src1(cpu, mem, w)?;
                    let mut out = [0u8; 32];
                    for l in 0..f64_lanes {
                        let x = f64_at(&s, l);
                        let r = if self.aux == 23 {
                            x.trunc()
                        } else {
                            round_f64_mxcsr(x, cpu.mxcsr)
                        };
                        let iv = if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                            i32::MIN as u32
                        } else {
                            (r as i32) as u32
                        };
                        set_u32_at(&mut out, l, iv);
                    }
                    write_vec_reg(cpu, self.dst as usize, false, &out);
                }
                _ => return Err(format!("unhandled AVX_CMP_CVT aux {}", self.aux)),
            },
            _ => return Err(format!("unhandled AVX IR opcode {op}")),
        }
        Ok(())
    }
}
