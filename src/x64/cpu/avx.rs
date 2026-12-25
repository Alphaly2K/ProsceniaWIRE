//! VEX-encoded AVX1/AVX2 128-bit and 256-bit execution for Burst / SIMD compute DLLs.
//! Every VEX instruction writing an XMM register zeroes the upper 128-bit lane (`ymm_hi`)
//! per Intel SDM Volume 1 Section 14.3.
use super::{Cpu64, AF, ARITH, CF, OF, PF, SF, ZF};
use crate::x64::memory::Memory;
use iced_x86::{Instruction, Mnemonic as M, OpKind, Register as R};

pub(super) fn is_avx(m: M) -> bool {
    matches!(
        m,
        M::Vmovaps
            | M::Vmovups
            | M::Vmovapd
            | M::Vmovupd
            | M::Vmovdqa
            | M::Vmovdqu
            | M::Vmovntdq
            | M::Vpmaskmovd
            | M::Vpmaskmovq
            | M::Vmaskmovps
            | M::Vmaskmovpd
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
            | M::Vmovshdup
            | M::Vmovsldup
            | M::Vmovddup
            | M::Vbroadcastss
            | M::Vbroadcastsd
            | M::Vpbroadcastb
            | M::Vpbroadcastw
            | M::Vpbroadcastd
            | M::Vpbroadcastq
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
            | M::Vpsrlq
            | M::Vpsllq
            | M::Vpsrld
            | M::Vpslld
            | M::Vpsrad
            | M::Vpsrlw
            | M::Vpsllw
            | M::Vpsraw
            | M::Vpsllvd
            | M::Vpsrlvd
            | M::Vpsravd
            | M::Vpsllvq
            | M::Vpsrlvq
            | M::Vpsrldq
            | M::Vpslldq
            | M::Vzeroupper
            | M::Vshufps
            | M::Vshufpd
            | M::Vpshufd
            | M::Vpshufb
            | M::Vpermilps
            | M::Vpermd
            | M::Vpermq
            | M::Vpermpd
            | M::Vperm2i128
            | M::Vperm2f128
            | M::Vpalignr
            | M::Vptest
            | M::Vpmulld
            | M::Vpmullw
            | M::Vpcmpgtb
            | M::Vpcmpgtw
            | M::Vpcmpgtq
            | M::Vpmovzxbw
            | M::Vpmovzxbd
            | M::Vpmovzxbq
            | M::Vpmovzxwd
            | M::Vpmovzxwq
            | M::Vpmovzxdq
            | M::Vpunpcklbw
            | M::Vpunpckhbw
            | M::Vpunpcklwd
            | M::Vpunpckhwd
            | M::Vpminub
            | M::Vpmaxub
            | M::Vpminsb
            | M::Vpmaxsb
            | M::Vpminuw
            | M::Vpmaxuw
            | M::Vpminsw
            | M::Vpmaxsw
            | M::Vpminud
            | M::Vpmaxud
            | M::Vpminsd
            | M::Vpmaxsd
            | M::Vunpcklps
            | M::Vunpckhps
            | M::Vunpcklpd
            | M::Vunpckhpd
            | M::Vpunpcklqdq
            | M::Vpunpckhqdq
            | M::Vpunpckldq
            | M::Vpunpckhdq
            | M::Vblendps
            | M::Vblendpd
            | M::Vpblendd
            | M::Vblendvps
            | M::Vblendvpd
            | M::Vinsertps
            | M::Vextractps
            | M::Vpinsrd
            | M::Vpextrb
            | M::Vpextrw
            | M::Vpextrd
            | M::Vpextrq
            | M::Vextracti128
            | M::Vinserti128
            | M::Vextractf128
            | M::Vinsertf128
            | M::Vpackssdw
            | M::Vpacksswb
            | M::Vpmovsxbd
            | M::Vpmovsxdq
            | M::Vmovmskps
            | M::Vmovmskpd
            | M::Vpmovmskb
            | M::Vtestps
            | M::Vtestpd
            | M::Vucomiss
            | M::Vucomisd
            | M::Vcomiss
            | M::Vcomisd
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
            | M::Vldmxcsr
            | M::Vstmxcsr
            | M::Vcvtph2ps
            | M::Vcvtps2ph
            | M::Vfmadd132ps | M::Vfmadd213ps | M::Vfmadd231ps
            | M::Vfmadd132pd | M::Vfmadd213pd | M::Vfmadd231pd
            | M::Vfmadd132ss | M::Vfmadd213ss | M::Vfmadd231ss
            | M::Vfmadd132sd | M::Vfmadd213sd | M::Vfmadd231sd
            | M::Vfmsub132ps | M::Vfmsub213ps | M::Vfmsub231ps
            | M::Vfmsub132pd | M::Vfmsub213pd | M::Vfmsub231pd
            | M::Vfmsub132ss | M::Vfmsub213ss | M::Vfmsub231ss
            | M::Vfmsub132sd | M::Vfmsub213sd | M::Vfmsub231sd
            | M::Vfnmadd132ps | M::Vfnmadd213ps | M::Vfnmadd231ps
            | M::Vfnmadd132pd | M::Vfnmadd213pd | M::Vfnmadd231pd
            | M::Vfnmadd132ss | M::Vfnmadd213ss | M::Vfnmadd231ss
            | M::Vfnmadd132sd | M::Vfnmadd213sd | M::Vfnmadd231sd
            | M::Vfnmsub132ps | M::Vfnmsub213ps | M::Vfnmsub231ps
            | M::Vfnmsub132pd | M::Vfnmsub213pd | M::Vfnmsub231pd
            | M::Vfnmsub132ss | M::Vfnmsub213ss | M::Vfnmsub231ss
            | M::Vfnmsub132sd | M::Vfnmsub213sd | M::Vfnmsub231sd
    )
}

#[inline]
pub(super) fn is_ymm(r: R) -> bool {
    (R::YMM0..=R::YMM15).contains(&r)
}

#[inline]
pub(super) fn vec_idx(r: R) -> Result<(usize, bool), String> {
    if (R::XMM0..=R::XMM15).contains(&r) {
        Ok((r as usize - R::XMM0 as usize, false))
    } else if is_ymm(r) {
        Ok((r as usize - R::YMM0 as usize, true))
    } else {
        Err(format!("unsupported AVX register {r:?}"))
    }
}

#[inline]
pub(super) fn f32_at(v: &[u8; 32], idx: usize) -> f32 {
    f32::from_le_bytes(v[idx * 4..idx * 4 + 4].try_into().unwrap())
}
#[inline]
pub(super) fn set_f32_at(v: &mut [u8; 32], idx: usize, val: f32) {
    v[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
}
#[inline]
pub(super) fn f64_at(v: &[u8; 32], idx: usize) -> f64 {
    f64::from_le_bytes(v[idx * 8..idx * 8 + 8].try_into().unwrap())
}
#[inline]
pub(super) fn set_f64_at(v: &mut [u8; 32], idx: usize, val: f64) {
    v[idx * 8..idx * 8 + 8].copy_from_slice(&val.to_le_bytes());
}
#[inline]
pub(super) fn round_f32_mxcsr(x: f32, mxcsr: u32) -> f32 {
    match (mxcsr >> 13) & 3 {
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => x.round_ties_even(),
    }
}
#[inline]
pub(super) fn round_f64_mxcsr(x: f64, mxcsr: u32) -> f64 {
    match (mxcsr >> 13) & 3 {
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => x.round_ties_even(),
    }
}
#[inline]
pub(super) fn u32_at(v: &[u8; 32], idx: usize) -> u32 {
    u32::from_le_bytes(v[idx * 4..idx * 4 + 4].try_into().unwrap())
}
#[inline]
pub(super) fn set_u32_at(v: &mut [u8; 32], idx: usize, val: u32) {
    v[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
}
#[inline]
pub(super) fn u64_at(v: &[u8; 32], idx: usize) -> u64 {
    u64::from_le_bytes(v[idx * 8..idx * 8 + 8].try_into().unwrap())
}
#[inline]
pub(super) fn set_u64_at(v: &mut [u8; 32], idx: usize, val: u64) {
    v[idx * 8..idx * 8 + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(super) fn x86_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() || (a == 0.0 && b == 0.0) {
        b
    } else if a < b {
        a
    } else {
        b
    }
}
#[inline]
pub(super) fn x86_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() || (a == 0.0 && b == 0.0) {
        b
    } else if a > b {
        a
    } else {
        b
    }
}
#[inline]
pub(super) fn x86_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || (a == 0.0 && b == 0.0) {
        b
    } else if a < b {
        a
    } else {
        b
    }
}
#[inline]
pub(super) fn x86_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || (a == 0.0 && b == 0.0) {
        b
    } else if a > b {
        a
    } else {
        b
    }
}

pub(super) fn cmp_f32(a: f32, b: f32, imm: u8) -> bool {
    let ord = !a.is_nan() && !b.is_nan();
    match imm & 0x1F {
        0 | 8 | 16 | 24 => ord && a == b,
        1 | 9 | 17 | 25 => ord && a < b,
        2 | 10 | 18 | 26 => ord && a <= b,
        3 | 11 | 19 | 27 => !ord,
        4 | 12 | 20 | 28 => !ord || a != b,
        5 | 13 | 21 | 29 => !ord || !(a < b),
        6 | 14 | 22 | 30 => !ord || !(a <= b),
        7 | 15 | 23 | 31 => ord,
        _ => unreachable!(),
    }
}
pub(super) fn cmp_f64(a: f64, b: f64, imm: u8) -> bool {
    let ord = !a.is_nan() && !b.is_nan();
    match imm & 0x1F {
        0 | 8 | 16 | 24 => ord && a == b,
        1 | 9 | 17 | 25 => ord && a < b,
        2 | 10 | 18 | 26 => ord && a <= b,
        3 | 11 | 19 | 27 => !ord,
        4 | 12 | 20 | 28 => !ord || a != b,
        5 | 13 | 21 | 29 => !ord || !(a < b),
        6 | 14 | 22 | 30 => !ord || !(a <= b),
        7 | 15 | 23 | 31 => ord,
        _ => unreachable!(),
    }
}

pub(super) fn round_f32(x: f32, imm: u8) -> f32 {
    if !x.is_finite() {
        return x;
    }
    match imm & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        _ => x.trunc(),
    }
}
pub(super) fn round_f64(x: f64, imm: u8) -> f64 {
    if !x.is_finite() {
        return x;
    }
    match imm & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        _ => x.trunc(),
    }
}

/// Returns `(order, neg_prod, neg_add, is_f64, is_scalar)` for FMA3 mnemonics.
/// `order`: 0 => 132 (op0*op2+op1), 1 => 213 (op0*op1+op2), 2 => 231 (op1*op2+op0).
fn fma_desc(m: M) -> Option<(u8, bool, bool, bool, bool)> {
    Some(match m {
        M::Vfmadd132ps => (0, false, false, false, false),
        M::Vfmadd213ps => (1, false, false, false, false),
        M::Vfmadd231ps => (2, false, false, false, false),
        M::Vfmadd132pd => (0, false, false, true, false),
        M::Vfmadd213pd => (1, false, false, true, false),
        M::Vfmadd231pd => (2, false, false, true, false),
        M::Vfmadd132ss => (0, false, false, false, true),
        M::Vfmadd213ss => (1, false, false, false, true),
        M::Vfmadd231ss => (2, false, false, false, true),
        M::Vfmadd132sd => (0, false, false, true, true),
        M::Vfmadd213sd => (1, false, false, true, true),
        M::Vfmadd231sd => (2, false, false, true, true),
        M::Vfmsub132ps => (0, false, true, false, false),
        M::Vfmsub213ps => (1, false, true, false, false),
        M::Vfmsub231ps => (2, false, true, false, false),
        M::Vfmsub132pd => (0, false, true, true, false),
        M::Vfmsub213pd => (1, false, true, true, false),
        M::Vfmsub231pd => (2, false, true, true, false),
        M::Vfmsub132ss => (0, false, true, false, true),
        M::Vfmsub213ss => (1, false, true, false, true),
        M::Vfmsub231ss => (2, false, true, false, true),
        M::Vfmsub132sd => (0, false, true, true, true),
        M::Vfmsub213sd => (1, false, true, true, true),
        M::Vfmsub231sd => (2, false, true, true, true),
        M::Vfnmadd132ps => (0, true, false, false, false),
        M::Vfnmadd213ps => (1, true, false, false, false),
        M::Vfnmadd231ps => (2, true, false, false, false),
        M::Vfnmadd132pd => (0, true, false, true, false),
        M::Vfnmadd213pd => (1, true, false, true, false),
        M::Vfnmadd231pd => (2, true, false, true, false),
        M::Vfnmadd132ss => (0, true, false, false, true),
        M::Vfnmadd213ss => (1, true, false, false, true),
        M::Vfnmadd231ss => (2, true, false, false, true),
        M::Vfnmadd132sd => (0, true, false, true, true),
        M::Vfnmadd213sd => (1, true, false, true, true),
        M::Vfnmadd231sd => (2, true, false, true, true),
        M::Vfnmsub132ps => (0, true, true, false, false),
        M::Vfnmsub213ps => (1, true, true, false, false),
        M::Vfnmsub231ps => (2, true, true, false, false),
        M::Vfnmsub132pd => (0, true, true, true, false),
        M::Vfnmsub213pd => (1, true, true, true, false),
        M::Vfnmsub231pd => (2, true, true, true, false),
        M::Vfnmsub132ss => (0, true, true, false, true),
        M::Vfnmsub213ss => (1, true, true, false, true),
        M::Vfnmsub231ss => (2, true, true, false, true),
        M::Vfnmsub132sd => (0, true, true, true, true),
        M::Vfnmsub213sd => (1, true, true, true, true),
        M::Vfnmsub231sd => (2, true, true, true, true),
        _ => return None,
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) >> 15) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7F80_0000 | ((mant | 0x200) << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn round_inc(sign: u16, lsb: u16, rem: u32, half: u32, rc: u8) -> bool {
    match rc & 3 {
        0 => rem > half || (rem == half && (lsb & 1) != 0),
        1 => rem != 0 && sign != 0,
        2 => rem != 0 && sign == 0,
        _ => false,
    }
}

fn f32_to_f16(x: f32, rc: u8) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            (sign << 15) | 0x7C00
        } else {
            (sign << 15) | 0x7E00 | ((mant >> 13) as u16 & 0x3FF)
        };
    }
    let unbiased = exp as i32 - 127;
    if unbiased > 15 {
        let to_max = match rc & 3 {
            1 => sign == 0,
            2 => sign != 0,
            3 => true,
            _ => false,
        };
        return (sign << 15) | if to_max { 0x7BFF } else { 0x7C00 };
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        let rem = mant & 0x1FFF;
        let inc = round_inc(sign, h_mant, rem, 0x1000, rc);
        let mag = (h_exp | h_mant).wrapping_add(u16::from(inc));
        return (sign << 15) | mag.min(0x7C00);
    }
    if unbiased >= -25 {
        let full = mant | 0x80_0000;
        let shift = (-1 - unbiased) as u32; // 14..=24
        let h_mant = (full >> shift) as u16;
        let mask = (1u32 << shift) - 1;
        let rem = full & mask;
        let half = 1u32 << (shift - 1);
        let inc = round_inc(sign, h_mant, rem, half, rc);
        return (sign << 15) | h_mant.wrapping_add(u16::from(inc));
    }
    let nonzero = exp != 0 || mant != 0;
    let inc = nonzero && matches!((rc & 3, sign), (1, 1) | (2, 0));
    (sign << 15) | u16::from(inc)
}

pub(super) fn shuffle_ps(a: [u8; 16], b: [u8; 16], imm: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    let get = |src: &[u8; 16], sel: u8| -> [u8; 4] {
        let i = (sel as usize & 3) * 4;
        src[i..i + 4].try_into().unwrap()
    };
    out[0..4].copy_from_slice(&get(&a, imm));
    out[4..8].copy_from_slice(&get(&a, imm >> 2));
    out[8..12].copy_from_slice(&get(&b, imm >> 4));
    out[12..16].copy_from_slice(&get(&b, imm >> 6));
    out
}
pub(super) fn shuffle_pd(a: [u8; 16], b: [u8; 16], imm: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    let a0 = if imm & 1 == 0 { &a[0..8] } else { &a[8..16] };
    let b0 = if imm & 2 == 0 { &b[0..8] } else { &b[8..16] };
    out[0..8].copy_from_slice(a0);
    out[8..16].copy_from_slice(b0);
    out
}
pub(super) fn pshufd_128(a: [u8; 16], imm: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    for lane in 0..4 {
        let sel = ((imm >> (lane * 2)) & 3) as usize;
        out[lane * 4..lane * 4 + 4].copy_from_slice(&a[sel * 4..sel * 4 + 4]);
    }
    out
}

impl Cpu64 {
    fn get_vec(&self, idx: usize) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(&self.xmm[idx]);
        out[16..].copy_from_slice(&self.ymm_hi[idx]);
        out
    }
    fn set_vec(&mut self, idx: usize, wide: bool, val: [u8; 32]) {
        self.xmm[idx].copy_from_slice(&val[..16]);
        if wide {
            self.ymm_hi[idx].copy_from_slice(&val[16..]);
        } else {
            self.ymm_hi[idx] = [0u8; 16];
        }
    }
    fn avx_read_op(&self, i: &Instruction, op: u32, mem: &Memory, size: usize) -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        match i.op_kind(op) {
            OpKind::Register => {
                let (idx, wide) = vec_idx(i.op_register(op))?;
                let full = self.get_vec(idx);
                let n = if wide { size.min(32) } else { size.min(16) };
                out[..n].copy_from_slice(&full[..n]);
            }
            OpKind::Memory => {
                let addr = self.address(i)?;
                mem.read(addr, &mut out[..size.min(32)])?;
            }
            _ => return Err(format!("unsupported AVX source operand {op}")),
        }
        Ok(out)
    }
    fn avx_write_op(&mut self, i: &Instruction, op: u32, val: [u8; 32], mem: &mut Memory) -> Result<(), String> {
        match i.op_kind(op) {
            OpKind::Register => {
                let (idx, wide) = vec_idx(i.op_register(op))?;
                self.set_vec(idx, wide, val);
                Ok(())
            }
            OpKind::Memory => {
                let size = i.memory_size().size().min(32);
                mem.write(self.address(i)?, &val[..size])
            }
            _ => Err(format!("unsupported AVX dest operand {op}")),
        }
    }
    fn avx_op_width(&self, i: &Instruction) -> usize {
        for op in 0..i.op_count() {
            if i.op_kind(op) == OpKind::Register && is_ymm(i.op_register(op)) {
                return 32;
            }
        }
        16
    }
    fn avx_ucomi(&mut self, unordered: bool, less: bool, eq: bool) {
        self.rflags &= !ARITH;
        if unordered {
            self.rflags |= ZF | PF | CF;
        } else if less {
            self.rflags |= CF;
        } else if eq {
            self.rflags |= ZF;
        }
    }

    pub(super) fn execute_avx(&mut self, i: &Instruction, mem: &mut Memory) -> Result<(), String> {
        let m = i.mnemonic();
        let w = self.avx_op_width(i);
        let wide = w == 32;
        let f32_lanes = w / 4;
        let f64_lanes = w / 8;

        match m {
            M::Vmovaps | M::Vmovups | M::Vmovapd | M::Vmovupd | M::Vmovdqa | M::Vmovdqu | M::Vmovntdq => {
                let v = self.avx_read_op(i, 1, mem, w)?;
                self.avx_write_op(i, 0, v, mem)?;
            }
            M::Vpmaskmovd | M::Vmaskmovps | M::Vpmaskmovq | M::Vmaskmovpd => {
                let is64 = matches!(m, M::Vpmaskmovq | M::Vmaskmovpd);
                let lane_bytes = if is64 { 8 } else { 4 };
                let lanes = w / lane_bytes;
                let mask_vec = self.avx_read_op(i, 1, mem, w)?;
                let base_addr = self.address(i)?;
                if i.op0_kind() == OpKind::Memory {
                    let src = self.avx_read_op(i, 2, mem, w)?;
                    for k in 0..lanes {
                        let sign_byte = mask_vec[(k + 1) * lane_bytes - 1];
                        if (sign_byte & 0x80) != 0 {
                            let off = k * lane_bytes;
                            mem.write(base_addr + off as u64, &src[off..off + lane_bytes])?;
                        }
                    }
                } else {
                    let mut out = [0u8; 32];
                    for k in 0..lanes {
                        let sign_byte = mask_vec[(k + 1) * lane_bytes - 1];
                        if (sign_byte & 0x80) != 0 {
                            let off = k * lane_bytes;
                            mem.read(base_addr + off as u64, &mut out[off..off + lane_bytes])?;
                        }
                    }
                    let (d, dw) = vec_idx(i.op0_register())?;
                    self.set_vec(d, dw, out);
                }
            }
            M::Vmovss => {
                if i.op_count() == 3 {
                    let mut a = self.avx_read_op(i, 1, mem, 16)?;
                    let b = self.avx_read_op(i, 2, mem, 4)?;
                    a[..4].copy_from_slice(&b[..4]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, a);
                } else if i.op0_kind() == OpKind::Memory {
                    let v = self.avx_read_op(i, 1, mem, 4)?;
                    mem.write(self.address(i)?, &v[..4])?;
                } else {
                    let mut v = [0u8; 32];
                    let b = self.avx_read_op(i, 1, mem, 4)?;
                    v[..4].copy_from_slice(&b[..4]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, v);
                }
            }
            M::Vmovsd => {
                if i.op_count() == 3 {
                    let mut a = self.avx_read_op(i, 1, mem, 16)?;
                    let b = self.avx_read_op(i, 2, mem, 8)?;
                    a[..8].copy_from_slice(&b[..8]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, a);
                } else if i.op0_kind() == OpKind::Memory {
                    let v = self.avx_read_op(i, 1, mem, 8)?;
                    mem.write(self.address(i)?, &v[..8])?;
                } else {
                    let mut v = [0u8; 32];
                    let b = self.avx_read_op(i, 1, mem, 8)?;
                    v[..8].copy_from_slice(&b[..8]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, v);
                }
            }
            M::Vmovd => {
                if matches!(i.op0_kind(), OpKind::Register)
                    && (R::XMM0..=R::XMM15).contains(&i.op0_register())
                {
                    let val = self.read(i, 1, mem)? as u32;
                    let mut out = [0u8; 32];
                    out[..4].copy_from_slice(&val.to_le_bytes());
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, out);
                } else {
                    let v = self.avx_read_op(i, 1, mem, 4)?;
                    let val = u32::from_le_bytes(v[..4].try_into().unwrap()) as u64;
                    self.write(i, 0, val, mem)?;
                }
            }
            M::Vmovq => {
                if matches!(i.op0_kind(), OpKind::Register)
                    && (R::XMM0..=R::XMM15).contains(&i.op0_register())
                {
                    let val = if i.op1_kind() == OpKind::Register
                        && (R::XMM0..=R::XMM15).contains(&i.op1_register())
                    {
                        u64_at(&self.avx_read_op(i, 1, mem, 8)?, 0)
                    } else {
                        self.read(i, 1, mem)?
                    };
                    let mut out = [0u8; 32];
                    out[..8].copy_from_slice(&val.to_le_bytes());
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, out);
                } else {
                    let v = self.avx_read_op(i, 1, mem, 8)?;
                    let val = u64_at(&v, 0);
                    self.write(i, 0, val, mem)?;
                }
            }
            M::Vmovlps | M::Vmovlpd => {
                if i.op0_kind() == OpKind::Memory {
                    let v = self.avx_read_op(i, 1, mem, 8)?;
                    mem.write(self.address(i)?, &v[..8])?;
                } else {
                    let mut a = self.avx_read_op(i, 1, mem, 16)?;
                    let b = self.avx_read_op(i, 2, mem, 8)?;
                    a[..8].copy_from_slice(&b[..8]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, a);
                }
            }
            M::Vmovhps | M::Vmovhpd => {
                if i.op0_kind() == OpKind::Memory {
                    let v = self.avx_read_op(i, 1, mem, 16)?;
                    mem.write(self.address(i)?, &v[8..16])?;
                } else {
                    let mut a = self.avx_read_op(i, 1, mem, 16)?;
                    let b = self.avx_read_op(i, 2, mem, 8)?;
                    a[8..16].copy_from_slice(&b[..8]);
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, a);
                }
            }
            M::Vmovlhps => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 16)?;
                a[8..16].copy_from_slice(&b[..8]);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vmovhlps => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 16)?;
                a[..8].copy_from_slice(&b[8..16]);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vmovshdup => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for lane in (0..f32_lanes).step_by(2) {
                    let v = u32_at(&s, lane + 1);
                    set_u32_at(&mut out, lane, v);
                    set_u32_at(&mut out, lane + 1, v);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vmovsldup => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for lane in (0..f32_lanes).step_by(2) {
                    let v = u32_at(&s, lane);
                    set_u32_at(&mut out, lane, v);
                    set_u32_at(&mut out, lane + 1, v);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vmovddup => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for half in 0..(w / 16) {
                    let v = u64_at(&s, half * 2);
                    set_u64_at(&mut out, half * 2, v);
                    set_u64_at(&mut out, half * 2 + 1, v);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vbroadcastss | M::Vpbroadcastd => {
                let s = self.avx_read_op(i, 1, mem, 4)?;
                let val = u32_at(&s, 0);
                let mut out = [0u8; 32];
                for lane in 0..f32_lanes {
                    set_u32_at(&mut out, lane, val);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vbroadcastsd | M::Vpbroadcastq => {
                let s = self.avx_read_op(i, 1, mem, 8)?;
                let val = u64_at(&s, 0);
                let mut out = [0u8; 32];
                for lane in 0..f64_lanes {
                    set_u64_at(&mut out, lane, val);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpbroadcastb => {
                let s = self.avx_read_op(i, 1, mem, 1)?;
                let out = [s[0]; 32];
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpbroadcastw => {
                let s = self.avx_read_op(i, 1, mem, 2)?;
                let mut out = [0u8; 32];
                for lane in 0..(w / 2) {
                    out[lane * 2..lane * 2 + 2].copy_from_slice(&s[..2]);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vaddps | M::Vsubps | M::Vmulps | M::Vdivps | M::Vminps | M::Vmaxps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for lane in 0..f32_lanes {
                    let x = f32_at(&a, lane);
                    let y = f32_at(&b, lane);
                    let r = match m {
                        M::Vaddps => x + y,
                        M::Vsubps => x - y,
                        M::Vmulps => x * y,
                        M::Vdivps => x / y,
                        M::Vminps => x86_min_f32(x, y),
                        _ => x86_max_f32(x, y),
                    };
                    set_f32_at(&mut out, lane, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vsqrtps => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for lane in 0..f32_lanes {
                    set_f32_at(&mut out, lane, f32_at(&s, lane).sqrt());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vhaddps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 4;
                    set_f32_at(&mut out, base, f32_at(&a, base) + f32_at(&a, base + 1));
                    set_f32_at(&mut out, base + 1, f32_at(&a, base + 2) + f32_at(&a, base + 3));
                    set_f32_at(&mut out, base + 2, f32_at(&b, base) + f32_at(&b, base + 1));
                    set_f32_at(&mut out, base + 3, f32_at(&b, base + 2) + f32_at(&b, base + 3));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vaddpd | M::Vsubpd | M::Vmulpd | M::Vdivpd | M::Vminpd | M::Vmaxpd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for lane in 0..f64_lanes {
                    let x = f64_at(&a, lane);
                    let y = f64_at(&b, lane);
                    let r = match m {
                        M::Vaddpd => x + y,
                        M::Vsubpd => x - y,
                        M::Vmulpd => x * y,
                        M::Vdivpd => x / y,
                        M::Vminpd => x86_min_f64(x, y),
                        _ => x86_max_f64(x, y),
                    };
                    set_f64_at(&mut out, lane, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vsqrtpd => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for lane in 0..f64_lanes {
                    set_f64_at(&mut out, lane, f64_at(&s, lane).sqrt());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vaddss | M::Vsubss | M::Vmulss | M::Vdivss | M::Vminss | M::Vmaxss | M::Vsqrtss => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 4)?;
                let x = f32_at(&a, 0);
                let y = f32_at(&b, 0);
                let r = match m {
                    M::Vaddss => x + y,
                    M::Vsubss => x - y,
                    M::Vmulss => x * y,
                    M::Vdivss => x / y,
                    M::Vminss => x86_min_f32(x, y),
                    M::Vmaxss => x86_max_f32(x, y),
                    _ => y.sqrt(),
                };
                set_f32_at(&mut a, 0, r);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vaddsd | M::Vsubsd | M::Vmulsd | M::Vdivsd | M::Vminsd | M::Vmaxsd | M::Vsqrtsd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 8)?;
                let x = f64_at(&a, 0);
                let y = f64_at(&b, 0);
                let r = match m {
                    M::Vaddsd => x + y,
                    M::Vsubsd => x - y,
                    M::Vmulsd => x * y,
                    M::Vdivsd => x / y,
                    M::Vminsd => x86_min_f64(x, y),
                    M::Vmaxsd => x86_max_f64(x, y),
                    _ => y.sqrt(),
                };
                set_f64_at(&mut a, 0, r);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vxorps | M::Vxorpd | M::Vpxor | M::Vandps | M::Vandpd | M::Vpand | M::Vandnps
            | M::Vandnpd | M::Vpandn | M::Vorps | M::Vorpd | M::Vpor => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..w {
                    out[k] = match m {
                        M::Vxorps | M::Vxorpd | M::Vpxor => a[k] ^ b[k],
                        M::Vandps | M::Vandpd | M::Vpand => a[k] & b[k],
                        M::Vandnps | M::Vandnpd | M::Vpandn => (!a[k]) & b[k],
                        _ => a[k] | b[k],
                    };
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpaddb | M::Vpsubb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..w {
                    out[k] = if m == M::Vpaddb { a[k].wrapping_add(b[k]) } else { a[k].wrapping_sub(b[k]) };
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpaddw | M::Vpsubw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let x = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let y = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                    let r = if m == M::Vpaddw { x.wrapping_add(y) } else { x.wrapping_sub(y) };
                    out[k * 2..k * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpaddd | M::Vpsubd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let r = if m == M::Vpaddd {
                        u32_at(&a, k).wrapping_add(u32_at(&b, k))
                    } else {
                        u32_at(&a, k).wrapping_sub(u32_at(&b, k))
                    };
                    set_u32_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpaddq | M::Vpsubq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let r = if m == M::Vpaddq {
                        u64_at(&a, k).wrapping_add(u64_at(&b, k))
                    } else {
                        u64_at(&a, k).wrapping_sub(u64_at(&b, k))
                    };
                    set_u64_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmuludq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let x = u32_at(&a, k * 2) as u64;
                    let y = u32_at(&b, k * 2) as u64;
                    set_u64_at(&mut out, k, x.wrapping_mul(y));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpeqb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..w {
                    out[k] = if a[k] == b[k] { 0xFF } else { 0 };
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpeqw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let eq = a[k * 2..k * 2 + 2] == b[k * 2..k * 2 + 2];
                    let fill = if eq { 0xFF } else { 0 };
                    out[k * 2] = fill;
                    out[k * 2 + 1] = fill;
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpeqd | M::Vpcmpgtd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let cond = if m == M::Vpcmpeqd {
                        u32_at(&a, k) == u32_at(&b, k)
                    } else {
                        (u32_at(&a, k) as i32) > (u32_at(&b, k) as i32)
                    };
                    set_u32_at(&mut out, k, if cond { u32::MAX } else { 0 });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpeqq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    set_u64_at(&mut out, k, if u64_at(&a, k) == u64_at(&b, k) { u64::MAX } else { 0 });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsrlq | M::Vpsllq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let cnt = if i.op2_kind() == OpKind::Immediate8 {
                    i.immediate8() as u64
                } else {
                    u64_at(&self.avx_read_op(i, 2, mem, 16)?, 0)
                };
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let r = if cnt >= 64 {
                        0
                    } else if m == M::Vpsrlq {
                        u64_at(&a, k) >> cnt
                    } else {
                        u64_at(&a, k) << cnt
                    };
                    set_u64_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsrld | M::Vpslld | M::Vpsrad => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let cnt = if i.op2_kind() == OpKind::Immediate8 {
                    i.immediate8() as u64
                } else {
                    u64_at(&self.avx_read_op(i, 2, mem, 16)?, 0)
                };
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let v = u32_at(&a, k);
                    let r = match m {
                        M::Vpsrld => if cnt >= 32 { 0 } else { v >> cnt },
                        M::Vpslld => if cnt >= 32 { 0 } else { v << cnt },
                        _ => ((v as i32) >> cnt.min(31)) as u32,
                    };
                    set_u32_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsrlw | M::Vpsllw | M::Vpsraw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let cnt = if i.op2_kind() == OpKind::Immediate8 {
                    i.immediate8() as u64
                } else {
                    u64_at(&self.avx_read_op(i, 2, mem, 16)?, 0)
                };
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let v = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let r = match m {
                        M::Vpsrlw => if cnt >= 16 { 0 } else { v >> cnt },
                        M::Vpsllw => if cnt >= 16 { 0 } else { v << cnt },
                        _ => ((v as i16) >> cnt.min(15)) as u16,
                    };
                    out[k * 2..k * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsllvd | M::Vpsrlvd | M::Vpsravd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let v = u32_at(&a, k);
                    let cnt = u32_at(&b, k);
                    let r = match m {
                        M::Vpsllvd => if cnt >= 32 { 0 } else { v << cnt },
                        M::Vpsrlvd => if cnt >= 32 { 0 } else { v >> cnt },
                        _ => ((v as i32) >> cnt.min(31)) as u32,
                    };
                    set_u32_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsllvq | M::Vpsrlvq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let v = u64_at(&a, k);
                    let cnt = u64_at(&b, k);
                    let r = if cnt >= 64 {
                        0
                    } else if m == M::Vpsllvq {
                        v << cnt
                    } else {
                        v >> cnt
                    };
                    set_u64_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpermq | M::Vpermpd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let sel = ((imm >> (k * 2)) & 3) as usize;
                    set_u64_at(&mut out, k, u64_at(&a, sel % f64_lanes));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vperm2i128 | M::Vperm2f128 => {
                let a = self.avx_read_op(i, 1, mem, 32)?;
                let b = self.avx_read_op(i, 2, mem, 32)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for lane in 0..2 {
                    let ctrl = (imm >> (lane * 4)) & 0x0f;
                    let dst = &mut out[lane * 16..(lane + 1) * 16];
                    if (ctrl & 8) != 0 {
                        dst.fill(0);
                    } else {
                        let src = match ctrl & 3 {
                            0 => &a[0..16],
                            1 => &a[16..32],
                            2 => &b[0..16],
                            _ => &b[16..32],
                        };
                        dst.copy_from_slice(src);
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpalignr => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8() as usize;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 16;
                    let mut cat = [0u8; 32];
                    cat[..16].copy_from_slice(&b[base..base + 16]);
                    cat[16..32].copy_from_slice(&a[base..base + 16]);
                    for k in 0..16 {
                        let idx = imm + k;
                        out[base + k] = if idx < 32 { cat[idx] } else { 0 };
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vptest => {
                let a = self.avx_read_op(i, 0, mem, w)?;
                let b = self.avx_read_op(i, 1, mem, w)?;
                let mut and_nz = false;
                let mut andn_nz = false;
                for k in 0..w {
                    if (a[k] & b[k]) != 0 {
                        and_nz = true;
                    }
                    if (!a[k] & b[k]) != 0 {
                        andn_nz = true;
                    }
                }
                self.rflags = (self.rflags & !ARITH)
                    | if !and_nz { ZF } else { 0 }
                    | if !andn_nz { CF } else { 0 };
            }
            M::Vpmulld => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    set_u32_at(&mut out, k, u32_at(&a, k).wrapping_mul(u32_at(&b, k)));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmullw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let va = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let vb = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                    out[k * 2..k * 2 + 2].copy_from_slice(&va.wrapping_mul(vb).to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpgtb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..w {
                    out[k] = if (a[k] as i8) > (b[k] as i8) { 0xff } else { 0 };
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpgtw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let va = i16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let vb = i16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                    let r: u16 = if va > vb { 0xffff } else { 0 };
                    out[k * 2..k * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpcmpgtq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    set_u64_at(
                        &mut out,
                        k,
                        if (u64_at(&a, k) as i64) > (u64_at(&b, k) as i64) {
                            u64::MAX
                        } else {
                            0
                        },
                    );
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxbw => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    out[k * 2..k * 2 + 2].copy_from_slice(&(s[k] as u16).to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxbd => {
                let s = self.avx_read_op(i, 1, mem, if wide { 8 } else { 4 })?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    set_u32_at(&mut out, k, s[k] as u32);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxbq => {
                let s = self.avx_read_op(i, 1, mem, if wide { 4 } else { 2 })?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    set_u64_at(&mut out, k, s[k] as u64);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxwd => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let v = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]) as u32;
                    set_u32_at(&mut out, k, v);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxwq => {
                let s = self.avx_read_op(i, 1, mem, if wide { 8 } else { 4 })?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    let v = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]) as u64;
                    set_u64_at(&mut out, k, v);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovzxdq => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for k in 0..f64_lanes {
                    set_u64_at(&mut out, k, u32_at(&s, k) as u64);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpunpcklbw | M::Vpunpckhbw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let hi = m == M::Vpunpckhbw;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 16;
                    let off = if hi { 8 } else { 0 };
                    for k in 0..8 {
                        out[base + k * 2] = a[base + off + k];
                        out[base + k * 2 + 1] = b[base + off + k];
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpunpcklwd | M::Vpunpckhwd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let hi = m == M::Vpunpckhwd;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 16;
                    let off = if hi { 8 } else { 0 };
                    for k in 0..4 {
                        out[base + k * 4..base + k * 4 + 2]
                            .copy_from_slice(&a[base + off + k * 2..base + off + k * 2 + 2]);
                        out[base + k * 4 + 2..base + k * 4 + 4]
                            .copy_from_slice(&b[base + off + k * 2..base + off + k * 2 + 2]);
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpminub | M::Vpmaxub | M::Vpminsb | M::Vpmaxsb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..w {
                    out[k] = match m {
                        M::Vpminub => a[k].min(b[k]),
                        M::Vpmaxub => a[k].max(b[k]),
                        M::Vpminsb => (a[k] as i8).min(b[k] as i8) as u8,
                        _ => (a[k] as i8).max(b[k] as i8) as u8,
                    };
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpminuw | M::Vpmaxuw | M::Vpminsw | M::Vpmaxsw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..(w / 2) {
                    let va = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let vb = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                    let r = match m {
                        M::Vpminuw => va.min(vb),
                        M::Vpmaxuw => va.max(vb),
                        M::Vpminsw => (va as i16).min(vb as i16) as u16,
                        _ => (va as i16).max(vb as i16) as u16,
                    };
                    out[k * 2..k * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpminud | M::Vpmaxud | M::Vpminsd | M::Vpmaxsd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for k in 0..f32_lanes {
                    let va = u32_at(&a, k);
                    let vb = u32_at(&b, k);
                    let r = match m {
                        M::Vpminud => va.min(vb),
                        M::Vpmaxud => va.max(vb),
                        M::Vpminsd => (va as i32).min(vb as i32) as u32,
                        _ => (va as i32).max(vb as i32) as u32,
                    };
                    set_u32_at(&mut out, k, r);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpsrldq | M::Vpslldq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let shift = (i.immediate8() as usize).min(16);
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 16;
                    if m == M::Vpsrldq {
                        if shift < 16 {
                            out[base..base + 16 - shift]
                                .copy_from_slice(&a[base + shift..base + 16]);
                        }
                    } else if shift < 16 {
                        out[base + shift..base + 16]
                            .copy_from_slice(&a[base..base + 16 - shift]);
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vzeroupper => {
                self.ymm_hi = [[0u8; 16]; 16];
            }
            M::Vshufps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                out[..16].copy_from_slice(&shuffle_ps(a[..16].try_into().unwrap(), b[..16].try_into().unwrap(), imm));
                if wide {
                    out[16..].copy_from_slice(&shuffle_ps(a[16..].try_into().unwrap(), b[16..].try_into().unwrap(), imm));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vshufpd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                out[..16].copy_from_slice(&shuffle_pd(a[..16].try_into().unwrap(), b[..16].try_into().unwrap(), imm));
                if wide {
                    out[16..].copy_from_slice(&shuffle_pd(a[16..].try_into().unwrap(), b[16..].try_into().unwrap(), imm >> 2));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpshufd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                out[..16].copy_from_slice(&pshufd_128(a[..16].try_into().unwrap(), imm));
                if wide {
                    out[16..].copy_from_slice(&pshufd_128(a[16..].try_into().unwrap(), imm));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpshufb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 16;
                    for k in 0..16 {
                        let ctrl = b[base + k];
                        out[base + k] = if (ctrl & 0x80) != 0 {
                            0
                        } else {
                            a[base + (ctrl & 0x0f) as usize]
                        };
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpermilps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                if i.op2_kind() == OpKind::Immediate8 {
                    let imm = i.immediate8();
                    out[..16].copy_from_slice(&pshufd_128(a[..16].try_into().unwrap(), imm));
                    if wide {
                        out[16..].copy_from_slice(&pshufd_128(a[16..].try_into().unwrap(), imm));
                    }
                } else {
                    let sel = self.avx_read_op(i, 2, mem, w)?;
                    for h in 0..(w / 16) {
                        for l in 0..4 {
                            let s = (u32_at(&sel, h * 4 + l) & 3) as usize;
                            set_u32_at(&mut out, h * 4 + l, u32_at(&a, h * 4 + s));
                        }
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpermd => {
                let idx = self.avx_read_op(i, 1, mem, 32)?;
                let src = self.avx_read_op(i, 2, mem, 32)?;
                let mut out = [0u8; 32];
                for l in 0..8 {
                    let s = (u32_at(&idx, l) & 7) as usize;
                    set_u32_at(&mut out, l, u32_at(&src, s));
                }
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, true, out);
            }
            M::Vunpcklps | M::Vunpckhps | M::Vpunpckldq | M::Vpunpckhdq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let off = if matches!(m, M::Vunpcklps | M::Vpunpckldq) { 0 } else { 2 };
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 4;
                    set_u32_at(&mut out, base, u32_at(&a, base + off));
                    set_u32_at(&mut out, base + 1, u32_at(&b, base + off));
                    set_u32_at(&mut out, base + 2, u32_at(&a, base + off + 1));
                    set_u32_at(&mut out, base + 3, u32_at(&b, base + off + 1));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vunpcklpd | M::Vunpckhpd | M::Vpunpcklqdq | M::Vpunpckhqdq => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let off = if matches!(m, M::Vunpcklpd | M::Vpunpcklqdq) { 0 } else { 1 };
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    let base = h * 2;
                    set_u64_at(&mut out, base, u64_at(&a, base + off));
                    set_u64_at(&mut out, base + 1, u64_at(&b, base + off));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vblendps | M::Vpblendd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    set_u32_at(&mut out, l, if (imm & (1 << l)) != 0 { u32_at(&b, l) } else { u32_at(&a, l) });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vblendpd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_u64_at(&mut out, l, if (imm & (1 << l)) != 0 { u64_at(&b, l) } else { u64_at(&a, l) });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vblendvps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mask = self.avx_read_op(i, 3, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    let take_b = (u32_at(&mask, l) & 0x8000_0000) != 0;
                    set_u32_at(&mut out, l, if take_b { u32_at(&b, l) } else { u32_at(&a, l) });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vblendvpd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mask = self.avx_read_op(i, 3, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    let take_b = (u64_at(&mask, l) & (1u64 << 63)) != 0;
                    set_u64_at(&mut out, l, if take_b { u64_at(&b, l) } else { u64_at(&a, l) });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vinsertps => {
                let a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, if i.op2_kind() == OpKind::Memory { 4 } else { 16 })?;
                let imm = i.immediate8();
                let count_s = if i.op2_kind() == OpKind::Memory { 0 } else { ((imm >> 6) & 3) as usize };
                let count_d = ((imm >> 4) & 3) as usize;
                let zmask = imm & 0x0F;
                let mut out = a;
                set_u32_at(&mut out, count_d, u32_at(&b, count_s));
                for l in 0..4 {
                    if (zmask & (1 << l)) != 0 {
                        set_u32_at(&mut out, l, 0);
                    }
                }
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, out);
            }
            M::Vextractps | M::Vpextrd => {
                let s = self.avx_read_op(i, 1, mem, 16)?;
                let lane = (i.immediate8() & 3) as usize;
                let val = u32_at(&s, lane) as u64;
                self.write(i, 0, val, mem)?;
            }
            M::Vpextrb => {
                let s = self.avx_read_op(i, 1, mem, 16)?;
                let lane = (i.immediate8() & 15) as usize;
                self.write(i, 0, s[lane] as u64, mem)?;
            }
            M::Vpextrw => {
                let s = self.avx_read_op(i, 1, mem, 16)?;
                let lane = (i.immediate8() & 7) as usize;
                let val = u16::from_le_bytes([s[lane * 2], s[lane * 2 + 1]]) as u64;
                self.write(i, 0, val, mem)?;
            }
            M::Vpextrq => {
                let s = self.avx_read_op(i, 1, mem, 16)?;
                let lane = (i.immediate8() & 1) as usize;
                self.write(i, 0, u64_at(&s, lane), mem)?;
            }
            M::Vpinsrd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let val = self.read(i, 2, mem)? as u32;
                let lane = (i.immediate8() & 3) as usize;
                set_u32_at(&mut a, lane, val);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vextracti128 | M::Vextractf128 => {
                let s = self.avx_read_op(i, 1, mem, 32)?;
                let hi = (i.immediate8() & 1) != 0;
                let mut out = [0u8; 32];
                if hi {
                    out[..16].copy_from_slice(&s[16..]);
                } else {
                    out[..16].copy_from_slice(&s[..16]);
                }
                if i.op0_kind() == OpKind::Memory {
                    mem.write(self.address(i)?, &out[..16])?;
                } else {
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, out);
                }
            }
            M::Vinserti128 | M::Vinsertf128 => {
                let mut a = self.avx_read_op(i, 1, mem, 32)?;
                let b = self.avx_read_op(i, 2, mem, 16)?;
                if (i.immediate8() & 1) != 0 {
                    a[16..].copy_from_slice(&b[..16]);
                } else {
                    a[..16].copy_from_slice(&b[..16]);
                }
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, true, a);
            }
            M::Vpackssdw => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    for l in 0..4 {
                        let va = (u32_at(&a, h * 4 + l) as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                        let vb = (u32_at(&b, h * 4 + l) as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                        let oa = h * 16 + l * 2;
                        out[oa..oa + 2].copy_from_slice(&va.to_le_bytes());
                        out[oa + 8..oa + 10].copy_from_slice(&vb.to_le_bytes());
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpacksswb => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let mut out = [0u8; 32];
                for h in 0..(w / 16) {
                    for l in 0..8 {
                        let oa = h * 16 + l * 2;
                        let va = (i16::from_le_bytes([a[oa], a[oa + 1]]) as i32)
                            .clamp(i8::MIN as i32, i8::MAX as i32) as i8 as u8;
                        let vb = (i16::from_le_bytes([b[oa], b[oa + 1]]) as i32)
                            .clamp(i8::MIN as i32, i8::MAX as i32) as i8 as u8;
                        out[h * 16 + l] = va;
                        out[h * 16 + 8 + l] = vb;
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovsxbd => {
                let s = self.avx_read_op(i, 1, mem, if wide { 8 } else { 4 })?;
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    set_u32_at(&mut out, l, (s[l] as i8 as i32) as u32);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vpmovsxdq => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_u64_at(&mut out, l, (u32_at(&s, l) as i32 as i64) as u64);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vmovmskps => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut mask = 0u64;
                for l in 0..f32_lanes {
                    if (u32_at(&s, l) & 0x8000_0000) != 0 {
                        mask |= 1u64 << l;
                    }
                }
                self.write(i, 0, mask, mem)?;
            }
            M::Vmovmskpd => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut mask = 0u64;
                for l in 0..f64_lanes {
                    if (u64_at(&s, l) & (1u64 << 63)) != 0 {
                        mask |= 1u64 << l;
                    }
                }
                self.write(i, 0, mask, mem)?;
            }
            M::Vpmovmskb => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut mask = 0u64;
                for k in 0..w {
                    if (s[k] & 0x80) != 0 {
                        mask |= 1u64 << k;
                    }
                }
                self.write(i, 0, mask, mem)?;
            }
            M::Vtestps => {
                let a = self.avx_read_op(i, 0, mem, w)?;
                let b = self.avx_read_op(i, 1, mem, w)?;
                let mut and_zero = true;
                let mut andn_zero = true;
                for l in 0..f32_lanes {
                    let sa = u32_at(&a, l) & 0x8000_0000;
                    let sb = u32_at(&b, l) & 0x8000_0000;
                    if (sa & sb) != 0 { and_zero = false; }
                    if ((!sa) & sb) != 0 { andn_zero = false; }
                }
                self.rflags &= !(ZF | CF | PF | AF | SF | OF);
                if and_zero { self.rflags |= ZF; }
                if andn_zero { self.rflags |= CF; }
            }
            M::Vtestpd => {
                let a = self.avx_read_op(i, 0, mem, w)?;
                let b = self.avx_read_op(i, 1, mem, w)?;
                let mut and_zero = true;
                let mut andn_zero = true;
                for l in 0..f64_lanes {
                    let sa = u64_at(&a, l) & (1u64 << 63);
                    let sb = u64_at(&b, l) & (1u64 << 63);
                    if (sa & sb) != 0 { and_zero = false; }
                    if ((!sa) & sb) != 0 { andn_zero = false; }
                }
                self.rflags &= !(ZF | CF | PF | AF | SF | OF);
                if and_zero { self.rflags |= ZF; }
                if andn_zero { self.rflags |= CF; }
            }
            M::Vucomiss | M::Vcomiss => {
                let a = f32_at(&self.avx_read_op(i, 0, mem, 4)?, 0);
                let b = f32_at(&self.avx_read_op(i, 1, mem, 4)?, 0);
                self.avx_ucomi(a.is_nan() || b.is_nan(), a < b, a == b);
            }
            M::Vucomisd | M::Vcomisd => {
                let a = f64_at(&self.avx_read_op(i, 0, mem, 8)?, 0);
                let b = f64_at(&self.avx_read_op(i, 1, mem, 8)?, 0);
                self.avx_ucomi(a.is_nan() || b.is_nan(), a < b, a == b);
            }
            M::Vcmpps => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    set_u32_at(&mut out, l, if cmp_f32(f32_at(&a, l), f32_at(&b, l), imm) { u32::MAX } else { 0 });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcmpss => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 4)?;
                let imm = i.immediate8();
                let res = if cmp_f32(f32_at(&a, 0), f32_at(&b, 0), imm) { u32::MAX } else { 0 };
                set_u32_at(&mut a, 0, res);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vcmppd => {
                let a = self.avx_read_op(i, 1, mem, w)?;
                let b = self.avx_read_op(i, 2, mem, w)?;
                let imm = i.immediate8();
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_u64_at(&mut out, l, if cmp_f64(f64_at(&a, l), f64_at(&b, l), imm) { u64::MAX } else { 0 });
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcmpsd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 8)?;
                let imm = i.immediate8();
                let res = if cmp_f64(f64_at(&a, 0), f64_at(&b, 0), imm) { u64::MAX } else { 0 };
                set_u64_at(&mut a, 0, res);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vcvttps2dq | M::Vcvtps2dq => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    let x = f32_at(&s, l);
                    let r = if m == M::Vcvttps2dq {
                        x.trunc()
                    } else {
                        round_f32_mxcsr(x, self.mxcsr)
                    };
                    let iv = if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                        i32::MIN as u32
                    } else {
                        (r as i32) as u32
                    };
                    set_u32_at(&mut out, l, iv);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcvtdq2ps => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f32_lanes {
                    set_f32_at(&mut out, l, (u32_at(&s, l) as i32) as f32);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcvtdq2pd => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_f64_at(&mut out, l, (u32_at(&s, l) as i32) as f64);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcvttpd2dq | M::Vcvtpd2dq => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    let x = f64_at(&s, l);
                    let r = if m == M::Vcvttpd2dq {
                        x.trunc()
                    } else {
                        round_f64_mxcsr(x, self.mxcsr)
                    };
                    let iv = if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                        i32::MIN as u32
                    } else {
                        (r as i32) as u32
                    };
                    set_u32_at(&mut out, l, iv);
                }
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, out);
            }
            M::Vcvttss2si | M::Vcvtss2si => {
                let s = f32_at(&self.avx_read_op(i, 1, mem, 4)?, 0);
                let r = if m == M::Vcvttss2si {
                    s.trunc()
                } else {
                    round_f32_mxcsr(s, self.mxcsr)
                };
                let is64 = Self::width(i, 0)? == 64;
                let v = if is64 {
                    if !r.is_finite() || r >= 9223372036854775808.0 || r < -9223372036854775808.0 {
                        i64::MIN as u64
                    } else {
                        (r as i64) as u64
                    }
                } else if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                    i32::MIN as u32 as u64
                } else {
                    (r as i32) as u32 as u64
                };
                self.write(i, 0, v, mem)?;
            }
            M::Vcvtsi2ss => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let is64 = Self::width(i, 2)? == 64;
                let raw = self.read(i, 2, mem)?;
                let val = if is64 { raw as i64 as f32 } else { raw as i32 as f32 };
                set_f32_at(&mut a, 0, val);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vcvttsd2si | M::Vcvtsd2si => {
                let s = f64_at(&self.avx_read_op(i, 1, mem, 8)?, 0);
                let r = if m == M::Vcvttsd2si {
                    s.trunc()
                } else {
                    round_f64_mxcsr(s, self.mxcsr)
                };
                let is64 = Self::width(i, 0)? == 64;
                let v = if is64 {
                    if !r.is_finite() || r >= 9223372036854775808.0 || r < -9223372036854775808.0 {
                        i64::MIN as u64
                    } else {
                        (r as i64) as u64
                    }
                } else if !r.is_finite() || r >= 2147483648.0 || r < -2147483648.0 {
                    i32::MIN as u32 as u64
                } else {
                    (r as i32) as u32 as u64
                };
                self.write(i, 0, v, mem)?;
            }
            M::Vcvtsi2sd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let is64 = Self::width(i, 2)? == 64;
                let raw = self.read(i, 2, mem)?;
                let val = if is64 { raw as i64 as f64 } else { raw as i32 as f64 };
                set_f64_at(&mut a, 0, val);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vcvtps2pd => {
                let s = self.avx_read_op(i, 1, mem, if wide { 16 } else { 8 })?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_f64_at(&mut out, l, f32_at(&s, l) as f64);
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcvtpd2ps => {
                let s = self.avx_read_op(i, 1, mem, w)?;
                let mut out = [0u8; 32];
                for l in 0..f64_lanes {
                    set_f32_at(&mut out, l, f64_at(&s, l) as f32);
                }
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, out);
            }
            M::Vcvtss2sd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 4)?;
                set_f64_at(&mut a, 0, f32_at(&b, 0) as f64);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vcvtsd2ss => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 8)?;
                set_f32_at(&mut a, 0, f64_at(&b, 0) as f32);
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vroundss => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 4)?;
                set_f32_at(&mut a, 0, round_f32(f32_at(&b, 0), i.immediate8()));
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vroundsd => {
                let mut a = self.avx_read_op(i, 1, mem, 16)?;
                let b = self.avx_read_op(i, 2, mem, 8)?;
                set_f64_at(&mut a, 0, round_f64(f64_at(&b, 0), i.immediate8()));
                let (d, _) = vec_idx(i.op0_register())?;
                self.set_vec(d, false, a);
            }
            M::Vldmxcsr => {
                let value = self.read(i, 0, mem)? as u32;
                if value & !0xffff != 0 {
                    return Err("reserved MXCSR bits (#GP)".into());
                }
                self.mxcsr = value;
                crate::simd::host::reconfigure(value);
            }
            M::Vstmxcsr => {
                crate::simd::host::sync_mxcsr(&mut self.mxcsr);
                self.write(i, 0, self.mxcsr as u64, mem)?;
            }
            M::Vcvtph2ps => {
                let src_bytes = if wide { 16 } else { 8 };
                let s = self.avx_read_op(i, 1, mem, src_bytes)?;
                let mut out = [0u8; 32];
                for lane in 0..f32_lanes {
                    let h = u16::from_le_bytes([s[lane * 2], s[lane * 2 + 1]]);
                    set_f32_at(&mut out, lane, f16_to_f32(h));
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw, out);
            }
            M::Vcvtps2ph => {
                let src_wide = i.op1_kind() == OpKind::Register && is_ymm(i.op1_register());
                let lanes = if src_wide { 8 } else { 4 };
                let s = self.avx_read_op(i, 1, mem, lanes * 4)?;
                let imm = i.immediate8();
                let rc = if (imm & 4) != 0 {
                    ((self.mxcsr >> 13) & 3) as u8
                } else {
                    imm & 3
                };
                let mut out = [0u8; 32];
                for lane in 0..lanes {
                    let h = f32_to_f16(f32_at(&s, lane), rc);
                    out[lane * 2..lane * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                if i.op0_kind() == OpKind::Memory {
                    mem.write(self.address(i)?, &out[..lanes * 2])?;
                } else {
                    let (d, _) = vec_idx(i.op0_register())?;
                    self.set_vec(d, false, out);
                }
            }
            m if fma_desc(m).is_some() => {
                let (order, neg_prod, neg_add, is_f64, is_scalar) = fma_desc(m).unwrap();
                let op_w = if is_scalar {
                    if is_f64 { 8 } else { 4 }
                } else {
                    w
                };
                let v0 = self.avx_read_op(i, 0, mem, if is_scalar { 16 } else { w })?;
                let v1 = self.avx_read_op(i, 1, mem, if is_scalar { 16 } else { w })?;
                let v2 = self.avx_read_op(i, 2, mem, op_w)?;
                let (a, b, c) = match order {
                    0 => (&v0, &v2, &v1),
                    1 => (&v0, &v1, &v2),
                    _ => (&v1, &v2, &v0),
                };
                let mut out = if is_scalar { v0 } else { [0u8; 32] };
                if is_f64 {
                    let n = if is_scalar { 1 } else { f64_lanes };
                    for lane in 0..n {
                        let p = if neg_prod { -f64_at(a, lane) } else { f64_at(a, lane) };
                        let q = if neg_add { -f64_at(c, lane) } else { f64_at(c, lane) };
                        set_f64_at(&mut out, lane, p.mul_add(f64_at(b, lane), q));
                    }
                } else {
                    let n = if is_scalar { 1 } else { f32_lanes };
                    for lane in 0..n {
                        let p = if neg_prod { -f32_at(a, lane) } else { f32_at(a, lane) };
                        let q = if neg_add { -f32_at(c, lane) } else { f32_at(c, lane) };
                        set_f32_at(&mut out, lane, p.mul_add(f32_at(b, lane), q));
                    }
                }
                let (d, dw) = vec_idx(i.op0_register())?;
                self.set_vec(d, dw && !is_scalar, out);
            }
            _ => return Err("unhandled AVX mnemonic".into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::Cpu64;
    use crate::x64::memory::{Memory, EXECUTE, READ, WRITE};

    #[test]
    fn avx_conversions_ir_matches_reference_interpreter() {
        const CODE: u64 = 0x1_4000_0000;
        const DATA: u64 = 0x1_4001_0000;
        let cases: &[(&str, &[u8], Option<&[u8]>)] = &[
            ("vcvtsi2sd_r32", &[0xC5, 0xF3, 0x2A, 0xC0], None),
            ("vcvtsi2sd_r64", &[0xC4, 0xE1, 0xF3, 0x2A, 0xC0], None),
            ("vcvtsi2sd_m32", &[0xC5, 0xF3, 0x2A, 0x06], Some(&(-77i32).to_le_bytes())),
            ("vcvtsi2sd_m64", &[0xC4, 0xE1, 0xF3, 0x2A, 0x06], Some(&(-9_000_000_000i64).to_le_bytes())),
            ("vcvtsd2si_r32", &[0xC5, 0xFB, 0x2D, 0xC0], None),
            ("vcvtsd2si_r64", &[0xC4, 0xE1, 0xFB, 0x2D, 0xC0], None),
            ("vcvttsd2si_r32", &[0xC5, 0xFB, 0x2C, 0xC0], None),
            ("vcvttsd2si_r64_m64", &[0xC4, 0xE1, 0xFB, 0x2C, 0x06], Some(&(-123.9f64).to_le_bytes())),
            ("vcvtss2sd_reg", &[0xC5, 0xF2, 0x5A, 0xC2], None),
            ("vcvtsd2ss_m64", &[0xC5, 0xF3, 0x5A, 0x06], Some(&(3.25f64).to_le_bytes())),
            ("vcvtps2dq_128", &[0xC5, 0xF9, 0x5B, 0xC2], None),
            ("vcvtps2dq_256", &[0xC5, 0xFD, 0x5B, 0xC2], None),
            ("vcvtdq2pd_256", &[0xC5, 0xFE, 0xE6, 0xC2], None),
            ("vcvttpd2dq_256", &[0xC5, 0xFD, 0xE6, 0xC2], None),
            ("vcvtpd2dq_256", &[0xC5, 0xFF, 0xE6, 0xC2], None),
        ];

        for &(label, code, data) in cases {
            let init = |cpu: &mut Cpu64| {
                cpu.regs[0] = (-123456789i64) as u64;
                cpu.regs[6] = DATA;
                cpu.xmm[0][0..8].copy_from_slice(&(-42.75f64).to_le_bytes());
                cpu.xmm[1][8..16].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
                cpu.xmm[2][0..8].copy_from_slice(&(-9.6f64).to_le_bytes());
                cpu.xmm[2][8..16].copy_from_slice(&(3.5f64).to_le_bytes());
                cpu.ymm_hi[0] = [0xAA; 16];
                cpu.ymm_hi[2][0..8].copy_from_slice(&(1.5f64).to_le_bytes());
                cpu.ymm_hi[2][8..16].copy_from_slice(&(-2.5f64).to_le_bytes());
            };
            let mut mem_ref = Memory::default();
            mem_ref.map(CODE, 4096, READ | WRITE | EXECUTE).unwrap();
            mem_ref.write(CODE, code).unwrap();
            mem_ref.protect(CODE, 4096, READ | EXECUTE).unwrap();
            mem_ref.map(DATA, 4096, READ | WRITE).unwrap();
            if let Some(bytes) = data {
                mem_ref.write(DATA, bytes).unwrap();
            }
            let mut cpu_ref = Cpu64::new(CODE, DATA + 2048);
            init(&mut cpu_ref);
            cpu_ref.step_reference(&mut mem_ref).unwrap();

            let mut mem_ir = Memory::default();
            mem_ir.map(CODE, 4096, READ | WRITE | EXECUTE).unwrap();
            mem_ir.write(CODE, code).unwrap();
            mem_ir.protect(CODE, 4096, READ | EXECUTE).unwrap();
            mem_ir.map(DATA, 4096, READ | WRITE).unwrap();
            if let Some(bytes) = data {
                mem_ir.write(DATA, bytes).unwrap();
            }
            for pass in 0..2 {
                let mut cpu_ir = Cpu64::new(CODE, DATA + 2048);
                init(&mut cpu_ir);
                cpu_ir.step(&mut mem_ir).unwrap();
                assert_eq!(cpu_ir.regs, cpu_ref.regs, "{label} pass {pass} GPR mismatch");
                assert_eq!(cpu_ir.xmm, cpu_ref.xmm, "{label} pass {pass} XMM mismatch");
                assert_eq!(
                    cpu_ir.ymm_hi, cpu_ref.ymm_hi,
                    "{label} pass {pass} YMM_HI mismatch"
                );
            }
        }
    }
}
