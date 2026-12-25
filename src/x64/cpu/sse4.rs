//! SSE4.1 and SSE4.2 execution (excluding insert/extract ops already handled in `cpu.rs`).
use super::avx::{round_f32, round_f64};
use super::{Cpu64, AF, CF, OF, PF, SF, ZF};
use crate::x64::memory::Memory;
use iced_x86::{Code, Instruction, Mnemonic as M, OpKind, Register as R};

pub(super) fn is_sse4(m: M) -> bool {
    matches!(
        m,
        M::Movntdqa
            | M::Blendps
            | M::Blendpd
            | M::Blendvps
            | M::Blendvpd
            | M::Pblendw
            | M::Pblendvb
            | M::Roundps
            | M::Roundpd
            | M::Roundss
            | M::Roundsd
            | M::Dpps
            | M::Dppd
            | M::Ptest
            | M::Pcmpeqq
            | M::Pcmpgtq
            | M::Pminsb
            | M::Pmaxsb
            | M::Pminuw
            | M::Pmaxuw
            | M::Pminud
            | M::Pmaxud
            | M::Pminsd
            | M::Pmaxsd
            | M::Pmulld
            | M::Pmuldq
            | M::Packusdw
            | M::Pmovsxbw
            | M::Pmovsxbd
            | M::Pmovsxbq
            | M::Pmovsxwd
            | M::Pmovsxwq
            | M::Pmovsxdq
            | M::Pmovzxbw
            | M::Pmovzxbd
            | M::Pmovzxbq
            | M::Pmovzxwd
            | M::Pmovzxwq
            | M::Pmovzxdq
            | M::Phminposuw
            | M::Mpsadbw
            | M::Crc32
            | M::Pcmpestri
            | M::Pcmpestrm
            | M::Pcmpistri
            | M::Pcmpistrm
            | M::Pshufb
    )
}

#[inline]
fn xmm_idx(r: R) -> Result<usize, String> {
    if (R::XMM0..=R::XMM15).contains(&r) {
        Ok(r as usize - R::XMM0 as usize)
    } else {
        Err(format!("unsupported SSE4 register {r:?}"))
    }
}

#[inline]
fn f32_at(v: &[u8; 16], idx: usize) -> f32 {
    f32::from_le_bytes(v[idx * 4..idx * 4 + 4].try_into().unwrap())
}
#[inline]
fn set_f32_at(v: &mut [u8; 16], idx: usize, val: f32) {
    v[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
}
#[inline]
fn f64_at(v: &[u8; 16], idx: usize) -> f64 {
    f64::from_le_bytes(v[idx * 8..idx * 8 + 8].try_into().unwrap())
}
#[inline]
fn set_f64_at(v: &mut [u8; 16], idx: usize, val: f64) {
    v[idx * 8..idx * 8 + 8].copy_from_slice(&val.to_le_bytes());
}
#[inline]
fn u32_at(v: &[u8; 16], idx: usize) -> u32 {
    u32::from_le_bytes(v[idx * 4..idx * 4 + 4].try_into().unwrap())
}
#[inline]
fn set_u32_at(v: &mut [u8; 16], idx: usize, val: u32) {
    v[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
}
#[inline]
fn u64_at(v: &[u8; 16], idx: usize) -> u64 {
    u64::from_le_bytes(v[idx * 8..idx * 8 + 8].try_into().unwrap())
}
#[inline]
fn set_u64_at(v: &mut [u8; 16], idx: usize, val: u64) {
    v[idx * 8..idx * 8 + 8].copy_from_slice(&val.to_le_bytes());
}

fn crc32c_step(mut crc: u32, byte: u8) -> u32 {
    crc ^= u32::from(byte);
    for _ in 0..8 {
        let mask = (crc & 1).wrapping_neg();
        crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
    }
    crc
}

/// Evaluates Intel SDM Vol. 2 `PCMP{E,I}STR{I,M}` returning `(int_res2, a_all_valid, b_all_valid, nlanes)`.
fn pcmpstr_eval(a: [u8; 16], b: [u8; 16], imm: u8, explicit: Option<(usize, usize)>) -> (u32, bool, bool, usize) {
    let is_word = (imm & 1) != 0;
    let is_signed = (imm & 2) != 0;
    let agg = (imm >> 2) & 3;
    let pol = (imm >> 4) & 3;
    let nlanes = if is_word { 8 } else { 16 };

    let elem_i32 = |buf: &[u8; 16], idx: usize| -> i32 {
        if is_word {
            let v = u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]]);
            if is_signed {
                (v as i16) as i32
            } else {
                v as i32
            }
        } else if is_signed {
            (buf[idx] as i8) as i32
        } else {
            buf[idx] as i32
        }
    };

    let (valid_a, valid_b, a_all, b_all) = if let Some((la, lb)) = explicit {
        let a_len = la.min(nlanes);
        let b_len = lb.min(nlanes);
        let va: [bool; 16] = std::array::from_fn(|k| k < a_len);
        let vb: [bool; 16] = std::array::from_fn(|k| k < b_len);
        (va, vb, la >= nlanes, lb >= nlanes)
    } else {
        let mut va = [false; 16];
        let mut vb = [false; 16];
        let mut a_open = true;
        let mut b_open = true;
        for k in 0..nlanes {
            if a_open {
                if elem_i32(&a, k) == 0 {
                    a_open = false;
                } else {
                    va[k] = true;
                }
            }
            if b_open {
                if elem_i32(&b, k) == 0 {
                    b_open = false;
                } else {
                    vb[k] = true;
                }
            }
        }
        (va, vb, a_open, b_open)
    };

    let mut int_res1 = 0u32;
    match agg {
        0 => {
            // EqualAny
            for j in 0..nlanes {
                if !valid_b[j] {
                    continue;
                }
                let bj = elem_i32(&b, j);
                if (0..nlanes).any(|k| valid_a[k] && elem_i32(&a, k) == bj) {
                    int_res1 |= 1u32 << j;
                }
            }
        }
        1 => {
            // Ranges
            for j in 0..nlanes {
                if !valid_b[j] {
                    continue;
                }
                let bj = elem_i32(&b, j);
                let mut hit = false;
                let mut k = 0;
                while k + 1 < nlanes {
                    if valid_a[k] && valid_a[k + 1] && bj >= elem_i32(&a, k) && bj <= elem_i32(&a, k + 1) {
                        hit = true;
                        break;
                    }
                    k += 2;
                }
                if hit {
                    int_res1 |= 1u32 << j;
                }
            }
        }
        2 => {
            // EqualEach
            for j in 0..nlanes {
                let eq = match (valid_a[j], valid_b[j]) {
                    (false, false) => true,
                    (true, true) => elem_i32(&a, j) == elem_i32(&b, j),
                    _ => false,
                };
                if eq {
                    int_res1 |= 1u32 << j;
                }
            }
        }
        _ => {
            // EqualOrdered
            for j in 0..nlanes {
                let mut ok = true;
                for k in 0..nlanes {
                    let va = valid_a[k];
                    let vb = (j + k < nlanes) && valid_b[j + k];
                    let m = match (va, vb) {
                        (false, _) => true,
                        (true, false) => false,
                        (true, true) => elem_i32(&a, k) == elem_i32(&b, j + k),
                    };
                    if !m {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    int_res1 |= 1u32 << j;
                }
            }
        }
    }

    let full_mask = (1u32 << nlanes) - 1;
    let valid_b_mask = (0..nlanes).fold(0u32, |acc, j| acc | if valid_b[j] { 1u32 << j } else { 0 });
    let int_res2 = match pol {
        1 => (!int_res1) & full_mask,
        3 => ((!int_res1) & valid_b_mask) | (int_res1 & !valid_b_mask & full_mask),
        _ => int_res1 & full_mask,
    };
    (int_res2, a_all, b_all, nlanes)
}

impl Cpu64 {
    fn sse4_read(&self, i: &Instruction, op: u32, mem: &Memory, size: usize, aligned: bool) -> Result<[u8; 16], String> {
        let mut out = [0u8; 16];
        match i.op_kind(op) {
            OpKind::Register => {
                let idx = xmm_idx(i.op_register(op))?;
                out[..size].copy_from_slice(&self.xmm[idx][..size]);
            }
            OpKind::Memory => {
                let addr = self.address(i)?;
                if aligned && size == 16 && !addr.is_multiple_of(16) {
                    return Err("unaligned AMD64 SSE4 memory access".into());
                }
                mem.read(addr, &mut out[..size])?;
            }
            _ => return Err(format!("unsupported SSE4 source operand {op}")),
        }
        Ok(out)
    }

    fn sse4_round_mode(&self, imm: u8) -> u8 {
        if (imm & 4) != 0 {
            ((self.mxcsr >> 13) & 3) as u8
        } else {
            imm & 3
        }
    }

    pub(super) fn execute_sse4(&mut self, i: &Instruction, mem: &mut Memory) -> Result<(), String> {
        let m = i.mnemonic();
        match m {
            M::Movntdqa => {
                let v = self.sse4_read(i, 1, mem, 16, true)?;
                self.xmm[xmm_idx(i.op0_register())?] = v;
            }
            M::Blendps | M::Blendpd | M::Pblendw => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let imm = i.immediate8();
                let mut out = a;
                match m {
                    M::Blendps => {
                        for l in 0..4 {
                            if (imm & (1 << l)) != 0 {
                                out[l * 4..l * 4 + 4].copy_from_slice(&b[l * 4..l * 4 + 4]);
                            }
                        }
                    }
                    M::Blendpd => {
                        for l in 0..2 {
                            if (imm & (1 << l)) != 0 {
                                out[l * 8..l * 8 + 8].copy_from_slice(&b[l * 8..l * 8 + 8]);
                            }
                        }
                    }
                    _ => {
                        for l in 0..8 {
                            if (imm & (1 << l)) != 0 {
                                out[l * 2..l * 2 + 2].copy_from_slice(&b[l * 2..l * 2 + 2]);
                            }
                        }
                    }
                }
                self.xmm[d] = out;
            }
            M::Blendvps | M::Blendvpd | M::Pblendvb => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mask = self.xmm[0];
                let mut out = a;
                match m {
                    M::Blendvps => {
                        for l in 0..4 {
                            if (u32_at(&mask, l) & 0x8000_0000) != 0 {
                                out[l * 4..l * 4 + 4].copy_from_slice(&b[l * 4..l * 4 + 4]);
                            }
                        }
                    }
                    M::Blendvpd => {
                        for l in 0..2 {
                            if (u64_at(&mask, l) & (1u64 << 63)) != 0 {
                                out[l * 8..l * 8 + 8].copy_from_slice(&b[l * 8..l * 8 + 8]);
                            }
                        }
                    }
                    _ => {
                        for k in 0..16 {
                            if (mask[k] & 0x80) != 0 {
                                out[k] = b[k];
                            }
                        }
                    }
                }
                self.xmm[d] = out;
            }
            M::Roundps => {
                let s = self.sse4_read(i, 1, mem, 16, true)?;
                let rc = self.sse4_round_mode(i.immediate8());
                let mut out = [0u8; 16];
                for l in 0..4 {
                    set_f32_at(&mut out, l, round_f32(f32_at(&s, l), rc));
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Roundpd => {
                let s = self.sse4_read(i, 1, mem, 16, true)?;
                let rc = self.sse4_round_mode(i.immediate8());
                let mut out = [0u8; 16];
                for l in 0..2 {
                    set_f64_at(&mut out, l, round_f64(f64_at(&s, l), rc));
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Roundss => {
                let d = xmm_idx(i.op0_register())?;
                let s = self.sse4_read(i, 1, mem, 4, false)?;
                let rc = self.sse4_round_mode(i.immediate8());
                let r = round_f32(f32_at(&s, 0), rc);
                set_f32_at(&mut self.xmm[d], 0, r);
            }
            M::Roundsd => {
                let d = xmm_idx(i.op0_register())?;
                let s = self.sse4_read(i, 1, mem, 8, false)?;
                let rc = self.sse4_round_mode(i.immediate8());
                let r = round_f64(f64_at(&s, 0), rc);
                set_f64_at(&mut self.xmm[d], 0, r);
            }
            M::Dpps => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let imm = i.immediate8();
                let mut sum = 0.0f32;
                for l in 0..4 {
                    if (imm & (1 << (4 + l))) != 0 {
                        sum += f32_at(&a, l) * f32_at(&b, l);
                    }
                }
                let mut out = [0u8; 16];
                for l in 0..4 {
                    if (imm & (1 << l)) != 0 {
                        set_f32_at(&mut out, l, sum);
                    }
                }
                self.xmm[d] = out;
            }
            M::Dppd => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let imm = i.immediate8();
                let mut sum = 0.0f64;
                for l in 0..2 {
                    if (imm & (1 << (4 + l))) != 0 {
                        sum += f64_at(&a, l) * f64_at(&b, l);
                    }
                }
                let mut out = [0u8; 16];
                for l in 0..2 {
                    if (imm & (1 << l)) != 0 {
                        set_f64_at(&mut out, l, sum);
                    }
                }
                self.xmm[d] = out;
            }
            M::Ptest => {
                let a = self.xmm[xmm_idx(i.op0_register())?];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let and_zero = (0..16).all(|k| (a[k] & b[k]) == 0);
                let andn_zero = (0..16).all(|k| ((!a[k]) & b[k]) == 0);
                self.rflags &= !(ZF | CF | PF | AF | SF | OF);
                if and_zero {
                    self.rflags |= ZF;
                }
                if andn_zero {
                    self.rflags |= CF;
                }
            }
            M::Pcmpeqq | M::Pcmpgtq => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for l in 0..2 {
                    let hit = if m == M::Pcmpeqq {
                        u64_at(&a, l) == u64_at(&b, l)
                    } else {
                        (u64_at(&a, l) as i64) > (u64_at(&b, l) as i64)
                    };
                    set_u64_at(&mut out, l, if hit { u64::MAX } else { 0 });
                }
                self.xmm[d] = out;
            }
            M::Pminsb | M::Pmaxsb => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..16 {
                    let x = a[k] as i8;
                    let y = b[k] as i8;
                    out[k] = (if m == M::Pminsb { x.min(y) } else { x.max(y) }) as u8;
                }
                self.xmm[d] = out;
            }
            M::Pminuw | M::Pmaxuw => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..8 {
                    let x = u16::from_le_bytes([a[k * 2], a[k * 2 + 1]]);
                    let y = u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]);
                    let r = if m == M::Pminuw { x.min(y) } else { x.max(y) };
                    out[k * 2..k * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                self.xmm[d] = out;
            }
            M::Pminud | M::Pmaxud | M::Pminsd | M::Pmaxsd | M::Pmulld => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..4 {
                    let x = u32_at(&a, k);
                    let y = u32_at(&b, k);
                    let r = match m {
                        M::Pminud => x.min(y),
                        M::Pmaxud => x.max(y),
                        M::Pminsd => (x as i32).min(y as i32) as u32,
                        M::Pmaxsd => (x as i32).max(y as i32) as u32,
                        _ => x.wrapping_mul(y),
                    };
                    set_u32_at(&mut out, k, r);
                }
                self.xmm[d] = out;
            }
            M::Pmuldq => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..2 {
                    let x = u32_at(&a, k * 2) as i32 as i64;
                    let y = u32_at(&b, k * 2) as i32 as i64;
                    set_u64_at(&mut out, k, x.wrapping_mul(y) as u64);
                }
                self.xmm[d] = out;
            }
            M::Packusdw => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..4 {
                    let va = (u32_at(&a, k) as i32).clamp(0, u16::MAX as i32) as u16;
                    let vb = (u32_at(&b, k) as i32).clamp(0, u16::MAX as i32) as u16;
                    out[k * 2..k * 2 + 2].copy_from_slice(&va.to_le_bytes());
                    out[8 + k * 2..10 + k * 2].copy_from_slice(&vb.to_le_bytes());
                }
                self.xmm[d] = out;
            }
            M::Pmovsxbw | M::Pmovzxbw => {
                let s = self.sse4_read(i, 1, mem, 8, false)?;
                let mut out = [0u8; 16];
                for k in 0..8 {
                    let v = if m == M::Pmovsxbw { s[k] as i8 as i16 as u16 } else { s[k] as u16 };
                    out[k * 2..k * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Pmovsxbd | M::Pmovzxbd => {
                let s = self.sse4_read(i, 1, mem, 4, false)?;
                let mut out = [0u8; 16];
                for k in 0..4 {
                    let v = if m == M::Pmovsxbd { s[k] as i8 as i32 as u32 } else { s[k] as u32 };
                    set_u32_at(&mut out, k, v);
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Pmovsxbq | M::Pmovzxbq => {
                let s = self.sse4_read(i, 1, mem, 2, false)?;
                let mut out = [0u8; 16];
                for k in 0..2 {
                    let v = if m == M::Pmovsxbq { s[k] as i8 as i64 as u64 } else { s[k] as u64 };
                    set_u64_at(&mut out, k, v);
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Pmovsxwd | M::Pmovzxwd => {
                let s = self.sse4_read(i, 1, mem, 8, false)?;
                let mut out = [0u8; 16];
                for k in 0..4 {
                    let raw = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]);
                    let v = if m == M::Pmovsxwd { raw as i16 as i32 as u32 } else { raw as u32 };
                    set_u32_at(&mut out, k, v);
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Pmovsxwq | M::Pmovzxwq => {
                let s = self.sse4_read(i, 1, mem, 4, false)?;
                let mut out = [0u8; 16];
                for k in 0..2 {
                    let raw = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]);
                    let v = if m == M::Pmovsxwq { raw as i16 as i64 as u64 } else { raw as u64 };
                    set_u64_at(&mut out, k, v);
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Pmovsxdq | M::Pmovzxdq => {
                let s = self.sse4_read(i, 1, mem, 8, false)?;
                let mut out = [0u8; 16];
                for k in 0..2 {
                    let raw = u32_at(&s, k);
                    let v = if m == M::Pmovsxdq { raw as i32 as i64 as u64 } else { raw as u64 };
                    set_u64_at(&mut out, k, v);
                }
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Phminposuw => {
                let s = self.sse4_read(i, 1, mem, 16, true)?;
                let mut best_val = u16::from_le_bytes([s[0], s[1]]);
                let mut best_idx = 0u16;
                for k in 1..8u16 {
                    let v = u16::from_le_bytes([s[k as usize * 2], s[k as usize * 2 + 1]]);
                    if v < best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                let mut out = [0u8; 16];
                out[0..2].copy_from_slice(&best_val.to_le_bytes());
                out[2..4].copy_from_slice(&best_idx.to_le_bytes());
                self.xmm[xmm_idx(i.op0_register())?] = out;
            }
            M::Mpsadbw => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let imm = i.immediate8() as usize;
                let a_off = ((imm >> 2) & 1) * 4;
                let b_off = (imm & 3) * 4;
                let mut out = [0u8; 16];
                for k in 0..8 {
                    let mut sum = 0u16;
                    for j in 0..4 {
                        sum += a[a_off + k + j].abs_diff(b[b_off + j]) as u16;
                    }
                    out[k * 2..k * 2 + 2].copy_from_slice(&sum.to_le_bytes());
                }
                self.xmm[d] = out;
            }
            M::Crc32 => {
                let src_bits = Self::width(i, 1)?;
                let mut crc = self.read(i, 0, mem)? as u32;
                let bytes = self.read(i, 1, mem)?.to_le_bytes();
                for &byte in &bytes[..(src_bits / 8) as usize] {
                    crc = crc32c_step(crc, byte);
                }
                self.write(i, 0, crc as u64, mem)?;
            }
            M::Pcmpestri | M::Pcmpestrm | M::Pcmpistri | M::Pcmpistrm => {
                let a = self.xmm[xmm_idx(i.op0_register())?];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let imm = i.immediate8();
                let is_explicit = matches!(m, M::Pcmpestri | M::Pcmpestrm);
                let explicit = if is_explicit {
                    let is64 = matches!(
                        i.code(),
                        Code::Pcmpestri64_xmm_xmmm128_imm8 | Code::Pcmpestrm64_xmm_xmmm128_imm8
                    );
                    let la = if is64 {
                        (self.regs[0] as i64).unsigned_abs() as usize
                    } else {
                        (self.regs[0] as i32).unsigned_abs() as usize
                    };
                    let lb = if is64 {
                        (self.regs[2] as i64).unsigned_abs() as usize
                    } else {
                        (self.regs[2] as i32).unsigned_abs() as usize
                    };
                    Some((la, lb))
                } else {
                    None
                };
                let (res2, a_all, b_all, nlanes) = pcmpstr_eval(a, b, imm, explicit);
                if matches!(m, M::Pcmpestri | M::Pcmpistri) {
                    let idx = if res2 == 0 {
                        nlanes as u32
                    } else if (imm & 0x40) != 0 {
                        31 - res2.leading_zeros()
                    } else {
                        res2.trailing_zeros()
                    };
                    self.regs[1] = idx as u64; // ECX zero-extended to RCX
                } else {
                    let mut out = [0u8; 16];
                    if (imm & 0x40) != 0 {
                        if nlanes == 16 {
                            for j in 0..16 {
                                out[j] = if (res2 & (1u32 << j)) != 0 { 0xFF } else { 0 };
                            }
                        } else {
                            for j in 0..8 {
                                let f = if (res2 & (1u32 << j)) != 0 { 0xFF } else { 0 };
                                out[j * 2] = f;
                                out[j * 2 + 1] = f;
                            }
                        }
                    } else {
                        out[0..2].copy_from_slice(&(res2 as u16).to_le_bytes());
                    }
                    self.xmm[0] = out;
                }
                self.rflags &= !(CF | ZF | SF | OF | AF | PF);
                if res2 != 0 {
                    self.rflags |= CF;
                }
                if !b_all {
                    self.rflags |= ZF;
                }
                if !a_all {
                    self.rflags |= SF;
                }
                if (res2 & 1) != 0 {
                    self.rflags |= OF;
                }
            }
            M::Pshufb => {
                let d = xmm_idx(i.op0_register())?;
                let a = self.xmm[d];
                let b = self.sse4_read(i, 1, mem, 16, true)?;
                let mut out = [0u8; 16];
                for k in 0..16 {
                    let ctrl = b[k];
                    out[k] = if (ctrl & 0x80) != 0 {
                        0
                    } else {
                        a[(ctrl & 0x0f) as usize]
                    };
                }
                self.xmm[d] = out;
            }
            _ => return Err("unhandled SSE4 mnemonic".into()),
        }
        Ok(())
    }
}
