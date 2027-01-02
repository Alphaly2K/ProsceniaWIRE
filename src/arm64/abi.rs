//! AArch64 calling convention marshaling for `Aapcs64` (Linux/Android Bionic)
//! and `DarwinArm64` (Apple iOS/macOS).
//!
//! References:
//! - Procedure Call Standard for the Arm 64-bit Architecture (AAPCS64)
//! - Apple "Writing ARM64 Code for Apple Platforms"

use crate::abi::{WireSig, WireVal, WireValKind};
use crate::ir::interp::IrCpuState;
use crate::ir::memory::GuestMemory;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Arm64AbiKind {
    Aapcs64,
    DarwinArm64,
}

#[inline]
fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let mask = align - 1;
    val.wrapping_add(mask) & !mask
}

/// Returns `(align, size)` in bytes for a stack argument under `abi`.
fn stack_arg_layout(abi: Arm64AbiKind, kind: WireValKind, declared_size: u32) -> (u64, u64) {
    match kind {
        WireValKind::Void => (1, 0),
        WireValKind::I64 | WireValKind::U64 => match abi {
            Arm64AbiKind::Aapcs64 => (8, 8),
            Arm64AbiKind::DarwinArm64 => match declared_size {
                1 => (1, 1),
                2 => (2, 2),
                4 => (4, 4),
                _ => (8, 8),
            },
        },
        WireValKind::Ptr | WireValKind::StructIndirect | WireValKind::F64 => (8, 8),
        WireValKind::F32 => match abi {
            Arm64AbiKind::Aapcs64 => (8, 8),
            Arm64AbiKind::DarwinArm64 => (4, 4),
        },
        WireValKind::Vec2 => match abi {
            Arm64AbiKind::Aapcs64 => (8, 8),
            Arm64AbiKind::DarwinArm64 => (4, 8),
        },
        WireValKind::Vec3 => match abi {
            Arm64AbiKind::Aapcs64 => (8, 16),
            Arm64AbiKind::DarwinArm64 => (4, 12),
        },
        WireValKind::Vec4 => match abi {
            Arm64AbiKind::Aapcs64 => (8, 16),
            Arm64AbiKind::DarwinArm64 => (4, 16),
        },
    }
}

#[inline]
fn hfa_lanes(kind: WireValKind) -> Option<usize> {
    match kind {
        WireValKind::Vec2 => Some(2),
        WireValKind::Vec3 => Some(3),
        WireValKind::Vec4 => Some(4),
        _ => None,
    }
}

/// Planned placement for a single argument.
enum ArgSlot {
    Skip,
    Gpr(usize),
    Fpr(usize),
    HfaRegs(usize, usize), // (start_vreg, lane_count)
    Stack(u64),            // byte offset from callee SP
}

fn plan_args(abi: Arm64AbiKind, params: &[(WireValKind, u32)]) -> (Vec<ArgSlot>, u64) {
    let mut ngrn: usize = 0;
    let mut nsrn: usize = 0;
    let mut nsaa: u64 = 0;
    let mut slots = Vec::with_capacity(params.len());

    for &(kind, size) in params {
        match kind {
            WireValKind::Void => slots.push(ArgSlot::Skip),
            WireValKind::I64 | WireValKind::U64 | WireValKind::Ptr | WireValKind::StructIndirect => {
                if ngrn < 8 {
                    slots.push(ArgSlot::Gpr(ngrn));
                    ngrn += 1;
                } else {
                    let (align, sz) = stack_arg_layout(abi, kind, size);
                    let off = align_up(nsaa, align);
                    nsaa = off + sz;
                    slots.push(ArgSlot::Stack(off));
                }
            }
            WireValKind::F32 | WireValKind::F64 => {
                if nsrn < 8 {
                    slots.push(ArgSlot::Fpr(nsrn));
                    nsrn += 1;
                } else {
                    let (align, sz) = stack_arg_layout(abi, kind, size);
                    let off = align_up(nsaa, align);
                    nsaa = off + sz;
                    slots.push(ArgSlot::Stack(off));
                }
            }
            WireValKind::Vec2 | WireValKind::Vec3 | WireValKind::Vec4 => {
                let lanes = hfa_lanes(kind).unwrap();
                if nsrn + lanes <= 8 {
                    slots.push(ArgSlot::HfaRegs(nsrn, lanes));
                    nsrn += lanes;
                } else {
                    // Per AAPCS64 C.2 / Darwin ARM64: once an HFA cannot fit in
                    // remaining v-regs, no subsequent FP/HFA arguments use v-regs.
                    nsrn = 8;
                    let (align, sz) = stack_arg_layout(abi, kind, size);
                    let off = align_up(nsaa, align);
                    nsaa = off + sz;
                    slots.push(ArgSlot::Stack(off));
                }
            }
        }
    }

    (slots, nsaa)
}

#[inline]
fn extract_lane_bits(val: &WireVal, lane: usize) -> u32 {
    match lane {
        0 => val.lo as u32,
        1 => (val.lo >> 32) as u32,
        2 => val.hi as u32,
        3 => (val.hi >> 32) as u32,
        _ => 0,
    }
}

/// Set up CPU registers and stack frame to call `target` from host code.
///
/// Returns `Ok(Some(sret_addr))` when `ret_kind == WireValKind::StructIndirect`
/// (the buffer is carved from the guest stack above outgoing arguments and
/// passed in `x8`).
pub fn push_host_call(
    abi: Arm64AbiKind,
    cpu: &mut IrCpuState,
    mem: &mut GuestMemory,
    target: u64,
    ret_pc: u64,
    args: &[WireVal],
    ret_kind: WireValKind,
    ret_size: u32,
) -> Result<Option<u64>, String> {
    let params: Vec<(WireValKind, u32)> = args.iter().map(|v| (v.val_kind(), v.size)).collect();
    let (slots, raw_stack_bytes) = plan_args(abi, &params);

    let old_sp = cpu.gpr[31] & !15;
    let (sret_addr, sret_base) = if ret_kind == WireValKind::StructIndirect {
        let sret_bytes = align_up(ret_size.max(1) as u64, 16);
        let addr = old_sp
            .checked_sub(sret_bytes)
            .ok_or_else(|| "guest stack underflow allocating sret buffer".to_string())?;
        // Zero-initialize the sret buffer so partial writes stay deterministic.
        let zeros = vec![0u8; sret_bytes as usize];
        mem.write_bytes(addr, &zeros)?;
        (Some(addr), addr)
    } else {
        (None, old_sp)
    };

    let stack_frame = align_up(raw_stack_bytes, 16);
    let new_sp = sret_base
        .checked_sub(stack_frame)
        .ok_or_else(|| "guest stack underflow allocating call arguments".to_string())?;

    // Clear argument registers for determinism.
    for r in 0..8 {
        cpu.gpr[r] = 0;
        cpu.vec[r] = 0;
    }
    cpu.gpr[8] = sret_addr.unwrap_or(0);

    for (val, slot) in args.iter().zip(slots.iter()) {
        let kind = val.val_kind();
        match *slot {
            ArgSlot::Skip => {}
            ArgSlot::Gpr(r) => {
                cpu.gpr[r] = val.lo;
            }
            ArgSlot::Fpr(v) => {
                cpu.vec[v] = match kind {
                    WireValKind::F32 => (val.lo & 0xFFFF_FFFF) as u128,
                    _ => val.lo as u128,
                };
            }
            ArgSlot::HfaRegs(start, lanes) => {
                for lane in 0..lanes {
                    cpu.vec[start + lane] = extract_lane_bits(val, lane) as u128;
                }
            }
            ArgSlot::Stack(off) => {
                let addr = new_sp + off;
                match kind {
                    WireValKind::Void => {}
                    WireValKind::I64 | WireValKind::U64 => match (abi, val.size) {
                        (Arm64AbiKind::DarwinArm64, 1) => mem.write_u8(addr, val.lo as u8)?,
                        (Arm64AbiKind::DarwinArm64, 2) => mem.write_u16(addr, val.lo as u16)?,
                        (Arm64AbiKind::DarwinArm64, 4) => mem.write_u32(addr, val.lo as u32)?,
                        _ => mem.write_u64(addr, val.lo)?,
                    },
                    WireValKind::Ptr | WireValKind::StructIndirect | WireValKind::F64 => {
                        mem.write_u64(addr, val.lo)?;
                    }
                    WireValKind::F32 => match abi {
                        Arm64AbiKind::Aapcs64 => mem.write_u64(addr, val.lo & 0xFFFF_FFFF)?,
                        Arm64AbiKind::DarwinArm64 => mem.write_u32(addr, val.lo as u32)?,
                    },
                    WireValKind::Vec2 => {
                        mem.write_u32(addr, extract_lane_bits(val, 0))?;
                        mem.write_u32(addr + 4, extract_lane_bits(val, 1))?;
                    }
                    WireValKind::Vec3 => {
                        mem.write_u32(addr, extract_lane_bits(val, 0))?;
                        mem.write_u32(addr + 4, extract_lane_bits(val, 1))?;
                        mem.write_u32(addr + 8, extract_lane_bits(val, 2))?;
                        if abi == Arm64AbiKind::Aapcs64 {
                            mem.write_u32(addr + 12, 0)?;
                        }
                    }
                    WireValKind::Vec4 => {
                        mem.write_u32(addr, extract_lane_bits(val, 0))?;
                        mem.write_u32(addr + 4, extract_lane_bits(val, 1))?;
                        mem.write_u32(addr + 8, extract_lane_bits(val, 2))?;
                        mem.write_u32(addr + 12, extract_lane_bits(val, 3))?;
                    }
                }
            }
        }
    }

    cpu.gpr[31] = new_sp;
    cpu.gpr[30] = ret_pc;
    cpu.pc = target;

    Ok(sret_addr)
}

/// Read the return value from `cpu` (or `sret_addr` for `StructIndirect`).
pub fn read_return(
    cpu: &IrCpuState,
    _mem: &GuestMemory,
    ret_kind: WireValKind,
    ret_size: u32,
    sret_addr: Option<u64>,
) -> Result<WireVal, String> {
    Ok(match ret_kind {
        WireValKind::Void => WireVal::void(),
        WireValKind::I64 => WireVal::i64(cpu.gpr[0] as i64),
        WireValKind::U64 => WireVal::u64(cpu.gpr[0]),
        WireValKind::Ptr => WireVal::ptr(cpu.gpr[0]),
        WireValKind::F32 => WireVal::f32(f32::from_bits(cpu.vec[0] as u32)),
        WireValKind::F64 => WireVal::f64(f64::from_bits(cpu.vec[0] as u64)),
        WireValKind::Vec2 => WireVal::vec2(
            f32::from_bits(cpu.vec[0] as u32),
            f32::from_bits(cpu.vec[1] as u32),
        ),
        WireValKind::Vec3 => WireVal::vec3(
            f32::from_bits(cpu.vec[0] as u32),
            f32::from_bits(cpu.vec[1] as u32),
            f32::from_bits(cpu.vec[2] as u32),
        ),
        WireValKind::Vec4 => WireVal::vec4(
            f32::from_bits(cpu.vec[0] as u32),
            f32::from_bits(cpu.vec[1] as u32),
            f32::from_bits(cpu.vec[2] as u32),
            f32::from_bits(cpu.vec[3] as u32),
        ),
        WireValKind::StructIndirect => {
            let addr = sret_addr
                .filter(|&a| a != 0)
                .or_else(|| (cpu.gpr[8] != 0).then_some(cpu.gpr[8]))
                .ok_or_else(|| "missing sret address for StructIndirect return".to_string())?;
            WireVal::struct_indirect(addr, ret_size)
        }
    })
}

/// Extract typed arguments for a guest-to-host callback described by `sig`.
///
/// Returns `(args, sret_addr)` where `sret_addr` is `Some(cpu.gpr[8])` when
/// `sig.ret_kind == WireValKind::StructIndirect`.
pub fn extract_callback_args(
    abi: Arm64AbiKind,
    cpu: &IrCpuState,
    mem: &GuestMemory,
    sig: &WireSig,
) -> Result<(Vec<WireVal>, Option<u64>), String> {
    let (slots, _) = plan_args(abi, &sig.params);
    let sp = cpu.gpr[31];
    let mut out = Vec::with_capacity(sig.params.len());

    for (&(kind, declared_size), slot) in sig.params.iter().zip(slots.iter()) {
        let val = match *slot {
            ArgSlot::Skip => WireVal::void(),
            ArgSlot::Gpr(r) => match kind {
                WireValKind::I64 => {
                    let raw = cpu.gpr[r];
                    let v = match declared_size {
                        1 => (raw as i8) as i64,
                        2 => (raw as i16) as i64,
                        4 => (raw as i32) as i64,
                        _ => raw as i64,
                    };
                    WireVal::i64(v)
                }
                WireValKind::U64 => {
                    let raw = cpu.gpr[r];
                    let v = match declared_size {
                        1 => raw & 0xFF,
                        2 => raw & 0xFFFF,
                        4 => raw & 0xFFFF_FFFF,
                        _ => raw,
                    };
                    WireVal::u64(v)
                }
                WireValKind::Ptr => WireVal::ptr(cpu.gpr[r]),
                WireValKind::StructIndirect => WireVal::struct_indirect(cpu.gpr[r], declared_size),
                _ => WireVal::u64(cpu.gpr[r]),
            },
            ArgSlot::Fpr(v) => match kind {
                WireValKind::F32 => WireVal::f32(f32::from_bits(cpu.vec[v] as u32)),
                _ => WireVal::f64(f64::from_bits(cpu.vec[v] as u64)),
            },
            ArgSlot::HfaRegs(start, lanes) => {
                let x = f32::from_bits(cpu.vec[start] as u32);
                let y = f32::from_bits(cpu.vec[start + 1] as u32);
                match lanes {
                    2 => WireVal::vec2(x, y),
                    3 => {
                        let z = f32::from_bits(cpu.vec[start + 2] as u32);
                        WireVal::vec3(x, y, z)
                    }
                    _ => {
                        let z = f32::from_bits(cpu.vec[start + 2] as u32);
                        let w = f32::from_bits(cpu.vec[start + 3] as u32);
                        WireVal::vec4(x, y, z, w)
                    }
                }
            }
            ArgSlot::Stack(off) => {
                let addr = sp + off;
                match kind {
                    WireValKind::Void => WireVal::void(),
                    WireValKind::I64 => {
                        let v = match declared_size {
                            1 => (mem.read_u8(addr)? as i8) as i64,
                            2 => (mem.read_u16(addr)? as i16) as i64,
                            4 => (mem.read_u32(addr)? as i32) as i64,
                            _ => mem.read_u64(addr)? as i64,
                        };
                        WireVal::i64(v)
                    }
                    WireValKind::U64 => {
                        let v = match declared_size {
                            1 => mem.read_u8(addr)? as u64,
                            2 => mem.read_u16(addr)? as u64,
                            4 => mem.read_u32(addr)? as u64,
                            _ => mem.read_u64(addr)?,
                        };
                        WireVal::u64(v)
                    }
                    WireValKind::Ptr => WireVal::ptr(mem.read_u64(addr)?),
                    WireValKind::StructIndirect => {
                        WireVal::struct_indirect(mem.read_u64(addr)?, declared_size)
                    }
                    WireValKind::F32 => WireVal::f32(f32::from_bits(mem.read_u32(addr)?)),
                    WireValKind::F64 => WireVal::f64(f64::from_bits(mem.read_u64(addr)?)),
                    WireValKind::Vec2 => WireVal::vec2(
                        f32::from_bits(mem.read_u32(addr)?),
                        f32::from_bits(mem.read_u32(addr + 4)?),
                    ),
                    WireValKind::Vec3 => WireVal::vec3(
                        f32::from_bits(mem.read_u32(addr)?),
                        f32::from_bits(mem.read_u32(addr + 4)?),
                        f32::from_bits(mem.read_u32(addr + 8)?),
                    ),
                    WireValKind::Vec4 => WireVal::vec4(
                        f32::from_bits(mem.read_u32(addr)?),
                        f32::from_bits(mem.read_u32(addr + 4)?),
                        f32::from_bits(mem.read_u32(addr + 8)?),
                        f32::from_bits(mem.read_u32(addr + 12)?),
                    ),
                }
            }
        };
        out.push(val);
    }

    let sret_addr = if sig.ret_kind == WireValKind::StructIndirect {
        Some(cpu.gpr[8])
    } else {
        None
    };

    Ok((out, sret_addr))
}

/// Write a host callback return value into guest registers (or `sret_addr`).
pub fn write_callback_ret(
    cpu: &mut IrCpuState,
    mem: &mut GuestMemory,
    ret_kind: WireValKind,
    ret_size: u32,
    sret_addr: Option<u64>,
    val: &WireVal,
) -> Result<(), String> {
    match ret_kind {
        WireValKind::Void => {}
        WireValKind::I64 | WireValKind::U64 | WireValKind::Ptr => {
            cpu.gpr[0] = val.lo;
        }
        WireValKind::F32 => {
            cpu.vec[0] = (val.lo & 0xFFFF_FFFF) as u128;
        }
        WireValKind::F64 => {
            cpu.vec[0] = val.lo as u128;
        }
        WireValKind::Vec2 => {
            cpu.vec[0] = extract_lane_bits(val, 0) as u128;
            cpu.vec[1] = extract_lane_bits(val, 1) as u128;
        }
        WireValKind::Vec3 => {
            cpu.vec[0] = extract_lane_bits(val, 0) as u128;
            cpu.vec[1] = extract_lane_bits(val, 1) as u128;
            cpu.vec[2] = extract_lane_bits(val, 2) as u128;
        }
        WireValKind::Vec4 => {
            cpu.vec[0] = extract_lane_bits(val, 0) as u128;
            cpu.vec[1] = extract_lane_bits(val, 1) as u128;
            cpu.vec[2] = extract_lane_bits(val, 2) as u128;
            cpu.vec[3] = extract_lane_bits(val, 3) as u128;
        }
        WireValKind::StructIndirect => {
            let dst = sret_addr
                .filter(|&a| a != 0)
                .or_else(|| (cpu.gpr[8] != 0).then_some(cpu.gpr[8]))
                .ok_or_else(|| "missing sret address for StructIndirect callback return".to_string())?;
            if val.lo != 0 && val.lo != dst && ret_size > 0 {
                let n = (ret_size as usize).min(if val.size > 0 {
                    val.size as usize
                } else {
                    ret_size as usize
                });
                let mut tmp = vec![0u8; n];
                mem.read_bytes(val.lo, &mut tmp)?;
                mem.write_bytes(dst, &tmp)?;
            }
            cpu.gpr[0] = dst;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::memory::Perm;

    fn make_cpu_mem() -> (IrCpuState, GuestMemory) {
        let mem = GuestMemory::new();
        let stack = mem.map_region(0x0000_0008_0000_0000, 0x10000, Perm::RW).unwrap();
        let mut cpu = IrCpuState::new();
        cpu.gpr[31] = stack + 0x10000;
        (cpu, mem)
    }

    #[test]
    fn roundtrip_regs_and_hfa() {
        for abi in [Arm64AbiKind::Aapcs64, Arm64AbiKind::DarwinArm64] {
            let (mut cpu, mut mem) = make_cpu_mem();
            let args = vec![
                WireVal::i64(-7),
                WireVal::u64(0x1234_5678_9ABC_DEF0),
                WireVal::ptr(0x4000_0000),
                WireVal::f32(1.5),
                WireVal::f64(-2.25),
                WireVal::vec3(1.0, 2.0, 3.0),
                WireVal::vec2(4.0, 5.0),
            ];
            let sret = push_host_call(
                abi,
                &mut cpu,
                &mut mem,
                0x1000,
                0xDEAD,
                &args,
                WireValKind::Vec4,
                16,
            )
            .unwrap();
            assert_eq!(sret, None);
            assert_eq!(cpu.pc, 0x1000);
            assert_eq!(cpu.gpr[30], 0xDEAD);
            assert_eq!(cpu.gpr[31] & 15, 0);

            let sig = WireSig::new(
                WireValKind::Vec4,
                16,
                args.iter().map(|v| (v.val_kind(), v.size)).collect(),
            );
            let (got, got_sret) = extract_callback_args(abi, &cpu, &mem, &sig).unwrap();
            assert_eq!(got_sret, None);
            assert_eq!(got, args);

            let ret_val = WireVal::vec4(9.0, 8.0, 7.0, 6.0);
            write_callback_ret(&mut cpu, &mut mem, WireValKind::Vec4, 16, None, &ret_val).unwrap();
            let read_back = read_return(&cpu, &mem, WireValKind::Vec4, 16, None).unwrap();
            assert_eq!(read_back, ret_val);
        }
    }

    #[test]
    fn stack_packing_aapcs64_vs_darwin() {
        let mut small_i32 = WireVal::i64(42);
        small_i32.size = 4;
        let mut small_i8 = WireVal::i64(-3);
        small_i8.size = 1;
        let args = vec![
            // Fill x0..x7
            WireVal::u64(0),
            WireVal::u64(1),
            WireVal::u64(2),
            WireVal::u64(3),
            WireVal::u64(4),
            WireVal::u64(5),
            WireVal::u64(6),
            WireVal::u64(7),
            // Spill to stack
            small_i8,
            small_i32,
            WireVal::u64(0xCAFE_BABE_1122_3344),
        ];

        // Aapcs64: each stack arg uses 8-byte slots => offsets 0, 8, 16
        let (mut cpu_a, mut mem_a) = make_cpu_mem();
        push_host_call(
            Arm64AbiKind::Aapcs64,
            &mut cpu_a,
            &mut mem_a,
            0x2000,
            0xBEEF,
            &args,
            WireValKind::Void,
            0,
        )
        .unwrap();
        let sp_a = cpu_a.gpr[31];
        assert_eq!(mem_a.read_u64(sp_a + 16).unwrap(), 0xCAFE_BABE_1122_3344);

        // DarwinArm64: i8 at 0, pad 3, i32 at 4, u64 at 8
        let (mut cpu_d, mut mem_d) = make_cpu_mem();
        push_host_call(
            Arm64AbiKind::DarwinArm64,
            &mut cpu_d,
            &mut mem_d,
            0x2000,
            0xBEEF,
            &args,
            WireValKind::Void,
            0,
        )
        .unwrap();
        let sp_d = cpu_d.gpr[31];
        assert_eq!(mem_d.read_u8(sp_d).unwrap() as i8, -3);
        assert_eq!(mem_d.read_u32(sp_d + 4).unwrap(), 42);
        assert_eq!(mem_d.read_u64(sp_d + 8).unwrap(), 0xCAFE_BABE_1122_3344);

        let sig = WireSig::new(
            WireValKind::Void,
            0,
            args.iter().map(|v| (v.val_kind(), v.size)).collect(),
        );
        let (got_d, _) = extract_callback_args(Arm64AbiKind::DarwinArm64, &cpu_d, &mem_d, &sig).unwrap();
        assert_eq!(got_d[8].as_i64(), -3);
        assert_eq!(got_d[9].as_i64(), 42);
        assert_eq!(got_d[10].as_u64(), 0xCAFE_BABE_1122_3344);
    }

    #[test]
    fn hfa_overflow_closes_vreg_bank_and_sret() {
        let args = vec![
            WireVal::f64(1.0), // v0
            WireVal::f64(2.0), // v1
            WireVal::f64(3.0), // v2
            WireVal::f64(4.0), // v3
            WireVal::f64(5.0), // v4
            WireVal::f64(6.0), // v5
            WireVal::vec3(10.0, 20.0, 30.0), // doesn't fit (6+3>8) -> stack, closes v-regs!
            WireVal::f32(99.0), // must also go to stack, NOT v6
        ];

        let (mut cpu, mut mem) = make_cpu_mem();
        let sret = push_host_call(
            Arm64AbiKind::Aapcs64,
            &mut cpu,
            &mut mem,
            0x3000,
            0xCAFE,
            &args,
            WireValKind::StructIndirect,
            40,
        )
        .unwrap()
        .unwrap();
        assert_eq!(cpu.gpr[8], sret);
        assert_eq!(cpu.vec[6], 0);

        let sig = WireSig::new(
            WireValKind::StructIndirect,
            40,
            args.iter().map(|v| (v.val_kind(), v.size)).collect(),
        );
        let (got, got_sret) = extract_callback_args(Arm64AbiKind::Aapcs64, &cpu, &mem, &sig).unwrap();
        assert_eq!(got_sret, Some(sret));
        assert_eq!(got[6], WireVal::vec3(10.0, 20.0, 30.0));
        assert_eq!(got[7], WireVal::f32(99.0));

        // Write struct via callback src buffer and verify copy into sret.
        let src = mem.alloc(40, 8).unwrap();
        let payload: Vec<u8> = (0..40u8).map(|i| i.wrapping_mul(3)).collect();
        mem.write_bytes(src, &payload).unwrap();
        write_callback_ret(
            &mut cpu,
            &mut mem,
            WireValKind::StructIndirect,
            40,
            Some(sret),
            &WireVal::struct_indirect(src, 40),
        )
        .unwrap();
        let mut out = vec![0u8; 40];
        mem.read_bytes(sret, &mut out).unwrap();
        assert_eq!(out, payload);
        let ret = read_return(&cpu, &mem, WireValKind::StructIndirect, 40, Some(sret)).unwrap();
        assert_eq!(ret, WireVal::struct_indirect(sret, 40));
    }
}
