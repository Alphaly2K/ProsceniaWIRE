//! Existing behavioral tests grouped by simd; expectations remain independent of API catalogs.

use super::*;

#[test]
fn amd64_memory_fences_retire_without_changing_architectural_state() {
    let mut mem = Memory::default();
    mem.map(BASE, 8192, READ | WRITE | EXECUTE).unwrap();
    mem.write(
        BASE,
        &[0x0f, 0xae, 0xe8, 0x0f, 0xae, 0xf0, 0x0f, 0xae, 0xf8],
    )
    .unwrap();
    mem.write_int(BASE + 4096, 8, 0x123456789abcdef0).unwrap();
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.rflags = 0xad7;
    cpu.regs = std::array::from_fn(|n| n as u64 * 0x123456789);
    cpu.xmm = [[0xa5; 16]; 16];
    let before = cpu.clone();
    for n in 1..=3 {
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.rip, BASE + n * 3);
        assert_eq!(cpu.regs, before.regs);
        assert_eq!(cpu.xmm, before.xmm);
        assert_eq!(cpu.rflags, before.rflags);
        assert_eq!(mem.read_int(BASE + 4096, 8).unwrap(), 0x123456789abcdef0);
    }
    assert_eq!(cpu.retired, before.retired + 3);
}

#[test]
fn amd64_x87_control_words_status_and_pending_exceptions_use_checked_high_addresses() {
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.regs[7] = BASE + 0x100;
    mem.write(BASE, &[0xd9, 0x3f, 0xd9, 0x2f, 0xdf, 0xe0])
        .unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(mem.read_int(BASE + 0x100, 2).unwrap(), 0x037f);
    mem.write_int(BASE + 0x100, 2, 0x0b7f).unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.fpu.cw, 0x0b7f);
    cpu.fpu.sw = 0x4500;
    cpu.regs[0] = 0xabcdef0123456789;
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.regs[0], 0xabcdef0123454500);
    mem.write(BASE, &[0x9b, 0xdb, 0xe2, 0x9b, 0xdb, 0xe3])
        .unwrap();
    cpu.rip = BASE;
    cpu.fpu.cw = 0x037e;
    cpu.fpu.sw = 0xc581;
    cpu.fpu.regs[0] = 0x3fff8000000000000001;
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).unwrap_err().contains("#MF"));
    assert_eq!(cpu.rip, before.rip);
    assert_eq!(cpu.fpu.sw, before.fpu.sw);
    assert_eq!(cpu.retired, before.retired);
    cpu.rip = BASE + 1;
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.fpu.sw, 0x4500);
    cpu.step(&mut mem).unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.fpu.cw, 0x037f);
    assert_eq!(cpu.fpu.sw, 0);
    assert_eq!(cpu.fpu.tags, 0xffff);
    assert_eq!(cpu.fpu.regs[0], 0x3fff8000000000000001);
    mem.write(BASE, &[0xd9, 0x3f]).unwrap();
    cpu.rip = BASE;
    cpu.regs[7] = BASE + 4095;
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).is_err());
    assert_eq!(cpu.rip, before.rip);
    assert_eq!(cpu.fpu.cw, before.fpu.cw);
    assert_eq!(cpu.retired, before.retired);
}

#[test]
fn amd64_x87_keeps_extended_precision_high_pointers_rounding_and_fault_atomicity() {
    const ONE: u128 = 0x3fff_8000_0000_0000_0000;
    let mut mem = Memory::default();
    mem.map(BASE, 8192, READ | WRITE | EXECUTE).unwrap();
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.regs[7] = BASE + 0x100;
    cpu.regs[6] = BASE + 0x120;
    cpu.regs[2] = BASE + 0x140;
    // Extended 1 + 2^-64 is halfway at FP80 precision, invisible in binary64.
    mem.write(BASE, &[0xdb, 0x2f, 0xdb, 0x2e, 0xde, 0xc1, 0xdb, 0x3a])
        .unwrap();
    mem.write(BASE + 0x100, &ONE.to_le_bytes()[..10]).unwrap();
    mem.write(
        BASE + 0x120,
        &(((16383u128 - 64) << 64) | (1 << 63)).to_le_bytes()[..10],
    )
    .unwrap();
    for (control, expected, status) in [(0x037f, ONE, 0x20), (0x0b7f, ONE + 1, 0x220)] {
        cpu.rip = BASE;
        cpu.fpu = wire::cpu::Fpu::default();
        cpu.fpu.cw = control;
        for _ in 0..3 {
            cpu.step(&mut mem).unwrap();
        }
        assert_eq!(cpu.fpu.st_bits(0), expected);
        assert_eq!(cpu.fpu.sw & 0x23f, status);
        assert_eq!(cpu.fpu.ip, BASE + 4);
        assert_eq!(cpu.fpu.dp, BASE + 0x120);
        cpu.step(&mut mem).unwrap();
        let mut bytes = [0; 16];
        mem.read(BASE + 0x140, &mut bytes[..10]).unwrap();
        assert_eq!(u128::from_le_bytes(bytes), expected);
        assert_eq!(cpu.fpu.tags, 0xffff);
        assert_eq!(cpu.fpu.ip, BASE + 6);
        assert_eq!(cpu.fpu.dp, BASE + 0x140);
    }
    // Signed 64-bit loads are exact; integer stores use CW or truncate explicitly.
    mem.write(BASE, &[0xdf, 0x2f, 0xdf, 0x3a]).unwrap();
    for value in [i64::MIN, i64::MAX, -(1i64 << 54) - 1] {
        cpu.rip = BASE;
        cpu.fpu = wire::cpu::Fpu::default();
        mem.write_int(BASE + 0x100, 8, value as u64).unwrap();
        cpu.step(&mut mem).unwrap();
        cpu.step(&mut mem).unwrap();
        assert_eq!(mem.read_int(BASE + 0x140, 8).unwrap(), value as u64);
    }
    mem.write_int(BASE + 0x100, 8, 2.75f64.to_bits()).unwrap();
    for (control, expected) in [(0x037f, 3), (0x077f, 2), (0x0b7f, 3), (0x0f7f, 2)] {
        mem.write(BASE, &[0xdd, 0x07, 0xdb, 0x1a]).unwrap();
        cpu.rip = BASE;
        cpu.fpu = wire::cpu::Fpu::default();
        cpu.fpu.cw = control;
        cpu.step(&mut mem).unwrap();
        cpu.step(&mut mem).unwrap();
        assert_eq!(mem.read_int(BASE + 0x140, 4).unwrap(), expected);
        assert_eq!(cpu.fpu.sw & 0x20, 0x20);
    }
    mem.write(BASE, &[0xdd, 0x07, 0xdb, 0x0a]).unwrap();
    cpu.rip = BASE;
    cpu.fpu = wire::cpu::Fpu::default();
    cpu.step(&mut mem).unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(mem.read_int(BASE + 0x140, 4).unwrap(), 2);
    // Read/write failures spanning pages preserve every CPU field and byte.
    for code in [[0xdb, 0x2f], [0xdb, 0x3f]] {
        mem.write(BASE, &code).unwrap();
        cpu.rip = BASE;
        cpu.regs[7] = BASE + 8192 - 5;
        mem.write(cpu.regs[7], &[0xa5; 5]).unwrap();
        let before = cpu.clone();
        assert!(cpu.step(&mut mem).is_err());
        assert_eq!(cpu, before);
        let mut bytes = [0; 5];
        mem.read(cpu.regs[7], &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5; 5]);
    }
    // An unsupported new unmasked exception must not emit a store or pop.
    mem.write(BASE, &[0xdb, 0x1a]).unwrap();
    cpu.rip = BASE;
    cpu.fpu = wire::cpu::Fpu::default();
    cpu.fpu.cw &= !1;
    cpu.fpu.set_st_bits(0, 0x7fff_c000_0000_0000_0000);
    let before = cpu.clone();
    let previous = mem.read_int(BASE + 0x140, 4).unwrap();
    assert!(cpu
        .step(&mut mem)
        .unwrap_err()
        .contains("deferred delivery"));
    assert_eq!(cpu, before);
    assert_eq!(mem.read_int(BASE + 0x140, 4).unwrap(), previous);
}

#[test]
fn amd64_sse_compare_nan_daz_flags_and_unmasked_faults_are_checked() {
    for prefix in [None, Some(0x66)] {
        let size = if prefix.is_some() { 8 } else { 4 };
        let one: u64 = if size == 4 {
            0x3f800000
        } else {
            0x3ff0000000000000
        };
        let quiet = if size == 4 {
            0x7fc00123
        } else {
            0x7ff8000000000123
        };
        let signal = if size == 4 {
            0x7f800456
        } else {
            0x7ff0000000000456
        };
        for opcode in [0x2e, 0x2f] {
            let mut code = Vec::new();
            code.extend(prefix);
            code.extend([0x0f, opcode, 0xc1]);
            let mut mem = Memory::default();
            mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
            mem.write(BASE, &code).unwrap();
            for (a, b, mode, flags, status) in [
                (one, one, 0, 0x40, 0),
                (one, 0, 0, 0, 0),
                (0, one, 0, 1, 0),
                (quiet, one, 0, 0x45, (opcode == 0x2f) as u32),
                (one, signal, 0, 0x45, 1),
                (1, 0, 0, 0, 2),
                (1, 0, 0x40, 0x40, 0),
            ] {
                let mut cpu = Cpu64::new(BASE, STACK);
                cpu.mxcsr |= mode;
                cpu.rflags = 0xed7;
                cpu.xmm[0][..size].copy_from_slice(&a.to_le_bytes()[..size]);
                cpu.xmm[1][..size].copy_from_slice(&b.to_le_bytes()[..size]);
                cpu.step(&mut mem).unwrap();
                assert_eq!(cpu.rflags & 0x8d5, flags);
                assert_eq!(cpu.mxcsr & 0x3f, status);
                if status != 0 {
                    cpu.rip = BASE;
                    cpu.mxcsr = (0x1f80 | mode) & !(status << 7);
                    cpu.rflags = 0xed7;
                    let before = cpu.clone();
                    assert!(cpu.step(&mut mem).unwrap_err().contains("#XM"));
                    assert_eq!(cpu.rflags, before.rflags);
                    assert_eq!(cpu.xmm, before.xmm);
                    assert_eq!(cpu.rip, BASE);
                    assert_eq!(cpu.retired, before.retired);
                }
            }
        }
    }
}

#[test]
fn amd64_packed_sqrt_aggregates_exceptions_and_checks_memory_before_committing() {
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    for lane in [4, 8] {
        let mut code = Vec::new();
        if lane == 8 {
            code.push(0x66);
        }
        code.extend([0x0f, 0x51, 0xc1]);
        mem.write(BASE, &code).unwrap();
        let mut cpu = Cpu64::new(BASE, STACK);
        cpu.mxcsr &= !(1 << 7); // Unmask invalid, leave denormal masked.
        cpu.xmm[0] = [0x55; 16];
        let inputs: [u64; 4] = if lane == 4 {
            [0xbf800000, 2, 0x40800000, 0x41100000]
        } else {
            [0xbff0000000000000, 4, 0, 0]
        };
        for (n, bits) in inputs.into_iter().take(16 / lane).enumerate() {
            cpu.xmm[1][n * lane..n * lane + lane].copy_from_slice(&bits.to_le_bytes()[..lane]);
        }
        let before = cpu.clone();
        assert!(cpu.step(&mut mem).unwrap_err().contains("#XM"));
        assert_eq!(cpu.mxcsr, before.mxcsr | 3); // Both invalid and denormal lanes observed.
        assert_eq!(cpu.xmm, before.xmm);
        assert_eq!(cpu.rip, before.rip);
        assert_eq!(cpu.rflags, before.rflags);
        assert_eq!(cpu.retired, before.retired);
        // Memory form SQRTPS/PD xmm0,[rax]: m128 requires alignment and readable data.
        *code.last_mut().unwrap() = 0;
        mem.write(BASE, &code).unwrap();
        for address in [BASE + 0x101, BASE + 4096] {
            let mut cpu = before.clone();
            cpu.regs[0] = address;
            let before = cpu.clone();
            assert!(cpu.step(&mut mem).is_err());
            assert_eq!(cpu, before);
        }
        // The aligned memory form replaces every destination lane.
        cpu = before.clone();
        cpu.mxcsr |= 1 << 7;
        cpu.regs[0] = BASE + 0x100;
        mem.write(BASE + 0x100, &cpu.xmm[1]).unwrap();
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.mxcsr & 0x3f, 3);
        assert_eq!(
            cpu.xmm[0][..lane],
            if lane == 4 {
                0xffc00000u64
            } else {
                0xfff8000000000000u64
            }
            .to_le_bytes()[..lane]
        );
    }
}

#[test]
fn amd64_reciprocal_estimates_obey_error_bound_and_ignore_mxcsr_controls() {
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    let mut seed = 0x772a53ddu32;
    for opcode in [0x52, 0x53] {
        for scalar in [false, true] {
            let mut code = Vec::new();
            if scalar {
                code.push(0xf3);
            }
            code.extend([0x0f, opcode, 0xc1]);
            mem.write(BASE, &code).unwrap();
            for mode in [0, 0x6000, 0x8040] {
                for _ in 0..256 {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // Positive normal inputs across every representable exponent.
                    let bits = ((seed % 254 + 1) << 23) | (seed & 0x7fffff);
                    let mut cpu = Cpu64::new(BASE, STACK);
                    cpu.mxcsr = mode; // All exceptions unmasked: these instructions never trap.
                    cpu.xmm[0] = [0x5a; 16];
                    for lane in 0..4 {
                        cpu.xmm[1][lane * 4..lane * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                    cpu.step(&mut mem).unwrap();
                    assert_eq!(cpu.mxcsr, mode);
                    let output = u32::from_le_bytes(cpu.xmm[0][..4].try_into().unwrap());
                    let input = f32::from_bits(bits) as f64;
                    let reference = if opcode == 0x52 {
                        1.0 / input.sqrt()
                    } else {
                        1.0 / input
                    };
                    if reference >= f32::MIN_POSITIVE as f64 {
                        assert!(
                            ((f32::from_bits(output) as f64 - reference) / reference).abs()
                                <= 1.5 / 4096.0
                        );
                    } else {
                        assert_eq!(output, 0);
                    }
                    if scalar {
                        assert_eq!(&cpu.xmm[0][4..], &[0x5a; 12]);
                    }
                }
            }
            for (input, expected) in [
                (0, 0x7f800000),
                (0x80000001, 0xff800000),
                (0x7f800000, 0),
                (0x7f800123, 0x7fc00123),
                (
                    0xbf800000,
                    if opcode == 0x52 {
                        0xffc00000
                    } else {
                        0xbf800000
                    },
                ),
            ] {
                let mut cpu = Cpu64::new(BASE, STACK);
                cpu.xmm[1][..4].copy_from_slice(&u32::to_le_bytes(input));
                cpu.step(&mut mem).unwrap();
                assert_eq!(
                    u32::from_le_bytes(cpu.xmm[0][..4].try_into().unwrap()),
                    expected
                );
                assert_eq!(cpu.mxcsr, 0x1f80);
            }
        }
    }
}

#[test]
fn amd64_sse_insert_extract_checked_widths_and_faults_preserve_state() {
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    mem.map(STACK, 8192, READ | WRITE).unwrap();
    for (code, width, store) in [
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x14, 0x09, 0xff], 1, true),
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x15, 0x09, 0xff], 2, true),
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x16, 0x09, 0xff], 4, true),
        (vec![0x66, 0x4c, 0x0f, 0x3a, 0x16, 0x09, 0xff], 8, true),
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x17, 0x09, 0xff], 4, true),
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x20, 0x09, 0xff], 1, false),
        (vec![0x66, 0x44, 0x0f, 0xc4, 0x09, 0xff], 2, false),
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x22, 0x09, 0xff], 4, false),
        (vec![0x66, 0x4c, 0x0f, 0x3a, 0x22, 0x09, 0xff], 8, false),
        // All-zero INSERTPS still reads m32 and faults on inaccessible memory.
        (vec![0x66, 0x44, 0x0f, 0x3a, 0x21, 0x09, 0xff], 4, false),
    ] {
        mem.write(BASE, &code).unwrap();
        mem.protect(STACK + 4096, 4096, 0).unwrap();
        let mut cpu = Cpu64::new(BASE, STACK);
        cpu.regs[1] = STACK + 4096 - width;
        cpu.xmm[9] = [0xa5; 16];
        cpu.rflags = 0xad7;
        cpu.mxcsr = 0xffbf;
        cpu.step(&mut mem).unwrap(); // Exact-width access never touches the next page.
        for protection in [0x01, 0x02, 0x104] {
            // Read-only permits loads; NOACCESS and guard must fault on both paths.
            if !store && protection == 0x02 {
                continue;
            }
            mem.virtual_protect(STACK + 4096, 4096, protection).unwrap();
            let mut cpu = Cpu64::new(BASE, STACK);
            cpu.regs[1] = STACK + 4096 - width / 2;
            cpu.xmm[9] = [0x5a; 16];
            cpu.rflags = 0xad7;
            cpu.mxcsr = 0xffbf;
            let before = cpu.clone();
            let mut bytes = [0; 16];
            mem.read(STACK + 4080, &mut bytes).unwrap();
            assert!(
                cpu.step(&mut mem).is_err(),
                "code={code:02x?} protection={protection:x}"
            );
            assert_eq!(cpu, before);
            let mut after = [0; 16];
            mem.read(STACK + 4080, &mut after).unwrap();
            assert_eq!(after, bytes); // No partial store before a later page fault.
            if protection == 0x104 {
                cpu.step(&mut mem).unwrap(); // One-shot guard was consumed.
            }
        }
        mem.protect(STACK + 4096, 4096, READ | WRITE).unwrap();
    }
    // Unsupported MMX forms must not modify the aliased x87 state.
    for code in [[0x0f, 0xc5, 0xc1, 0xff], [0x0f, 0xc4, 0xc1, 0xff]] {
        mem.write(BASE, &code).unwrap();
        let mut cpu = Cpu64::new(BASE, STACK);
        let before = cpu.clone();
        assert!(cpu
            .step(&mut mem)
            .unwrap_err()
            .contains("unsupported AMD64 vector register"));
        assert_eq!(cpu, before);
    }
}

#[test]
fn amd64_fprem_keeps_exact_extended_remainders_quotient_bits_and_control_independence() {
    use rustc_apfloat::{ieee::X87DoubleExtended as Ext, Float};
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    mem.write(BASE, &[0xd9, 0xf8]).unwrap();
    for control in [0x007f, 0x027f, 0x037f, 0x077f, 0x0b7f, 0x0f7f] {
        for (a, b, remainder, quotient) in [
            (11, 3, 2, 3i64),
            (-11, 3, -2, 3),
            (11, -3, 2, 3),
            (-11, -3, -2, 3),
        ] {
            let mut cpu = Cpu64::new(BASE, STACK);
            cpu.fpu.cw = control;
            cpu.fpu.set_st_bits(0, Ext::from_i128(a).value.to_bits());
            cpu.fpu.set_st_bits(1, Ext::from_i128(b).value.to_bits());
            cpu.fpu.sw |= 0x4700;
            let before = cpu.clone();
            cpu.step(&mut mem).unwrap();
            assert_eq!(
                cpu.fpu.st_bits(0),
                Ext::from_i128(remainder).value.to_bits()
            );
            assert_eq!(cpu.fpu.st_bits(1), before.fpu.st_bits(1));
            assert_eq!(cpu.fpu.top(), before.fpu.top());
            let q = quotient as u16;
            assert_eq!(
                cpu.fpu.sw & 0x473f,
                ((q & 4) << 6) | ((q & 2) << 13) | ((q & 1) << 9)
            );
            assert_eq!(cpu.rflags, before.rflags);
        }
        let mut cpu = Cpu64::new(BASE, STACK);
        cpu.fpu.cw = control;
        cpu.fpu.set_st_bits(0, 0x403f_8000_0000_0000_0001); // 2^64 + 2
        cpu.fpu.set_st_bits(1, Ext::from_i128(3).value.to_bits());
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.fpu.st_bits(0), 0);
        assert_eq!(cpu.fpu.sw & 0x473f, 0x4100);
    }
}

#[test]
fn amd64_fprem_reduces_large_exponents_and_preserves_exception_rollback() {
    const ONE: u128 = 0x3fff_8000_0000_0000_0000;
    const INFINITY: u128 = 0x7fff_8000_0000_0000_0000;
    const INDEFINITE: u128 = 0xffff_c000_0000_0000_0000;
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    mem.write(BASE, &[0xd9, 0xf8]).unwrap();
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.fpu.set_st_bits(0, ONE + (200 << 64));
    cpu.fpu.set_st_bits(1, 0x4000_c000_0000_0000_0000);
    let mut steps = 0;
    loop {
        cpu.rip = BASE;
        cpu.step(&mut mem).unwrap();
        steps += 1;
        assert!(steps < 10);
        if cpu.fpu.sw & 0x400 == 0 {
            break;
        }
        if steps == 1 {
            assert_eq!(cpu.fpu.st_bits(0), ONE + (168 << 64));
        }
    }
    assert!(steps > 1);
    assert_eq!(cpu.fpu.st_bits(0), ONE);
    assert_eq!(cpu.fpu.sw & 0x473f, 0x300);
    for (a, b, result, exceptions) in [
        (INFINITY, ONE, INDEFINITE, 1),
        (ONE, 0, INDEFINITE, 1),
        (1 << 79, ONE, 1 << 79, 0),
        (ONE, INFINITY, ONE, 0),
        (ONE | (1 << 79), ONE, 1 << 79, 0),
        (1, ONE, 1, 2),
        (
            0x7fff_c000_0000_0000_0011,
            ONE,
            0x7fff_c000_0000_0000_0011,
            0,
        ),
        (
            0x7fff_8000_0000_0000_0011,
            ONE,
            0x7fff_c000_0000_0000_0011,
            1,
        ),
    ] {
        let mut cpu = Cpu64::new(BASE, STACK);
        cpu.fpu.set_st_bits(0, a);
        cpu.fpu.set_st_bits(1, b);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.fpu.st_bits(0), result);
        assert_eq!(cpu.fpu.sw & 0x3f, exceptions);
        if exceptions != 0 {
            let mut cpu = Cpu64::new(BASE, STACK);
            cpu.fpu.set_st_bits(0, a);
            cpu.fpu.set_st_bits(1, b);
            cpu.fpu.cw &= !exceptions;
            let before = cpu.clone();
            assert!(cpu
                .step(&mut mem)
                .unwrap_err()
                .contains("deferred delivery"));
            assert_eq!(cpu, before);
        }
    }
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.fpu.set_st_bits(0, ONE);
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.fpu.st_bits(0), INDEFINITE);
    assert_eq!(cpu.fpu.sw & 0x41, 0x41);
}

#[test]
fn avx_scalar_and_packed_conversions_match_between_interpreter_and_ir() {
    fn run_both(
        code: &[u8],
        mem_init: Option<(u64, &[u8])>,
        setup: impl Fn(&mut Cpu64),
    ) -> Cpu64 {
        let mut mem_ir = Memory::default();
        mem_ir.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
        mem_ir.write(BASE, code).unwrap();
        mem_ir.protect(BASE, 4096, READ | EXECUTE).unwrap();
        mem_ir.map(STACK, 4096, READ | WRITE).unwrap();
        if let Some((addr, data)) = mem_init {
            mem_ir.write(addr, data).unwrap();
        }
        // Run twice on mem_ir so the second execution runs from the cached IR slot.
        let mut cpu_ir1 = Cpu64::new(BASE, STACK);
        setup(&mut cpu_ir1);
        cpu_ir1.step(&mut mem_ir).unwrap();

        let mut cpu_ir2 = Cpu64::new(BASE, STACK);
        setup(&mut cpu_ir2);
        cpu_ir2.step(&mut mem_ir).unwrap();
        assert_eq!(cpu_ir2.regs, cpu_ir1.regs, "cached IR step GPR mismatch");
        assert_eq!(cpu_ir2.xmm, cpu_ir1.xmm, "cached IR step XMM mismatch");
        assert_eq!(cpu_ir2.ymm_hi, cpu_ir1.ymm_hi, "cached IR step YMM_HI mismatch");
        cpu_ir1
    }

    let hi_sentinel = 0x1122_3344_5566_7788u64.to_le_bytes();
    let set_xmm1_and_dirty_ymm0 = |c: &mut Cpu64| {
        c.xmm[1][8..16].copy_from_slice(&hi_sentinel);
        c.ymm_hi[0] = [0xAA; 16];
    };

    // 1. vcvtsi2sd xmm0, xmm1, eax (32-bit signed reg) -> preserves xmm1[127:64], zeroes ymm0[255:128]
    let c = run_both(&[0xC5, 0xF3, 0x2A, 0xC0], None, |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.regs[0] = 0xFFFF_FFFF_FFFF_FFD6u64; // eax = -42
    });
    assert_eq!(f64::from_le_bytes(c.xmm[0][0..8].try_into().unwrap()), -42.0);
    assert_eq!(&c.xmm[0][8..16], &hi_sentinel);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    // 2. vcvtsi2sd xmm0, xmm1, rax (64-bit signed reg)
    let big_i64: i64 = -9_007_199_254_740_991;
    let c = run_both(&[0xC4, 0xE1, 0xF3, 0x2A, 0xC0], None, |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.regs[0] = big_i64 as u64;
    });
    assert_eq!(
        f64::from_le_bytes(c.xmm[0][0..8].try_into().unwrap()),
        big_i64 as f64
    );
    assert_eq!(&c.xmm[0][8..16], &hi_sentinel);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    // 3. vcvtsi2sd xmm0, xmm1, dword ptr [rsi] and qword ptr [rsi]
    let c = run_both(&[0xC5, 0xF3, 0x2A, 0x06], Some((STACK + 64, &(-12345i32).to_le_bytes())), |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.regs[6] = STACK + 64;
    });
    assert_eq!(f64::from_le_bytes(c.xmm[0][0..8].try_into().unwrap()), -12345.0);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    let c = run_both(&[0xC4, 0xE1, 0xF3, 0x2A, 0x06], Some((STACK + 64, &1_000_000_000_000i64.to_le_bytes())), |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.regs[6] = STACK + 64;
    });
    assert_eq!(f64::from_le_bytes(c.xmm[0][0..8].try_into().unwrap()), 1_000_000_000_000.0);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    // 4. vcvtsd2si eax/rax, xmm0 (rounding modes + overflow indefinite + 32-bit zero extension)
    let c = run_both(&[0xC5, 0xFB, 0x2D, 0xC0], None, |c| {
        c.regs[0] = u64::MAX;
        c.xmm[0][0..8].copy_from_slice(&(-3.6f64).to_le_bytes());
    });
    assert_eq!(c.regs[0], (-4i32) as u32 as u64);

    // Floor rounding mode (MXCSR RC=1 -> bit 13)
    let c = run_both(&[0xC5, 0xFB, 0x2D, 0xC0], None, |c| {
        c.mxcsr = 0x3F80; // RC=1 (floor)
        c.xmm[0][0..8].copy_from_slice(&(2.9f64).to_le_bytes());
    });
    assert_eq!(c.regs[0], 2);

    // 64-bit vcvtsd2si rax, xmm0 + NaN indefinite
    let c = run_both(&[0xC4, 0xE1, 0xFB, 0x2D, 0xC0], None, |c| {
        c.xmm[0][0..8].copy_from_slice(&f64::NAN.to_le_bytes());
    });
    assert_eq!(c.regs[0], i64::MIN as u64);

    // 5. vcvttsd2si eax/rax, xmm0 & [rsi] (truncation + overflow)
    let c = run_both(&[0xC5, 0xFB, 0x2C, 0xC0], None, |c| {
        c.regs[0] = u64::MAX;
        c.xmm[0][0..8].copy_from_slice(&(-3.9f64).to_le_bytes());
    });
    assert_eq!(c.regs[0], (-3i32) as u32 as u64);

    let c = run_both(&[0xC4, 0xE1, 0xFB, 0x2C, 0x06], Some((STACK + 64, &(5_000_000_000.75f64).to_le_bytes())), |c| {
        c.regs[6] = STACK + 64;
    });
    assert_eq!(c.regs[0], 5_000_000_000u64);

    // 6. vcvtss2sd xmm0, xmm1, xmm2 / [rsi] and vcvtsd2ss xmm0, xmm1, xmm2 / [rsi]
    let c = run_both(&[0xC5, 0xF2, 0x5A, 0xC2], None, |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.xmm[2][0..4].copy_from_slice(&(1.5f32).to_le_bytes());
    });
    assert_eq!(f64::from_le_bytes(c.xmm[0][0..8].try_into().unwrap()), 1.5f64);
    assert_eq!(&c.xmm[0][8..16], &hi_sentinel);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    let c = run_both(&[0xC5, 0xF3, 0x5A, 0x06], Some((STACK + 64, &(-6.25f64).to_le_bytes())), |c| {
        set_xmm1_and_dirty_ymm0(c);
        c.xmm[1][4..8].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        c.regs[6] = STACK + 64;
    });
    assert_eq!(f32::from_le_bytes(c.xmm[0][0..4].try_into().unwrap()), -6.25f32);
    assert_eq!(&c.xmm[0][4..8], &0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(&c.xmm[0][8..16], &hi_sentinel);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);

    // 7. vcvtps2dq xmm0, xmm2 (128-bit rounded, zeroes ymm_hi)
    let c = run_both(&[0xC5, 0xF9, 0x5B, 0xC2], None, |c| {
        c.ymm_hi[0] = [0xBB; 16];
        for (idx, val) in [1.5f32, 2.5f32, -2.5f32, f32::NAN].into_iter().enumerate() {
            c.xmm[2][idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    });
    let lanes: Vec<i32> = (0..4)
        .map(|l| i32::from_le_bytes(c.xmm[0][l * 4..l * 4 + 4].try_into().unwrap()))
        .collect();
    assert_eq!(lanes, vec![2, 2, -2, i32::MIN]);
    assert_eq!(c.ymm_hi[0], [0u8; 16]);
}


