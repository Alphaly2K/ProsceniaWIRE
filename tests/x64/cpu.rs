//! Existing behavioral tests grouped by cpu; expectations remain independent of API catalogs.

use super::*;

#[test]
fn amd64_high_registers_widths_rip_relative_and_gateway_shadow_space() {
    let b = fixture();
    let pe = Pe64::parse(&b).unwrap();
    let mut m = pe
        .load(&b, BASE, |_, _| Err("unexpected import".into()))
        .unwrap();
    m.map(STACK, 4096, READ | WRITE).unwrap();
    let rsp = STACK + 0xfc8;
    m.write_int(rsp, 8, BASE + 0x1300).unwrap();
    let mut cpu = Cpu64::new(BASE + 0x1000, rsp);
    for _ in 0..3 {
        cpu.step(&mut m).unwrap();
    }
    assert_eq!(cpu.regs[0], 0x123456789abcdef0);
    assert_eq!(cpu.regs[8], cpu.regs[0]);
    assert_eq!(cpu.rip, BASE + 0x1300);
    assert_eq!(cpu.regs[4], rsp + 8);
    // 32-bit writes zero extend; high byte retains the other 56 bits; REX selects SPL.
    m.write(
        BASE + 0x1300,
        &[
            0x41, 0xb8, 1, 0, 0, 0, 0xb4, 0x7f, 0x48, 0x8b, 0x05, 0x11, 0, 0, 0,
        ],
    )
    .unwrap();
    cpu.rip = BASE + 0x1300;
    cpu.step(&mut m).unwrap();
    assert_eq!(cpu.regs[8], 1);
    cpu.step(&mut m).unwrap();
    assert_eq!(cpu.regs[0], 0x123456789abc7ff0);
    m.write_int(BASE + 0x1320, 8, 0x12345678ffffffff).unwrap();
    cpu.step(&mut m).unwrap();
    assert_eq!(cpu.regs[0], 0x12345678ffffffff);
    cpu.regs[4] = rsp;
    cpu.regs[1] = BASE;
    cpu.regs[2] = 1;
    cpu.regs[8] = 2;
    cpu.regs[9] = 3;
    m.write_int(rsp + 40, 8, STACK).unwrap();
    m.write_int(rsp + 48, 8, 0xfedcba9876543210).unwrap();
    assert_eq!(
        cpu.arguments(&m, 6).unwrap(),
        [BASE, 1, 2, 3, STACK, 0xfedcba9876543210]
    );
    cpu.return_integer(&m, 0x123456789abcdef0).unwrap();
    assert_eq!(cpu.regs[4], rsp + 8);
    assert_eq!(cpu.regs[0], 0x123456789abcdef0);
}

#[test]
fn amd64_faults_do_not_commit_registers_flags_or_store_and_fetch_stops_at_page_end() {
    let mut m = Memory::default();
    m.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    m.write(BASE + 4095, &[0x90]).unwrap();
    let mut cpu = Cpu64::new(BASE + 4095, STACK);
    cpu.step(&mut m).unwrap();
    assert_eq!(cpu.rip, BASE + 4096);
    m.write(BASE, &[0x48, 0x83, 0x00, 1]).unwrap();
    cpu.rip = BASE;
    cpu.regs[0] = STACK;
    let before = cpu.clone();
    assert!(cpu.step(&mut m).is_err());
    assert_eq!(cpu.regs, before.regs);
    assert_eq!(cpu.rflags, before.rflags);
    assert_eq!(cpu.rip, before.rip);
    assert_eq!(cpu.retired, before.retired);
    for code in [
        [0x0f, 0x18, 0x00],
        [0x0f, 0x18, 0x08],
        [0x0f, 0x18, 0x10],
        [0x0f, 0x18, 0x18],
        [0x0f, 0x0d, 0x08],
    ] {
        m.write(BASE, &code).unwrap();
        cpu.rip = BASE;
        cpu.regs[0] = 1 << 48; // Hints must not fault on an inaccessible/noncanonical operand.
        let before = cpu.clone();
        cpu.step(&mut m).unwrap();
        assert_eq!(cpu.regs, before.regs);
        assert_eq!(cpu.rflags, before.rflags);
        assert_eq!(cpu.rip, BASE + 3);
    }
    m.write(BASE, &[0xf0, 0x0f, 0x18, 0x00]).unwrap();
    cpu.rip = BASE;
    let before = cpu.clone();
    assert!(cpu.step(&mut m).is_err());
    assert_eq!(cpu.regs, before.regs);
    assert_eq!(cpu.rip, before.rip);
}

#[test]
fn amd64_scalar_ir_preserves_address_width_gs_and_fault_atomicity() {
    let mut mem = Memory::default();
    mem.map(BASE, 4096, READ | WRITE | EXECUTE).unwrap();
    mem.map(STACK, 8192, READ | WRITE).unwrap();
    mem.map(0x10000, 4096, READ | WRITE).unwrap();
    mem.enable_execution_stats();
    let mut cpu = Cpu64::new(BASE, STACK + 0x800);
    cpu.gs_base = STACK;
    cpu.regs[0] = 0xfeed000000010000;
    cpu.regs[1] = 0xbeef000000000002;
    // addr32 [eax+ecx*4], addr32 [ecx*4+0x10000] (no base), GS:addr32
    // and GS-prefixed LEA, which must ignore the segment base.
    let cases: &[(&[u8], u64)] = &[
        (&[0x67, 0x48, 0x8b, 0x14, 0x88], 0x123456789abcdef0),
        (
            &[0x67, 0x48, 0x8b, 0x14, 0x8d, 0, 0, 1, 0],
            0x123456789abcdef0,
        ),
        (
            &[0x65, 0x67, 0x48, 0x8b, 0x14, 0x8d, 0, 0, 0, 0],
            0xfedcba9876543210,
        ),
        (&[0x65, 0x67, 0x48, 0x8d, 0x14, 0x88], 0x10008),
    ];
    mem.write_int(0x10008, 8, 0x123456789abcdef0).unwrap();
    mem.write_int(STACK + 8, 8, 0xfedcba9876543210).unwrap();
    for (code, expected) in cases {
        mem.write(BASE, code).unwrap();
        cpu.rip = BASE;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[2], *expected);
    }
    // A read succeeds, but an ALU write crosses into a readonly page.
    mem.write(BASE, &[0x48, 0x83, 0x00, 1]).unwrap();
    cpu.regs[0] = STACK + 4092;
    mem.write_int(cpu.regs[0], 8, u64::MAX).unwrap();
    mem.protect(STACK + 4096, 4096, READ).unwrap();
    cpu.rip = BASE;
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).is_err());
    assert_eq!(cpu, before);
    assert_eq!(mem.read_int(cpu.regs[0], 8).unwrap(), u64::MAX);
    // False CMOV still reads/faults, and a successful I32 false CMOV clears high bits.
    mem.write(BASE, &[0x0f, 0x44, 0x08]).unwrap();
    cpu.rflags &= !0x40;
    cpu.regs[0] = 1 << 48;
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).is_err());
    assert_eq!(cpu, before);
    cpu.regs[0] = STACK;
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.regs[1], 2);
    // POP [RSP] uses the incremented RSP. A destination failure rolls it back.
    mem.write(BASE, &[0x8f, 0x04, 0x24]).unwrap();
    cpu.rip = BASE;
    cpu.regs[4] = STACK + 4088;
    mem.write_int(cpu.regs[4], 8, 0x5555666677778888).unwrap();
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).is_err());
    assert_eq!(cpu, before);
    mem.protect(STACK + 4096, 4096, READ | WRITE).unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.regs[4], STACK + 4096);
    assert_eq!(mem.read_int(cpu.regs[4], 8).unwrap(), 0x5555666677778888);
    assert_eq!(mem.execution_stats().unwrap().fallback_steps, 0);
}

#[test]
fn amd64_rep_has_bounded_partial_progress_and_checked_fault_restart() {
    let mut mem = Memory::default();
    mem.map(BASE, 8192, READ | WRITE | EXECUTE).unwrap();
    mem.write(BASE, &[0xf3, 0x48, 0xab]).unwrap(); // rep stosq
    let mut cpu = Cpu64::new(BASE, STACK);
    cpu.regs[0] = 0x1122334455667788;
    cpu.regs[1] = 3;
    cpu.regs[7] = BASE + 8192 - 16;
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.rip, BASE);
    assert_eq!(cpu.retired, 0);
    assert_eq!(cpu.work, 1);
    assert_eq!(cpu.regs[1], 2);
    cpu.step(&mut mem).unwrap();
    let before = cpu.clone();
    assert!(cpu.step(&mut mem).is_err());
    assert_eq!(cpu.regs, before.regs);
    assert_eq!(cpu.rip, BASE);
    assert_eq!(cpu.retired, 0);
    assert_eq!(cpu.work, 2);
    assert_eq!(
        mem.read_int(BASE + 8192 - 16, 8).unwrap(),
        0x1122334455667788
    );
    mem.map(BASE + 8192, 4096, READ | WRITE).unwrap();
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.rip, BASE + 3);
    assert_eq!(cpu.retired, 1);
    assert_eq!(cpu.work, 3);
    assert_eq!(cpu.regs[1], 0);
    // Empty REP never accesses either pointer, and still finishes one instruction.
    cpu.rip = BASE;
    cpu.regs[7] = u64::MAX;
    cpu.step(&mut mem).unwrap();
    assert_eq!(cpu.regs[7], u64::MAX);
    assert_eq!(cpu.retired, 2);
    // Backwards overlapping MOVS follows individual architectural copies.
    mem.write(BASE, &[0xf3, 0xa4]).unwrap();
    mem.write(BASE + 0x1000, &[1, 2, 3, 4, 5]).unwrap();
    cpu.rip = BASE;
    cpu.regs[6] = BASE + 0x1003;
    cpu.regs[7] = BASE + 0x1004;
    cpu.regs[1] = 4;
    cpu.rflags |= 1024;
    for _ in 0..4 {
        cpu.step(&mut mem).unwrap();
    }
    let mut bytes = [0; 5];
    mem.read(BASE + 0x1000, &mut bytes).unwrap();
    assert_eq!(bytes, [1, 1, 2, 3, 4]);
}

