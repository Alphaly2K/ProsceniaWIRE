//! Reproducible quantitative performance benchmarks for ProsceniaWIRE.
//!
//! Run with:
//! ```text
//! cargo test --manifest-path /Users/alphaly/Projects/ProsceniaWIRE/Cargo.toml \
//!   --release --test perf_bench -- --ignored --nocapture
//! ```

use std::hint::black_box;
use std::time::Instant;

use wire::arm64::Arm64Lifter;
use wire::ir::interp::{IrCpuState, IrInterpreter, IrOutcome};
use wire::ir::memory::{GuestMemory, Perm};

const CODE_BASE: u64 = 0x0010_0000;
const DATA_BASE: u64 = 0x0010_4000;
const STACK_BASE: u64 = 0x0020_0000;
const STACK_SIZE: u64 = 0x0001_0000;
const SENTINEL_RET_PC: u64 = 0xDEAD_0000;

const COND_NE: u32 = 0x1;
const COND_LT: u32 = 0xB;

#[inline]
const fn add_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn sub_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn subs_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xF100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn add_reg64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn eor_reg64(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn cmp_reg64(rn: u32, rm: u32) -> u32 {
    0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
}

#[inline]
const fn ldr_uoff64(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn str_uoff64(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xF900_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn ldp_off64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
    let imm7 = ((byte_off / 8) as u32) & 0x7F;
    0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}

#[inline]
const fn stp_off64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
    let imm7 = ((byte_off / 8) as u32) & 0x7F;
    0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}

#[inline]
fn adrp(rd: u32, cur_pc: u64, target_page: u64) -> u32 {
    let imm_pages = ((target_page >> 12) as i64) - ((cur_pc >> 12) as i64);
    let immlo = (imm_pages as u32) & 0x3;
    let immhi = ((imm_pages as u32) >> 2) & 0x7_FFFF;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

#[inline]
const fn b_cond(cond: u32, off_bytes: i32) -> u32 {
    let imm19 = ((off_bytes >> 2) as u32) & 0x7_FFFF;
    0x5400_0000 | (imm19 << 5) | (cond & 0xF)
}

#[inline]
const fn b_uncond(off_bytes: i32) -> u32 {
    let imm26 = ((off_bytes >> 2) as u32) & 0x03FF_FFFF;
    0x1400_0000 | imm26
}

#[inline]
const fn cbz64(rt: u32, off_bytes: i32) -> u32 {
    let imm19 = ((off_bytes >> 2) as u32) & 0x7_FFFF;
    0xB400_0000 | (imm19 << 5) | (rt & 31)
}

#[inline]
const fn ret(rn: u32) -> u32 {
    0xD65F_0000 | ((rn & 31) << 5)
}

fn write_code(mem: &GuestMemory, base: u64, insns: &[u32]) {
    let mut bytes = Vec::with_capacity(insns.len() * 4);
    for &insn in insns {
        bytes.extend_from_slice(&insn.to_le_bytes());
    }
    mem.write_bytes(base, &bytes).expect("write guest code");
}

#[test]
#[ignore]
fn bench_ir_loop_single_core() {
    // 8 guest instructions per iteration * 6_250_000 iters + 1 ret = 50,000,001 guest insns.
    const ITERS: u64 = 6_250_000;
    const EXPECTED_INSNS: u64 = ITERS * 8 + 1;

    let mem = GuestMemory::new();
    mem.map_region(CODE_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(DATA_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(STACK_BASE, STACK_SIZE, Perm::RW).unwrap();

    let code: [u32; 9] = [
        add_reg64(1, 1, 2),       // 0:  add  x1, x1, x2
        eor_reg64(2, 2, 1),       // 4:  eor  x2, x2, x1
        add_imm64(2, 2, 7),       // 8:  add  x2, x2, #7
        ldr_uoff64(4, 3, 0),      // 12: ldr  x4, [x3, #0]
        add_reg64(4, 4, 1),       // 16: add  x4, x4, x1
        str_uoff64(4, 3, 0),      // 20: str  x4, [x3, #0]
        subs_imm64(0, 0, 1),      // 24: subs x0, x0, #1
        b_cond(COND_NE, -28),     // 28: b.ne loop (offset 0)
        ret(30),                  // 32: ret
    ];
    write_code(&mem, CODE_BASE, &code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();
    mem.write_bytes(DATA_BASE, &1u64.to_le_bytes()).unwrap();

    let mut cpu = IrCpuState::new();
    cpu.pc = CODE_BASE;
    cpu.gpr[0] = ITERS;
    cpu.gpr[1] = 0x1234_5678;
    cpu.gpr[2] = 0x0102_0304;
    cpu.gpr[3] = DATA_BASE;
    cpu.gpr[30] = SENTINEL_RET_PC;
    cpu.gpr[31] = STACK_BASE + STACK_SIZE - 0x100;

    let mut lifter = Arm64Lifter::new();
    let mut interp = IrInterpreter::new();

    let start = Instant::now();
    let outcome = interp
        .run(
            &mut lifter,
            &mut cpu,
            &mem,
            SENTINEL_RET_PC,
            (0, 0),
            EXPECTED_INSNS + 1000,
        )
        .expect("IR loop execution failed");
    let elapsed = start.elapsed();

    assert_eq!(outcome, IrOutcome::Returned(0));
    assert_eq!(cpu.retired, EXPECTED_INSNS);
    let mut final_mem_buf = [0u8; 8];
    mem.read_bytes(DATA_BASE, &mut final_mem_buf).unwrap();
    black_box((cpu.gpr[1], u64::from_le_bytes(final_mem_buf)));

    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let mips = (cpu.retired as f64 / elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_ir_loop_single_core] insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        cpu.retired, elapsed_ms, mips
    );
}

#[test]
#[ignore]
fn bench_guest_memory_alloc_and_bulk() {
    const ALLOC_COUNT: usize = 100_000;
    const WINDOW: usize = 256;
    const SIZES: [u64; 4] = [32, 64, 128, 256];

    // Part A: 100,000 small allocations & frees with a rolling live window.
    let mem = GuestMemory::new();
    let mut live: Vec<u64> = Vec::with_capacity(WINDOW + 1);

    let alloc_start = Instant::now();
    for i in 0..ALLOC_COUNT {
        let size = SIZES[i & 3];
        let addr = mem.alloc(size, 16).expect("alloc failed");
        live.push(addr);
        if live.len() > WINDOW {
            let victim = (i.wrapping_mul(37)) % live.len();
            let old = live.swap_remove(victim);
            mem.free(old).expect("free failed");
        }
    }
    while let Some(old) = live.pop() {
        mem.free(old).expect("drain free failed");
    }
    let alloc_elapsed = alloc_start.elapsed();
    let alloc_ms = alloc_elapsed.as_secs_f64() * 1000.0;
    let pairs_per_s = ALLOC_COUNT as f64 / alloc_elapsed.as_secs_f64();
    let total_ops_per_s = (ALLOC_COUNT * 2) as f64 / alloc_elapsed.as_secs_f64();
    println!(
        "[bench_guest_memory_alloc] pairs={} total_ops={} window={} elapsed_ms={:.3} pairs_per_s={:.1} ops_per_s={:.1}",
        ALLOC_COUNT,
        ALLOC_COUNT * 2,
        WINDOW,
        alloc_ms,
        pairs_per_s,
        total_ops_per_s
    );

    // Part B: Bulk write_bytes / read_bytes over 1 MiB region (64 iterations = 64 MiB each way).
    const REGION_SIZE: usize = 1024 * 1024;
    const BULK_ITERS: usize = 64;
    const TOTAL_MIB: f64 = BULK_ITERS as f64;
    const TOTAL_BYTES_MB: f64 = (BULK_ITERS * REGION_SIZE) as f64 / 1_000_000.0;

    let region = mem
        .map_region(0, REGION_SIZE as u64, Perm::RW)
        .expect("map 1 MiB region failed");
    let src: Vec<u8> = (0..REGION_SIZE).map(|i| (i.wrapping_mul(31)) as u8).collect();
    let mut dst = vec![0u8; REGION_SIZE];

    let write_start = Instant::now();
    for _ in 0..BULK_ITERS {
        mem.write_bytes(region, black_box(&src))
            .expect("bulk write_bytes failed");
    }
    let write_elapsed = write_start.elapsed();

    let read_start = Instant::now();
    for _ in 0..BULK_ITERS {
        mem.read_bytes(region, black_box(&mut dst))
            .expect("bulk read_bytes failed");
    }
    let read_elapsed = read_start.elapsed();

    assert_eq!(dst, src);

    let write_ms = write_elapsed.as_secs_f64() * 1000.0;
    let read_ms = read_elapsed.as_secs_f64() * 1000.0;
    println!(
        "[bench_guest_memory_bulk_write] bytes_MiB={:.0} elapsed_ms={:.3} MiB_per_s={:.2} MB_per_s={:.2}",
        TOTAL_MIB,
        write_ms,
        TOTAL_MIB / write_elapsed.as_secs_f64(),
        TOTAL_BYTES_MB / write_elapsed.as_secs_f64()
    );
    println!(
        "[bench_guest_memory_bulk_read]  bytes_MiB={:.0} elapsed_ms={:.3} MiB_per_s={:.2} MB_per_s={:.2}",
        TOTAL_MIB,
        read_ms,
        TOTAL_MIB / read_elapsed.as_secs_f64(),
        TOTAL_BYTES_MB / read_elapsed.as_secs_f64()
    );
}

#[test]
#[ignore]
fn bench_ir_branch_call_mix() {
    // Representative libil2cpp.so hot-code mix:
    // ADRP+ADD, LDP+STP, LDR+CBZ, CMP+B.LT.
    // Executes 17 insns when B.LT taken, 18 insns when not taken (~17.35 avg).
    // 1,150,000 iterations => ~20,000,000 retired guest instructions.
    const ITERS: u64 = 1_150_000;
    const FIELD_ADDR: u64 = DATA_BASE + 0x40;

    let mem = GuestMemory::new();
    mem.map_region(CODE_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(DATA_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(STACK_BASE, STACK_SIZE, Perm::RW).unwrap();

    // Non-zero fields so CBZ null-check falls through on hot path.
    mem.write_bytes(FIELD_ADDR, &5u64.to_le_bytes()).unwrap();
    mem.write_bytes(FIELD_ADDR + 8, &2u64.to_le_bytes()).unwrap();

    let code: [u32; 20] = [
        adrp(19, CODE_BASE, DATA_BASE), // 0:  adrp x19, DATA_BASE
        add_imm64(19, 19, 0x40),        // 4:  add  x19, x19, #0x40
        stp_off64(1, 2, 31, 0),         // 8:  stp  x1, x2, [sp, #0]
        ldp_off64(4, 5, 31, 0),         // 12: ldp  x4, x5, [sp, #0]
        ldr_uoff64(6, 19, 0),           // 16: ldr  x6, [x19, #0]
        cbz64(6, 16),                   // 20: cbz  x6, skip_null (36)
        add_reg64(1, 4, 6),             // 24: add  x1, x4, x6
        ldr_uoff64(7, 19, 8),           // 28: ldr  x7, [x19, #8]
        add_reg64(1, 1, 7),             // 32: add  x1, x1, x7
        cmp_reg64(4, 5),                // 36: skip_null: cmp x4, x5
        b_cond(COND_LT, 12),            // 40: b.lt taken_lt (52)
        sub_imm64(1, 1, 17),            // 44: sub  x1, x1, #17
        b_uncond(8),                    // 48: b    join (56)
        add_imm64(1, 1, 13),            // 52: taken_lt: add x1, x1, #13
        stp_off64(1, 0, 31, 16),        // 56: join: stp x1, x0, [sp, #16]
        ldp_off64(8, 9, 31, 16),        // 60: ldp  x8, x9, [sp, #16]
        add_imm64(1, 8, 1),             // 64: add  x1, x8, #1
        subs_imm64(0, 0, 1),            // 68: subs x0, x0, #1
        b_cond(COND_NE, -72),           // 72: b.ne loop (0)
        ret(30),                        // 76: ret
    ];
    write_code(&mem, CODE_BASE, &code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();

    let mut cpu = IrCpuState::new();
    cpu.pc = CODE_BASE;
    cpu.gpr[0] = ITERS;
    cpu.gpr[1] = 500;
    cpu.gpr[2] = 500; // threshold so CMP+B.LT alternates taken/not-taken
    cpu.gpr[30] = SENTINEL_RET_PC;
    cpu.gpr[31] = STACK_BASE + STACK_SIZE - 0x100;

    let mut lifter = Arm64Lifter::new();
    let mut interp = IrInterpreter::new();

    let start = Instant::now();
    let outcome = interp
        .run(
            &mut lifter,
            &mut cpu,
            &mem,
            SENTINEL_RET_PC,
            (0, 0),
            ITERS * 20 + 1000,
        )
        .expect("IR branch/call mix execution failed");
    let elapsed = start.elapsed();

    assert_eq!(outcome, IrOutcome::Returned(0));
    assert!(
        cpu.retired >= ITERS * 17 && cpu.retired <= ITERS * 18 + 1,
        "unexpected retired count: {}",
        cpu.retired
    );
    black_box(cpu.gpr[1]);

    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
    let mips = (cpu.retired as f64 / elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_ir_branch_call_mix] insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        cpu.retired, elapsed_ms, mips
    );
}

#[test]
#[ignore]
fn bench_multicore_4x_scaling() {
    use std::sync::Arc;
    use wire::ir::interp::SharedBlockCache;

    const THREADS: usize = 4;
    const ITERS: u64 = 6_250_000;
    const EXPECTED_INSNS: u64 = ITERS * 8 + 1;

    let mem = Arc::new(GuestMemory::new());
    mem.map_region(CODE_BASE, 0x1000, Perm::RW).unwrap();
    let code: [u32; 9] = [
        add_reg64(1, 1, 2),
        eor_reg64(2, 2, 1),
        add_imm64(2, 2, 7),
        ldr_uoff64(4, 3, 0),
        add_reg64(4, 4, 1),
        str_uoff64(4, 3, 0),
        subs_imm64(0, 0, 1),
        b_cond(COND_NE, -28),
        ret(30),
    ];
    write_code(&mem, CODE_BASE, &code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();

    // Separate data slots on different pages so threads don't false-share the same page cell.
    let mut data_addrs = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let page = DATA_BASE + (t as u64) * 0x1000;
        mem.map_region(page, 0x1000, Perm::RW).unwrap();
        mem.write_bytes(page, &1u64.to_le_bytes()).unwrap();
        data_addrs.push(page);
    }

    let shared_cache = Arc::new(SharedBlockCache::new());

    // Measure 1-thread baseline with SharedBlockCache.
    let t1_start = Instant::now();
    {
        let mut cpu = IrCpuState::new();
        cpu.pc = CODE_BASE;
        cpu.gpr[0] = ITERS;
        cpu.gpr[1] = 1;
        cpu.gpr[2] = 3;
        cpu.gpr[3] = data_addrs[0];
        cpu.gpr[30] = SENTINEL_RET_PC;
        let mut lifter = Arm64Lifter::new();
        let mut interp = IrInterpreter::with_shared_cache(Arc::clone(&shared_cache));
        let out = interp
            .run(&mut lifter, &mut cpu, &mem, SENTINEL_RET_PC, (0, 0), EXPECTED_INSNS + 100)
            .expect("1T failed");
        assert_eq!(out, IrOutcome::Returned(0));
        assert_eq!(cpu.retired, EXPECTED_INSNS);
    }
    let t1_elapsed = t1_start.elapsed();
    let t1_mips = (EXPECTED_INSNS as f64 / t1_elapsed.as_secs_f64()) / 1_000_000.0;

    // Reset data slot 0 and run 4 concurrent vCPU threads sharing GuestMemory + SharedBlockCache.
    for &addr in &data_addrs {
        mem.write_bytes(addr, &1u64.to_le_bytes()).unwrap();
    }
    let t4_start = Instant::now();
    let mut handles = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let m = Arc::clone(&mem);
        let c = Arc::clone(&shared_cache);
        let data_addr = data_addrs[t];
        handles.push(std::thread::spawn(move || {
            let mut cpu = IrCpuState::new();
            cpu.pc = CODE_BASE;
            cpu.gpr[0] = ITERS;
            cpu.gpr[1] = 1;
            cpu.gpr[2] = 3;
            cpu.gpr[3] = data_addr;
            cpu.gpr[30] = SENTINEL_RET_PC;
            let mut lifter = Arm64Lifter::new();
            let mut interp = IrInterpreter::with_shared_cache(c);
            let out = interp
                .run(&mut lifter, &mut cpu, &m, SENTINEL_RET_PC, (0, 0), EXPECTED_INSNS + 100)
                .expect("4T worker failed");
            assert_eq!(out, IrOutcome::Returned(0));
            assert_eq!(cpu.retired, EXPECTED_INSNS);
            cpu.retired
        }));
    }
    let mut total_insns = 0u64;
    for h in handles {
        total_insns += h.join().expect("worker panicked");
    }
    let t4_elapsed = t4_start.elapsed();
    let t4_mips = (total_insns as f64 / t4_elapsed.as_secs_f64()) / 1_000_000.0;
    let scaling = t4_mips / t1_mips;
    println!(
        "[bench_multicore_4x_scaling] 1T={:.3}M/s ({:.3}ms) 4T_agg={:.3}M/s ({:.3}ms, total_insns={}) scaling={:.2}x",
        t1_mips,
        t1_elapsed.as_secs_f64() * 1000.0,
        t4_mips,
        t4_elapsed.as_secs_f64() * 1000.0,
        total_insns,
        scaling
    );
}

#[test]
#[ignore]
fn bench_jit_arm64_loop_and_mix() {
    // 1. Hot ALU + load/store loop (50,000,001 guest insns)
    const LOOP_ITERS: u64 = 6_250_000;
    const EXPECTED_LOOP_INSNS: u64 = LOOP_ITERS * 8 + 1;

    let mem = GuestMemory::new();
    mem.map_region(CODE_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(DATA_BASE, 0x1000, Perm::RW).unwrap();
    mem.map_region(STACK_BASE, STACK_SIZE, Perm::RW).unwrap();

    let loop_code: [u32; 9] = [
        add_reg64(1, 1, 2),
        eor_reg64(2, 2, 1),
        add_imm64(2, 2, 7),
        ldr_uoff64(4, 3, 0),
        add_reg64(4, 4, 1),
        str_uoff64(4, 3, 0),
        subs_imm64(0, 0, 1),
        b_cond(COND_NE, -28),
        ret(30),
    ];
    write_code(&mem, CODE_BASE, &loop_code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();
    mem.write_bytes(DATA_BASE, &1u64.to_le_bytes()).unwrap();

    let mut cpu = IrCpuState::new();
    cpu.pc = CODE_BASE;
    cpu.gpr[0] = LOOP_ITERS;
    cpu.gpr[1] = 0x1234_5678;
    cpu.gpr[2] = 0x0102_0304;
    cpu.gpr[3] = DATA_BASE;
    cpu.gpr[30] = SENTINEL_RET_PC;
    cpu.gpr[31] = STACK_BASE + STACK_SIZE - 0x100;

    let mut lifter = Arm64Lifter::new();
    let mut interp = IrInterpreter::new();
    if !interp.set_jit_enabled(true) {
        println!("[bench_jit_arm64_loop_and_mix] JIT unsupported on this target; skipping");
        return;
    }

    let start = Instant::now();
    let outcome = interp
        .run(
            &mut lifter,
            &mut cpu,
            &mem,
            SENTINEL_RET_PC,
            (0, 0),
            EXPECTED_LOOP_INSNS + 1000,
        )
        .expect("JIT loop failed");
    let elapsed = start.elapsed();
    assert_eq!(outcome, IrOutcome::Returned(0));
    assert_eq!(cpu.retired, EXPECTED_LOOP_INSNS);
    let mut final_mem_buf = [0u8; 8];
    mem.read_bytes(DATA_BASE, &mut final_mem_buf).unwrap();
    let jit_loop_val = (cpu.gpr[1], u64::from_le_bytes(final_mem_buf));
    black_box(jit_loop_val);
    let loop_mips = (cpu.retired as f64 / elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_jit_arm64_loop] insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        cpu.retired,
        elapsed.as_secs_f64() * 1000.0,
        loop_mips
    );

    // 2. Branch/pair/null-check mix (~20.35M guest insns)
    const MIX_ITERS: u64 = 1_150_000;
    const FIELD_ADDR: u64 = DATA_BASE + 0x40;
    mem.set_perm(CODE_BASE, 0x1000, Perm::RW).unwrap();
    mem.write_bytes(FIELD_ADDR, &5u64.to_le_bytes()).unwrap();
    mem.write_bytes(FIELD_ADDR + 8, &2u64.to_le_bytes()).unwrap();
    let mix_code: [u32; 20] = [
        adrp(19, CODE_BASE, DATA_BASE),
        add_imm64(19, 19, 0x40),
        stp_off64(1, 2, 31, 0),
        ldp_off64(4, 5, 31, 0),
        ldr_uoff64(6, 19, 0),
        cbz64(6, 16),
        add_reg64(1, 4, 6),
        ldr_uoff64(7, 19, 8),
        add_reg64(1, 1, 7),
        cmp_reg64(4, 5),
        b_cond(COND_LT, 12),
        sub_imm64(1, 1, 17),
        b_uncond(8),
        add_imm64(1, 1, 13),
        stp_off64(1, 0, 31, 16),
        ldp_off64(8, 9, 31, 16),
        add_imm64(1, 8, 1),
        subs_imm64(0, 0, 1),
        b_cond(COND_NE, -72),
        ret(30),
    ];
    write_code(&mem, CODE_BASE, &mix_code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();

    let mut mix_cpu = IrCpuState::new();
    mix_cpu.pc = CODE_BASE;
    mix_cpu.gpr[0] = MIX_ITERS;
    mix_cpu.gpr[1] = 500;
    mix_cpu.gpr[2] = 500;
    mix_cpu.gpr[30] = SENTINEL_RET_PC;
    mix_cpu.gpr[31] = STACK_BASE + STACK_SIZE - 0x100;

    let mut mix_interp = IrInterpreter::new();
    assert!(mix_interp.set_jit_enabled(true));
    let mut mix_lifter = Arm64Lifter::new();
    let mix_start = Instant::now();
    let mix_out = mix_interp
        .run(
            &mut mix_lifter,
            &mut mix_cpu,
            &mem,
            SENTINEL_RET_PC,
            (0, 0),
            MIX_ITERS * 20 + 1000,
        )
        .expect("JIT mix failed");
    let mix_elapsed = mix_start.elapsed();
    assert_eq!(mix_out, IrOutcome::Returned(0));
    assert!(
        mix_cpu.retired >= MIX_ITERS * 17 && mix_cpu.retired <= MIX_ITERS * 18 + 1,
        "unexpected retired count: {}",
        mix_cpu.retired
    );
    black_box(mix_cpu.gpr[1]);
    let mix_mips = (mix_cpu.retired as f64 / mix_elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_jit_arm64_mix]  insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        mix_cpu.retired,
        mix_elapsed.as_secs_f64() * 1000.0,
        mix_mips
    );
}

#[test]
#[ignore]
fn bench_jit_multicore_4x_scaling() {
    use std::sync::Arc;
    use wire::ir::interp::SharedBlockCache;
    use wire::ir::jit_arm64::SharedJitCache;

    if !SharedJitCache::is_supported() {
        println!("[bench_jit_multicore_4x_scaling] JIT unsupported on this target; skipping");
        return;
    }

    const THREADS: usize = 4;
    const ITERS: u64 = 6_250_000;
    const EXPECTED_INSNS: u64 = ITERS * 8 + 1;

    let mem = Arc::new(GuestMemory::new());
    mem.map_region(CODE_BASE, 0x1000, Perm::RW).unwrap();
    let code: [u32; 9] = [
        add_reg64(1, 1, 2),
        eor_reg64(2, 2, 1),
        add_imm64(2, 2, 7),
        ldr_uoff64(4, 3, 0),
        add_reg64(4, 4, 1),
        str_uoff64(4, 3, 0),
        subs_imm64(0, 0, 1),
        b_cond(COND_NE, -28),
        ret(30),
    ];
    write_code(&mem, CODE_BASE, &code);
    mem.set_perm(CODE_BASE, 0x1000, Perm::RX).unwrap();

    let mut data_addrs = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let page = DATA_BASE + (t as u64) * 0x1000;
        mem.map_region(page, 0x1000, Perm::RW).unwrap();
        mem.write_bytes(page, &1u64.to_le_bytes()).unwrap();
        data_addrs.push(page);
    }

    let shared_cache = Arc::new(SharedBlockCache::new());
    let shared_jit = Arc::new(SharedJitCache::new());

    // Warm up compilation once before timing 1T.
    {
        let mut cpu = IrCpuState::new();
        cpu.pc = CODE_BASE;
        cpu.gpr[0] = 10;
        cpu.gpr[3] = data_addrs[0];
        cpu.gpr[30] = SENTINEL_RET_PC;
        let mut lifter = Arm64Lifter::new();
        let mut interp = IrInterpreter::with_shared_cache(Arc::clone(&shared_cache));
        assert!(interp.set_jit_cache(Some(Arc::clone(&shared_jit))));
        let _ = interp.run(&mut lifter, &mut cpu, &mem, SENTINEL_RET_PC, (0, 0), 10_000);
    }

    mem.write_bytes(data_addrs[0], &1u64.to_le_bytes()).unwrap();
    let t1_start = Instant::now();
    {
        let mut cpu = IrCpuState::new();
        cpu.pc = CODE_BASE;
        cpu.gpr[0] = ITERS;
        cpu.gpr[1] = 1;
        cpu.gpr[2] = 3;
        cpu.gpr[3] = data_addrs[0];
        cpu.gpr[30] = SENTINEL_RET_PC;
        let mut lifter = Arm64Lifter::new();
        let mut interp = IrInterpreter::with_shared_cache(Arc::clone(&shared_cache));
        assert!(interp.set_jit_cache(Some(Arc::clone(&shared_jit))));
        let out = interp
            .run(&mut lifter, &mut cpu, &mem, SENTINEL_RET_PC, (0, 0), EXPECTED_INSNS + 100)
            .expect("1T JIT failed");
        assert_eq!(out, IrOutcome::Returned(0));
        assert_eq!(cpu.retired, EXPECTED_INSNS);
    }
    let t1_elapsed = t1_start.elapsed();
    let t1_mips = (EXPECTED_INSNS as f64 / t1_elapsed.as_secs_f64()) / 1_000_000.0;

    for &addr in &data_addrs {
        mem.write_bytes(addr, &1u64.to_le_bytes()).unwrap();
    }
    let t4_start = Instant::now();
    let mut handles = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let m = Arc::clone(&mem);
        let c = Arc::clone(&shared_cache);
        let j = Arc::clone(&shared_jit);
        let data_addr = data_addrs[t];
        handles.push(std::thread::spawn(move || {
            let mut cpu = IrCpuState::new();
            cpu.pc = CODE_BASE;
            cpu.gpr[0] = ITERS;
            cpu.gpr[1] = 1;
            cpu.gpr[2] = 3;
            cpu.gpr[3] = data_addr;
            cpu.gpr[30] = SENTINEL_RET_PC;
            let mut lifter = Arm64Lifter::new();
            let mut interp = IrInterpreter::with_shared_cache(c);
            assert!(interp.set_jit_cache(Some(j)));
            let out = interp
                .run(&mut lifter, &mut cpu, &m, SENTINEL_RET_PC, (0, 0), EXPECTED_INSNS + 100)
                .expect("4T JIT worker failed");
            assert_eq!(out, IrOutcome::Returned(0));
            assert_eq!(cpu.retired, EXPECTED_INSNS);
            cpu.retired
        }));
    }
    let mut total_insns = 0u64;
    for h in handles {
        total_insns += h.join().expect("JIT worker panicked");
    }
    let t4_elapsed = t4_start.elapsed();
    let t4_mips = (total_insns as f64 / t4_elapsed.as_secs_f64()) / 1_000_000.0;
    let scaling = t4_mips / t1_mips;
    println!(
        "[bench_jit_multicore_4x_scaling] 1T={:.3}M/s ({:.3}ms) 4T_agg={:.3}M/s ({:.3}ms, total_insns={}) scaling={:.2}x",
        t1_mips,
        t1_elapsed.as_secs_f64() * 1000.0,
        t4_mips,
        t4_elapsed.as_secs_f64() * 1000.0,
        total_insns,
        scaling
    );
}

#[test]
#[ignore]
fn bench_x64_wire_ir_loop() {
    use wire::x64::cpu::Cpu64;
    use wire::x64::memory::{Memory, EXECUTE, PAGE, READ, WRITE};
    use wire::x64::wire_ir::X64WireEngine;

    // 4 guest instructions per iteration * 12_500_000 iters + 1 ret = 50,000,001 guest insns.
    const ITERS: u64 = 12_500_000;
    const EXPECTED_INSNS: u64 = ITERS * 4 + 1;
    const X64_CODE_BASE: u64 = 0x0001_4000_0000;
    const X64_STACK_BASE: u64 = 0x0000_7ff0_0000_0000;
    const X64_SENTINEL: u64 = 0x0000_7ffe_1000_0000;

    // 0x00: add rbx, rcx       (48 01 cb)
    // 0x03: add rcx, 7         (48 83 c1 07)
    // 0x07: sub rax, 1         (48 83 e8 01)
    // 0x0b: jne 0x00           (75 f3)
    // 0x0d: ret                (c3)
    let code: &[u8] = &[
        0x48, 0x01, 0xcb, 0x48, 0x83, 0xc1, 0x07, 0x48, 0x83, 0xe8, 0x01, 0x75, 0xf3, 0xc3,
    ];

    let setup = || {
        let mut mem = Memory::default();
        mem.map(X64_CODE_BASE, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(X64_CODE_BASE, code).unwrap();
        mem.protect(X64_CODE_BASE, PAGE, READ | EXECUTE).unwrap();
        mem.map(X64_STACK_BASE, PAGE * 2, READ | WRITE).unwrap();
        let rsp = X64_STACK_BASE + PAGE + 0x800;
        mem.write_int(rsp, 8, X64_SENTINEL).unwrap();
        let mut cpu = Cpu64::new(X64_CODE_BASE, rsp);
        cpu.regs[0] = ITERS; // RAX
        cpu.regs[1] = 0x0102_0304; // RCX
        cpu.regs[3] = 0x1234_5678; // RBX
        (cpu, mem)
    };

    let limit = EXPECTED_INSNS + 1000;

    // 1. Unified WireIR No-JIT (`X64WireEngine`, `set_jit_enabled(false)`)
    let (mut cpu_nojit, mut mem_nojit) = setup();
    let mut nojit = X64WireEngine::new();
    nojit.set_jit_enabled(false);
    let nojit_start = Instant::now();
    while cpu_nojit.work < limit && cpu_nojit.rip != X64_SENTINEL {
        let rem = limit.saturating_sub(cpu_nojit.work).max(1);
        match nojit.try_execute(&mut cpu_nojit, &mut mem_nojit, rem, X64_SENTINEL, |pc| {
            pc == X64_SENTINEL
        }) {
            Some(true) | None => cpu_nojit
                .step_with_budget(&mut mem_nojit, 1)
                .expect("nojit fallback failed"),
            Some(false) => {}
        }
    }
    let nojit_elapsed = nojit_start.elapsed();
    assert_eq!(cpu_nojit.rip, X64_SENTINEL);
    assert_eq!(cpu_nojit.retired, EXPECTED_INSNS);
    black_box((cpu_nojit.regs[3], cpu_nojit.regs[1]));
    let nojit_mips = (cpu_nojit.retired as f64 / nojit_elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_x64_wire_ir_nojit]     insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        cpu_nojit.retired,
        nojit_elapsed.as_secs_f64() * 1000.0,
        nojit_mips
    );

    // 2. Unified WireIR JIT (`X64WireEngine`, `set_jit_enabled(true)`)
    let mut jit = X64WireEngine::new();
    if !jit.set_jit_enabled(true) {
        println!("[bench_x64_wire_ir_jit]       JIT unsupported on this target; skipping");
        return;
    }
    let (mut cpu_jit, mut mem_jit) = setup();
    let jit_start = Instant::now();
    while cpu_jit.work < limit && cpu_jit.rip != X64_SENTINEL {
        let rem = limit.saturating_sub(cpu_jit.work).max(1);
        match jit.try_execute(&mut cpu_jit, &mut mem_jit, rem, X64_SENTINEL, |pc| {
            pc == X64_SENTINEL
        }) {
            Some(true) | None => cpu_jit
                .step_with_budget(&mut mem_jit, 1)
                .expect("jit fallback failed"),
            Some(false) => {}
        }
    }
    let jit_elapsed = jit_start.elapsed();
    assert_eq!(cpu_jit.rip, X64_SENTINEL);
    assert_eq!(cpu_jit.retired, EXPECTED_INSNS);
    assert_eq!(cpu_jit.regs[0], cpu_nojit.regs[0]);
    assert_eq!(cpu_jit.regs[1], cpu_nojit.regs[1]);
    assert_eq!(cpu_jit.regs[3], cpu_nojit.regs[3]);
    black_box((cpu_jit.regs[3], cpu_jit.regs[1]));
    let jit_mips = (cpu_jit.retired as f64 / jit_elapsed.as_secs_f64()) / 1_000_000.0;
    println!(
        "[bench_x64_wire_ir_jit]       insns={} elapsed_ms={:.3} M_insns_per_s={:.3}",
        cpu_jit.retired,
        jit_elapsed.as_secs_f64() * 1000.0,
        jit_mips
    );
}
