use std::time::{Duration, Instant};

use wire::abi::{WireVal, WireValKind};
use wire::arm64::{Arm64AbiKind, Arm64Outcome, Arm64Process};

// Tiny AArch64 machine-code emitters for self-contained multi-core tests.
const NOP: u32 = 0xD503_201F;
const RET: u32 = 0xD65F_03C0;

#[inline]
fn mov_reg(dst: u32, src: u32) -> u32 {
    0xAA00_03E0 | (src << 16) | dst
}

#[inline]
fn movz(dst: u32, imm16: u16, shift: u32) -> u32 {
    0xD280_0000 | ((shift / 16) << 21) | ((imm16 as u32) << 5) | dst
}

#[inline]
fn movk(dst: u32, imm16: u16, shift: u32) -> u32 {
    0xF280_0000 | ((shift / 16) << 21) | ((imm16 as u32) << 5) | dst
}

fn emit_mov_imm64(out: &mut Vec<u32>, dst: u32, val: u64) {
    out.push(movz(dst, (val & 0xFFFF) as u16, 0));
    out.push(movk(dst, ((val >> 16) & 0xFFFF) as u16, 16));
    out.push(movk(dst, ((val >> 32) & 0xFFFF) as u16, 32));
    out.push(movk(dst, ((val >> 48) & 0xFFFF) as u16, 48));
}

#[inline]
fn add_imm(dst: u32, src: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | (src << 5) | dst
}

#[inline]
fn sub_imm(dst: u32, src: u32, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | (src << 5) | dst
}

#[inline]
fn subs_imm(dst: u32, src: u32, imm12: u32) -> u32 {
    0xF100_0000 | ((imm12 & 0xFFF) << 10) | (src << 5) | dst
}

#[inline]
fn ldr_u64(dst: u32, base: u32, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off & 7, 0);
    0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | (base << 5) | dst
}

#[inline]
fn str_u64(src: u32, base: u32, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off & 7, 0);
    0xF900_0000 | (((byte_off / 8) & 0xFFF) << 10) | (base << 5) | src
}

#[inline]
fn ldr_u64_reg_off(dst: u32, base: u32, idx: u32) -> u32 {
    // LDR Xdst, [Xbase, Xidx, LSL #3]
    0xF860_7800 | (idx << 16) | (base << 5) | dst
}

#[inline]
fn ldxr_u64(dst: u32, base: u32) -> u32 {
    0xC85F_7C00 | (base << 5) | dst
}

#[inline]
fn stxr_u64(status_w: u32, src: u32, base: u32) -> u32 {
    0xC800_7C00 | (status_w << 16) | (base << 5) | src
}

#[inline]
fn ldadd_u64(val: u32, dst: u32, base: u32) -> u32 {
    0xF820_0000 | (val << 16) | (base << 5) | dst
}

#[inline]
fn blr(reg: u32) -> u32 {
    0xD63F_0000 | (reg << 5)
}

#[inline]
fn b_rel(off_insns: i32) -> u32 {
    0x1400_0000 | ((off_insns as u32) & 0x03FF_FFFF)
}

#[inline]
fn b_cond_rel(cond: u32, off_insns: i32) -> u32 {
    0x5400_0000 | (((off_insns as u32) & 0x7_FFFF) << 5) | (cond & 0xF)
}

#[inline]
fn cbz_x(reg: u32, off_insns: i32) -> u32 {
    0xB400_0000 | (((off_insns as u32) & 0x7_FFFF) << 5) | reg
}

#[inline]
fn cbnz_w(reg: u32, off_insns: i32) -> u32 {
    0x3500_0000 | (((off_insns as u32) & 0x7_FFFF) << 5) | reg
}

#[inline]
fn cbnz_x(reg: u32, off_insns: i32) -> u32 {
    0xB500_0000 | (((off_insns as u32) & 0x7_FFFF) << 5) | reg
}

#[inline]
fn stp_sp(t1: u32, t2: u32, byte_off: u32) -> u32 {
    0xA900_03E0 | (((byte_off / 8) & 0x7F) << 15) | (t2 << 10) | t1
}

#[inline]
fn ldp_sp(t1: u32, t2: u32, byte_off: u32) -> u32 {
    0xA940_03E0 | (((byte_off / 8) & 0x7F) << 15) | (t2 << 10) | t1
}

#[inline]
fn write_u64(proc: &mut Arm64Process, addr: u64, val: u64) {
    proc.write_guest(addr, &val.to_le_bytes()).unwrap();
}

#[inline]
fn read_u64(proc: &Arm64Process, addr: u64) -> u64 {
    let mut b = [0u8; 8];
    proc.read_guest(addr, &mut b).unwrap();
    u64::from_le_bytes(b)
}

#[test]
fn mutex_counter_4_threads_exact_200k() {
    let mut code = Vec::<u32>::new();

    // ctx layout (u64 slots):
    //   0: counter
    //   8: mutex_addr
    //  16: pthread_mutex_lock
    //  24: pthread_mutex_unlock
    //  32: pthread_create
    //  40: pthread_join
    //  48: worker_pc
    //  56: iters
    //  64..96: tids[4]

    // entry(ctx):
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0)); // x19 = ctx
    code.push(movz(20, 0, 0)); // x20 = i = 0

    let spawn_loop = code.len();
    // pthread_create(&ctx.tids[i], 0, ctx.worker_pc, ctx)
    code.push(add_imm(0, 19, 64));
    code.push(0x8B14_0C00); // add x0, x0, x20, lsl #3
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(2, 19, 48));
    code.push(mov_reg(3, 19));
    code.push(ldr_u64(8, 19, 32));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = spawn_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off)); // b.lt spawn_loop

    code.push(movz(20, 0, 0));
    let join_loop = code.len();
    code.push(add_imm(8, 19, 64));
    code.push(ldr_u64_reg_off(0, 8, 20)); // x0 = ctx.tids[i]
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(8, 19, 40));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = join_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off));

    code.push(ldr_u64(0, 19, 0)); // return ctx.counter
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    // worker(ctx):
    let worker_off = code.len();
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));
    code.push(ldr_u64(20, 19, 56)); // x20 = remaining iters

    let w_loop = code.len();
    code.push(ldr_u64(0, 19, 8));
    code.push(ldr_u64(8, 19, 16));
    code.push(blr(8)); // lock

    code.push(ldr_u64(9, 19, 0));
    code.push(add_imm(9, 9, 1));
    code.push(str_u64(9, 19, 0));

    code.push(ldr_u64(0, 19, 8));
    code.push(ldr_u64(8, 19, 24));
    code.push(blr(8)); // unlock

    code.push(sub_imm(20, 20, 1));
    let off = w_loop as i32 - code.len() as i32;
    code.push(cbnz_x(20, off));

    code.push(movz(0, 0, 0));
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &code,
        Arm64AbiKind::Aapcs64,
        &[
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
            "pthread_create",
            "pthread_join",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(128).unwrap();
    let mtx = proc.alloc_guest(64).unwrap();
    write_u64(&mut proc, ctx, 0);
    write_u64(&mut proc, ctx + 8, mtx);
    write_u64(&mut proc, ctx + 16, stubs["pthread_mutex_lock"]);
    write_u64(&mut proc, ctx + 24, stubs["pthread_mutex_unlock"]);
    write_u64(&mut proc, ctx + 32, stubs["pthread_create"]);
    write_u64(&mut proc, ctx + 40, stubs["pthread_join"]);
    write_u64(&mut proc, ctx + 48, base + (worker_off * 4) as u64);
    write_u64(&mut proc, ctx + 56, 50_000);

    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    let out = proc.run_step(10_000_000).unwrap();
    assert_eq!(out, Arm64Outcome::Returned(WireVal::u64(200_000)));
    assert_eq!(read_u64(&proc, ctx), 200_000);
}

#[test]
fn atomic_ldxr_stxr_counter_4_threads_exact_200k() {
    let mut code = Vec::<u32>::new();

    // ctx layout:
    //   0: counter
    //   8: pthread_create
    //  16: pthread_join
    //  24: worker_pc
    //  32: iters
    //  40..72: tids[4]
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));
    code.push(movz(20, 0, 0));

    let spawn_loop = code.len();
    code.push(add_imm(0, 19, 40));
    code.push(0x8B14_0C00); // add x0, x0, x20, lsl #3
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(2, 19, 24));
    code.push(mov_reg(3, 19));
    code.push(ldr_u64(8, 19, 8));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = spawn_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off));

    code.push(movz(20, 0, 0));
    let join_loop = code.len();
    code.push(add_imm(8, 19, 40));
    code.push(ldr_u64_reg_off(0, 8, 20));
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(8, 19, 16));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = join_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off));

    code.push(ldr_u64(0, 19, 0));
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    let worker_off = code.len();
    code.push(ldr_u64(1, 0, 32)); // x1 = remaining iters
    let outer = code.len();
    let retry = code.len();
    code.push(ldxr_u64(2, 0));
    code.push(add_imm(2, 2, 1));
    code.push(stxr_u64(3, 2, 0));
    let off = retry as i32 - code.len() as i32;
    code.push(cbnz_w(3, off));
    code.push(sub_imm(1, 1, 1));
    let off = outer as i32 - code.len() as i32;
    code.push(cbnz_x(1, off));
    code.push(movz(0, 0, 0));
    code.push(RET);

    let (mut proc, base, stubs) =
        Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &["pthread_create", "pthread_join"])
            .unwrap();

    let ctx = proc.alloc_guest(128).unwrap();
    write_u64(&mut proc, ctx, 0);
    write_u64(&mut proc, ctx + 8, stubs["pthread_create"]);
    write_u64(&mut proc, ctx + 16, stubs["pthread_join"]);
    write_u64(&mut proc, ctx + 24, base + (worker_off * 4) as u64);
    write_u64(&mut proc, ctx + 32, 50_000);

    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    let out = proc.run_step(10_000_000).unwrap();
    assert_eq!(out, Arm64Outcome::Returned(WireVal::u64(200_000)));
    assert_eq!(read_u64(&proc, ctx), 200_000);
}

#[test]
fn cond_var_ping_pong_2_threads() {
    let mut code = Vec::<u32>::new();

    // ctx layout:
    //   0: turn (0=main, 1=worker)
    //   8: done_count
    //  16: rounds (1000)
    //  24: mutex
    //  32: cond
    //  40: pthread_mutex_lock
    //  48: pthread_mutex_unlock
    //  56: pthread_cond_wait
    //  64: pthread_cond_signal
    //  72: pthread_create
    //  80: pthread_join
    //  88: worker_pc
    //  96: tid_out

    // entry(ctx) - plays turn 0 for `rounds` iterations
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));

    // pthread_create(&ctx.tid_out, 0, ctx.worker_pc, ctx)
    code.push(add_imm(0, 19, 96));
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(2, 19, 88));
    code.push(mov_reg(3, 19));
    code.push(ldr_u64(8, 19, 72));
    code.push(blr(8));

    code.push(ldr_u64(20, 19, 16)); // rounds
    let m_loop = code.len();
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 40));
    code.push(blr(8)); // lock

    let m_wait = code.len();
    code.push(ldr_u64(9, 19, 0)); // turn
    let m_go_idx = code.len();
    code.push(NOP); // cbz x9, m_go
    code.push(ldr_u64(0, 19, 32));
    code.push(ldr_u64(1, 19, 24));
    code.push(ldr_u64(8, 19, 56));
    code.push(blr(8)); // cond_wait
    let off = m_wait as i32 - code.len() as i32;
    code.push(b_rel(off));

    let m_go = code.len();
    code[m_go_idx] = cbz_x(9, m_go as i32 - m_go_idx as i32);
    code.push(ldr_u64(9, 19, 8));
    code.push(add_imm(9, 9, 1));
    code.push(str_u64(9, 19, 8));
    code.push(movz(9, 1, 0));
    code.push(str_u64(9, 19, 0)); // turn = 1
    code.push(ldr_u64(0, 19, 32));
    code.push(ldr_u64(8, 19, 64));
    code.push(blr(8)); // cond_signal
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 48));
    code.push(blr(8)); // unlock

    code.push(sub_imm(20, 20, 1));
    let off = m_loop as i32 - code.len() as i32;
    code.push(cbnz_x(20, off));

    // pthread_join(ctx.tid_out, 0)
    code.push(ldr_u64(0, 19, 96));
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(8, 19, 80));
    code.push(blr(8));

    code.push(ldr_u64(0, 19, 8)); // return done_count
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    // worker(ctx) - plays turn 1 for `rounds` iterations
    let worker_off = code.len();
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));
    code.push(ldr_u64(20, 19, 16));

    let w_loop = code.len();
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 40));
    code.push(blr(8)); // lock

    let w_wait = code.len();
    code.push(ldr_u64(9, 19, 0));
    code.push(subs_imm(31, 9, 1));
    let w_go_idx = code.len();
    code.push(NOP); // b.eq w_go
    code.push(ldr_u64(0, 19, 32));
    code.push(ldr_u64(1, 19, 24));
    code.push(ldr_u64(8, 19, 56));
    code.push(blr(8)); // cond_wait
    let off = w_wait as i32 - code.len() as i32;
    code.push(b_rel(off));

    let w_go = code.len();
    code[w_go_idx] = b_cond_rel(0x0, w_go as i32 - w_go_idx as i32); // b.eq
    code.push(ldr_u64(9, 19, 8));
    code.push(add_imm(9, 9, 1));
    code.push(str_u64(9, 19, 8));
    code.push(movz(9, 0, 0));
    code.push(str_u64(9, 19, 0)); // turn = 0
    code.push(ldr_u64(0, 19, 32));
    code.push(ldr_u64(8, 19, 64));
    code.push(blr(8)); // cond_signal
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 48));
    code.push(blr(8)); // unlock

    code.push(sub_imm(20, 20, 1));
    let off = w_loop as i32 - code.len() as i32;
    code.push(cbnz_x(20, off));

    code.push(movz(0, 0, 0));
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &code,
        Arm64AbiKind::Aapcs64,
        &[
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
            "pthread_cond_wait",
            "pthread_cond_signal",
            "pthread_create",
            "pthread_join",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(128).unwrap();
    let mtx = proc.alloc_guest(64).unwrap();
    let cond = proc.alloc_guest(64).unwrap();
    write_u64(&mut proc, ctx, 0);
    write_u64(&mut proc, ctx + 8, 0);
    write_u64(&mut proc, ctx + 16, 1000);
    write_u64(&mut proc, ctx + 24, mtx);
    write_u64(&mut proc, ctx + 32, cond);
    write_u64(&mut proc, ctx + 40, stubs["pthread_mutex_lock"]);
    write_u64(&mut proc, ctx + 48, stubs["pthread_mutex_unlock"]);
    write_u64(&mut proc, ctx + 56, stubs["pthread_cond_wait"]);
    write_u64(&mut proc, ctx + 64, stubs["pthread_cond_signal"]);
    write_u64(&mut proc, ctx + 72, stubs["pthread_create"]);
    write_u64(&mut proc, ctx + 80, stubs["pthread_join"]);
    write_u64(&mut proc, ctx + 88, base + (worker_off * 4) as u64);

    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    let out = proc.run_step(10_000_000).unwrap();
    assert_eq!(out, Arm64Outcome::Returned(WireVal::u64(2000)));
}

#[test]
fn semaphore_barrier_4_threads() {
    let mut code = Vec::<u32>::new();

    // ctx layout:
    //   0: before_barrier (u64)
    //   8: after_barrier (u64)
    //  16: sem_done
    //  24: sem_go
    //  32: sem_init
    //  40: sem_wait
    //  48: sem_post
    //  56: pthread_create
    //  64: pthread_join
    //  72: worker_pc
    //  80..112: tids[4]
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));

    // sem_init(sem_done, 0, 0) & sem_init(sem_go, 0, 0)
    code.push(ldr_u64(0, 19, 16));
    code.push(movz(1, 0, 0));
    code.push(movz(2, 0, 0));
    code.push(ldr_u64(8, 19, 32));
    code.push(blr(8));

    code.push(ldr_u64(0, 19, 24));
    code.push(movz(1, 0, 0));
    code.push(movz(2, 0, 0));
    code.push(ldr_u64(8, 19, 32));
    code.push(blr(8));

    code.push(movz(20, 0, 0));
    let spawn_loop = code.len();
    code.push(add_imm(0, 19, 80));
    code.push(0x8B14_0C00);
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(2, 19, 72));
    code.push(mov_reg(3, 19));
    code.push(ldr_u64(8, 19, 56));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = spawn_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off));

    // Wait 4 times on sem_done
    code.push(movz(20, 4, 0));
    let wd_loop = code.len();
    code.push(ldr_u64(0, 19, 16));
    code.push(ldr_u64(8, 19, 40));
    code.push(blr(8));
    code.push(sub_imm(20, 20, 1));
    let off = wd_loop as i32 - code.len() as i32;
    code.push(cbnz_x(20, off));

    // Verify before_barrier == 4 and after_barrier == 0 before releasing!
    code.push(ldr_u64(9, 19, 0));
    code.push(subs_imm(31, 9, 4));
    let fail_idx1 = code.len();
    code.push(NOP);
    code.push(ldr_u64(9, 19, 8));
    let fail_idx2 = code.len();
    code.push(NOP);

    // Post sem_go 4 times
    code.push(movz(20, 4, 0));
    let pg_loop = code.len();
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 48));
    code.push(blr(8));
    code.push(sub_imm(20, 20, 1));
    let off = pg_loop as i32 - code.len() as i32;
    code.push(cbnz_x(20, off));

    // Join all 4
    code.push(movz(20, 0, 0));
    let join_loop = code.len();
    code.push(add_imm(8, 19, 80));
    code.push(ldr_u64_reg_off(0, 8, 20));
    code.push(movz(1, 0, 0));
    code.push(ldr_u64(8, 19, 64));
    code.push(blr(8));
    code.push(add_imm(20, 20, 1));
    code.push(subs_imm(31, 20, 4));
    let off = join_loop as i32 - code.len() as i32;
    code.push(b_cond_rel(0xB, off));

    code.push(ldr_u64(0, 19, 8)); // return after_barrier (expect 4)
    let epilogue = code.len();
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    let fail_label = code.len();
    code[fail_idx1] = b_cond_rel(0x1, fail_label as i32 - fail_idx1 as i32);
    code[fail_idx2] = cbnz_x(9, fail_label as i32 - fail_idx2 as i32);
    code.push(movz(0, 0xDEAD, 0));
    code.push(b_rel(epilogue as i32 - code.len() as i32));

    // worker(ctx)
    let worker_off = code.len();
    code.push(sub_imm(31, 31, 32));
    code.push(stp_sp(29, 30, 0));
    code.push(stp_sp(19, 20, 16));
    code.push(mov_reg(19, 0));
    code.push(movz(9, 1, 0));
    code.push(ldadd_u64(9, 10, 19)); // before_barrier++
    code.push(ldr_u64(0, 19, 16));
    code.push(ldr_u64(8, 19, 48));
    code.push(blr(8)); // sem_post(sem_done)
    code.push(ldr_u64(0, 19, 24));
    code.push(ldr_u64(8, 19, 40));
    code.push(blr(8)); // sem_wait(sem_go)
    code.push(add_imm(11, 19, 8));
    code.push(movz(9, 1, 0));
    code.push(ldadd_u64(9, 10, 11)); // after_barrier++
    code.push(movz(0, 0, 0));
    code.push(ldp_sp(19, 20, 16));
    code.push(ldp_sp(29, 30, 0));
    code.push(add_imm(31, 31, 32));
    code.push(RET);

    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &code,
        Arm64AbiKind::Aapcs64,
        &[
            "sem_init",
            "sem_wait",
            "sem_post",
            "pthread_create",
            "pthread_join",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(128).unwrap();
    let sem_done = proc.alloc_guest(32).unwrap();
    let sem_go = proc.alloc_guest(32).unwrap();
    write_u64(&mut proc, ctx, 0);
    write_u64(&mut proc, ctx + 8, 0);
    write_u64(&mut proc, ctx + 16, sem_done);
    write_u64(&mut proc, ctx + 24, sem_go);
    write_u64(&mut proc, ctx + 32, stubs["sem_init"]);
    write_u64(&mut proc, ctx + 40, stubs["sem_wait"]);
    write_u64(&mut proc, ctx + 48, stubs["sem_post"]);
    write_u64(&mut proc, ctx + 56, stubs["pthread_create"]);
    write_u64(&mut proc, ctx + 64, stubs["pthread_join"]);
    write_u64(&mut proc, ctx + 72, base + (worker_off * 4) as u64);

    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    let out = proc.run_step(10_000_000).unwrap();
    assert_eq!(out, Arm64Outcome::Returned(WireVal::u64(4)));
    assert_eq!(read_u64(&proc, ctx), 4);
    assert_eq!(read_u64(&proc, ctx + 8), 4);
}

#[test]
fn safepoint_stw_compute_and_sleeping_worker() {
    const SIG_SUSPEND: i32 = 30;
    const SIG_RESUME: i32 = 31;
    const SENTINEL_X21: u64 = 0xCAFE_BABE_1234_5678;

    // ctx layout:
    //   0: compute_started
    //   8: sleep_started
    //  16: stop_flag
    //  24: wake_flag
    //  32: compute_iters
    //  40: suspend_entered
    //  48: resume_handled
    //  56: mutex
    //  64: cond
    //  72: ack_sem
    //  80: tid_compute
    //  88: tid_sleep
    //  96: pthread_mutex_lock
    // 104: pthread_mutex_unlock
    // 112: pthread_cond_wait
    // 120: pthread_cond_signal
    // 128: sem_post
    // 136: sigsuspend
    // 144: pthread_create
    // 152: pthread_join
    // 160: pthread_kill
    // 168: worker_compute_pc
    // 176: worker_sleep_pc
    // 184: compute_ret
    // 192: sleep_ret

    // Reserve layout positions by building with a dummy ctx_addr first, then patch.
    let build_code = |ctx_addr: u64| -> (Vec<u32>, usize, usize, usize, usize) {
        let mut code = Vec::<u32>::new();

        // entry(ctx): spawns both workers, returns 0 once joined (coordinated from host test).
        code.push(sub_imm(31, 31, 32));
        code.push(stp_sp(29, 30, 0));
        code.push(stp_sp(19, 20, 16));
        code.push(mov_reg(19, 0));

        // spawn compute worker
        code.push(add_imm(0, 19, 80));
        code.push(movz(1, 0, 0));
        code.push(ldr_u64(2, 19, 168));
        code.push(mov_reg(3, 19));
        code.push(ldr_u64(8, 19, 144));
        code.push(blr(8));

        // spawn sleep worker
        code.push(add_imm(0, 19, 88));
        code.push(movz(1, 0, 0));
        code.push(ldr_u64(2, 19, 176));
        code.push(mov_reg(3, 19));
        code.push(ldr_u64(8, 19, 144));
        code.push(blr(8));

        code.push(movz(0, 0, 0));
        code.push(ldp_sp(19, 20, 16));
        code.push(ldp_sp(29, 30, 0));
        code.push(add_imm(31, 31, 32));
        code.push(RET);

        // worker_compute(ctx)
        let w_compute = code.len();
        code.push(mov_reg(19, 0));
        emit_mov_imm64(&mut code, 21, SENTINEL_X21);
        code.push(movz(9, 1, 0));
        code.push(str_u64(9, 19, 0)); // compute_started = 1
        code.push(add_imm(22, 19, 32)); // &compute_iters
        let c_loop = code.len();
        code.push(movz(9, 1, 0));
        code.push(ldadd_u64(9, 10, 22));
        code.push(ldr_u64(11, 19, 16)); // stop_flag
        let off = c_loop as i32 - code.len() as i32;
        code.push(cbz_x(11, off));
        code.push(ldr_u64(0, 19, 32));
        code.push(str_u64(0, 19, 184));
        code.push(RET);

        // worker_sleep(ctx)
        let w_sleep = code.len();
        code.push(sub_imm(31, 31, 32));
        code.push(stp_sp(29, 30, 0));
        code.push(stp_sp(19, 20, 16));
        code.push(mov_reg(19, 0));
        code.push(ldr_u64(0, 19, 56));
        code.push(ldr_u64(8, 19, 96));
        code.push(blr(8)); // lock
        code.push(movz(9, 1, 0));
        code.push(str_u64(9, 19, 8)); // sleep_started = 1
        let s_wait = code.len();
        code.push(ldr_u64(9, 19, 24)); // wake_flag
        let s_done_idx = code.len();
        code.push(NOP);
        code.push(ldr_u64(0, 19, 64));
        code.push(ldr_u64(1, 19, 56));
        code.push(ldr_u64(8, 19, 112));
        code.push(blr(8)); // cond_wait
        let off = s_wait as i32 - code.len() as i32;
        code.push(b_rel(off));
        let s_done = code.len();
        code[s_done_idx] = cbnz_x(9, s_done as i32 - s_done_idx as i32);
        code.push(ldr_u64(0, 19, 56));
        code.push(ldr_u64(8, 19, 104));
        code.push(blr(8)); // unlock
        code.push(movz(0, 77, 0));
        code.push(str_u64(0, 19, 192));
        code.push(ldp_sp(19, 20, 16));
        code.push(ldp_sp(29, 30, 0));
        code.push(add_imm(31, 31, 32));
        code.push(RET);

        // sig_suspend_handler(sig, info, uctx)
        let h_suspend = code.len();
        code.push(sub_imm(31, 31, 32));
        code.push(stp_sp(29, 30, 0));
        code.push(stp_sp(19, 20, 16));
        emit_mov_imm64(&mut code, 19, ctx_addr);
        code.push(add_imm(10, 19, 40));
        code.push(movz(9, 1, 0));
        code.push(ldadd_u64(9, 11, 10)); // suspend_entered++
        code.push(ldr_u64(0, 19, 72));
        code.push(ldr_u64(8, 19, 128));
        code.push(blr(8)); // sem_post(ack_sem)
        code.push(movz(0, 0, 0));
        code.push(ldr_u64(8, 19, 136));
        code.push(blr(8)); // sigsuspend(0)
        code.push(ldp_sp(19, 20, 16));
        code.push(ldp_sp(29, 30, 0));
        code.push(add_imm(31, 31, 32));
        code.push(RET);

        // sig_resume_handler(sig, info, uctx)
        let h_resume = code.len();
        emit_mov_imm64(&mut code, 9, ctx_addr);
        code.push(add_imm(10, 9, 48));
        code.push(movz(11, 1, 0));
        code.push(ldadd_u64(11, 12, 10)); // resume_handled++
        code.push(RET);

        // join_both(ctx)
        let join_both = code.len();
        code.push(sub_imm(31, 31, 32));
        code.push(stp_sp(29, 30, 0));
        code.push(stp_sp(19, 20, 16));
        code.push(mov_reg(19, 0));
        code.push(ldr_u64(0, 19, 80));
        code.push(movz(1, 0, 0));
        code.push(ldr_u64(8, 19, 152));
        code.push(blr(8));
        code.push(ldr_u64(0, 19, 88));
        code.push(movz(1, 0, 0));
        code.push(ldr_u64(8, 19, 152));
        code.push(blr(8));
        code.push(movz(0, 0, 0));
        code.push(ldp_sp(19, 20, 16));
        code.push(ldp_sp(29, 30, 0));
        code.push(add_imm(31, 31, 32));
        code.push(RET);

        let _ = join_both;
        (code, w_compute, w_sleep, h_suspend, h_resume)
    };

    // Determine exact code size first.
    let placeholder_code = build_code(0).0;
    let code_bytes_len = placeholder_code.len() * 4;
    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &placeholder_code,
        Arm64AbiKind::Aapcs64,
        &[
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
            "pthread_cond_wait",
            "pthread_cond_signal",
            "sem_post",
            "sigsuspend",
            "pthread_create",
            "pthread_join",
            "pthread_kill",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(256).unwrap();
    let (patched_code, w_compute, w_sleep, h_suspend, h_resume) = build_code(ctx);
    assert_eq!(patched_code.len() * 4, code_bytes_len);
    let mut raw = Vec::with_capacity(code_bytes_len);
    for &w in &patched_code {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    proc.shared_memory().write_bytes_force(base, &raw).unwrap();
    proc.shared_cache().invalidate_all();

    let mtx = proc.alloc_guest(64).unwrap();
    let cond = proc.alloc_guest(64).unwrap();
    let ack_sem = proc.alloc_guest(32).unwrap();

    for off in (0..256).step_by(8) {
        write_u64(&mut proc, ctx + off, 0);
    }
    write_u64(&mut proc, ctx + 56, mtx);
    write_u64(&mut proc, ctx + 64, cond);
    write_u64(&mut proc, ctx + 72, ack_sem);
    write_u64(&mut proc, ctx + 96, stubs["pthread_mutex_lock"]);
    write_u64(&mut proc, ctx + 104, stubs["pthread_mutex_unlock"]);
    write_u64(&mut proc, ctx + 112, stubs["pthread_cond_wait"]);
    write_u64(&mut proc, ctx + 120, stubs["pthread_cond_signal"]);
    write_u64(&mut proc, ctx + 128, stubs["sem_post"]);
    write_u64(&mut proc, ctx + 136, stubs["sigsuspend"]);
    write_u64(&mut proc, ctx + 144, stubs["pthread_create"]);
    write_u64(&mut proc, ctx + 152, stubs["pthread_join"]);
    write_u64(&mut proc, ctx + 160, stubs["pthread_kill"]);
    write_u64(&mut proc, ctx + 168, base + (w_compute * 4) as u64);
    write_u64(&mut proc, ctx + 176, base + (w_sleep * 4) as u64);

    // Register cooperative guest signal handlers for SIG_SUSPEND / SIG_RESUME.
    proc.posix()
        .set_signal_handler(SIG_SUSPEND, base + (h_suspend * 4) as u64);
    proc.posix()
        .set_signal_handler(SIG_RESUME, base + (h_resume * 4) as u64);

    // Spawn both guest workers via `entry(ctx)`.
    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    assert_eq!(
        proc.run_step(1_000_000).unwrap(),
        Arm64Outcome::Returned(WireVal::u64(0))
    );

    let tid_compute = read_u64(&proc, ctx + 80);
    let tid_sleep = read_u64(&proc, ctx + 88);
    assert_ne!(tid_compute, 0);
    assert_ne!(tid_sleep, 0);

    // Wait until both workers have started and sleeping worker is parked in safepoint.
    let start = Instant::now();
    while (read_u64(&proc, ctx) == 0 || read_u64(&proc, ctx + 8) == 0)
        && start.elapsed() < Duration::from_secs(2)
    {
        std::thread::yield_now();
    }
    assert_eq!(read_u64(&proc, ctx), 1, "compute worker did not start");
    assert_eq!(read_u64(&proc, ctx + 8), 1, "sleep worker did not start");

    let sps = proc.safepoints();
    assert!(
        sps.wait_for_safepoint(tid_sleep, Duration::from_secs(2)),
        "sleeping worker should already be in safepoint inside pthread_cond_wait"
    );

    // Trigger cooperative GC suspend signal on both workers!
    assert!(sps.request_signal(tid_compute, SIG_SUSPEND));
    assert!(sps.request_signal(tid_sleep, SIG_SUSPEND));

    assert!(
        sps.wait_for_safepoint(tid_compute, Duration::from_secs(2)),
        "compute worker must enter safepoint in sigsuspend"
    );
    assert!(
        sps.wait_for_safepoint(tid_sleep, Duration::from_secs(2)),
        "sleep worker must remain in safepoint"
    );

    // Verify captured GPR + SP snapshots on compute worker.
    let sp_compute = sps.get(tid_compute).unwrap();
    assert_eq!(sp_compute.load_regs_snapshot()[21], SENTINEL_X21);
    assert_ne!(sp_compute.stack_ptr_snapshot(), 0);

    // Release both workers!
    write_u64(&mut proc, ctx + 16, 1); // stop_flag = 1
    write_u64(&mut proc, ctx + 24, 1); // wake_flag = 1
    assert!(sps.request_signal(tid_compute, SIG_RESUME));
    sps.resume_thread(tid_sleep);

    // Wake sleep worker from pthread_cond_wait via a tiny call to cond_signal stub.
    proc.push_host_call_v2(
        stubs["pthread_cond_signal"],
        &[WireVal::ptr(cond)],
        WireValKind::U64,
        8,
    )
    .unwrap();
    // Directly invoke pthread_cond_signal on host side through shared posix or guest helper.
    let _ = proc.run_step(1000);
    // Actually call pthread_join through the guest join stubs via a small direct stub invocation.
    let wait_done = Instant::now();
    while (read_u64(&proc, ctx + 184) == 0 || read_u64(&proc, ctx + 192) == 0)
        && wait_done.elapsed() < Duration::from_secs(2)
    {
        std::thread::yield_now();
    }

    let compute_ret = read_u64(&proc, ctx + 184);
    let sleep_ret = read_u64(&proc, ctx + 192);
    let suspend_entered = read_u64(&proc, ctx + 40);
    let resume_handled = read_u64(&proc, ctx + 48);

    assert!(compute_ret > 0, "compute worker should have resumed and exited");
    assert_eq!(sleep_ret, 77, "sleep worker should have woken and returned 77");
    assert!(suspend_entered >= 1, "suspend handler should have run");
    assert!(resume_handled >= 1, "resume handler should have run");
}

#[inline]
fn add_reg(dst: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | (rm << 16) | (rn << 5) | dst
}

#[inline]
fn cmp_reg(rn: u32, rm: u32) -> u32 {
    0xEB00_001F | (rm << 16) | (rn << 5)
}

#[inline]
fn str_u64_reg_off(src: u32, base: u32, idx: u32) -> u32 {
    // STR Xsrc, [Xbase, Xidx, LSL #3]
    0xF820_7800 | (idx << 16) | (base << 5) | src
}

#[inline]
fn ldr_u32(dst: u32, base: u32, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off & 3, 0);
    0xB940_0000 | (((byte_off / 4) & 0xFFF) << 10) | (base << 5) | dst
}

#[inline]
fn str_u32(src: u32, base: u32, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off & 3, 0);
    0xB900_0000 | (((byte_off / 4) & 0xFFF) << 10) | (base << 5) | src
}

/// Full Boehm GC (`bdwgc` / Android `libil2cpp.so`) Stop-The-World integration test:
///
/// Exercises 5 concurrent guest worker threads across every STW-critical state:
///   0. Compute loop (running hot guest code in interpreter or AArch64 JIT)
///   1. Contended `pthread_mutex_lock(&gc_alloc_lock)` (held by the collector!)
///   2. `pthread_cond_wait(&app_cv, &app_mtx)` (while `app_mtx` is held by the collector!)
///   3. `sem_wait(&work_sem)` (with POSIX `EINTR` retry loop)
///   4. `nanosleep(5s)` (wakes immediately on `SIG_SUSPEND`, retries on `EINTR`)
///
/// Across 3 consecutive `GC_stop_world` -> conservative stack root scan -> `GC_start_world`
/// cycles, verifies:
/// - Zero deadlocks across all 5 states (including collector-held mutexes + condvar mutex).
/// - `sigfillset`/`sigdelset`/`sigaction` (`SA_SIGINFO`, `sa_mask`) + `sigsuspend(&mask)`
///   filters duplicate `SIG_SUSPEND` and invokes `GC_restart_handler` BEFORE `sigsuspend` returns.
/// - `siginfo_t->si_signo` and AArch64 Bionic `ucontext_t->uc_mcontext.regs[21]` match every
///   worker's live register root.
/// - Conservative scan of `[stop_sp[i], stack_end[i])` (obtained via `pthread_getattr_np` +
///   `pthread_attr_getstack` + `setjmp`) finds every worker's register-only root pointer on stack.
/// - All 5 workers resume with zero register corruption and join cleanly.
fn run_boehm_gc_stw_5_workers_suite(enable_jit: bool) {
    const SIG_SUSPEND: u16 = 30; // SIGPWR (Linux/Android Boehm GC)
    const SIG_RESTART: u16 = 24; // SIGXCPU (Linux/Android Boehm GC)
    const SA_SIGINFO_RESTART: u64 = 0x1000_0004;
    const ROOTS: [u64; 5] = [
        0x5555_0001_CAFE_0001,
        0x5555_0002_CAFE_0002,
        0x5555_0003_CAFE_0003,
        0x5555_0004_CAFE_0004,
        0x5555_0005_CAFE_0005,
    ];

    // ctx layout (1024 bytes):
    //   0..40:   tids[5]
    //  40..80:   ready[5]
    //  80..120:  stop_sp[5]
    // 120..160:  stack_end[5]
    // 160..200:  uctx_x21_seen[5]
    // 200..240:  worker_ret[5]
    // 240:       world_is_stopped
    // 248:       stop_all_flag
    // 256:       suspend_count
    // 264:       restart_count
    // 272:       bad_siginfo_count
    // 280:       gc_alloc_lock
    // 288:       app_mtx
    // 296:       app_cv
    // 304:       work_sem
    // 312:       ack_sem
    // 320:       suspend_mask_ptr
    // 328:       sleep_ts_ptr
    // 336:       rem_ts_ptr
    // 344:       act_buf_ptr
    // 352:       full_mask_ptr
    // 360:       cond_wake_flag
    // 368:       compute_iters
    // 376:       mutex_acquired_count
    // 384:       sem_acquired_count
    // 392:       sleep_eintr_count
    // 400..440:  worker_pc[5]
    // 440:       h_suspend_pc
    // 448:       h_restart_pc
    // 456:       pthread_create
    // 464:       pthread_join
    // 472:       pthread_self
    // 480:       pthread_kill
    // 488:       pthread_mutex_lock
    // 496:       pthread_mutex_unlock
    // 504:       pthread_cond_wait
    // 512:       pthread_cond_signal
    // 520:       sem_init
    // 528:       sem_wait
    // 536:       sem_post
    // 544:       nanosleep
    // 552:       sigaction
    // 560:       sigfillset
    // 568:       sigdelset
    // 576:       sigsuspend
    // 584:       pthread_getattr_np
    // 592:       pthread_attr_getstack
    // 600:       setjmp
    // 608:       sched_yield

    struct Offsets {
        init_and_spawn: usize,
        stop_world: usize,
        start_world: usize,
        shutdown_and_join: usize,
        workers: [usize; 5],
        h_suspend: usize,
        h_restart: usize,
    }

    let build_code = |ctx_addr: u64| -> (Vec<u32>, Offsets) {
        let mut c = Vec::<u32>::new();

        // ---------------- 1. init_and_spawn(ctx) ----------------
        let init_and_spawn = c.len();
        c.push(sub_imm(31, 31, 48));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 20, 16));
        c.push(stp_sp(21, 22, 32));
        c.push(mov_reg(19, 0)); // x19 = ctx

        // sigfillset(full_mask_ptr)
        c.push(ldr_u64(0, 19, 352));
        c.push(ldr_u64(8, 19, 560));
        c.push(blr(8));

        // sigfillset(suspend_mask_ptr) + sigdelset(suspend_mask_ptr, SIG_RESTART)
        c.push(ldr_u64(0, 19, 320));
        c.push(ldr_u64(8, 19, 560));
        c.push(blr(8));
        c.push(ldr_u64(0, 19, 320));
        c.push(movz(1, SIG_RESTART, 0));
        c.push(ldr_u64(8, 19, 568));
        c.push(blr(8));

        // sigaction(SIG_SUSPEND, act_buf, 0) with sa_flags=SA_SIGINFO|SA_RESTART, sa_mask=*full_mask
        c.push(ldr_u64(20, 19, 344)); // act_buf
        emit_mov_imm64(&mut c, 9, SA_SIGINFO_RESTART);
        c.push(str_u32(9, 20, 0));
        c.push(ldr_u64(9, 19, 440)); // h_suspend_pc
        c.push(str_u64(9, 20, 8));
        c.push(ldr_u64(10, 19, 352));
        c.push(ldr_u64(9, 10, 0));
        c.push(str_u64(9, 20, 16));
        c.push(movz(0, SIG_SUSPEND, 0));
        c.push(mov_reg(1, 20));
        c.push(movz(2, 0, 0));
        c.push(ldr_u64(8, 19, 552));
        c.push(blr(8));

        // sigaction(SIG_RESTART, act_buf, 0)
        c.push(ldr_u64(9, 19, 448)); // h_restart_pc
        c.push(str_u64(9, 20, 8));
        c.push(movz(0, SIG_RESTART, 0));
        c.push(mov_reg(1, 20));
        c.push(movz(2, 0, 0));
        c.push(ldr_u64(8, 19, 552));
        c.push(blr(8));

        // sem_init(ack_sem, 0, 0) & sem_init(work_sem, 0, 0)
        c.push(ldr_u64(0, 19, 312));
        c.push(movz(1, 0, 0));
        c.push(movz(2, 0, 0));
        c.push(ldr_u64(8, 19, 520));
        c.push(blr(8));
        c.push(ldr_u64(0, 19, 304));
        c.push(movz(1, 0, 0));
        c.push(movz(2, 0, 0));
        c.push(ldr_u64(8, 19, 520));
        c.push(blr(8));

        // Collector locks gc_alloc_lock BEFORE spawning worker 1 (so worker 1 blocks on it!).
        c.push(ldr_u64(0, 19, 280));
        c.push(ldr_u64(8, 19, 488));
        c.push(blr(8));

        // Spawn all 5 workers: tids[i], worker_pc[i](ctx)
        c.push(movz(20, 0, 0));
        let spawn_loop = c.len();
        c.push(add_imm(0, 19, 0));
        c.push(0x8B14_0C00); // add x0, x0, x20, lsl #3
        c.push(movz(1, 0, 0));
        c.push(add_imm(9, 19, 400));
        c.push(ldr_u64_reg_off(2, 9, 20));
        c.push(mov_reg(3, 19));
        c.push(ldr_u64(8, 19, 456));
        c.push(blr(8));
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = spawn_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        // Wait until all 5 ready[i] == 1.
        c.push(movz(20, 0, 0));
        let ready_loop = c.len();
        c.push(add_imm(9, 19, 40));
        c.push(ldr_u64_reg_off(10, 9, 20));
        let ready_ok_idx = c.len();
        c.push(NOP);
        c.push(ldr_u64(8, 19, 608));
        c.push(blr(8)); // sched_yield()
        let off = ready_loop as i32 - c.len() as i32;
        c.push(b_rel(off));
        let ready_ok = c.len();
        c[ready_ok_idx] = cbnz_x(10, ready_ok as i32 - ready_ok_idx as i32);
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = ready_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        // Now lock app_mtx AFTER worker 2 signaled ready[2]=1 and entered pthread_cond_wait!
        // Because worker 2 holds app_mtx until pthread_cond_wait atomically releases it,
        // acquiring app_mtx here guarantees worker 2 is parked inside pthread_cond_wait,
        // AND collector holds app_mtx across GC_stop_world (testing the 3-thread deadlock fix!).
        c.push(ldr_u64(0, 19, 288));
        c.push(ldr_u64(8, 19, 488));
        c.push(blr(8));

        c.push(movz(0, 0, 0));
        c.push(ldp_sp(21, 22, 32));
        c.push(ldp_sp(19, 20, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 48));
        c.push(RET);

        // ---------------- 2. stop_world(ctx) ----------------
        let stop_world = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 20, 16));
        c.push(mov_reg(19, 0));

        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 240)); // world_is_stopped = 1

        // Send SIG_SUSPEND to all 5 workers (and send a duplicate SIG_SUSPEND to test
        // that sa_mask + suspend_mask filter duplicate suspend signals cleanly!).
        c.push(movz(20, 0, 0));
        let kill_loop = c.len();
        c.push(ldr_u64_reg_off(0, 19, 20));
        c.push(movz(1, SIG_SUSPEND, 0));
        c.push(ldr_u64(8, 19, 480));
        c.push(blr(8));
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = kill_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        // Wait 5 times on ack_sem (retrying on EINTR just like bdwgc pthread_stop_world.c).
        c.push(movz(20, 5, 0));
        let ack_loop = c.len();
        c.push(ldr_u64(0, 19, 312));
        c.push(ldr_u64(8, 19, 528));
        c.push(blr(8));
        let off = ack_loop as i32 - c.len() as i32;
        c.push(cbnz_x(0, off)); // if sem_wait != 0 (EINTR), retry
        c.push(sub_imm(20, 20, 1));
        let off = ack_loop as i32 - c.len() as i32;
        c.push(cbnz_x(20, off));

        // Send a duplicate SIG_SUSPEND while all 5 are parked in sigsuspend(&suspend_mask);
        // suspend_mask blocks SIG_SUSPEND so none may wake spuriously!
        c.push(movz(20, 0, 0));
        let dup_kill_loop = c.len();
        c.push(ldr_u64_reg_off(0, 19, 20));
        c.push(movz(1, SIG_SUSPEND, 0));
        c.push(ldr_u64(8, 19, 480));
        c.push(blr(8));
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = dup_kill_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        c.push(movz(0, 0, 0));
        c.push(ldp_sp(19, 20, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- 3. start_world(ctx) ----------------
        let start_world = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 20, 16));
        c.push(mov_reg(19, 0));

        c.push(movz(9, 0, 0));
        c.push(str_u64(9, 19, 240)); // world_is_stopped = 0

        c.push(movz(20, 0, 0));
        let resume_loop = c.len();
        c.push(ldr_u64_reg_off(0, 19, 20));
        c.push(movz(1, SIG_RESTART, 0));
        c.push(ldr_u64(8, 19, 480));
        c.push(blr(8));
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = resume_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        c.push(movz(0, 0, 0));
        c.push(ldp_sp(19, 20, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- 4. shutdown_and_join(ctx) ----------------
        let shutdown_and_join = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 20, 16));
        c.push(mov_reg(19, 0));

        // stop_all_flag = 1, cond_wake_flag = 1
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 248));
        c.push(str_u64(9, 19, 360));

        // Unlock gc_alloc_lock so worker 1 acquires and exits.
        c.push(ldr_u64(0, 19, 280));
        c.push(ldr_u64(8, 19, 496));
        c.push(blr(8));

        // Signal app_cv and unlock app_mtx so worker 2 wakes, reacquires, unlocks, and exits.
        c.push(ldr_u64(0, 19, 296));
        c.push(ldr_u64(8, 19, 512));
        c.push(blr(8));
        c.push(ldr_u64(0, 19, 288));
        c.push(ldr_u64(8, 19, 496));
        c.push(blr(8));

        // Post work_sem so worker 3 exits.
        c.push(ldr_u64(0, 19, 304));
        c.push(ldr_u64(8, 19, 536));
        c.push(blr(8));

        // Wake worker 4 from nanosleep via SIG_RESTART (stop_all_flag is already 1).
        c.push(ldr_u64(0, 19, 32)); // tids[4]
        c.push(movz(1, SIG_RESTART, 0));
        c.push(ldr_u64(8, 19, 480));
        c.push(blr(8));

        // Join all 5 workers.
        c.push(movz(20, 0, 0));
        let join_loop = c.len();
        c.push(ldr_u64_reg_off(0, 19, 20));
        c.push(movz(1, 0, 0));
        c.push(ldr_u64(8, 19, 464));
        c.push(blr(8));
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = join_loop as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));

        c.push(movz(0, 0, 0));
        c.push(ldp_sp(19, 20, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- Worker 0: Compute loop ----------------
        let w0 = c.len();
        c.push(mov_reg(19, 0));
        emit_mov_imm64(&mut c, 21, ROOTS[0]);
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 40)); // ready[0] = 1
        c.push(add_imm(22, 19, 368)); // &compute_iters
        let w0_loop = c.len();
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 10, 22));
        c.push(ldr_u64(11, 19, 248)); // stop_all_flag
        let off = w0_loop as i32 - c.len() as i32;
        c.push(cbz_x(11, off));
        c.push(str_u64(21, 19, 200)); // worker_ret[0] = x21
        c.push(mov_reg(0, 21));
        c.push(RET);

        // ---------------- Worker 1: Contended pthread_mutex_lock(&gc_alloc_lock) ----------------
        let w1 = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 21, 16));
        c.push(mov_reg(19, 0));
        emit_mov_imm64(&mut c, 21, ROOTS[1]);
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 48)); // ready[1] = 1
        c.push(ldr_u64(0, 19, 280));
        c.push(ldr_u64(8, 19, 488));
        c.push(blr(8)); // pthread_mutex_lock(&gc_alloc_lock) — held by collector across 3 GCs!
        c.push(add_imm(10, 19, 376));
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 11, 10)); // mutex_acquired_count++
        c.push(ldr_u64(0, 19, 280));
        c.push(ldr_u64(8, 19, 496));
        c.push(blr(8)); // unlock
        c.push(str_u64(21, 19, 208)); // worker_ret[1] = x21
        c.push(mov_reg(0, 21));
        c.push(ldp_sp(19, 21, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- Worker 2: pthread_cond_wait(&app_cv, &app_mtx) ----------------
        let w2 = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 21, 16));
        c.push(mov_reg(19, 0));
        emit_mov_imm64(&mut c, 21, ROOTS[2]);
        c.push(ldr_u64(0, 19, 288));
        c.push(ldr_u64(8, 19, 488));
        c.push(blr(8)); // lock(app_mtx)
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 56)); // ready[2] = 1 (while holding app_mtx!)
        let w2_wait = c.len();
        c.push(ldr_u64(9, 19, 360)); // cond_wake_flag
        let w2_done_idx = c.len();
        c.push(NOP);
        c.push(ldr_u64(0, 19, 296));
        c.push(ldr_u64(1, 19, 288));
        c.push(ldr_u64(8, 19, 504));
        c.push(blr(8)); // pthread_cond_wait(app_cv, app_mtx)
        let off = w2_wait as i32 - c.len() as i32;
        c.push(b_rel(off));
        let w2_done = c.len();
        c[w2_done_idx] = cbnz_x(9, w2_done as i32 - w2_done_idx as i32);
        c.push(ldr_u64(0, 19, 288));
        c.push(ldr_u64(8, 19, 496));
        c.push(blr(8)); // unlock(app_mtx)
        c.push(str_u64(21, 19, 216)); // worker_ret[2] = x21
        c.push(mov_reg(0, 21));
        c.push(ldp_sp(19, 21, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- Worker 3: sem_wait(&work_sem) with EINTR retry ----------------
        let w3 = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 21, 16));
        c.push(mov_reg(19, 0));
        emit_mov_imm64(&mut c, 21, ROOTS[3]);
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 64)); // ready[3] = 1
        let w3_wait = c.len();
        c.push(ldr_u64(0, 19, 304));
        c.push(ldr_u64(8, 19, 528));
        c.push(blr(8)); // sem_wait(work_sem)
        let off = w3_wait as i32 - c.len() as i32;
        c.push(cbnz_x(0, off)); // retry on EINTR (-1)
        c.push(add_imm(10, 19, 384));
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 11, 10)); // sem_acquired_count++
        c.push(str_u64(21, 19, 224)); // worker_ret[3] = x21
        c.push(mov_reg(0, 21));
        c.push(ldp_sp(19, 21, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- Worker 4: nanosleep(5s) loop ----------------
        let w4 = c.len();
        c.push(sub_imm(31, 31, 32));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 21, 16));
        c.push(mov_reg(19, 0));
        emit_mov_imm64(&mut c, 21, ROOTS[4]);
        c.push(movz(9, 1, 0));
        c.push(str_u64(9, 19, 72)); // ready[4] = 1
        let w4_loop = c.len();
        c.push(ldr_u64(9, 19, 248)); // stop_all_flag
        let w4_done_idx = c.len();
        c.push(NOP);
        c.push(ldr_u64(0, 19, 328)); // sleep_ts_ptr (5s)
        c.push(ldr_u64(1, 19, 336)); // rem_ts_ptr
        c.push(ldr_u64(8, 19, 544));
        c.push(blr(8)); // nanosleep
        let w4_not_eintr_idx = c.len();
        c.push(NOP);
        c.push(add_imm(10, 19, 392));
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 11, 10)); // sleep_eintr_count++
        let w4_next = c.len();
        c[w4_not_eintr_idx] = cbz_x(0, w4_next as i32 - w4_not_eintr_idx as i32);
        let off = w4_loop as i32 - c.len() as i32;
        c.push(b_rel(off));
        let w4_done = c.len();
        c[w4_done_idx] = cbnz_x(9, w4_done as i32 - w4_done_idx as i32);
        c.push(str_u64(21, 19, 232)); // worker_ret[4] = x21
        c.push(mov_reg(0, 21));
        c.push(ldp_sp(19, 21, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 32));
        c.push(RET);

        // ---------------- GC_suspend_handler(sig=x0, info=x1, uctx=x2) ----------------
        // Stack frame (352 bytes):
        //   0..48:   saved x29,x30,x19..x24
        //  64..240:  jmp_buf (setjmp)
        // 240..304:  pthread_attr_t
        // 304:       stack_base out
        // 312:       stack_size out
        let h_suspend = c.len();
        c.push(sub_imm(31, 31, 352));
        c.push(stp_sp(29, 30, 0));
        c.push(stp_sp(19, 20, 16));
        c.push(stp_sp(21, 22, 32));
        c.push(stp_sp(23, 24, 48));
        emit_mov_imm64(&mut c, 19, ctx_addr);
        c.push(mov_reg(22, 1)); // x22 = info
        c.push(mov_reg(23, 2)); // x23 = uctx

        // Just like bdwgc's GC_suspend_handler_inner: if a stale/duplicate SIG_SUSPEND
        // is delivered after GC_start_world cleared world_is_stopped, return immediately.
        c.push(ldr_u64(9, 19, 240));
        let stale_ret_idx = c.len();
        c.push(NOP);

        // Verify info->si_signo == SIG_SUSPEND
        c.push(ldr_u32(9, 22, 0));
        c.push(subs_imm(31, 9, SIG_SUSPEND as u32));
        let info_ok_idx = c.len();
        c.push(NOP);
        c.push(add_imm(10, 19, 272));
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 11, 10)); // bad_siginfo_count++
        let info_ok = c.len();
        c[info_ok_idx] = b_cond_rel(0x0, info_ok as i32 - info_ok_idx as i32);

        // Identify worker slot idx (0..5) via pthread_self()
        c.push(ldr_u64(8, 19, 472));
        c.push(blr(8));
        c.push(mov_reg(24, 0)); // x24 = my_tid
        c.push(movz(20, 0, 0)); // idx = 0
        let find_tid = c.len();
        c.push(ldr_u64_reg_off(9, 19, 20));
        c.push(cmp_reg(9, 24));
        let found_tid_idx = c.len();
        c.push(NOP);
        c.push(add_imm(20, 20, 1));
        c.push(subs_imm(31, 20, 5));
        let off = find_tid as i32 - c.len() as i32;
        c.push(b_cond_rel(0xB, off));
        let found_tid = c.len();
        c[found_tid_idx] = b_cond_rel(0x0, found_tid as i32 - found_tid_idx as i32);

        // Record uctx->uc_mcontext.regs[21] (offset 184 + 21*8 = 352) into uctx_x21_seen[idx]
        c.push(ldr_u64(9, 23, 352));
        c.push(add_imm(10, 19, 160));
        c.push(str_u64_reg_off(9, 10, 20));

        // Call setjmp(sp + 64) (like GC_with_callee_saves_pushed)
        c.push(add_imm(0, 31, 64));
        c.push(ldr_u64(8, 19, 600));
        c.push(blr(8));

        // Query stack bounds via pthread_getattr_np(my_tid, sp+240) + pthread_attr_getstack
        c.push(mov_reg(0, 24));
        c.push(add_imm(1, 31, 240));
        c.push(ldr_u64(8, 19, 584));
        c.push(blr(8));
        c.push(add_imm(0, 31, 240));
        c.push(add_imm(1, 31, 304));
        c.push(add_imm(2, 31, 312));
        c.push(ldr_u64(8, 19, 592));
        c.push(blr(8));

        // Store stop_sp[idx] = sp and stack_end[idx] = stack_base + stack_size
        c.push(add_imm(9, 31, 0)); // x9 = sp
        c.push(add_imm(10, 19, 80));
        c.push(str_u64_reg_off(9, 10, 20));
        c.push(ldr_u64(9, 31, 304));
        c.push(ldr_u64(11, 31, 312));
        c.push(add_reg(9, 9, 11)); // stack_end
        c.push(add_imm(10, 19, 120));
        c.push(str_u64_reg_off(9, 10, 20));

        // suspend_count++
        c.push(add_imm(10, 19, 256));
        c.push(movz(9, 1, 0));
        c.push(ldadd_u64(9, 11, 10));

        // sem_post(ack_sem)
        c.push(ldr_u64(0, 19, 312));
        c.push(ldr_u64(8, 19, 536));
        c.push(blr(8));

        // do { sigsuspend(suspend_mask_ptr); } while (world_is_stopped != 0);
        let sus_loop = c.len();
        c.push(ldr_u64(0, 19, 320));
        c.push(ldr_u64(8, 19, 576));
        c.push(blr(8));
        c.push(ldr_u64(9, 19, 240));
        let off = sus_loop as i32 - c.len() as i32;
        c.push(cbnz_x(9, off));

        let sus_epilogue = c.len();
        c[stale_ret_idx] = cbz_x(9, sus_epilogue as i32 - stale_ret_idx as i32);
        c.push(ldp_sp(23, 24, 48));
        c.push(ldp_sp(21, 22, 32));
        c.push(ldp_sp(19, 20, 16));
        c.push(ldp_sp(29, 30, 0));
        c.push(add_imm(31, 31, 352));
        c.push(RET);

        // ---------------- GC_restart_handler(sig, info, uctx) ----------------
        let h_restart = c.len();
        emit_mov_imm64(&mut c, 9, ctx_addr);
        c.push(add_imm(10, 9, 264));
        c.push(movz(11, 1, 0));
        c.push(ldadd_u64(11, 12, 10)); // restart_count++
        c.push(RET);

        (
            c,
            Offsets {
                init_and_spawn,
                stop_world,
                start_world,
                shutdown_and_join,
                workers: [w0, w1, w2, w3, w4],
                h_suspend,
                h_restart,
            },
        )
    };

    let (placeholder, _) = build_code(0);
    let code_bytes_len = placeholder.len() * 4;
    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &placeholder,
        Arm64AbiKind::Aapcs64,
        &[
            "pthread_create",
            "pthread_join",
            "pthread_self",
            "pthread_kill",
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
            "pthread_cond_wait",
            "pthread_cond_signal",
            "sem_init",
            "sem_wait",
            "sem_post",
            "nanosleep",
            "sigaction",
            "sigfillset",
            "sigdelset",
            "sigsuspend",
            "pthread_getattr_np",
            "pthread_attr_getstack",
            "setjmp",
            "sched_yield",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(1024).unwrap();
    let (patched, offs) = build_code(ctx);
    assert_eq!(patched.len() * 4, code_bytes_len);
    let mut raw = Vec::with_capacity(code_bytes_len);
    for &w in &patched {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    proc.shared_memory().write_bytes_force(base, &raw).unwrap();
    proc.shared_cache().invalidate_all();
    proc.set_jit_enabled(enable_jit);

    for off in (0..1024).step_by(8) {
        write_u64(&mut proc, ctx + off, 0);
    }

    let gc_alloc_lock = proc.alloc_guest(64).unwrap();
    let app_mtx = proc.alloc_guest(64).unwrap();
    let app_cv = proc.alloc_guest(64).unwrap();
    let work_sem = proc.alloc_guest(32).unwrap();
    let ack_sem = proc.alloc_guest(32).unwrap();
    let suspend_mask_ptr = proc.alloc_guest(16).unwrap();
    let sleep_ts_ptr = proc.alloc_guest(16).unwrap();
    let rem_ts_ptr = proc.alloc_guest(16).unwrap();
    let act_buf_ptr = proc.alloc_guest(64).unwrap();
    let full_mask_ptr = proc.alloc_guest(16).unwrap();

    // 5-second sleep — proves nanosleep wakes immediately on SIG_SUSPEND instead of hanging 5s!
    write_u64(&mut proc, sleep_ts_ptr, 5);
    write_u64(&mut proc, sleep_ts_ptr + 8, 0);

    write_u64(&mut proc, ctx + 280, gc_alloc_lock);
    write_u64(&mut proc, ctx + 288, app_mtx);
    write_u64(&mut proc, ctx + 296, app_cv);
    write_u64(&mut proc, ctx + 304, work_sem);
    write_u64(&mut proc, ctx + 312, ack_sem);
    write_u64(&mut proc, ctx + 320, suspend_mask_ptr);
    write_u64(&mut proc, ctx + 328, sleep_ts_ptr);
    write_u64(&mut proc, ctx + 336, rem_ts_ptr);
    write_u64(&mut proc, ctx + 344, act_buf_ptr);
    write_u64(&mut proc, ctx + 352, full_mask_ptr);

    for i in 0..5 {
        write_u64(
            &mut proc,
            ctx + 400 + (i as u64) * 8,
            base + (offs.workers[i] * 4) as u64,
        );
    }
    write_u64(&mut proc, ctx + 440, base + (offs.h_suspend * 4) as u64);
    write_u64(&mut proc, ctx + 448, base + (offs.h_restart * 4) as u64);

    let stub_order = [
        (456, "pthread_create"),
        (464, "pthread_join"),
        (472, "pthread_self"),
        (480, "pthread_kill"),
        (488, "pthread_mutex_lock"),
        (496, "pthread_mutex_unlock"),
        (504, "pthread_cond_wait"),
        (512, "pthread_cond_signal"),
        (520, "sem_init"),
        (528, "sem_wait"),
        (536, "sem_post"),
        (544, "nanosleep"),
        (552, "sigaction"),
        (560, "sigfillset"),
        (568, "sigdelset"),
        (576, "sigsuspend"),
        (584, "pthread_getattr_np"),
        (592, "pthread_attr_getstack"),
        (600, "setjmp"),
        (608, "sched_yield"),
    ];
    for (off, name) in stub_order {
        write_u64(&mut proc, ctx + off, stubs[name]);
    }

    let t_start = Instant::now();

    // 1. Setup signals, lock gc_alloc_lock, spawn 5 workers, wait until ready, lock app_mtx.
    proc.push_host_call_v2(
        base + (offs.init_and_spawn * 4) as u64,
        &[WireVal::ptr(ctx)],
        WireValKind::U64,
        8,
    )
    .unwrap();
    assert_eq!(
        proc.run_step(20_000_000).unwrap(),
        Arm64Outcome::Returned(WireVal::u64(0))
    );

    // Wait briefly so workers 1, 3, and 4 are actively parked in mutex/sem/nanosleep safepoints.
    let sps = proc.safepoints();
    for i in 1..5 {
        let tid = read_u64(&proc, ctx + (i as u64) * 8);
        assert!(
            sps.wait_for_safepoint(tid, Duration::from_secs(2)),
            "worker {i} (tid={tid}) did not enter blocking safepoint"
        );
    }

    // 2. Run 3 consecutive Boehm GC Stop-The-World -> Conservative Stack Scan -> Start-The-World cycles!
    for cycle in 1..=3u64 {
        // Clear per-cycle observed snapshots.
        for i in 0..5u64 {
            write_u64(&mut proc, ctx + 80 + i * 8, 0);
            write_u64(&mut proc, ctx + 120 + i * 8, 0);
            write_u64(&mut proc, ctx + 160 + i * 8, 0);
        }

        proc.push_host_call_v2(
            base + (offs.stop_world * 4) as u64,
            &[WireVal::ptr(ctx)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(20_000_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(0)),
            "GC_stop_world cycle {cycle} failed/deadlocked (jit={enable_jit})"
        );

        // World is now stopped! Verify compute worker is genuinely frozen across a 15ms pause.
        let iters_frozen = read_u64(&proc, ctx + 368);
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(
            read_u64(&proc, ctx + 368),
            iters_frozen,
            "compute worker kept running during STW cycle {cycle}"
        );
        assert_eq!(read_u64(&proc, ctx + 272), 0, "siginfo_t->si_signo mismatch");

        // Perform conservative Boehm-style stack scan [stop_sp[i], stack_end[i]) for all 5 workers!
        for i in 0..5 {
            let stop_sp = read_u64(&proc, ctx + 80 + (i as u64) * 8);
            let stack_end = read_u64(&proc, ctx + 120 + (i as u64) * 8);
            let uctx_x21 = read_u64(&proc, ctx + 160 + (i as u64) * 8);
            assert_eq!(
                uctx_x21, ROOTS[i],
                "worker {i} cycle {cycle} ucontext x21 mismatch"
            );
            assert!(
                stop_sp != 0 && stack_end > stop_sp && (stack_end - stop_sp) <= 2 * 1024 * 1024,
                "worker {i} invalid stack scan range [{stop_sp:#x}, {stack_end:#x})"
            );
            let scan_len = (stack_end - stop_sp) as usize;
            let mut stack_bytes = vec![0u8; scan_len];
            proc.read_guest(stop_sp, &mut stack_bytes).unwrap();
            let found_root = stack_bytes
                .chunks_exact(8)
                .any(|c| u64::from_le_bytes(c.try_into().unwrap()) == ROOTS[i]);
            assert!(
                found_root,
                "worker {i} cycle {cycle} register-only root {:#x} missing from conservative stack scan [{stop_sp:#x}, {stack_end:#x})",
                ROOTS[i]
            );
        }

        // Start the world!
        proc.push_host_call_v2(
            base + (offs.start_world * 4) as u64,
            &[WireVal::ptr(ctx)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(20_000_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(0))
        );

        // Confirm restart handler ran for all 5 workers before the next cycle!
        let wait_restart = Instant::now();
        while read_u64(&proc, ctx + 264) < cycle * 5
            && wait_restart.elapsed() < Duration::from_secs(2)
        {
            std::thread::yield_now();
        }
        assert_eq!(
            read_u64(&proc, ctx + 264),
            cycle * 5,
            "all 5 workers must execute GC_restart_handler on cycle {cycle}"
        );
        // Confirm compute worker actually resumed making progress!
        let wait_progress = Instant::now();
        while read_u64(&proc, ctx + 368) == iters_frozen
            && wait_progress.elapsed() < Duration::from_secs(2)
        {
            std::thread::yield_now();
        }
        assert!(
            read_u64(&proc, ctx + 368) > iters_frozen,
            "compute worker did not resume after STW cycle {cycle}"
        );
    }

    // 3. Release all blocking primitives and join all 5 workers cleanly.
    proc.push_host_call_v2(
        base + (offs.shutdown_and_join * 4) as u64,
        &[WireVal::ptr(ctx)],
        WireValKind::U64,
        8,
    )
    .unwrap();
    assert_eq!(
        proc.run_step(20_000_000).unwrap(),
        Arm64Outcome::Returned(WireVal::u64(0))
    );

    assert_eq!(read_u64(&proc, ctx + 256), 15, "expected 5*3 suspend entries");
    assert!(read_u64(&proc, ctx + 264) >= 15, "expected >= 5*3 restart entries");
    assert_eq!(read_u64(&proc, ctx + 376), 1, "worker 1 must acquire gc_alloc_lock after GC");
    assert_eq!(read_u64(&proc, ctx + 384), 1, "worker 3 must acquire work_sem after GC");
    assert!(
        read_u64(&proc, ctx + 392) >= 3,
        "worker 4 nanosleep must observe EINTR on all 3 GCs"
    );
    for i in 0..5 {
        assert_eq!(
            read_u64(&proc, ctx + 200 + (i as u64) * 8),
            ROOTS[i],
            "worker {i} register x21 corrupted across STW"
        );
    }
    assert!(
        t_start.elapsed() < Duration::from_secs(4),
        "nanosleep(5s) must wake immediately on SIG_SUSPEND, elapsed={:?}",
        t_start.elapsed()
    );
}

#[test]
fn boehm_gc_stw_5_workers_all_blocking_states_interpreter() {
    run_boehm_gc_stw_5_workers_suite(false);
}

#[test]
fn boehm_gc_stw_5_workers_all_blocking_states_jit() {
    run_boehm_gc_stw_5_workers_suite(true);
}

#[test]
fn pthread_exit_full_64bit_retval_and_siglongjmp_from_signal_handler() {
    // Verifies two real-world Boehm GC / POSIX edge cases end-to-end:
    // 1. A worker calling `pthread_exit(0x1234_5678_9ABC_DEF0)` cleanly unwinds,
    //    delivers full 64-bit retval to `pthread_join`, and unregisters its safepoint/stack.
    // 2. A guest function calling `sigsetjmp(env, 1)`, blocking in `sigsuspend(0)`,
    //    receiving `SIGUSR1` via `tgkill(getpid(), gettid(), SIGUSR1)`, and executing
    //    `siglongjmp(env, 77)` FROM INSIDE the signal handler unwinds cleanly with
    //    exact return value 77, restored callee-saved x21, restored signal mask, and
    //    `!is_in_safepoint()`.
    const SIG_USR1: u16 = 10;
    let mut c = Vec::<u32>::new();

    // ctx layout (u64 slots):
    //   0: pthread_create
    //   8: pthread_join
    //  16: pthread_exit
    //  24: sigaction
    //  32: sigsetjmp
    //  40: siglongjmp
    //  48: sigsuspend
    //  56: tgkill
    //  64: gettid
    //  72: getpid
    //  80: worker_pc
    //  88: handler_pc
    //  96: worker_tid_slot
    // 104: worker_retval_out
    // 112: sigaction_struct (32B)
    // 144: jmp_buf (256B, at +144..+400)
    // 400: sig_mask_zero (8B)
    // 408: siglongjmp_result
    // 416: handler_ran_flag

    // entry(ctx):
    c.push(sub_imm(31, 31, 48));
    c.push(stp_sp(29, 30, 0));
    c.push(stp_sp(19, 20, 16));
    c.push(stp_sp(21, 22, 32));
    c.push(mov_reg(19, 0)); // x19 = ctx

    // Part 1: pthread_create(&ctx[96], 0, worker_pc, ctx) + pthread_join
    c.push(add_imm(0, 19, 96));
    c.push(movz(1, 0, 0));
    c.push(ldr_u64(2, 19, 80));
    c.push(mov_reg(3, 19));
    c.push(ldr_u64(8, 19, 0));
    c.push(blr(8));

    c.push(ldr_u64(0, 19, 96));
    c.push(add_imm(1, 19, 104));
    c.push(ldr_u64(8, 19, 8));
    c.push(blr(8));

    // Part 2: install SIGUSR1 handler via sigaction(10, &act, 0)
    // Bionic struct sigaction: sa_flags(+0), sa_handler(+8), sa_mask(+16)
    c.push(movz(9, 0, 0));
    c.push(str_u64(9, 19, 112));
    c.push(ldr_u64(9, 19, 88));
    c.push(str_u64(9, 19, 120));
    c.push(movz(9, 0, 0));
    c.push(str_u64(9, 19, 128));
    c.push(movz(0, SIG_USR1, 0));
    c.push(add_imm(1, 19, 112));
    c.push(movz(2, 0, 0));
    c.push(ldr_u64(8, 19, 24));
    c.push(blr(8));

    // Set sentinel callee-saved register x21 = 0xCAFE_1234
    emit_mov_imm64(&mut c, 21, 0xCAFE_1234_5678_9ABCu64);

    // if (sigsetjmp(&ctx[144], 1) == 0) {
    //   tgkill(getpid(), gettid(), SIGUSR1);
    //   sigsuspend(&ctx[400]); // handler siglongjmps out with 77!
    //   // unreachable if siglongjmp worked: store 0xBAD
    // }
    c.push(add_imm(0, 19, 144));
    c.push(movz(1, 1, 0));
    c.push(ldr_u64(8, 19, 32));
    c.push(blr(8));
    let j_after_jump = c.len();
    c.push(cbnz_x(0, 0)); // patched below

    // Queue SIGUSR1 to self via tgkill(getpid(), gettid(), SIGUSR1)
    c.push(ldr_u64(8, 19, 72));
    c.push(blr(8));
    c.push(mov_reg(20, 0)); // x20 = pid
    c.push(ldr_u64(8, 19, 64));
    c.push(blr(8));
    c.push(mov_reg(1, 0));  // x1 = tid
    c.push(mov_reg(0, 20)); // x0 = pid
    c.push(movz(2, SIG_USR1, 0));
    c.push(ldr_u64(8, 19, 56));
    c.push(blr(8));

    // Should be preempted right after tgkill or inside sigsuspend; mark failure if we reach here.
    c.push(movz(0, 0xBAD, 0));

    let after_jump = c.len();
    c[j_after_jump] = cbnz_x(0, (after_jump as i32) - (j_after_jump as i32));
    // Store siglongjmp return value and return x21 to prove callee-saved regs survived!
    c.push(str_u64(0, 19, 408));
    c.push(mov_reg(0, 21));
    c.push(ldp_sp(21, 22, 32));
    c.push(ldp_sp(19, 20, 16));
    c.push(ldp_sp(29, 30, 0));
    c.push(add_imm(31, 31, 48));
    c.push(RET);

    // worker(ctx): calls pthread_exit(0x1234_5678_9ABC_DEF0)
    let worker_off = c.len();
    c.push(mov_reg(19, 0));
    emit_mov_imm64(&mut c, 0, 0x1234_5678_9ABC_DEF0u64);
    c.push(ldr_u64(8, 19, 16));
    c.push(blr(8));
    c.push(RET); // unreachable

    // handler(sig, info, uctx): loads ctx from uctx->uc_mcontext.regs[19] (offset 184 + 19*8 = 336),
    // sets flag, clobbers x21, and calls siglongjmp(&ctx[144], 77).
    let handler_off = c.len();
    c.push(ldr_u64(10, 2, 184 + 19 * 8));
    c.push(movz(9, 1, 0));
    c.push(str_u64(9, 10, 416));
    c.push(movz(21, 0xDEAD, 0)); // clobber x21; siglongjmp must restore it!
    c.push(add_imm(0, 10, 144));
    c.push(movz(1, 77, 0));
    c.push(ldr_u64(8, 10, 40));
    c.push(blr(8));
    c.push(RET);

    let (mut proc, base, stubs) = Arm64Process::from_synthetic(
        &c,
        Arm64AbiKind::Aapcs64,
        &[
            "pthread_create",
            "pthread_join",
            "pthread_exit",
            "sigaction",
            "sigsetjmp",
            "siglongjmp",
            "sigsuspend",
            "tgkill",
            "gettid",
            "getpid",
        ],
    )
    .unwrap();

    let ctx = proc.alloc_guest(512).unwrap();

    for (off, name) in [
        (0, "pthread_create"),
        (8, "pthread_join"),
        (16, "pthread_exit"),
        (24, "sigaction"),
        (32, "sigsetjmp"),
        (40, "siglongjmp"),
        (48, "sigsuspend"),
        (56, "tgkill"),
        (64, "gettid"),
        (72, "getpid"),
    ] {
        write_u64(&mut proc, ctx + off, stubs[name]);
    }
    write_u64(&mut proc, ctx + 80, base + (worker_off * 4) as u64);
    write_u64(&mut proc, ctx + 88, base + (handler_off * 4) as u64);
    write_u64(&mut proc, ctx + 400, 0);
    write_u64(&mut proc, ctx + 408, 0);
    write_u64(&mut proc, ctx + 416, 0);

    proc.push_host_call_v2(base, &[WireVal::ptr(ctx)], WireValKind::U64, 8)
        .unwrap();
    let out = proc.run_step(10_000_000).unwrap();
    assert_eq!(
        out,
        Arm64Outcome::Returned(WireVal::u64(0xCAFE_1234_5678_9ABCu64))
    );
    assert_eq!(read_u64(&proc, ctx + 104), 0x1234_5678_9ABC_DEF0u64);
    assert_eq!(read_u64(&proc, ctx + 408), 77);
    assert_eq!(read_u64(&proc, ctx + 416), 1);
    assert_eq!(proc.active_thread_count(), 1);
    let main_sp = proc.safepoints().get(1).unwrap();
    assert!(!main_sp.is_in_safepoint());
    assert_eq!(main_sp.signal_mask(), 0);
}
