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

// ===========================================================================
// Win64 x86-64 1:1 OS vCPU Multicore & Unified Safepoint Tests
// ===========================================================================
mod win64_x64_multicore {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use wire::ir::jit_arm64::SharedJitCache;
    use wire::x64::memory::{EXECUTE, READ, WRITE, X64_FLAT_GUEST_BASE};
    use wire::x64::process::{Outcome, Process64};

    const PE_BASE: u64 = 0x140000000;
    const CODE: u64 = X64_FLAT_GUEST_BASE + 0x2000_0000; // Inside Win64 high-base FlatArena
    const WORKER_A: u64 = CODE + 0x1000;
    const WORKER_B: u64 = CODE + 0x2000;
    const DATA: u64 = X64_FLAT_GUEST_BASE + 0x2100_0000; // Inside Win64 high-base FlatArena

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn minimal_pe64_fixture() -> Vec<u8> {
        let mut b = vec![0u8; 0x600];
        let put16 = |buf: &mut [u8], at: usize, n: u16| buf[at..at + 2].copy_from_slice(&n.to_le_bytes());
        let put32 = |buf: &mut [u8], at: usize, n: u32| buf[at..at + 4].copy_from_slice(&n.to_le_bytes());
        let put64 = |buf: &mut [u8], at: usize, n: u64| buf[at..at + 8].copy_from_slice(&n.to_le_bytes());
        b[..2].copy_from_slice(b"MZ");
        put32(&mut b, 0x3c, 0x80);
        b[0x80..0x84].copy_from_slice(b"PE\0\0");
        put16(&mut b, 0x84, 0x8664);
        put16(&mut b, 0x86, 1);
        put16(&mut b, 0x94, 0xf0);
        let opt = 0x98;
        put16(&mut b, opt, 0x20b);
        put32(&mut b, opt + 16, 0x1000);
        put64(&mut b, opt + 24, PE_BASE);
        put32(&mut b, opt + 32, 0x1000);
        put32(&mut b, opt + 36, 0x200);
        put32(&mut b, opt + 56, 0x2000);
        put32(&mut b, opt + 60, 0x200);
        put64(&mut b, opt + 72, 0x100000);
        put64(&mut b, opt + 80, 0x1000);
        put32(&mut b, opt + 108, 16);
        let s = opt + 0xf0;
        b[s..s + 5].copy_from_slice(b".text");
        put32(&mut b, s + 8, 0x400);
        put32(&mut b, s + 12, 0x1000);
        put32(&mut b, s + 16, 0x400);
        put32(&mut b, s + 20, 0x200);
        put32(&mut b, s + 36, 0xe0000020);
        b[0x200] = 0xc3; // ret
        b
    }

    fn load_temp_x64_process(tag: &str) -> (Process64, std::path::PathBuf) {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "wire-x64-mc-{tag}-{}-{seq}.exe",
            std::process::id()
        ));
        std::fs::write(&path, minimal_pe64_fixture()).unwrap();
        let mut proc = Process64::load(&path, false).unwrap();
        proc.enable_multicore_vcpus();
        proc.memory
            .map(CODE, 4 * 4096, READ | WRITE | EXECUTE)
            .unwrap();
        proc.memory.map(DATA, 4 * 4096, READ | WRITE).unwrap();
        (proc, path)
    }

    fn mov_imm64(code: &mut Vec<u8>, reg: u8, value: u64) {
        code.extend([0x48 | (reg >> 3), 0xb8 | (reg & 7)]);
        code.extend(value.to_le_bytes());
    }

    fn call_k32(p: &mut Process64, code: &mut Vec<u8>, name: &str, args: &[u64]) {
        for (n, &value) in args.iter().enumerate() {
            if n < 4 {
                mov_imm64(code, [1, 2, 8, 9][n], value);
            } else {
                mov_imm64(code, 0, value);
                code.extend([0x48, 0x89, 0x44, 0x24, 0x20 + ((n - 4) as u8) * 8]);
            }
        }
        mov_imm64(code, 0, p.runtime.register("kernel32.dll", name));
        code.extend([0xff, 0xd0]);
    }

    fn run_x64_parallel_atomic_counter(enable_jit: bool) {
        let (mut p, path) = load_temp_x64_process(if enable_jit { "atomic-jit" } else { "atomic-nojit" });
        if enable_jit {
            assert!(p.set_jit_enabled(true));
        } else {
            assert!(!p.set_jit_enabled(false));
        }

        // DATA layout (all inside FlatArena):
        //   +0: counter (u64)
        //   +8: iters (50_000)
        //  +16: start_event handle
        //  +24: ready_count (u64)
        //  +32..+64: thread handles[4]
        p.memory.write_int(DATA, 8, 0).unwrap();
        p.memory.write_int(DATA + 8, 8, 50_000).unwrap();
        p.memory.write_int(DATA + 16, 8, 0).unwrap();
        p.memory.write_int(DATA + 24, 8, 0).unwrap();

        let gw_wfso = p.runtime.register("kernel32.dll", "WaitForSingleObject");
        let gw_switch = p.runtime.register("kernel32.dll", "SwitchToThread");
        let gw_set_ev = p.runtime.register("kernel32.dll", "SetEvent");

        // Worker(rcx = DATA):
        //   push rbx; sub rsp, 0x20
        //   mov rbx, rcx
        //   mov rax, 1; lock xadd [rbx+24], rax
        //   WaitForSingleObject([rbx+16], INFINITE)
        //   mov rdx, [rbx+8]
        //   loop: mov rax, 1; lock xadd [rbx], rax; dec rdx; jnz loop
        //   xor eax, eax; add rsp, 0x20; pop rbx; ret
        let mut worker = Vec::new();
        worker.extend([0x53, 0x48, 0x83, 0xec, 0x20]); // push rbx; sub rsp, 0x20
        worker.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        mov_imm64(&mut worker, 0, 1);
        worker.extend([0xf0, 0x48, 0x0f, 0xc1, 0x43, 0x18]); // lock xadd [rbx+24], rax
        worker.extend([0x48, 0x8b, 0x4b, 0x10]); // mov rcx, [rbx+16]
        worker.extend([0xba, 0xff, 0xff, 0xff, 0xff]); // mov edx, INFINITE
        mov_imm64(&mut worker, 0, gw_wfso);
        worker.extend([0xff, 0xd0]); // call rax
        worker.extend([0x48, 0x8b, 0x53, 0x08]); // mov rdx, [rbx+8]
        let loop_start = worker.len();
        mov_imm64(&mut worker, 0, 1);
        worker.extend([0xf0, 0x48, 0x0f, 0xc1, 0x03]); // lock xadd [rbx], rax
        worker.extend([0x48, 0xff, 0xca]); // dec rdx
        let jnz_rel = (loop_start as isize - (worker.len() as isize + 2)) as i8;
        worker.extend([0x75, jnz_rel as u8]); // jnz loop_start
        worker.extend([0x31, 0xc0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]); // xor eax,eax; add rsp,0x20; pop rbx; ret

        // Main:
        let mut main = Vec::new();
        main.extend([0x53, 0x48, 0x83, 0xec, 0x30]); // push rbx; sub rsp, 0x30
        mov_imm64(&mut main, 3, DATA); // rbx = DATA
        // CreateEventW(NULL, manual=1, initial=0, NULL) -> [DATA+16]
        call_k32(&mut p, &mut main, "CreateEventW", &[0, 1, 0, 0]);
        main.extend([0x48, 0x89, 0x43, 0x10]); // mov [rbx+16], rax
        // Spawn 4 OS vCPU worker threads
        for i in 0..4u8 {
            call_k32(
                &mut p,
                &mut main,
                "CreateThread",
                &[0, 0, WORKER_A, DATA, 0, 0],
            );
            main.extend([0x48, 0x89, 0x43, 0x20 + i * 8]); // mov [rbx+32+i*8], rax
        }
        // Wait until all 4 workers increment ready_count to 4
        let wait_ready = main.len();
        main.extend([0x48, 0x8b, 0x43, 0x18]); // mov rax, [rbx+24]
        main.extend([0x48, 0x83, 0xf8, 0x04]); // cmp rax, 4
        let je_patch = main.len();
        main.extend([0x74, 0x00]); // je all_ready
        mov_imm64(&mut main, 0, gw_switch);
        main.extend([0xff, 0xd0]);
        let jmp_back = (wait_ready as isize - (main.len() as isize + 2)) as i8;
        main.extend([0xeb, jmp_back as u8]);
        let all_ready = main.len();
        main[je_patch + 1] = (all_ready - (je_patch + 2)) as u8;

        // Release all 4 workers simultaneously via SetEvent
        main.extend([0x48, 0x8b, 0x4b, 0x10]); // mov rcx, [rbx+16]
        mov_imm64(&mut main, 0, gw_set_ev);
        main.extend([0xff, 0xd0]);
        // WaitForMultipleObjects(4, DATA+32, TRUE, INFINITE)
        call_k32(
            &mut p,
            &mut main,
            "WaitForMultipleObjects",
            &[4, DATA + 32, 1, u32::MAX as u64],
        );
        // Return counter from [rbx]
        main.extend([0x48, 0x8b, 0x03]); // mov rax, [rbx]
        main.extend([0x48, 0x83, 0xc4, 0x30, 0x5b, 0xc3]);

        p.memory.write(CODE, &main).unwrap();
        p.memory.write(WORKER_A, &worker).unwrap();
        p.cpu.rip = CODE;

        let out = p.run(50_000_000).unwrap();
        assert_eq!(out, Outcome::Returned(200_000));
        assert_eq!(p.memory.read_int(DATA, 8).unwrap(), 200_000);
        assert_eq!(p.memory.read_int(DATA + 24, 8).unwrap(), 4);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn win64_x64_parallel_vcpus_shared_flat_arena_atomic_counter_nojit() {
        run_x64_parallel_atomic_counter(false);
    }

    #[test]
    fn win64_x64_parallel_vcpus_shared_flat_arena_atomic_counter_jit() {
        if !SharedJitCache::is_supported() {
            return;
        }
        run_x64_parallel_atomic_counter(true);
    }

    #[test]
    fn win64_x64_event_and_semaphore_barrier_multicore() {
        let (mut p, path) = load_temp_x64_process("barrier");
        assert!(!p.set_jit_enabled(false));

        // DATA layout:
        //   +0: before_barrier (u64)
        //   +8: after_barrier (u64)
        //  +16: sem_done handle
        //  +24: ev_go handle
        //  +32..+64: handles[4]
        //  +64: before_observed (u64)
        //  +72: after_observed_pre_go (u64)
        for off in (0..80).step_by(8) {
            p.memory.write_int(DATA + off, 8, 0).unwrap();
        }
        let gw_rel_sem = p.runtime.register("kernel32.dll", "ReleaseSemaphore");
        let gw_wfso = p.runtime.register("kernel32.dll", "WaitForSingleObject");
        let gw_set_ev = p.runtime.register("kernel32.dll", "SetEvent");

        // Worker(rcx = DATA):
        //   before_barrier++; ReleaseSemaphore(sem_done, 1, 0);
        //   WaitForSingleObject(ev_go, INFINITE); after_barrier++; ret 0
        let mut worker = Vec::new();
        worker.extend([0x53, 0x48, 0x83, 0xec, 0x20]);
        worker.extend([0x48, 0x89, 0xcb]); // rbx = DATA
        mov_imm64(&mut worker, 0, 1);
        worker.extend([0xf0, 0x48, 0x0f, 0xc1, 0x03]); // lock xadd [rbx], rax
        worker.extend([0x48, 0x8b, 0x4b, 0x10]); // rcx = sem_done
        mov_imm64(&mut worker, 2, 1); // rdx = 1
        mov_imm64(&mut worker, 8, 0); // r8 = NULL
        mov_imm64(&mut worker, 0, gw_rel_sem);
        worker.extend([0xff, 0xd0]);
        worker.extend([0x48, 0x8b, 0x4b, 0x18]); // rcx = ev_go
        worker.extend([0xba, 0xff, 0xff, 0xff, 0xff]); // edx = INFINITE
        mov_imm64(&mut worker, 0, gw_wfso);
        worker.extend([0xff, 0xd0]);
        mov_imm64(&mut worker, 0, 1);
        worker.extend([0xf0, 0x48, 0x0f, 0xc1, 0x43, 0x08]); // lock xadd [rbx+8], rax
        worker.extend([0x31, 0xc0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);

        // Main:
        let mut main = Vec::new();
        main.extend([0x53, 0x48, 0x83, 0xec, 0x30]);
        mov_imm64(&mut main, 3, DATA);
        call_k32(&mut p, &mut main, "CreateSemaphoreW", &[0, 0, 4, 0]);
        main.extend([0x48, 0x89, 0x43, 0x10]); // [rbx+16] = sem_done
        call_k32(&mut p, &mut main, "CreateEventW", &[0, 1, 0, 0]);
        main.extend([0x48, 0x89, 0x43, 0x18]); // [rbx+24] = ev_go
        for i in 0..4u8 {
            call_k32(
                &mut p,
                &mut main,
                "CreateThread",
                &[0, 0, WORKER_A, DATA, 0, 0],
            );
            main.extend([0x48, 0x89, 0x43, 0x20 + i * 8]);
        }
        // Acquire sem_done 4 times (blocks on host Condvar until all 4 workers reach barrier)
        for _ in 0..4 {
            main.extend([0x48, 0x8b, 0x4b, 0x10]);
            main.extend([0xba, 0xff, 0xff, 0xff, 0xff]);
            mov_imm64(&mut main, 0, gw_wfso);
            main.extend([0xff, 0xd0]);
        }
        // Snapshot before_barrier and after_barrier BEFORE releasing ev_go
        main.extend([0x48, 0x8b, 0x03, 0x48, 0x89, 0x43, 0x40]); // [rbx+64] = [rbx]
        main.extend([0x48, 0x8b, 0x43, 0x08, 0x48, 0x89, 0x43, 0x48]); // [rbx+72] = [rbx+8]
        // Release all 4 workers via SetEvent(ev_go)
        main.extend([0x48, 0x8b, 0x4b, 0x18]);
        mov_imm64(&mut main, 0, gw_set_ev);
        main.extend([0xff, 0xd0]);
        // Join all 4 workers via WaitForMultipleObjects
        call_k32(
            &mut p,
            &mut main,
            "WaitForMultipleObjects",
            &[4, DATA + 32, 1, u32::MAX as u64],
        );
        main.extend([0x48, 0x8b, 0x43, 0x08]); // return after_barrier
        main.extend([0x48, 0x83, 0xc4, 0x30, 0x5b, 0xc3]);

        p.memory.write(CODE, &main).unwrap();
        p.memory.write(WORKER_A, &worker).unwrap();
        p.cpu.rip = CODE;

        let out = p.run(50_000_000).unwrap();
        assert_eq!(out, Outcome::Returned(4));
        assert_eq!(p.memory.read_int(DATA + 64, 8).unwrap(), 4);
        assert_eq!(p.memory.read_int(DATA + 72, 8).unwrap(), 0);
        assert_eq!(p.memory.read_int(DATA + 8, 8).unwrap(), 4);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn win64_x64_safepoint_suspend_resume_and_get_thread_context() {
        const SENTINEL_R13: u64 = 0xCAFE_BABE_1234_5678;
        const CTX_BUF: u64 = DATA + 0x100; // 16-byte aligned Win64 CONTEXT buffer
        let (mut p, path) = load_temp_x64_process("stw-suspend");
        assert!(!p.set_jit_enabled(false));

        // DATA layout:
        //   +0: compute_started (u64)
        //   +8: compute_counter (u64)
        //  +16: stop_flag (u64)
        //  +24: r13_after_resume (u64)
        //  +32: sleep_started (u64)
        //  +40: frozen_before_sleep (u64)
        //  +48: frozen_after_sleep (u64)
        //  +56: get_ctx_ret (u64)
        for off in (0..64).step_by(8) {
            p.memory.write_int(DATA + off, 8, 0).unwrap();
        }
        // CONTEXT_CONTROL | CONTEXT_INTEGER = 0x100003
        p.memory.write(CTX_BUF, &[0u8; 1232]).unwrap();
        p.memory.write_int(CTX_BUF + 48, 4, 0x100003).unwrap();

        let gw_sleep = p.runtime.register("kernel32.dll", "Sleep");
        let gw_switch = p.runtime.register("kernel32.dll", "SwitchToThread");
        let gw_suspend = p.runtime.register("kernel32.dll", "SuspendThread");
        let gw_resume = p.runtime.register("kernel32.dll", "ResumeThread");
        let gw_get_ctx = p.runtime.register("kernel32.dll", "GetThreadContext");
        let gw_wfso = p.runtime.register("kernel32.dll", "WaitForSingleObject");

        // Worker A (compute loop with sentinel in R13):
        //   push rbx; push r13; sub rsp, 0x28
        //   mov rbx, rcx; mov r13, SENTINEL_R13
        //   mov qword [rbx], 1
        //   loop: mov rax, 1; lock xadd [rbx+8], rax; mov rax, [rbx+16]; test rax, rax; je loop
        //   mov [rbx+24], r13; mov eax, 42; add rsp, 0x28; pop r13; pop rbx; ret
        let mut wa = Vec::new();
        wa.extend([0x53, 0x41, 0x55, 0x48, 0x83, 0xec, 0x28]);
        wa.extend([0x48, 0x89, 0xcb]); // rbx = DATA
        mov_imm64(&mut wa, 13, SENTINEL_R13);
        wa.extend([0x48, 0xc7, 0x43, 0x00, 0x01, 0x00, 0x00, 0x00]); // mov qword [rbx+0], 1
        let wa_loop = wa.len();
        mov_imm64(&mut wa, 0, 1);
        wa.extend([0xf0, 0x48, 0x0f, 0xc1, 0x43, 0x08]); // lock xadd [rbx+8], rax
        wa.extend([0x48, 0x8b, 0x43, 0x10]); // mov rax, [rbx+16]
        wa.extend([0x48, 0x85, 0xc0]); // test rax, rax
        let je_rel = (wa_loop as isize - (wa.len() as isize + 2)) as i8;
        wa.extend([0x74, je_rel as u8]); // je wa_loop
        wa.extend([0x4c, 0x89, 0x6b, 0x18]); // mov [rbx+24], r13
        wa.extend([0xb8, 42, 0, 0, 0]); // mov eax, 42
        wa.extend([0x48, 0x83, 0xc4, 0x28, 0x41, 0x5d, 0x5b, 0xc3]);

        // Worker B (blocks in Sleep(5000)):
        let mut wb = Vec::new();
        wb.extend([0x53, 0x48, 0x83, 0xec, 0x20]);
        wb.extend([0x48, 0x89, 0xcb]);
        wb.extend([0x48, 0xc7, 0x43, 0x20, 0x01, 0x00, 0x00, 0x00]); // mov qword [rbx+32], 1
        mov_imm64(&mut wb, 1, 5000);
        mov_imm64(&mut wb, 0, gw_sleep);
        wb.extend([0xff, 0xd0]);
        wb.extend([0xb8, 99, 0, 0, 0]);
        wb.extend([0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);

        // Main:
        //   push rbx; push r12; push r13; push r14; sub rsp, 0x38
        //   (4 pushes = 32B -> rsp ends in 8; sub 0x38 -> ends in 0!)
        let mut main = Vec::new();
        main.extend([0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x48, 0x83, 0xec, 0x38]);
        mov_imm64(&mut main, 3, DATA); // rbx = DATA
        call_k32(&mut p, &mut main, "CreateThread", &[0, 0, WORKER_A, DATA, 0, 0]);
        main.extend([0x49, 0x89, 0xc4]); // r12 = hWorkerA
        call_k32(&mut p, &mut main, "CreateThread", &[0, 0, WORKER_B, DATA, 0, 0]);
        main.extend([0x49, 0x89, 0xc5]); // r13 = hWorkerB

        // Wait until Worker A has done >= 64 iters AND Worker B has entered Sleep(5000)
        let wait_start = main.len();
        main.extend([0x48, 0x8b, 0x43, 0x08]); // rax = compute_counter
        main.extend([0x48, 0x83, 0xf8, 64]); // cmp rax, 64
        let jb_not_ready = main.len();
        main.extend([0x72, 0x00]); // jb yield_wait
        main.extend([0x48, 0x8b, 0x43, 0x20]); // rax = sleep_started
        main.extend([0x48, 0x85, 0xc0]); // test rax, rax
        let jnz_ready = main.len();
        main.extend([0x75, 0x00]); // jnz ready
        let yield_wait = main.len();
        main[jb_not_ready + 1] = (yield_wait - (jb_not_ready + 2)) as u8;
        mov_imm64(&mut main, 0, gw_switch);
        main.extend([0xff, 0xd0]);
        let back_wait = (wait_start as isize - (main.len() as isize + 2)) as i8;
        main.extend([0xeb, back_wait as u8]);
        let ready = main.len();
        main[jnz_ready + 1] = (ready - (jnz_ready + 2)) as u8;

        // Suspend both Worker A (spinning) and Worker B (sleeping in Sleep(5000))!
        main.extend([0x4c, 0x89, 0xe1]); // mov rcx, r12
        mov_imm64(&mut main, 0, gw_suspend);
        main.extend([0xff, 0xd0]);
        main.extend([0x4c, 0x89, 0xe9]); // mov rcx, r13
        mov_imm64(&mut main, 0, gw_suspend);
        main.extend([0xff, 0xd0]);

        // GetThreadContext(hWorkerA, CTX_BUF)
        main.extend([0x4c, 0x89, 0xe1]); // mov rcx, r12
        mov_imm64(&mut main, 2, CTX_BUF);
        mov_imm64(&mut main, 0, gw_get_ctx);
        main.extend([0xff, 0xd0]);
        main.extend([0x48, 0x89, 0x43, 0x38]); // [rbx+56] = get_ctx_ret

        // Snapshot counter before and after Sleep(20) to prove Worker A is frozen during STW
        main.extend([0x48, 0x8b, 0x43, 0x08, 0x48, 0x89, 0x43, 0x28]); // [rbx+40] = counter
        main.extend([0x49, 0x89, 0xc6]); // r14 = frozen counter
        mov_imm64(&mut main, 1, 20);
        mov_imm64(&mut main, 0, gw_sleep);
        main.extend([0xff, 0xd0]);
        main.extend([0x48, 0x8b, 0x43, 0x08, 0x48, 0x89, 0x43, 0x30]); // [rbx+48] = counter

        // Resume Worker A and confirm counter advances past r14
        main.extend([0x4c, 0x89, 0xe1]); // mov rcx, r12
        mov_imm64(&mut main, 0, gw_resume);
        main.extend([0xff, 0xd0]);
        let wait_prog = main.len();
        main.extend([0x48, 0x8b, 0x43, 0x08]); // rax = counter
        main.extend([0x4c, 0x39, 0xf0]); // cmp rax, r14
        let ja_prog = main.len();
        main.extend([0x77, 0x00]); // ja progressed
        mov_imm64(&mut main, 0, gw_switch);
        main.extend([0xff, 0xd0]);
        let back_prog = (wait_prog as isize - (main.len() as isize + 2)) as i8;
        main.extend([0xeb, back_prog as u8]);
        let progressed = main.len();
        main[ja_prog + 1] = (progressed - (ja_prog + 2)) as u8;

        // Signal stop_flag = 1 and join Worker A
        main.extend([0x48, 0xc7, 0x43, 0x10, 0x01, 0x00, 0x00, 0x00]);
        main.extend([0x4c, 0x89, 0xe1]); // mov rcx, r12
        main.extend([0xba, 0xff, 0xff, 0xff, 0xff]);
        mov_imm64(&mut main, 0, gw_wfso);
        main.extend([0xff, 0xd0]);

        // Resume Worker B and return 0 (Process64::run must cleanly interrupt Sleep(5000) and join)
        main.extend([0x4c, 0x89, 0xe9]); // mov rcx, r13
        mov_imm64(&mut main, 0, gw_resume);
        main.extend([0xff, 0xd0]);
        main.extend([0x31, 0xc0]); // xor eax, eax
        main.extend([0x48, 0x83, 0xc4, 0x38, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5b, 0xc3]);

        p.memory.write(CODE, &main).unwrap();
        p.memory.write(WORKER_A, &wa).unwrap();
        p.memory.write(WORKER_B, &wb).unwrap();
        p.cpu.rip = CODE;

        let t0 = Instant::now();
        let out = p.run(50_000_000).unwrap();
        assert_eq!(out, Outcome::Returned(0));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "STW suspend + Sleep(5000) shutdown must not stall: {:?}",
            t0.elapsed()
        );
        assert_eq!(p.memory.read_int(DATA + 56, 8).unwrap(), 1);
        let frozen1 = p.memory.read_int(DATA + 40, 8).unwrap();
        let frozen2 = p.memory.read_int(DATA + 48, 8).unwrap();
        let final_cnt = p.memory.read_int(DATA + 8, 8).unwrap();
        assert_eq!(frozen1, frozen2, "Worker A kept mutating memory while suspended!");
        assert!(final_cnt > frozen2, "Worker A did not resume after ResumeThread!");
        assert_eq!(
            p.memory.read_int(CTX_BUF + 224, 8).unwrap(),
            SENTINEL_R13,
            "GetThreadContext R13 mismatch"
        );
        let captured_rip = p.memory.read_int(CTX_BUF + 248, 8).unwrap();
        assert!(
            captured_rip >= WORKER_A && captured_rip < WORKER_A + wa.len() as u64,
            "GetThreadContext RIP {captured_rip:#x} outside worker A"
        );
        assert_eq!(
            p.memory.read_int(DATA + 24, 8).unwrap(),
            SENTINEL_R13,
            "Worker A R13 corrupted across STW"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn win64_x64_host_spawn_vcpu_stw_and_clean_drop_shutdown() {
        const SENTINEL_R13: u64 = 0x1122_3344_5566_7788;
        let (mut p, path) = load_temp_x64_process("host-spawn");
        assert!(!p.set_jit_enabled(false));

        // Worker A: increments [rcx] while [rcx+8] == 0, holds SENTINEL_R13 in r13, exits 0x1234.
        let mut wa = Vec::new();
        wa.extend([0x53, 0x41, 0x55]); // push rbx; push r13
        wa.extend([0x48, 0x89, 0xcb]); // rbx = rcx
        mov_imm64(&mut wa, 13, SENTINEL_R13);
        let wa_loop = wa.len();
        mov_imm64(&mut wa, 0, 1);
        wa.extend([0xf0, 0x48, 0x0f, 0xc1, 0x03]); // lock xadd [rbx], rax
        wa.extend([0x48, 0x8b, 0x43, 0x08]); // rax = [rbx+8]
        wa.extend([0x48, 0x85, 0xc0]);
        let je_rel = (wa_loop as isize - (wa.len() as isize + 2)) as i8;
        wa.extend([0x74, je_rel as u8]);
        wa.extend([0xb8, 0x34, 0x12, 0x00, 0x00]); // mov eax, 0x1234
        wa.extend([0x41, 0x5d, 0x5b, 0xc3]);

        // Worker B: infinite spin incrementing [rcx] (must shut down cleanly on `drop(p)`!)
        let mut wb = Vec::new();
        wb.extend([0x48, 0x89, 0xcb]); // rbx = rcx
        let wb_loop = wb.len();
        mov_imm64(&mut wb, 0, 1);
        wb.extend([0xf0, 0x48, 0x0f, 0xc1, 0x03]);
        let jmp_rel = (wb_loop as isize - (wb.len() as isize + 2)) as i8;
        wb.extend([0xeb, jmp_rel as u8]);

        p.memory.write_int(DATA, 8, 0).unwrap();
        p.memory.write_int(DATA + 8, 8, 0).unwrap();
        p.memory.write_int(DATA + 64, 8, 0).unwrap();
        p.memory.write(WORKER_A, &wa).unwrap();
        p.memory.write(WORKER_B, &wb).unwrap();

        let flat = p.flat_arena().expect("FlatArena active");
        let sps = p.safepoints();

        let tid1 = p.spawn_vcpu_thread(WORKER_A, DATA).unwrap();
        let tid2 = p.spawn_vcpu_thread(WORKER_B, DATA + 64).unwrap();

        let read_flat_u64 = |addr: u64| -> u64 {
            let mut b = [0u8; 8];
            flat.read_bytes(addr, &mut b).unwrap();
            u64::from_le_bytes(b)
        };

        let deadline = Instant::now() + Duration::from_secs(2);
        while (read_flat_u64(DATA) < 100 || read_flat_u64(DATA + 64) < 100)
            && Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert!(read_flat_u64(DATA) >= 100);
        assert!(read_flat_u64(DATA + 64) >= 100);

        // Host-driven STW suspend on tid1 while tid2 keeps running in parallel!
        assert!(sps.suspend_thread(tid1, Duration::from_secs(2)));
        let frozen_a = read_flat_u64(DATA);
        let before_b = read_flat_u64(DATA + 64);
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(read_flat_u64(DATA), frozen_a, "tid1 must remain frozen during STW");
        assert!(
            read_flat_u64(DATA + 64) > before_b,
            "tid2 must keep running in parallel while tid1 is suspended"
        );
        let ctx1 = p.vcpu_context(tid1).expect("tid1 paused context");
        assert_eq!(ctx1.regs[13], SENTINEL_R13);

        // Resume tid1, confirm progress, stop & join tid1 cleanly
        assert_eq!(sps.resume_suspended_thread(tid1), Some(1));
        let deadline = Instant::now() + Duration::from_secs(2);
        while read_flat_u64(DATA) == frozen_a && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(read_flat_u64(DATA) > frozen_a);
        p.write_shared_guest(DATA + 8, &1u64.to_le_bytes()).unwrap();
        assert_eq!(p.join_vcpu_thread(tid1).unwrap(), 0x1234);

        // Drop Process64 while tid2 is STILL in an infinite loop: must shut down cleanly & fast!
        let drop_start = Instant::now();
        drop(p);
        assert!(
            drop_start.elapsed() < Duration::from_secs(1),
            "dropping Process64 with live spinning OS vCPU hung: {:?}",
            drop_start.elapsed()
        );
        assert!(sps.get(tid2).unwrap().is_exited());
        let _ = std::fs::remove_file(path);
    }
}
