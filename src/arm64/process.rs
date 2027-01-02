//! High-level multi-core AArch64 guest process tying together `GuestMemory`, `IrCpuState`,
//! `IrInterpreter`, `Arm64Lifter`, `LoadedImage`, `PosixCoreRuntime`, and `SafepointRegistry`.
//!
//! Each guest thread runs on a dedicated 1:1 host `std::thread` with its own `IrCpuState`,
//! 2 MiB private guest stack, private TLS (`tpidr_el0`), private `ThreadExecContext`
//! (private `errno`), private `IrInterpreter` (private TLB + L1 block cache sharing
//! `SharedBlockCache`), and `Arc<VcpuSafepoint>`.
//!
//! Lock hierarchy (deadlock-free):
//!   `L1 SafepointRegistry` -> `L2 thread_registry` -> `L3 GuestHeap` -> `L4 PageTable(RwLock)`.
//! Leaf locks (`callbacks`, `FdTable`, `SyncTable`, `TlsKeyTable`, `SignalTable`,
//! `OnceTable`, `MiscState`, `SharedBlockCache`) are never held across blocking waits
//! or while acquiring another lock.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crate::abi::{WireSig, WireVal, WireValKind};
use crate::arm64::abi::{extract_callback_args, read_return, Arm64AbiKind};
use crate::arm64::decoder::Arm64Lifter;
use crate::ir::bcl_hle::{bcl_hle_jit_trampoline, BclHleEntry};
use crate::ir::interp::{IrCpuState, IrInterpreter, IrOutcome, SharedBlockCache};
use crate::ir::jit_arm64::{JitCpuFrame, SharedJitCache};
use crate::ir::memory::{GuestMemory, Perm, DEFAULT_ELF_BASE, DEFAULT_MAIN_STACK_BASE};
use crate::ir::safepoint::{
    signal_bit, SafepointGuard, SafepointRegistry, SigSuspendWake, VcpuSafepoint, WaitCvGuard,
};
use crate::loader::{
    align_up, detect_binary_kind, load_elf64_arm64, load_macho64_arm64, BinaryKind, LoadedImage,
    IMPORT_STUB_BASE, IMPORT_STUB_STRIDE,
};
use crate::posix::runtime::{
    write_guest_siginfo, write_guest_ucontext, CondWaitStep, OnceAction, ThreadExecContext,
    GUEST_SIGINFO_FRAME_BYTES, GUEST_UCONTEXT_FRAME_BYTES,
};
use crate::posix::{AbiProfileKind, PosixCoreRuntime, StubResult};

pub const SENTINEL_RET_PC: u64 = 0x7FFE_0000_0000;
pub const HOST_CALLBACK_BASE: u64 = 0x7FFE_2000_0000;
pub const HOST_CALLBACK_STRIDE: u64 = 16;
pub const HOST_CALLBACK_END: u64 = 0x7FFE_2FFF_0000;

const GUEST_STACK_BASE: u64 = DEFAULT_MAIN_STACK_BASE;
const GUEST_STACK_SIZE: u64 = 2 * 1024 * 1024;
const INIT_BUDGET: u64 = 50_000_000;
const POSIX_ESRCH: u64 = 3;
const POSIX_EINTR: i32 = 4;

fn arm64_tls_audit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("WIRE_ARM64_TLS_AUDIT") {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    })
}

static AUDIT_GETSPECIFIC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static AUDIT_SELF_FALLBACK: AtomicU64 = AtomicU64::new(0);
static AUDIT_GETSPECIFIC_OOB: AtomicU64 = AtomicU64::new(0);

fn wire_trace_unwind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("WIRE_TRACE_UNWIND") {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    })
}

#[derive(Default)]
struct UnwindTraceState {
    dl_iterate_calls: u64,
    dl_iterate_cb_insns: u64,
    dl_iterate_lrs: HashMap<u64, u64>,
    dl_iterate_cbs: HashMap<u64, u64>,
    dl_iterate_buckets: [u64; 16],
    dladdr_calls: u64,
    dladdr_lrs: HashMap<u64, u64>,
    dladdr_targets: HashMap<u64, u64>,
    dladdr_buckets: [u64; 16],
    bsearch_calls: u64,
    bsearch_cb_insns: u64,
    bsearch_lrs: HashMap<u64, u64>,
    pthread_once_calls: u64,
    pthread_once_lrs: HashMap<u64, u64>,
    readlink_calls: u64,
    readlink_samples: Vec<String>,
    last_exc_addr: u64,
    last_exc_retired: u64,
    cur_throw_start_retired: u64,
    cur_throw_last_retired: u64,
    unwind_span_insns: u64,
    unique_throws: u64,
    exc_class_counts: HashMap<String, u64>,
    exc_detail_counts: HashMap<(String, String), u64>,
    exc_stack_counts: HashMap<String, u64>,
    exc_buckets: [u64; 16],
    exc_samples_printed: u64,
    fast_stub_samples: u64,
    strcmp_samples: Vec<String>,
    strlen_samples: Vec<String>,
    memcmp_samples: Vec<String>,
    mtx_lr_counts: HashMap<u64, u64>,
    malloc_lr_counts: HashMap<u64, u64>,
}

fn unwind_trace_state() -> &'static Mutex<UnwindTraceState> {
    static STATE: std::sync::OnceLock<Mutex<UnwindTraceState>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| Mutex::new(UnwindTraceState::default()))
}

fn read_guest_ascii_ident(mem: &GuestMemory, addr: u64, max_len: usize) -> Option<String> {
    if addr < 0x10000 || addr >= 0x7000_0000_0000 {
        return None;
    }
    let mut buf = [0u8; 160];
    let n = max_len.min(buf.len());
    if mem.read_bytes(addr, &mut buf[..n]).is_err() {
        return None;
    }
    let end = buf[..n].iter().position(|&b| b == 0)?;
    if end == 0 {
        return Some(String::new());
    }
    if buf[..end].iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        String::from_utf8(buf[..end].to_vec()).ok()
    } else {
        None
    }
}

fn read_il2cpp_class_name(mem: &GuestMemory, klass: u64) -> Option<String> {
    if klass < 0x10000 || klass >= 0x7000_0000_0000 || (klass & 7) != 0 {
        return None;
    }
    let name_ptr = mem.read_u64(klass.wrapping_add(0x10)).ok()?;
    let ns_ptr = mem.read_u64(klass.wrapping_add(0x18)).ok()?;
    let name = read_guest_ascii_ident(mem, name_ptr, 128)?;
    if name.is_empty() {
        return None;
    }
    let first = name.as_bytes()[0];
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'<') {
        return None;
    }
    let ns = read_guest_ascii_ident(mem, ns_ptr, 128).unwrap_or_default();
    if ns.is_empty() {
        Some(name)
    } else {
        Some(format!("{ns}.{name}"))
    }
}

fn read_il2cpp_string_utf8(mem: &GuestMemory, str_ptr: u64) -> Option<String> {
    if str_ptr < 0x10000 || str_ptr >= 0x7000_0000_0000 || (str_ptr & 7) != 0 {
        return None;
    }
    let klass = mem.read_u64(str_ptr).ok()?;
    let cname = read_il2cpp_class_name(mem, klass)?;
    if cname != "System.String" {
        return None;
    }
    let len = mem.read_u32(str_ptr.wrapping_add(0x10)).ok()? as usize;
    if len == 0 || len > 4096 {
        return None;
    }
    let take = len.min(120);
    let mut raw = vec![0u8; take * 2];
    mem.read_bytes(str_ptr.wrapping_add(0x14), &mut raw).ok()?;
    let u16s: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let s = String::from_utf16_lossy(&u16s);
    Some(s.replace('\n', "\\n").replace('\r', ""))
}

fn is_cxx_unwind_class(val: u64) -> bool {
    let b = val.to_le_bytes();
    b.windows(3).any(|w| w == b"C++" || w == b"++C")
}

fn probe_unwind_exception(
    mem: &GuestMemory,
    cpu: &IrCpuState,
    slide: u64,
) -> Option<(u64, String, String, String, String)> {
    // Scan GPRs and top 4 KiB of guest stack for an Itanium `_Unwind_Exception*`.
    let mut candidates = Vec::with_capacity(64);
    for &r in &cpu.gpr[..30] {
        if r >= 0x10000 && r < 0x7000_0000_0000 && (r & 7) == 0 {
            candidates.push(r);
        }
    }
    let sp = cpu.gpr[31];
    if sp >= 0x10000 && (sp & 7) == 0 {
        let mut stack_buf = [0u8; 4096];
        if mem.read_bytes(sp, &mut stack_buf).is_ok() {
            for chunk in stack_buf.chunks_exact(8) {
                let v = u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8]));
                if v >= 0x10000 && v < 0x7000_0000_0000 && (v & 7) == 0 {
                    candidates.push(v);
                }
            }
        }
    }
    let mut found_exc: Option<u64> = None;
    for cand in candidates {
        if let Ok(cls_word) = mem.read_u64(cand) {
            if is_cxx_unwind_class(cls_word) {
                found_exc = Some(cand);
                break;
            }
        }
    }
    let exc_addr = found_exc?;
    let mut raw_hdr = String::new();
    let w0 = mem.read_u64(exc_addr).unwrap_or(0);
    let w3 = mem.read_u64(exc_addr.wrapping_add(24)).unwrap_or(0);
    let w4 = mem.read_u64(exc_addr.wrapping_add(32)).unwrap_or(0);
    let w5 = mem.read_u64(exc_addr.wrapping_add(40)).unwrap_or(0);
    raw_hdr.push_str(&format!(
        "hdr={exc_addr:#x} cls={w0:#x} +24={w3:#x} +32={w4:#x} +40={w5:#x}"
    ));

    let mut exc_class = "<non-il2cpp-or-unknown>".to_string();
    let mut exc_msg = String::new();
    let mut exc_key_addr = exc_addr;
    for obj_cand in [w4, w3, w5] {
        if let Ok(klass) = mem.read_u64(obj_cand) {
            if let Some(cname) = read_il2cpp_class_name(mem, klass) {
                exc_class = cname;
                exc_key_addr = obj_cand;
                for off in (0x10u64..=0x60u64).step_by(8) {
                    if let Ok(fptr) = mem.read_u64(obj_cand.wrapping_add(off)) {
                        if let Some(msg) = read_il2cpp_string_utf8(mem, fptr) {
                            exc_msg = msg;
                            break;
                        }
                    }
                }
                break;
            }
        }
    }

    // Walk ARM64 FP chain for relative caller frames.
    let mut fp = cpu.gpr[29];
    let mut frames = Vec::new();
    frames.push(format!("{:#x}", cpu.gpr[30].wrapping_sub(slide)));
    for _ in 0..16 {
        if fp < 0x10000 || (fp & 7) != 0 {
            break;
        }
        let Ok(next_fp) = mem.read_u64(fp) else {
            break;
        };
        let Ok(lr) = mem.read_u64(fp.wrapping_add(8)) else {
            break;
        };
        if lr != 0 {
            frames.push(format!("{:#x}", lr.wrapping_sub(slide)));
        }
        if next_fp <= fp || next_fp.wrapping_sub(fp) > 0x100000 {
            break;
        }
        fp = next_fp;
    }
    Some((exc_key_addr, exc_class, exc_msg, frames.join(" <- "), raw_hdr))
}

fn dump_unwind_trace(slide: u64, total_retired: u64) {
    let st = unwind_trace_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    eprintln!(
        "\n[WIRE-TRACE-UNWIND] total_retired={total_retired} slide={slide:#x}"
    );
    eprintln!(
        "[WIRE-TRACE-UNWIND] dl_iterate_phdr: calls={} cb_insns={} ({:.2}% of total) unwind_span_insns={} ({:.2}% of total) unique_cxx_throws={}",
        st.dl_iterate_calls,
        st.dl_iterate_cb_insns,
        (st.dl_iterate_cb_insns as f64) * 100.0 / (total_retired.max(1) as f64),
        st.unwind_span_insns,
        (st.unwind_span_insns as f64) * 100.0 / (total_retired.max(1) as f64),
        st.unique_throws,
    );
    eprintln!(
        "[WIRE-TRACE-UNWIND] dladdr={} bsearch={} (cb_insns={}, {:.2}%) pthread_once={} readlink={}",
        st.dladdr_calls,
        st.bsearch_calls,
        st.bsearch_cb_insns,
        (st.bsearch_cb_insns as f64) * 100.0 / (total_retired.max(1) as f64),
        st.pthread_once_calls,
        st.readlink_calls,
    );
    eprintln!(
        "[WIRE-TRACE-UNWIND] dl_iterate_phdr by 10B-insn bucket: {:?}",
        &st.dl_iterate_buckets[..12]
    );
    eprintln!(
        "[WIRE-TRACE-UNWIND] unique_throws by 10B-insn bucket:   {:?}",
        &st.exc_buckets[..12]
    );
    eprintln!(
        "[WIRE-TRACE-UNWIND] dladdr by 10B-insn bucket:          {:?}",
        &st.dladdr_buckets[..12]
    );

    let mut cls: Vec<(&String, &u64)> = st.exc_class_counts.iter().collect();
    cls.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top Exception Classes (unique throws):");
    for (c, cnt) in cls.into_iter().take(20) {
        eprintln!("[WIRE-TRACE-UNWIND]   cnt={cnt}  class={c}");
    }

    let mut det: Vec<(&(String, String), &u64)> = st.exc_detail_counts.iter().collect();
    det.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top Exception (Class, Message):");
    for ((c, m), cnt) in det.into_iter().take(25) {
        eprintln!("[WIRE-TRACE-UNWIND]   cnt={cnt}  class={c}  msg=\"{m}\"");
    }

    let mut stk: Vec<(&String, &u64)> = st.exc_stack_counts.iter().collect();
    stk.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top Throw Call Stacks (rel to slide):");
    for (s, cnt) in stk.into_iter().take(15) {
        eprintln!("[WIRE-TRACE-UNWIND]   cnt={cnt}  stack={s}");
    }

    let mut lrs: Vec<(&u64, &u64)> = st.dl_iterate_lrs.iter().collect();
    lrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top dl_iterate_phdr caller LRs:");
    for (lr, cnt) in lrs.into_iter().take(10) {
        eprintln!(
            "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} cnt={cnt}",
            lr.wrapping_sub(slide)
        );
    }

    let mut dlrs: Vec<(&u64, &u64)> = st.dladdr_lrs.iter().collect();
    dlrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top dladdr caller LRs:");
    for (lr, cnt) in dlrs.into_iter().take(10) {
        eprintln!(
            "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} cnt={cnt}",
            lr.wrapping_sub(slide)
        );
    }

    let mut blrs: Vec<(&u64, &u64)> = st.bsearch_lrs.iter().collect();
    blrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top bsearch caller LRs:");
    for (lr, cnt) in blrs.into_iter().take(10) {
        eprintln!(
            "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} cnt={cnt}",
            lr.wrapping_sub(slide)
        );
    }

    let mut olrs: Vec<(&u64, &u64)> = st.pthread_once_lrs.iter().collect();
    olrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
    eprintln!("[WIRE-TRACE-UNWIND] Top pthread_once caller LRs:");
    for (lr, cnt) in olrs.into_iter().take(10) {
        eprintln!(
            "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} cnt={cnt}",
            lr.wrapping_sub(slide)
        );
    }

    if !st.readlink_samples.is_empty() {
        eprintln!("[WIRE-TRACE-UNWIND] readlink samples: {:?}", st.readlink_samples);
    }
    if !st.strcmp_samples.is_empty() {
        eprintln!("[WIRE-TRACE-UNWIND] Sampled strcmp calls:");
        for s in &st.strcmp_samples {
            eprintln!("[WIRE-TRACE-UNWIND]   {s}");
        }
    }
    if !st.strlen_samples.is_empty() {
        eprintln!("[WIRE-TRACE-UNWIND] Sampled strlen calls:");
        for s in &st.strlen_samples {
            eprintln!("[WIRE-TRACE-UNWIND]   {s}");
        }
    }
    if !st.memcmp_samples.is_empty() {
        eprintln!("[WIRE-TRACE-UNWIND] Sampled memcmp calls:");
        for s in &st.memcmp_samples {
            eprintln!("[WIRE-TRACE-UNWIND]   {s}");
        }
    }
    if !st.mtx_lr_counts.is_empty() {
        let mut mlrs: Vec<(&u64, &u64)> = st.mtx_lr_counts.iter().collect();
        mlrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
        eprintln!("[WIRE-TRACE-UNWIND] Sampled pthread_mutex_lock LRs:");
        for (lr, cnt) in mlrs.into_iter().take(10) {
            eprintln!(
                "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} samples={cnt}",
                lr.wrapping_sub(slide)
            );
        }
    }
    if !st.malloc_lr_counts.is_empty() {
        let mut mlrs: Vec<(&u64, &u64)> = st.malloc_lr_counts.iter().collect();
        mlrs.sort_unstable_by(|a, b| b.1.cmp(a.1));
        eprintln!("[WIRE-TRACE-UNWIND] Sampled malloc LRs:");
        for (lr, cnt) in mlrs.into_iter().take(10) {
            eprintln!(
                "[WIRE-TRACE-UNWIND]   lr={lr:#x} rel={:#x} samples={cnt}",
                lr.wrapping_sub(slide)
            );
        }
    }
}

fn arm64_profile_stride() -> u64 {
    static STRIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| match std::env::var("WIRE_ARM64_PROFILE") {
        Ok(v) if !v.is_empty() && v != "0" => v.parse::<u64>().ok().filter(|&n| n >= 1000).unwrap_or(50_000),
        _ => 0,
    })
}

#[derive(Default)]
struct Arm64Profile {
    stub_counts: HashMap<String, u64>,
    stub_lr_counts: HashMap<u64, u64>,
    callback_counts: HashMap<u64, u64>,
    callback_lr_counts: HashMap<u64, u64>,
    last_dumped_retired: u64,
}

fn dump_arm64_profile(
    reason: &str,
    tid: u64,
    slide: u64,
    retired: u64,
    jit: bool,
    interp: &IrInterpreter,
    prof: &mut Arm64Profile,
) {
    if retired == prof.last_dumped_retired && prof.stub_counts.is_empty() && prof.callback_counts.is_empty() {
        return;
    }
    prof.last_dumped_retired = retired;
    eprintln!(
        "[WIRE-ARM64-PROF] reason={reason} tid={tid} retired={retired} slide={slide:#x} jit={jit}"
    );
    if let Some(ip) = interp.profile_stats() {
        eprintln!(
            "[WIRE-ARM64-PROF]   jit_samples={} interp_blocks={} interp_insns={} total_insns={} unique_jit_pcs={} unique_interp_pcs={}",
            ip.jit_samples,
            ip.interp_blocks,
            ip.interp_insns,
            ip.total_insns,
            ip.pc_hits.len(),
            ip.interp_pc_hits.len(),
        );
        let jdenom = ip.jit_samples.max(1) as f64;
        let mut pcs: Vec<(u64, u64)> = ip.pc_hits.iter().map(|(&k, &v)| (k, v)).collect();
        pcs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top JIT sampled PCs:");
        for (pc, cnt) in pcs.into_iter().take(25) {
            eprintln!(
                "[WIRE-ARM64-PROF]     jpc={pc:#x} rel={:#x} samples={cnt} ({:.2}%)",
                pc.wrapping_sub(slide),
                (cnt as f64) * 100.0 / jdenom
            );
        }
        let mut lrs: Vec<(u64, u64)> = ip.lr_hits.iter().map(|(&k, &v)| (k, v)).collect();
        lrs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top JIT sampled LRs:");
        for (lr, cnt) in lrs.into_iter().take(20) {
            eprintln!(
                "[WIRE-ARM64-PROF]     jlr={lr:#x} rel={:#x} samples={cnt} ({:.2}%)",
                lr.wrapping_sub(slide),
                (cnt as f64) * 100.0 / jdenom
            );
        }
        if ip.interp_insns > 0 {
            let idenom = ip.interp_insns.max(1) as f64;
            let mut ipcs: Vec<(u64, u64)> =
                ip.interp_pc_hits.iter().map(|(&k, &v)| (k, v)).collect();
            ipcs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            eprintln!("[WIRE-ARM64-PROF]   Top INTERP fallback PCs (insns):");
            for (pc, cnt) in ipcs.into_iter().take(15) {
                eprintln!(
                    "[WIRE-ARM64-PROF]     ipc={pc:#x} rel={:#x} insns={cnt} ({:.2}%)",
                    pc.wrapping_sub(slide),
                    (cnt as f64) * 100.0 / idenom
                );
            }
        }
    }
    if !prof.stub_counts.is_empty() {
        let mut stubs: Vec<(&str, u64)> =
            prof.stub_counts.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        stubs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top POSIX stubs:");
        for (name, cnt) in stubs.into_iter().take(30) {
            eprintln!("[WIRE-ARM64-PROF]     stub={name} count={cnt}");
        }
        let mut slrs: Vec<(u64, u64)> =
            prof.stub_lr_counts.iter().map(|(&k, &v)| (k, v)).collect();
        slrs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top POSIX stub caller LRs:");
        for (lr, cnt) in slrs.into_iter().take(20) {
            eprintln!(
                "[WIRE-ARM64-PROF]     stub_lr={lr:#x} rel={:#x} count={cnt}",
                lr.wrapping_sub(slide)
            );
        }
    }
    if !prof.callback_counts.is_empty() {
        let mut cbs: Vec<(u64, u64)> =
            prof.callback_counts.iter().map(|(&k, &v)| (k, v)).collect();
        cbs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top host callbacks:");
        for (addr, cnt) in cbs.into_iter().take(20) {
            eprintln!("[WIRE-ARM64-PROF]     cb={addr:#x} count={cnt}");
        }
        let mut clrs: Vec<(u64, u64)> =
            prof.callback_lr_counts.iter().map(|(&k, &v)| (k, v)).collect();
        clrs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        eprintln!("[WIRE-ARM64-PROF]   Top host callback caller LRs:");
        for (lr, cnt) in clrs.into_iter().take(15) {
            eprintln!(
                "[WIRE-ARM64-PROF]     cb_lr={lr:#x} rel={:#x} count={cnt}",
                lr.wrapping_sub(slide)
            );
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arm64Outcome {
    Returned(WireVal),
    HostCallback(u64),
    Exited(i32),
    Budget,
}

/// Optional thread-safe callback handler invoked when a spawned worker guest vCPU
/// (`tid != 1`) calls a registered host callback stub address.
pub type WorkerCallbackHandler = Arc<
    dyn Fn(u64, Arm64AbiKind, &mut IrCpuState, &GuestMemory) -> Result<(), String> + Send + Sync,
>;

#[derive(Clone, Debug)]
struct CallFrame {
    saved_cpu: IrCpuState,
    ret_kind: WireValKind,
    ret_size: u32,
    sret_addr: Option<u64>,
    /// Lowest stack address of a signal-delivery frame (`Some(info_sp)` for frames
    /// pushed by `deliver_guest_signal`, `None` for normal call frames). Used so
    /// `siglongjmp`/`longjmp` out of a signal handler unwinds past the signal frame
    /// without clobbering the restored CPU state or signal mask.
    signal_frame_sp: Option<u64>,
}

enum VcpuStep {
    Outcome(Arm64Outcome),
    ThreadExit(u64),
    LongJmp,
}

enum SignalDelivery {
    Handled,
    LongJmp,
    Early(VcpuStep),
}

struct CallbackTable {
    active: HashSet<u64>,
    free: Vec<u64>,
    next_addr: u64,
}

impl CallbackTable {
    fn new() -> Self {
        Self {
            active: HashSet::new(),
            free: Vec::new(),
            next_addr: HOST_CALLBACK_BASE,
        }
    }
}

struct ThreadFinishState {
    finished: bool,
    retval: u64,
    detached: bool,
    joined: bool,
    resources_freed: bool,
    stack_base: u64,
    stack_size: u64,
    tls_base: u64,
    errno_addr: u64,
}

struct ThreadRecord {
    finish: Mutex<ThreadFinishState>,
    cv: Arc<Condvar>,
    join_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ThreadRecord {
    fn new(stack_base: u64, stack_size: u64, tls_base: u64) -> Self {
        Self {
            finish: Mutex::new(ThreadFinishState {
                finished: false,
                retval: 0,
                detached: false,
                joined: false,
                resources_freed: false,
                stack_base,
                stack_size,
                tls_base,
                errno_addr: 0,
            }),
            cv: Arc::new(Condvar::new()),
            join_handle: Mutex::new(None),
        }
    }

    fn begin_join(&self, einval: u64) -> Result<(), u64> {
        let mut st = self.finish.lock().unwrap_or_else(|e| e.into_inner());
        if st.detached || st.joined {
            return Err(einval);
        }
        st.joined = true;
        Ok(())
    }

    /// Wait for this thread to finish, returning `Some(retval)` once finished (or on
    /// shutdown) and `None` if interrupted by a deliverable guest signal.
    fn wait_finish_step(
        &self,
        caller_sp: Option<&VcpuSafepoint>,
        caller_regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> Option<u64> {
        let mut st = self.finish.lock().unwrap_or_else(|e| e.into_inner());
        if st.finished || shutdown.load(Ordering::Acquire) {
            return Some(st.retval);
        }
        let _guard = SafepointGuard::enter(caller_sp, caller_regs);
        let _cv_guard = WaitCvGuard::enter(caller_sp, &self.cv);
        while !st.finished {
            if shutdown.load(Ordering::Acquire) {
                return Some(st.retval);
            }
            if let Some(s) = caller_sp {
                if s.pending_signal_relaxed() != 0 {
                    return None;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(st, std::time::Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
                if st.finished || shutdown.load(Ordering::Acquire) {
                    return Some(st.retval);
                }
                if s.pending_signal_relaxed() != 0 {
                    return None;
                }
            } else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        Some(st.retval)
    }

    /// Free guest stack/TLS/errno at most once, strictly outside `finish` lock.
    fn reclaim_resources(&self, mem: &GuestMemory) {
        let to_free = {
            let mut st = self.finish.lock().unwrap_or_else(|e| e.into_inner());
            if st.resources_freed {
                None
            } else {
                st.resources_freed = true;
                Some((st.stack_base, st.stack_size, st.tls_base, st.errno_addr))
            }
        };
        if let Some((sb, ss, tls, err)) = to_free {
            if err != 0 {
                let _ = mem.free(err);
            }
            if tls != 0 {
                let _ = mem.free(tls);
            }
            if sb != 0 && ss != 0 {
                let _ = mem.unmap_region(sb, ss);
            }
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FastStubKind {
    None = 0,
    PthreadGetSpecific = 1,
    PthreadSetSpecific = 2,
    PthreadSelf = 3,
    PthreadMutexLock = 4,
    PthreadMutexUnlock = 5,
    PthreadMutexTryLock = 6,
    Strlen = 7,
    Memcmp = 8,
    Memcpy = 9,
    Memmove = 10,
    Strcmp = 11,
    Strncmp = 12,
    Memset = 13,
    Malloc = 14,
    Free = 15,
    Calloc = 16,
    Realloc = 17,
}

impl FastStubKind {
    fn from_symbol(symbol: &str) -> Self {
        let s = match symbol.find('$') {
            Some(pos) => &symbol[..pos],
            None => symbol,
        };
        match s {
            "__memcpy_chk" | "___memcpy_chk" => return Self::Memcpy,
            "__memmove_chk" | "___memmove_chk" => return Self::Memmove,
            "__memset_chk" | "___memset_chk" => return Self::Memset,
            "__strlen_chk" | "___strlen_chk" => return Self::Strlen,
            _ => {}
        }
        let canon = s.strip_prefix('_').unwrap_or(s);
        match canon {
            "pthread_getspecific" => Self::PthreadGetSpecific,
            "pthread_setspecific" => Self::PthreadSetSpecific,
            "pthread_self" => Self::PthreadSelf,
            "pthread_mutex_lock" => Self::PthreadMutexLock,
            "pthread_mutex_unlock" => Self::PthreadMutexUnlock,
            "pthread_mutex_trylock" => Self::PthreadMutexTryLock,
            "strlen" => Self::Strlen,
            "memcmp" => Self::Memcmp,
            "memcpy" => Self::Memcpy,
            "memmove" => Self::Memmove,
            "strcmp" => Self::Strcmp,
            "strncmp" => Self::Strncmp,
            "memset" => Self::Memset,
            "malloc" => Self::Malloc,
            "free" => Self::Free,
            "calloc" => Self::Calloc,
            "realloc" => Self::Realloc,
            _ => Self::None,
        }
    }

    #[inline]
    fn name(self) -> &'static str {
        match self {
            Self::None => "",
            Self::PthreadGetSpecific => "pthread_getspecific",
            Self::PthreadSetSpecific => "pthread_setspecific",
            Self::PthreadSelf => "pthread_self",
            Self::PthreadMutexLock => "pthread_mutex_lock",
            Self::PthreadMutexUnlock => "pthread_mutex_unlock",
            Self::PthreadMutexTryLock => "pthread_mutex_trylock",
            Self::Strlen => "strlen",
            Self::Memcmp => "memcmp",
            Self::Memcpy => "memcpy",
            Self::Memmove => "memmove",
            Self::Strcmp => "strcmp",
            Self::Strncmp => "strncmp",
            Self::Memset => "memset",
            Self::Malloc => "malloc",
            Self::Free => "free",
            Self::Calloc => "calloc",
            Self::Realloc => "realloc",
        }
    }
}

/// O(1) direct-indexed fast-stub lookup table keyed by `(addr - IMPORT_STUB_BASE) >> 4`.
struct FastStubTable {
    kinds: Box<[FastStubKind]>,
    pthread_getspecific: u64,
    pthread_self: u64,
}

impl FastStubTable {
    const MAX_SLOTS: usize = 16_384;

    fn from_image(image: &LoadedImage) -> Self {
        let mut entries: Vec<(usize, u64, FastStubKind)> = Vec::new();
        let mut max_idx: usize = 0;
        let mut pthread_getspecific = 0u64;
        let mut pthread_self = 0u64;

        for (&addr, name) in &image.import_stubs {
            let kind = FastStubKind::from_symbol(name);
            if kind == FastStubKind::None {
                continue;
            }
            if kind == FastStubKind::PthreadGetSpecific && pthread_getspecific == 0 {
                pthread_getspecific = addr;
            } else if kind == FastStubKind::PthreadSelf && pthread_self == 0 {
                pthread_self = addr;
            }
            let diff = addr.wrapping_sub(IMPORT_STUB_BASE);
            if (diff & (IMPORT_STUB_STRIDE - 1)) == 0 {
                let idx = (diff >> 4) as usize;
                if idx < Self::MAX_SLOTS {
                    max_idx = max_idx.max(idx);
                    entries.push((idx, addr, kind));
                }
            }
        }

        let mut kinds = if entries.is_empty() {
            Vec::new().into_boxed_slice()
        } else {
            vec![FastStubKind::None; max_idx + 1].into_boxed_slice()
        };
        for (idx, _addr, kind) in entries {
            kinds[idx] = kind;
        }
        Self {
            kinds,
            pthread_getspecific,
            pthread_self,
        }
    }

    #[inline(always)]
    fn lookup(&self, addr: u64) -> FastStubKind {
        let diff = addr.wrapping_sub(IMPORT_STUB_BASE);
        if (diff & (IMPORT_STUB_STRIDE - 1)) != 0 {
            return FastStubKind::None;
        }
        let idx = (diff >> 4) as usize;
        self.kinds.get(idx).copied().unwrap_or(FastStubKind::None)
    }

    #[inline]
    fn lookup_sym(&self, addr: u64) -> Option<&'static str> {
        match self.lookup(addr) {
            FastStubKind::None => None,
            kind => Some(kind.name()),
        }
    }

    fn iter_entries(&self) -> impl Iterator<Item = (u64, FastStubKind)> + '_ {
        self.kinds
            .iter()
            .enumerate()
            .filter_map(|(idx, &kind)| {
                if kind == FastStubKind::None {
                    None
                } else {
                    Some((IMPORT_STUB_BASE + (idx as u64) * IMPORT_STUB_STRIDE, kind))
                }
            })
    }
}

/// Shared thread-safe process state referenced by the main vCPU and every spawned guest thread.
pub struct SharedProcessState {
    pub mem: Arc<GuestMemory>,
    pub image: Arc<LoadedImage>,
    pub shared_cache: Arc<SharedBlockCache>,
    pub posix: Arc<PosixCoreRuntime>,
    pub safepoints: Arc<SafepointRegistry>,
    pub abi: Arm64AbiKind,
    fast_stubs: FastStubTable,
    jit_cache: Mutex<Option<Arc<SharedJitCache>>>,
    callbacks: Arc<RwLock<CallbackTable>>,
    worker_callback: RwLock<Option<WorkerCallbackHandler>>,
    thread_registry: Mutex<HashMap<u64, Arc<ThreadRecord>>>,
    /// Lazily allocated, immutable guest `dl_phdr_info` + name + `Elf64_Phdr[]` block
    /// shared across all `dl_iterate_phdr` calls and threads (`0` until first call).
    dl_phdr_info_addr: AtomicU64,
    dl_phdr_init_lock: Mutex<()>,
    next_tid: AtomicU64,
    shutdown: AtomicBool,
}

impl SharedProcessState {
    fn new(
        mem: Arc<GuestMemory>,
        image: LoadedImage,
        posix: PosixCoreRuntime,
        abi: Arm64AbiKind,
    ) -> Self {
        let fast_stubs = FastStubTable::from_image(&image);
        let safepoints = Arc::new(SafepointRegistry::new());
        posix.set_safepoints(Arc::clone(&safepoints));
        Self {
            mem,
            image: Arc::new(image),
            shared_cache: Arc::new(SharedBlockCache::new()),
            posix: Arc::new(posix),
            safepoints,
            abi,
            fast_stubs,
            jit_cache: Mutex::new(None),
            callbacks: Arc::new(RwLock::new(CallbackTable::new())),
            worker_callback: RwLock::new(None),
            thread_registry: Mutex::new(HashMap::new()),
            dl_phdr_info_addr: AtomicU64::new(0),
            dl_phdr_init_lock: Mutex::new(()),
            next_tid: AtomicU64::new(2),
            shutdown: AtomicBool::new(false),
        }
    }

    /// Return the cached guest `dl_phdr_info*` address, lazily allocating and populating
    /// the static `dl_phdr_info` + soname + `Elf64_Phdr[]` buffer at most once per process.
    #[inline]
    fn get_or_init_dl_phdr_info(&self) -> Option<u64> {
        let cached = self.dl_phdr_info_addr.load(Ordering::Acquire);
        if cached != 0 {
            return Some(cached);
        }
        self.init_dl_phdr_info_slow()
    }

    #[cold]
    #[inline(never)]
    fn init_dl_phdr_info_slow(&self) -> Option<u64> {
        let _guard = self
            .dl_phdr_init_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cached = self.dl_phdr_info_addr.load(Ordering::Acquire);
        if cached != 0 {
            return Some(cached);
        }
        if self.image.phdrs.is_empty() {
            return None;
        }
        // Single 8-byte aligned guest block:
        //   [0..64):                   struct dl_phdr_info (zero-padded)
        //   [64..96):                  "libil2cpp.so\0"
        //   [96..96 + phdrs.len()*56): Elf64_Phdr[]
        const INFO_OFF: usize = 0;
        const NAME_OFF: usize = 64;
        const PHDR_OFF: usize = 96;
        let phdr_bytes = self.image.phdrs.len() * 56;
        let total = PHDR_OFF + phdr_bytes;
        let base = self.mem.alloc(total as u64, 8).ok()?;
        let info_addr = base + INFO_OFF as u64;
        let name_addr = base + NAME_OFF as u64;
        let phdr_addr = base + PHDR_OFF as u64;

        let mut buf = vec![0u8; total];
        buf[INFO_OFF..INFO_OFF + 8].copy_from_slice(&self.image.slide.to_le_bytes());
        buf[INFO_OFF + 8..INFO_OFF + 16].copy_from_slice(&name_addr.to_le_bytes());
        buf[INFO_OFF + 16..INFO_OFF + 24].copy_from_slice(&phdr_addr.to_le_bytes());
        buf[INFO_OFF + 24..INFO_OFF + 26]
            .copy_from_slice(&(self.image.phdrs.len() as u16).to_le_bytes());
        let soname = b"libil2cpp.so\0";
        buf[NAME_OFF..NAME_OFF + soname.len()].copy_from_slice(soname);
        for (i, p) in self.image.phdrs.iter().enumerate() {
            let off = PHDR_OFF + i * 56;
            buf[off..off + 4].copy_from_slice(&p.p_type.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&p.p_flags.to_le_bytes());
            buf[off + 8..off + 16].copy_from_slice(&p.p_offset.to_le_bytes());
            buf[off + 16..off + 24].copy_from_slice(&p.p_vaddr.to_le_bytes());
            buf[off + 24..off + 32].copy_from_slice(&p.p_paddr.to_le_bytes());
            buf[off + 32..off + 40].copy_from_slice(&p.p_filesz.to_le_bytes());
            buf[off + 40..off + 48].copy_from_slice(&p.p_memsz.to_le_bytes());
            buf[off + 48..off + 56].copy_from_slice(&p.p_align.to_le_bytes());
        }
        if self.mem.write_bytes(base, &buf).is_err() {
            let _ = self.mem.free(base);
            return None;
        }
        self.dl_phdr_info_addr.store(info_addr, Ordering::Release);
        Some(info_addr)
    }

    fn get_jit_cache(&self) -> Option<Arc<SharedJitCache>> {
        self.jit_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn set_jit_enabled(&self, enabled: bool) -> Option<Arc<SharedJitCache>> {
        if !enabled {
            let mut slot = self.jit_cache.lock().unwrap_or_else(|e| e.into_inner());
            *slot = None;
            return None;
        }
        if !SharedJitCache::is_supported() {
            return None;
        }
        let mut slot = self.jit_cache.lock().unwrap_or_else(|e| e.into_inner());
        let cache = slot
            .get_or_insert_with(|| {
                let c = Arc::new(SharedJitCache::new());
                if arm64_profile_stride() == 0 {
                    let mut g_ok = false;
                    let mut s_ok = false;
                    let mut h_ok = 0u32;
                    let mut h_total = 0u32;
                    for (addr, kind) in self.fast_stubs.iter_entries() {
                        match kind {
                            FastStubKind::PthreadGetSpecific => {
                                g_ok |= c.install_pthread_getspecific_stub(addr);
                            }
                            FastStubKind::PthreadSelf => {
                                s_ok |= c.install_pthread_self_stub(addr);
                            }
                            FastStubKind::None => {}
                            other => {
                                h_total += 1;
                                if c.install_host_fast_stub(
                                    addr,
                                    other as u32,
                                    fast_host_stub_trampoline,
                                ) {
                                    h_ok += 1;
                                }
                            }
                        }
                    }
                    if arm64_tls_audit_enabled() {
                        eprintln!(
                            "[WIRE-TLS-AUDIT] installed getspecific={:#x} (ok={g_ok}) self={:#x} (ok={s_ok}) host_fast_stubs={h_ok}/{h_total}",
                            self.fast_stubs.pthread_getspecific, self.fast_stubs.pthread_self
                        );
                    }
                }
                // Install all previously registered standard `.NET BCL` native HLE trampolines
                // unconditionally (including during profiling so A/B measurements work cleanly).
                for (guest_pc, entry) in self.shared_cache.all_hle_entries() {
                    c.install_bcl_hle_stub(
                        guest_pc,
                        entry.pack(),
                        Arc::clone(self.shared_cache.hle_stats()),
                        bcl_hle_jit_trampoline,
                    );
                }
                c
            })
            .clone();
        Some(cache)
    }

    fn is_active_callback(&self, addr: u64) -> bool {
        let tbl = self.callbacks.read().unwrap_or_else(|e| e.into_inner());
        tbl.active.contains(&addr)
    }

    fn get_worker_callback(&self) -> Option<WorkerCallbackHandler> {
        self.worker_callback
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn get_thread(&self, tid: u64) -> Option<Arc<ThreadRecord>> {
        let reg = self.thread_registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.get(&tid).cloned()
    }

    fn remove_thread(&self, tid: u64) {
        let mut reg = self.thread_registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.remove(&tid);
    }

    fn spawn_guest_thread(
        self: &Arc<Self>,
        thread_out: u64,
        start_routine: u64,
        arg: u64,
        initial_sigmask: u64,
    ) -> Result<u64, String> {
        let tid = self.next_tid.fetch_add(1, Ordering::AcqRel);
        let stack_base = self.mem.map_region(0, GUEST_STACK_SIZE, Perm::RW)?;
        let (tls_base, tls_static_addr) = match self.posix.init_tls_for_thread(&self.mem, &self.image) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = self.mem.unmap_region(stack_base, GUEST_STACK_SIZE);
                return Err(e);
            }
        };

        let sp = Arc::new(VcpuSafepoint::with_signal_mask(tid, initial_sigmask));
        self.safepoints.register(Arc::clone(&sp));
        self.posix
            .register_thread_stack(tid, stack_base, GUEST_STACK_SIZE);

        let record = Arc::new(ThreadRecord::new(stack_base, GUEST_STACK_SIZE, tls_base));
        {
            let mut reg = self.thread_registry.lock().unwrap_or_else(|e| e.into_inner());
            reg.insert(tid, Arc::clone(&record));
        }

        if thread_out != 0 {
            let _ = self.mem.write_u64(thread_out, tid);
        }

        self.posix.inc_active_threads();

        let shared = Arc::clone(self);
        let rec_thread = Arc::clone(&record);
        let sp_thread = Arc::clone(&sp);
        let join_handle = std::thread::Builder::new()
            .name(format!("wire-vcpu-{tid}"))
            .spawn(move || {
                let mut cpu = IrCpuState::new();
                cpu.gpr[31] = stack_base + GUEST_STACK_SIZE;
                cpu.gpr[30] = SENTINEL_RET_PC;
                cpu.gpr[0] = arg;
                cpu.pc = start_routine;
                cpu.tpidr_el0 = tls_base;
                cpu.tpidrro_el0 = tls_base;

                let mut interp =
                    IrInterpreter::with_shared_cache(Arc::clone(&shared.shared_cache));
                interp.set_safepoint(Some(Arc::clone(&sp_thread)));
                if let Some(jc) = shared.get_jit_cache() {
                    interp.set_jit_cache(Some(jc));
                }
                let mut lifter = Arm64Lifter::new();
                let mut tctx = ThreadExecContext::with_thread_state(
                    tid,
                    tls_base,
                    tls_static_addr,
                    stack_base,
                    GUEST_STACK_SIZE,
                    initial_sigmask,
                    Some(Arc::clone(&sp_thread)),
                );
                let mut call_stack = vec![CallFrame {
                    saved_cpu: IrCpuState::new(),
                    ret_kind: WireValKind::U64,
                    ret_size: 8,
                    sret_addr: None,
                    signal_frame_sp: None,
                }];
                let mut last_ret = None;

                let mut retval: u64 = 0;
                loop {
                    if shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    match run_vcpu_loop(
                        &shared,
                        &mut cpu,
                        &mut interp,
                        &mut lifter,
                        &mut tctx,
                        &mut call_stack,
                        &mut last_ret,
                        10_000_000,
                        None,
                    ) {
                        Ok(VcpuStep::Outcome(Arm64Outcome::Returned(v))) => {
                            retval = v.as_u64();
                            break;
                        }
                        Ok(VcpuStep::ThreadExit(v)) => {
                            retval = v;
                            break;
                        }
                        Ok(VcpuStep::Outcome(Arm64Outcome::Exited(code))) => {
                            retval = code as i64 as u64;
                            break;
                        }
                        Ok(VcpuStep::Outcome(Arm64Outcome::Budget)) | Ok(VcpuStep::LongJmp) => {
                            continue;
                        }
                        Ok(VcpuStep::Outcome(Arm64Outcome::HostCallback(cb))) => {
                            if let Some(handler) = shared.get_worker_callback() {
                                let _guard = SafepointGuard::enter(Some(&sp_thread), &cpu.gpr);
                                match handler(cb, shared.abi, &mut cpu, &shared.mem) {
                                    Ok(()) => {
                                        cpu.pc = cpu.gpr[30];
                                        continue;
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "[WIRE-ARM64] worker tid={tid} host callback {cb:#x} error: {e}"
                                        );
                                        break;
                                    }
                                }
                            } else {
                                eprintln!(
                                    "[WIRE-ARM64] worker tid={tid} hit unexpected host callback {cb:#x}"
                                );
                                break;
                            }
                        }
                        Err(e) => {
                            eprintln!("[WIRE-ARM64] worker tid={tid} error: {e}");
                            break;
                        }
                    }
                }

                // Atomically transition to exited; if a GC STW signal arrived right before
                // exit (so `pthread_kill` returned 0), deliver it before unregistering so
                // `GC_stop_world` never waits forever on `GC_suspend_ack_sem`.
                let mut exit_rem = 10_000_000u64;
                let mut no_prof: Option<&mut Arm64Profile> = None;
                while !sp_thread.mark_exited(&cpu.gpr) {
                    if shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = deliver_all_pending_signals(
                        &shared,
                        &mut cpu,
                        &mut interp,
                        &mut lifter,
                        &mut tctx,
                        &mut call_stack,
                        &mut last_ret,
                        &mut exit_rem,
                        &mut no_prof,
                    );
                }
                shared.safepoints.unregister(tid);
                shared.posix.release_mutexes_owned_by(tid);
                shared.posix.unregister_thread_stack(tid);
                shared.posix.dec_active_threads();

                let should_reclaim = {
                    let mut st = rec_thread.finish.lock().unwrap_or_else(|e| e.into_inner());
                    st.finished = true;
                    st.retval = retval;
                    st.errno_addr = tctx.errno_addr;
                    rec_thread.cv.notify_all();
                    st.detached && !st.joined
                };
                if should_reclaim {
                    shared.remove_thread(tid);
                    rec_thread.reclaim_resources(&shared.mem);
                }
            });

        match join_handle {
            Ok(h) => {
                *record.join_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(h);
                Ok(tid)
            }
            Err(e) => {
                self.posix.dec_active_threads();
                self.posix.unregister_thread_stack(tid);
                self.safepoints.unregister(tid);
                self.remove_thread(tid);
                record.reclaim_resources(&self.mem);
                Err(format!("failed to spawn host thread for guest tid {tid}: {e}"))
            }
        }
    }

    fn finish_join_guest_thread(&self, tid: u64, rec: &ThreadRecord, retval_out: u64, ret_val: u64) {
        self.remove_thread(tid);
        let jh = rec
            .join_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = jh {
            let _ = h.join();
        }
        rec.reclaim_resources(&self.mem);
        if retval_out != 0 {
            let _ = self.mem.write_u64(retval_out, ret_val);
        }
    }

    fn detach_guest_thread(&self, tid: u64) -> u64 {
        let Some(rec) = self.get_thread(tid) else {
            return POSIX_ESRCH;
        };
        let should_reclaim = {
            let mut st = rec.finish.lock().unwrap_or_else(|e| e.into_inner());
            st.detached = true;
            st.finished && !st.joined
        };
        if should_reclaim {
            self.remove_thread(tid);
            let jh = rec
                .join_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(h) = jh {
                let _ = h.join();
            }
            rec.reclaim_resources(&self.mem);
        }
        0
    }

    fn shutdown_and_join_all(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.posix.notify_shutdown();
        self.safepoints.notify_all();
        let records: Vec<Arc<ThreadRecord>> = {
            let mut reg = self.thread_registry.lock().unwrap_or_else(|e| e.into_inner());
            reg.drain().map(|(_, r)| r).collect()
        };
        for rec in records {
            let jh = rec
                .join_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(h) = jh {
                let _ = h.join();
            }
            rec.reclaim_resources(&self.mem);
        }
    }
}

pub struct Arm64Process {
    shared: Arc<SharedProcessState>,
    cpu: IrCpuState,
    interp: IrInterpreter,
    lifter: Arm64Lifter,
    async_lifter: Option<crate::ir::async_lift::AsyncLifter>,
    tctx: ThreadExecContext,
    call_stack: Vec<CallFrame>,
    last_ret: Option<WireVal>,
    profile: Option<Box<Arm64Profile>>,
}

impl Drop for Arm64Process {
    fn drop(&mut self) {
        if arm64_tls_audit_enabled() {
            if let Some(jc) = self.shared.get_jit_cache() {
                let st = jc.stats();
                let g_hit = jc.lookup_fast(self.shared.fast_stubs.pthread_getspecific).is_some();
                let s_hit = jc.lookup_fast(self.shared.fast_stubs.pthread_self).is_some();
                eprintln!(
                    "[WIRE-TLS-AUDIT] drop retired={} entries={} compiled={} failed={} invalidated={} patched={} getspec_in_disp={g_hit} self_in_disp={s_hit} getspec_fallback={} getspec_oob={} self_fallback={}",
                    self.cpu.retired,
                    st.entries,
                    st.blocks_compiled,
                    st.blocks_failed,
                    st.blocks_invalidated,
                    st.patched_links,
                    AUDIT_GETSPECIFIC_FALLBACK.load(Ordering::Relaxed),
                    AUDIT_GETSPECIFIC_OOB.load(Ordering::Relaxed),
                    AUDIT_SELF_FALLBACK.load(Ordering::Relaxed),
                );
                let mut stub_names: HashMap<u64, &str> = HashMap::new();
                for (name, &addr) in &self.shared.image.stub_by_name {
                    stub_names.insert(addr, name.as_str());
                }
                jc.dump_exit_audit(self.shared.image.slide, |addr| {
                    self.shared
                        .fast_stubs
                        .lookup_sym(addr)
                        .map(str::to_string)
                        .or_else(|| stub_names.get(&addr).map(|s| (*s).to_string()))
                });
            }
        }
        if wire_trace_unwind_enabled() {
            dump_unwind_trace(self.shared.image.slide, self.cpu.retired);
        }
        if let Some(ref mut prof) = self.profile {
            dump_arm64_profile(
                "drop",
                self.tctx.tid,
                self.shared.image.slide,
                self.cpu.retired,
                self.interp.jit_enabled(),
                &self.interp,
                prof,
            );
        }
        if let Some(mut al) = self.async_lifter.take() {
            al.shutdown();
        }
        self.shared.shutdown_and_join_all();
        self.shared.safepoints.unregister(self.tctx.tid);
    }
}

impl Arm64Process {
    /// Load an AArch64 ELF64 `.so` or Mach-O 64 `.dylib` (thin or FAT) from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let guest_root = path
            .parent()
            .and_then(|abi_dir| {
                if abi_dir
                    .parent()
                    .and_then(|d| d.file_name())
                    .and_then(|s| s.to_str())
                    == Some("lib")
                {
                    abi_dir.parent().and_then(Path::parent)
                } else {
                    Some(abi_dir)
                }
            })
            .map(Path::to_path_buf);
        Self::load_bytes(&bytes, guest_root)
    }

    /// Load an AArch64 ELF64 `.so` or Mach-O 64 `.dylib` from an in-memory buffer.
    pub fn load_bytes(bytes: &[u8], guest_root: Option<PathBuf>) -> Result<Self, String> {
        let mut mem = GuestMemory::new();
        let (image, profile, abi) = match detect_binary_kind(bytes) {
            BinaryKind::Elf64Arm64 => (
                load_elf64_arm64(bytes, &mut mem)?,
                AbiProfileKind::AndroidBionic,
                Arm64AbiKind::Aapcs64,
            ),
            BinaryKind::MachO64Arm64 => (
                load_macho64_arm64(bytes, &mut mem)?,
                AbiProfileKind::DarwinArm64,
                Arm64AbiKind::DarwinArm64,
            ),
            other => {
                return Err(format!(
                    "unsupported binary format for Arm64Process: {other:?}"
                ));
            }
        };

        let stack_base = mem.map_region(GUEST_STACK_BASE, GUEST_STACK_SIZE, Perm::RW)?;
        let _ = mem.map_region(SENTINEL_RET_PC, 0x1000, Perm::RX);
        let _ = mem.write_bytes_force(SENTINEL_RET_PC, &0xd65f_03c0u32.to_le_bytes());
        let mut cpu = IrCpuState::new();
        cpu.gpr[31] = stack_base + GUEST_STACK_SIZE;

        let posix = PosixCoreRuntime::new(profile, guest_root);
        posix.set_main_stack(stack_base, GUEST_STACK_SIZE);
        let (tls_base, tls_static_addr) = posix.init_tls_for_thread(&mem, &image)?;
        cpu.tpidr_el0 = tls_base;
        cpu.tpidrro_el0 = tls_base;

        let shared = Arc::new(SharedProcessState::new(Arc::new(mem), image, posix, abi));
        let main_sp = Arc::new(VcpuSafepoint::new(1));
        shared.safepoints.register(Arc::clone(&main_sp));

        let mut interp = IrInterpreter::with_shared_cache(Arc::clone(&shared.shared_cache));
        interp.set_safepoint(Some(Arc::clone(&main_sp)));
        let prof_stride = arm64_profile_stride();
        let profile = if prof_stride > 0 {
            interp.set_profile_stride(prof_stride);
            Some(Box::new(Arm64Profile::default()))
        } else {
            None
        };

        let tctx = ThreadExecContext::with_thread_state(
            1,
            tls_base,
            tls_static_addr,
            stack_base,
            GUEST_STACK_SIZE,
            0,
            Some(main_sp),
        );

        let async_lifter = crate::ir::async_lift::AsyncLifter::spawn(
            Arc::clone(&shared.mem),
            Arc::clone(&shared.shared_cache),
            Arm64Lifter::new,
            256,
            64,
        );
        for &addr in &shared.image.init_addrs {
            if addr != 0 {
                let _ = async_lifter.submit(addr);
            }
        }

        let mut proc = Self {
            shared,
            cpu,
            interp,
            lifter: Arm64Lifter::new(),
            async_lifter: Some(async_lifter),
            tctx,
            call_stack: Vec::new(),
            last_ret: None,
            profile,
        };

        let init_addrs = proc.shared.image.init_addrs.clone();
        for addr in init_addrs {
            if addr == 0 {
                continue;
            }
            let _ = proc.push_host_call_v2(addr, &[], WireValKind::Void, 0)?;
            match proc.run_step(INIT_BUDGET)? {
                Arm64Outcome::Returned(_) => {}
                Arm64Outcome::Exited(code) => {
                    return Err(format!("init function {addr:#x} exited with code {code}"));
                }
                Arm64Outcome::Budget => {
                    return Err(format!("init function {addr:#x} exceeded budget"));
                }
                Arm64Outcome::HostCallback(cb) => {
                    return Err(format!(
                        "unexpected host callback {cb:#x} during init function {addr:#x}"
                    ));
                }
            }
        }
        proc.last_ret = None;
        Ok(proc)
    }

    /// Build a synthetic AArch64 guest process directly from machine-code words and
    /// named POSIX import stubs (useful for unit and multi-core integration tests).
    pub fn from_synthetic(
        code: &[u32],
        abi: Arm64AbiKind,
        import_names: &[&str],
    ) -> Result<(Self, u64, HashMap<String, u64>), String> {
        let mem = GuestMemory::new();
        let code_len = align_up((code.len() * 4).max(4096) as u64, 4096);
        let code_base = mem.map_region(DEFAULT_ELF_BASE, code_len, Perm::RX)?;
        let mut bytes = Vec::with_capacity(code.len() * 4);
        for &w in code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        mem.write_bytes_force(code_base, &bytes)?;

        let stack_base = mem.map_region(GUEST_STACK_BASE, GUEST_STACK_SIZE, Perm::RW)?;
        let _ = mem.map_region(SENTINEL_RET_PC, 0x1000, Perm::RX);
        let _ = mem.write_bytes_force(SENTINEL_RET_PC, &0xd65f_03c0u32.to_le_bytes());

        let mut import_stubs = HashMap::new();
        let mut stub_by_name = HashMap::new();
        let mut stub_addrs = HashMap::new();
        let mut next_stub = IMPORT_STUB_BASE;
        for &name in import_names {
            let addr = next_stub;
            next_stub += 16;
            import_stubs.insert(addr, name.to_string());
            stub_by_name.insert(name.to_string(), addr);
            stub_addrs.insert(name.to_string(), addr);
        }

        let mut exports = HashMap::new();
        exports.insert("entry".to_string(), code_base);

        let (bin_kind, profile_kind) = match abi {
            Arm64AbiKind::Aapcs64 => (BinaryKind::Elf64Arm64, AbiProfileKind::AndroidBionic),
            Arm64AbiKind::DarwinArm64 => (BinaryKind::MachO64Arm64, AbiProfileKind::DarwinArm64),
        };

        let image = LoadedImage {
            kind: bin_kind,
            base: code_base,
            end: code_base + code_len,
            slide: 0,
            exports,
            import_stubs,
            stub_by_name,
            data_symbols: HashMap::new(),
            phdrs: Vec::new(),
            init_addrs: Vec::new(),
            tls_template: None,
            tlv_descriptors: Vec::new(),
            next_stub_addr: next_stub,
        };

        let posix = PosixCoreRuntime::new(profile_kind, None);
        posix.set_main_stack(stack_base, GUEST_STACK_SIZE);
        let (tls_base, tls_static_addr) = posix.init_tls_for_thread(&mem, &image)?;

        let mut cpu = IrCpuState::new();
        cpu.gpr[31] = stack_base + GUEST_STACK_SIZE;
        cpu.tpidr_el0 = tls_base;
        cpu.tpidrro_el0 = tls_base;

        let shared = Arc::new(SharedProcessState::new(Arc::new(mem), image, posix, abi));
        let main_sp = Arc::new(VcpuSafepoint::new(1));
        shared.safepoints.register(Arc::clone(&main_sp));

        let mut interp = IrInterpreter::with_shared_cache(Arc::clone(&shared.shared_cache));
        interp.set_safepoint(Some(Arc::clone(&main_sp)));

        let tctx = ThreadExecContext::with_thread_state(
            1,
            tls_base,
            tls_static_addr,
            stack_base,
            GUEST_STACK_SIZE,
            0,
            Some(main_sp),
        );

        let proc = Self {
            shared,
            cpu,
            interp,
            lifter: Arm64Lifter::new(),
            async_lifter: None,
            tctx,
            call_stack: Vec::new(),
            last_ret: None,
            profile: None,
        };

        Ok((proc, code_base, stub_addrs))
    }

    pub fn abi_kind(&self) -> Arm64AbiKind {
        self.shared.abi
    }

    /// Enable or disable the optional `WireIR -> AArch64` JIT for this process.
    /// Returns `true` if JIT is active after this call (`false` on iOS or non-ARM64).
    pub fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        match self.shared.set_jit_enabled(enabled) {
            Some(cache) => self.interp.set_jit_cache(Some(cache)),
            None => {
                self.interp.set_jit_cache(None);
                false
            }
        }
    }

    pub fn jit_enabled(&self) -> bool {
        self.interp.jit_enabled()
    }

    pub fn safepoints(&self) -> Arc<SafepointRegistry> {
        Arc::clone(&self.shared.safepoints)
    }

    pub fn posix(&self) -> Arc<PosixCoreRuntime> {
        Arc::clone(&self.shared.posix)
    }

    pub fn shared_cache(&self) -> Arc<SharedBlockCache> {
        Arc::clone(&self.shared.shared_cache)
    }

    pub fn active_thread_count(&self) -> usize {
        self.shared.posix.active_thread_count()
    }

    pub fn find_export(&self, name: &str) -> Option<u64> {
        self.shared
            .image
            .exports
            .get(name)
            .copied()
            .or_else(|| {
                name.strip_prefix('_')
                    .and_then(|s| self.shared.image.exports.get(s).copied())
            })
    }

    pub fn alloc_guest(&mut self, size: u64) -> Result<u64, String> {
        self.shared.mem.alloc(size.max(1), 16)
    }

    pub fn free_guest(&mut self, addr: u64) -> Result<(), String> {
        self.shared.mem.free(addr)
    }

    pub fn write_guest(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        self.shared.mem.write_bytes(addr, data)
    }

    pub fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.shared.mem.read_bytes(addr, out)
    }

    pub fn shared_memory(&self) -> Arc<GuestMemory> {
        Arc::clone(&self.shared.mem)
    }

    pub fn register_host_callback(&mut self) -> Result<u64, String> {
        let mut tbl = self
            .shared
            .callbacks
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let addr = if let Some(reused) = tbl.free.pop() {
            reused
        } else {
            let next = tbl.next_addr;
            if next.saturating_add(HOST_CALLBACK_STRIDE) > HOST_CALLBACK_END {
                return Err("exhausted host callback stub address range".to_string());
            }
            tbl.next_addr = next + HOST_CALLBACK_STRIDE;
            next
        };
        tbl.active.insert(addr);
        Ok(addr)
    }

    pub fn unregister_host_callback(&mut self, addr: u64) -> bool {
        let mut tbl = self
            .shared
            .callbacks
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if tbl.active.remove(&addr) {
            tbl.free.push(addr);
            true
        } else {
            false
        }
    }

    pub fn register_bcl_hle(&mut self, guest_pc: u64, entry: BclHleEntry) -> Result<(), String> {
        if guest_pc == 0 {
            return Err("guest_pc must be non-zero".to_string());
        }
        self.shared.shared_cache.register_hle(guest_pc, entry);
        if let Some(jc) = self.shared.get_jit_cache() {
            jc.install_bcl_hle_stub(
                guest_pc,
                entry.pack(),
                Arc::clone(self.shared.shared_cache.hle_stats()),
                bcl_hle_jit_trampoline,
            );
        }
        Ok(())
    }

    pub fn hle_hits(&self) -> u64 {
        self.shared.shared_cache.hle_hits()
    }

    pub fn hle_fallbacks(&self) -> u64 {
        self.shared.shared_cache.hle_fallbacks()
    }

    pub fn set_worker_callback_handler(&self, handler: Option<WorkerCallbackHandler>) {
        let mut slot = self
            .shared
            .worker_callback
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *slot = handler;
    }

    pub fn push_host_call_v2(
        &mut self,
        target: u64,
        args: &[WireVal],
        ret_kind: WireValKind,
        ret_size: u32,
    ) -> Result<Option<u64>, String> {
        let saved_cpu = self.cpu.clone();
        let sret_addr = push_host_call_shared(
            self.shared.abi,
            &mut self.cpu,
            &self.shared.mem,
            target,
            SENTINEL_RET_PC,
            args,
            ret_kind,
            ret_size,
        )?;
        self.call_stack.push(CallFrame {
            saved_cpu,
            ret_kind,
            ret_size,
            sret_addr,
            signal_frame_sp: None,
        });
        Ok(sret_addr)
    }

    pub fn read_host_call_ret(
        &self,
        ret_kind: WireValKind,
        ret_size: u32,
        sret_addr: Option<u64>,
    ) -> Result<WireVal, String> {
        if ret_kind == WireValKind::StructIndirect {
            let addr = sret_addr
                .filter(|&a| a != 0)
                .or_else(|| self.last_ret.map(|v| v.lo).filter(|&a| a != 0))
                .ok_or_else(|| "missing sret address for StructIndirect return".to_string())?;
            return Ok(WireVal::struct_indirect(addr, ret_size));
        }
        if let Some(val) = self.last_ret {
            if val.val_kind() == ret_kind {
                return Ok(val);
            }
        }
        read_return(&self.cpu, &self.shared.mem, ret_kind, ret_size, sret_addr)
    }

    pub fn extract_callback_args(
        &self,
        sig: &WireSig,
    ) -> Result<(Vec<WireVal>, Option<u64>), String> {
        extract_callback_args(self.shared.abi, &self.cpu, &self.shared.mem, sig)
    }

    pub fn write_callback_ret(
        &mut self,
        ret_kind: WireValKind,
        ret_size: u32,
        sret_addr: Option<u64>,
        val: &WireVal,
    ) -> Result<(), String> {
        write_callback_ret_shared(
            &mut self.cpu,
            &self.shared.mem,
            ret_kind,
            ret_size,
            sret_addr,
            val,
        )?;
        self.cpu.pc = self.cpu.gpr[30];
        Ok(())
    }

    pub fn run_step(&mut self, budget: u64) -> Result<Arm64Outcome, String> {
        let res = run_vcpu_loop(
            &self.shared,
            &mut self.cpu,
            &mut self.interp,
            &mut self.lifter,
            &mut self.tctx,
            &mut self.call_stack,
            &mut self.last_ret,
            budget,
            self.profile.as_deref_mut(),
        )
        .map(|step| match step {
            VcpuStep::Outcome(o) => o,
            VcpuStep::ThreadExit(v) => Arm64Outcome::Exited(v as i32),
            VcpuStep::LongJmp => Arm64Outcome::Budget,
        });
        if matches!(res, Ok(Arm64Outcome::Budget)) {
            if let Some(ref mut prof) = self.profile {
                dump_arm64_profile(
                    "budget",
                    self.tctx.tid,
                    self.shared.image.slide,
                    self.cpu.retired,
                    self.interp.jit_enabled(),
                    &self.interp,
                    prof,
                );
            }
        }
        if res.is_err() {
            if let Some(frame) = self.call_stack.pop() {
                let total_retired = self.cpu.retired;
                self.cpu = frame.saved_cpu;
                self.cpu.retired = total_retired;
            }
        }
        res
    }

    pub fn retired_instructions(&self) -> u64 {
        self.cpu.retired
    }
}

struct FastStubCtx {
    shared: *const SharedProcessState,
    tctx: *mut ThreadExecContext,
    profiling: bool,
    trace_unwind: bool,
    trace_ctr: u64,
}

thread_local! {
    static TLS_FAST_STUB_CTX: std::cell::Cell<*mut FastStubCtx> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
}

struct FastStubCtxGuard(*mut FastStubCtx);

impl FastStubCtxGuard {
    #[inline]
    fn install(ctx: &mut FastStubCtx) -> Self {
        let prev = TLS_FAST_STUB_CTX.with(|c| c.replace(ctx as *mut FastStubCtx));
        Self(prev)
    }
}

impl Drop for FastStubCtxGuard {
    #[inline]
    fn drop(&mut self) {
        TLS_FAST_STUB_CTX.with(|c| c.set(self.0));
    }
}

const FAST_KIND_SETSPECIFIC: u32 = FastStubKind::PthreadSetSpecific as u32;
const FAST_KIND_MTX_LOCK: u32 = FastStubKind::PthreadMutexLock as u32;
const FAST_KIND_MTX_UNLOCK: u32 = FastStubKind::PthreadMutexUnlock as u32;
const FAST_KIND_MTX_TRYLOCK: u32 = FastStubKind::PthreadMutexTryLock as u32;
const FAST_KIND_STRLEN: u32 = FastStubKind::Strlen as u32;
const FAST_KIND_MEMCMP: u32 = FastStubKind::Memcmp as u32;
const FAST_KIND_MEMCPY: u32 = FastStubKind::Memcpy as u32;
const FAST_KIND_MEMMOVE: u32 = FastStubKind::Memmove as u32;
const FAST_KIND_STRCMP: u32 = FastStubKind::Strcmp as u32;
const FAST_KIND_STRNCMP: u32 = FastStubKind::Strncmp as u32;
const FAST_KIND_MEMSET: u32 = FastStubKind::Memset as u32;
const FAST_KIND_MALLOC: u32 = FastStubKind::Malloc as u32;
const FAST_KIND_FREE: u32 = FastStubKind::Free as u32;
const FAST_KIND_CALLOC: u32 = FastStubKind::Calloc as u32;
const FAST_KIND_REALLOC: u32 = FastStubKind::Realloc as u32;

unsafe extern "C" fn fast_host_stub_trampoline(kind: u32, frame: *mut JitCpuFrame) -> u32 {
    let ctx_ptr = TLS_FAST_STUB_CTX.with(|c| c.get());
    if ctx_ptr.is_null() || frame.is_null() {
        return 0;
    }
    let ctx = &mut *ctx_ptr;
    if ctx.profiling {
        return 0;
    }
    let shared = &*ctx.shared;
    if shared.shutdown.load(Ordering::Relaxed) {
        return 0;
    }
    let fr = &mut *frame;
    if ctx.trace_unwind {
        ctx.trace_ctr = ctx.trace_ctr.wrapping_add(1);
        if (ctx.trace_ctr & 0x1_FFFF) == 0 {
            let slide = shared.image.slide;
            let lr_rel = fr.gpr[30].wrapping_sub(slide);
            let ret_m = fr.retired / 1_000_000;
            let mut st = unwind_trace_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.fast_stub_samples += 1;
            match kind {
                FAST_KIND_STRCMP if st.strcmp_samples.len() < 24 => {
                    let s0 = read_guest_ascii_ident(&shared.mem, fr.gpr[0], 64)
                        .unwrap_or_else(|| "<non-ascii>".to_string());
                    let s1 = read_guest_ascii_ident(&shared.mem, fr.gpr[1], 64)
                        .unwrap_or_else(|| "<non-ascii>".to_string());
                    st.strcmp_samples.push(format!(
                        "ret={ret_m}M lr={lr_rel:#x} s0=\"{s0}\" s1=\"{s1}\""
                    ));
                }
                FAST_KIND_STRLEN if st.strlen_samples.len() < 24 => {
                    let s0 = read_guest_ascii_ident(&shared.mem, fr.gpr[0], 64)
                        .unwrap_or_else(|| "<non-ascii>".to_string());
                    st.strlen_samples
                        .push(format!("ret={ret_m}M lr={lr_rel:#x} s0=\"{s0}\""));
                }
                FAST_KIND_MEMCMP if st.memcmp_samples.len() < 24 => {
                    let len = fr.gpr[2].min(48) as usize;
                    let mut b0 = vec![0u8; len];
                    let mut b1 = vec![0u8; len];
                    let _ = shared.mem.read_bytes(fr.gpr[0], &mut b0);
                    let _ = shared.mem.read_bytes(fr.gpr[1], &mut b1);
                    let p0: String = b0
                        .iter()
                        .map(|&b| if (0x20..=0x7e).contains(&b) { b as char } else { '.' })
                        .collect();
                    let p1: String = b1
                        .iter()
                        .map(|&b| if (0x20..=0x7e).contains(&b) { b as char } else { '.' })
                        .collect();
                    st.memcmp_samples.push(format!(
                        "ret={ret_m}M lr={lr_rel:#x} n={} a=\"{p0}\" b=\"{p1}\"",
                        fr.gpr[2]
                    ));
                }
                FAST_KIND_MTX_LOCK => {
                    *st.mtx_lr_counts.entry(fr.gpr[30]).or_insert(0) += 1;
                }
                FAST_KIND_MALLOC => {
                    *st.malloc_lr_counts.entry(fr.gpr[30]).or_insert(0) += 1;
                }
                _ => {}
            }
        }
    }
    let tctx = &mut *ctx.tctx;
    match kind {
        FAST_KIND_MTX_LOCK => {
            if shared
                .posix
                .fast_pthread_mutex_lock(fr.gpr[0], tctx, &fr.gpr)
            {
                fr.gpr[0] = 0;
                1
            } else {
                0
            }
        }
        FAST_KIND_MTX_UNLOCK => {
            shared.posix.fast_pthread_mutex_unlock(fr.gpr[0], tctx);
            fr.gpr[0] = 0;
            1
        }
        FAST_KIND_MTX_TRYLOCK => {
            fr.gpr[0] = shared.posix.fast_pthread_mutex_trylock(fr.gpr[0], tctx);
            1
        }
        FAST_KIND_SETSPECIFIC => {
            shared
                .posix
                .fast_pthread_setspecific(fr.gpr[0], tctx.tid, fr.gpr[1]);
            fr.gpr[0] = 0;
            1
        }
        FAST_KIND_STRLEN => {
            fr.gpr[0] = shared.posix.fast_strlen(&shared.mem, fr.gpr[0]);
            1
        }
        FAST_KIND_MEMCMP => {
            fr.gpr[0] =
                shared
                    .posix
                    .fast_memcmp(&shared.mem, fr.gpr[0], fr.gpr[1], fr.gpr[2] as usize);
            1
        }
        FAST_KIND_MEMCPY | FAST_KIND_MEMMOVE => {
            fr.gpr[0] =
                shared
                    .posix
                    .fast_memcpy(&shared.mem, fr.gpr[0], fr.gpr[1], fr.gpr[2] as usize);
            1
        }
        FAST_KIND_STRCMP => {
            fr.gpr[0] = shared.posix.fast_strcmp(&shared.mem, fr.gpr[0], fr.gpr[1]);
            1
        }
        FAST_KIND_STRNCMP => {
            fr.gpr[0] = shared.posix.fast_strncmp(
                &shared.mem,
                fr.gpr[0],
                fr.gpr[1],
                fr.gpr[2] as usize,
            );
            1
        }
        FAST_KIND_MEMSET => {
            fr.gpr[0] = shared.posix.fast_memset(
                &shared.mem,
                fr.gpr[0],
                fr.gpr[1] as u8,
                fr.gpr[2] as usize,
            );
            1
        }
        FAST_KIND_MALLOC => {
            fr.gpr[0] = shared.posix.fast_malloc(&shared.mem, tctx, fr.gpr[0]);
            1
        }
        FAST_KIND_FREE => {
            fr.gpr[0] = shared.posix.fast_free(&shared.mem, fr.gpr[0]);
            1
        }
        FAST_KIND_CALLOC => {
            fr.gpr[0] = shared
                .posix
                .fast_calloc(&shared.mem, tctx, fr.gpr[0], fr.gpr[1]);
            1
        }
        FAST_KIND_REALLOC => {
            fr.gpr[0] = shared
                .posix
                .fast_realloc(&shared.mem, tctx, fr.gpr[0], fr.gpr[1]);
            1
        }
        _ => 0,
    }
}

/// Core per-vCPU execution loop shared by the main guest thread and all spawned workers.
#[allow(clippy::too_many_arguments)]
fn run_vcpu_loop(
    shared: &Arc<SharedProcessState>,
    cpu: &mut IrCpuState,
    interp: &mut IrInterpreter,
    lifter: &mut Arm64Lifter,
    tctx: &mut ThreadExecContext,
    call_stack: &mut Vec<CallFrame>,
    last_ret: &mut Option<WireVal>,
    budget: u64,
    mut profile: Option<&mut Arm64Profile>,
) -> Result<VcpuStep, String> {
    let mut remaining = budget;
    let stub_range = (IMPORT_STUB_BASE, HOST_CALLBACK_END);
    let (tls_row_ptr, tls_inline_keys) = match u32::try_from(tctx.tid) {
        Ok(tid32) => shared.posix.tls_thread_row_ptr(tid32),
        Err(_) => (std::ptr::null(), 0),
    };
    interp.set_jit_tls(tls_row_ptr, tls_inline_keys, tctx.tid);
    let trace_hb = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("WIRE_TRACE_FS").is_some())
    };
    let tls_audit = arm64_tls_audit_enabled();
    let mut next_hb = cpu.retired.saturating_add(20_000_000);
    let mut fast_stub_ctx = FastStubCtx {
        shared: Arc::as_ptr(shared),
        tctx: tctx as *mut ThreadExecContext,
        profiling: profile.is_some(),
        trace_unwind: wire_trace_unwind_enabled(),
        trace_ctr: 0,
    };
    let _fast_stub_guard = FastStubCtxGuard::install(&mut fast_stub_ctx);
    let fast_stubs = &shared.fast_stubs;

    loop {
        let before = cpu.retired;
        let step_budget = if trace_hb {
            remaining.min(5_000_000)
        } else {
            remaining
        };
        let outcome = match interp.run_with_fast_stubs(
            lifter,
            cpu,
            &shared.mem,
            SENTINEL_RET_PC,
            stub_range,
            step_budget,
            |addr, gpr| {
                let kind = fast_stubs.lookup(addr);
                if kind == FastStubKind::None {
                    return false;
                }
                if shared.shutdown.load(Ordering::Relaxed) {
                    return false;
                }
                if tls_audit {
                    if kind == FastStubKind::PthreadGetSpecific {
                        AUDIT_GETSPECIFIC_FALLBACK.fetch_add(1, Ordering::Relaxed);
                        if gpr[0] >= tls_inline_keys as u64 {
                            AUDIT_GETSPECIFIC_OOB.fetch_add(1, Ordering::Relaxed);
                        }
                    } else if kind == FastStubKind::PthreadSelf {
                        AUDIT_SELF_FALLBACK.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some(ref mut prof) = profile {
                    let sym = kind.name();
                    if let Some(cnt) = prof.stub_counts.get_mut(sym) {
                        *cnt += 1;
                    } else {
                        prof.stub_counts.insert(sym.to_string(), 1);
                    }
                    *prof.stub_lr_counts.entry(gpr[30]).or_insert(0) += 1;
                }
                match kind {
                    FastStubKind::PthreadGetSpecific => {
                        let key = gpr[0];
                        gpr[0] = if !tls_row_ptr.is_null() && key < tls_inline_keys as u64 {
                            // SAFETY: `tls_row_ptr` points to `tls_inline_keys` contiguous
                            // `AtomicU64` slots alive for the lifetime of `shared.posix`.
                            unsafe { (*tls_row_ptr.add(key as usize)).load(Ordering::Acquire) }
                        } else {
                            shared.posix.fast_pthread_getspecific(key, tctx.tid)
                        };
                        true
                    }
                    FastStubKind::PthreadSelf => {
                        gpr[0] = tctx.tid;
                        true
                    }
                    FastStubKind::PthreadSetSpecific => {
                        shared
                            .posix
                            .fast_pthread_setspecific(gpr[0], tctx.tid, gpr[1]);
                        gpr[0] = 0;
                        true
                    }
                    FastStubKind::PthreadMutexLock => {
                        if shared.posix.fast_pthread_mutex_lock(gpr[0], tctx, gpr) {
                            gpr[0] = 0;
                            true
                        } else {
                            false
                        }
                    }
                    FastStubKind::PthreadMutexUnlock => {
                        shared.posix.fast_pthread_mutex_unlock(gpr[0], tctx);
                        gpr[0] = 0;
                        true
                    }
                    FastStubKind::PthreadMutexTryLock => {
                        gpr[0] = shared.posix.fast_pthread_mutex_trylock(gpr[0], tctx);
                        true
                    }
                    FastStubKind::Strlen => {
                        gpr[0] = shared.posix.fast_strlen(&shared.mem, gpr[0]);
                        true
                    }
                    FastStubKind::Memcmp => {
                        gpr[0] = shared.posix.fast_memcmp(
                            &shared.mem,
                            gpr[0],
                            gpr[1],
                            gpr[2] as usize,
                        );
                        true
                    }
                    FastStubKind::Memcpy | FastStubKind::Memmove => {
                        gpr[0] = shared.posix.fast_memcpy(
                            &shared.mem,
                            gpr[0],
                            gpr[1],
                            gpr[2] as usize,
                        );
                        true
                    }
                    FastStubKind::Strcmp => {
                        gpr[0] = shared.posix.fast_strcmp(&shared.mem, gpr[0], gpr[1]);
                        true
                    }
                    FastStubKind::Strncmp => {
                        gpr[0] = shared.posix.fast_strncmp(
                            &shared.mem,
                            gpr[0],
                            gpr[1],
                            gpr[2] as usize,
                        );
                        true
                    }
                    FastStubKind::Memset => {
                        gpr[0] = shared.posix.fast_memset(
                            &shared.mem,
                            gpr[0],
                            gpr[1] as u8,
                            gpr[2] as usize,
                        );
                        true
                    }
                    FastStubKind::Malloc => {
                        gpr[0] = shared.posix.fast_malloc(&shared.mem, tctx, gpr[0]);
                        true
                    }
                    FastStubKind::Free => {
                        gpr[0] = shared.posix.fast_free(&shared.mem, gpr[0]);
                        true
                    }
                    FastStubKind::Calloc => {
                        gpr[0] = shared.posix.fast_calloc(&shared.mem, tctx, gpr[0], gpr[1]);
                        true
                    }
                    FastStubKind::Realloc => {
                        gpr[0] = shared
                            .posix
                            .fast_realloc(&shared.mem, tctx, gpr[0], gpr[1]);
                        true
                    }
                    FastStubKind::None => false,
                }
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                eprintln!(
                    "[WIRE-ARM64] t={} FAULT: {e} | pc={:#x} (rel={:#x}) lr={:#x} (rel={:#x}) sp={:#x} x0={:#x} x1={:#x} x2={:#x} x19={:#x} x20={:#x}",
                    tctx.tid,
                    cpu.pc,
                    cpu.pc.wrapping_sub(shared.image.slide),
                    cpu.gpr[30],
                    cpu.gpr[30].wrapping_sub(shared.image.slide),
                    cpu.gpr[31],
                    cpu.gpr[0],
                    cpu.gpr[1],
                    cpu.gpr[2],
                    cpu.gpr[19],
                    cpu.gpr[20],
                );
                return Err(e);
            }
        };
        let used = cpu.retired.saturating_sub(before);
        remaining = remaining.saturating_sub(used);
        if trace_hb && cpu.retired >= next_hb {
            eprintln!(
                "[WIRE-HB] t={} retired={}M pc={:#x} (rel={:#x}) lr={:#x} (rel={:#x}) sp={:#x} rem={}M",
                tctx.tid,
                cpu.retired / 1_000_000,
                cpu.pc,
                cpu.pc.wrapping_sub(shared.image.slide),
                cpu.gpr[30],
                cpu.gpr[30].wrapping_sub(shared.image.slide),
                cpu.gpr[31],
                remaining / 1_000_000,
            );
            next_hb = cpu.retired.saturating_add(20_000_000);
        }
        if matches!(outcome, IrOutcome::Budget) && remaining > 0 {
            continue;
        }

        match outcome {
            IrOutcome::Returned(_) => {
                let val = if let Some(frame) = call_stack.pop() {
                    let v = read_return(
                        cpu,
                        &shared.mem,
                        frame.ret_kind,
                        frame.ret_size,
                        frame.sret_addr,
                    )?;
                    let total_retired = cpu.retired;
                    *cpu = frame.saved_cpu;
                    cpu.retired = total_retired;
                    v
                } else {
                    WireVal::u64(cpu.gpr[0])
                };
                *last_ret = Some(val);
                return Ok(VcpuStep::Outcome(Arm64Outcome::Returned(val)));
            }
            IrOutcome::Budget => {
                return Ok(VcpuStep::Outcome(Arm64Outcome::Budget));
            }
            IrOutcome::Safepoint(sig) => {
                let sig_to_handle = match tctx.safepoint.as_ref() {
                    Some(sp) => sp.take_pending_signal(),
                    None => sig,
                };
                if shared.shutdown.load(Ordering::Acquire) {
                    return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                }
                if sig_to_handle == 0 {
                    continue;
                }
                match deliver_guest_signal(
                    shared,
                    cpu,
                    interp,
                    lifter,
                    tctx,
                    call_stack,
                    last_ret,
                    &mut remaining,
                    &mut profile,
                    sig_to_handle,
                    None,
                    None,
                )? {
                    SignalDelivery::Handled | SignalDelivery::LongJmp => {}
                    SignalDelivery::Early(step) => return Ok(step),
                }
                continue;
            }
            IrOutcome::HostStub(addr) => {
                if shared.is_active_callback(addr) {
                    if let Some(ref mut prof) = profile {
                        *prof.callback_counts.entry(addr).or_insert(0) += 1;
                        *prof.callback_lr_counts.entry(cpu.gpr[30]).or_insert(0) += 1;
                    }
                    return Ok(VcpuStep::Outcome(Arm64Outcome::HostCallback(addr)));
                }
                let Some(symbol) = shared.image.import_stubs.get(&addr).map(String::as_str) else {
                    return Err(format!("call to unregistered stub address {addr:#x}"));
                };
                if let Some(ref mut prof) = profile {
                    if let Some(cnt) = prof.stub_counts.get_mut(symbol) {
                        *cnt += 1;
                    } else {
                        prof.stub_counts.insert(symbol.to_string(), 1);
                    }
                    *prof.stub_lr_counts.entry(cpu.gpr[30]).or_insert(0) += 1;
                }

                if wire_trace_unwind_enabled() {
                    let bucket = ((cpu.retired / 10_000_000_000) as usize).min(15);
                    match symbol {
                        "dladdr" => {
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.dladdr_calls += 1;
                            st.dladdr_buckets[bucket] += 1;
                            *st.dladdr_lrs.entry(cpu.gpr[30]).or_insert(0) += 1;
                            *st.dladdr_targets.entry(cpu.gpr[0]).or_insert(0) += 1;
                        }
                        "pthread_once" => {
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.pthread_once_calls += 1;
                            *st.pthread_once_lrs.entry(cpu.gpr[30]).or_insert(0) += 1;
                        }
                        "readlink" => {
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.readlink_calls += 1;
                            if st.readlink_samples.len() < 8 {
                                if let Some(p) = read_guest_ascii_ident(&shared.mem, cpu.gpr[0], 128) {
                                    st.readlink_samples.push(p);
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Multi-core thread lifecycle & cooperative GC signal stubs.
                match symbol {
                    "pthread_create" => {
                        let thread_out = cpu.gpr[0];
                        let start_routine = cpu.gpr[2];
                        let arg = cpu.gpr[3];
                        let init_mask = tctx
                            .safepoint
                            .as_ref()
                            .map(|sp| sp.signal_mask())
                            .unwrap_or(tctx.sigmask);
                        let ret = if start_routine == 0 {
                            shared.posix.profile().einval as u64
                        } else {
                            match shared.spawn_guest_thread(thread_out, start_routine, arg, init_mask) {
                                Ok(_) => 0,
                                Err(e) => {
                                    eprintln!("[WIRE-ARM64] pthread_create failed: {e}");
                                    shared.posix.profile().eagain as u64
                                }
                            }
                        };
                        cpu.gpr[0] = ret;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "pthread_exit" => {
                        return Ok(VcpuStep::ThreadExit(cpu.gpr[0]));
                    }
                    "pthread_join" => {
                        let target_tid = cpu.gpr[0];
                        let retval_out = cpu.gpr[1];
                        let Some(rec) = shared.get_thread(target_tid) else {
                            cpu.gpr[0] = POSIX_ESRCH;
                            cpu.pc = cpu.gpr[30];
                            continue;
                        };
                        if let Err(err_code) =
                            rec.begin_join(shared.posix.profile().einval as u64)
                        {
                            cpu.gpr[0] = err_code;
                            cpu.pc = cpu.gpr[30];
                            continue;
                        }
                        let mut jumped = false;
                        let mut ret_val = 0u64;
                        loop {
                            if let Some(v) = rec.wait_finish_step(
                                tctx.safepoint.as_deref(),
                                &cpu.gpr,
                                &shared.shutdown,
                            ) {
                                ret_val = v;
                                break;
                            }
                            match deliver_all_pending_signals(
                                shared,
                                cpu,
                                interp,
                                lifter,
                                tctx,
                                call_stack,
                                last_ret,
                                &mut remaining,
                                &mut profile,
                            )? {
                                SignalDelivery::Handled => {}
                                SignalDelivery::LongJmp => {
                                    jumped = true;
                                    break;
                                }
                                SignalDelivery::Early(step) => return Ok(step),
                            }
                        }
                        if jumped {
                            continue;
                        }
                        if shared.shutdown.load(Ordering::Acquire) {
                            return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                        }
                        shared.finish_join_guest_thread(target_tid, &rec, retval_out, ret_val);
                        cpu.gpr[0] = 0;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "pthread_detach" => {
                        let target_tid = cpu.gpr[0];
                        let ret = shared.detach_guest_thread(target_tid);
                        cpu.gpr[0] = ret;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "pthread_cond_wait" | "pthread_cond_timedwait" => {
                        let cond_addr = cpu.gpr[0];
                        let mtx_addr = cpu.gpr[1];
                        let ts_addr = cpu.gpr[2];
                        if shared.posix.active_thread_count() <= 1 {
                            cpu.gpr[0] = shared.posix.profile().etimedout as u64;
                            cpu.pc = cpu.gpr[30];
                            continue;
                        }
                        let deadline = if symbol == "pthread_cond_timedwait" {
                            Some(shared.posix.cond_abs_deadline(cond_addr, &shared.mem, ts_addr))
                        } else {
                            None
                        };
                        let (start_seq, saved_rec) =
                            shared.posix.cond_begin_wait(cond_addr, mtx_addr);
                        let mut jumped = false;
                        let mut timed_out = false;
                        loop {
                            match shared.posix.cond_wait_step(
                                cond_addr,
                                start_seq,
                                tctx.safepoint.as_deref(),
                                &cpu.gpr,
                                deadline,
                            ) {
                                CondWaitStep::Woken => {
                                    timed_out = false;
                                    break;
                                }
                                CondWaitStep::TimedOut => {
                                    timed_out = true;
                                    break;
                                }
                                CondWaitStep::SignalPending => {
                                    match deliver_all_pending_signals(
                                        shared,
                                        cpu,
                                        interp,
                                        lifter,
                                        tctx,
                                        call_stack,
                                        last_ret,
                                        &mut remaining,
                                        &mut profile,
                                    )? {
                                        SignalDelivery::Handled => {}
                                        SignalDelivery::LongJmp => {
                                            jumped = true;
                                            break;
                                        }
                                        SignalDelivery::Early(step) => return Ok(step),
                                    }
                                }
                            }
                        }
                        if jumped {
                            continue;
                        }
                        while !shared.posix.mutex_relock_step(
                            mtx_addr,
                            tctx.tid,
                            saved_rec,
                            tctx.safepoint.as_deref(),
                            &cpu.gpr,
                        ) {
                            match deliver_all_pending_signals(
                                shared,
                                cpu,
                                interp,
                                lifter,
                                tctx,
                                call_stack,
                                last_ret,
                                &mut remaining,
                                &mut profile,
                            )? {
                                SignalDelivery::Handled => {}
                                SignalDelivery::LongJmp => {
                                    jumped = true;
                                    break;
                                }
                                SignalDelivery::Early(step) => return Ok(step),
                            }
                        }
                        if jumped {
                            continue;
                        }
                        if shared.shutdown.load(Ordering::Acquire) {
                            return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                        }
                        cpu.gpr[0] = if timed_out {
                            shared.posix.profile().etimedout as u64
                        } else {
                            0
                        };
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "pthread_kill" => {
                        let target_tid = cpu.gpr[0];
                        let sig = cpu.gpr[1] as i32;
                        let max_sig = match shared.posix.profile().kind {
                            AbiProfileKind::AndroidBionic => 64,
                            AbiProfileKind::DarwinArm64 => 32,
                        };
                        let ret = if sig < 0 || sig > max_sig {
                            shared.posix.profile().einval as u64
                        } else if sig == 0 {
                            if shared.safepoints.is_live(target_tid) {
                                0
                            } else {
                                POSIX_ESRCH
                            }
                        } else if shared.safepoints.request_signal(target_tid, sig) {
                            0
                        } else {
                            POSIX_ESRCH
                        };
                        cpu.gpr[0] = ret;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "sigsuspend" | "sigsuspend64" => {
                        let mask_ptr = cpu.gpr[0];
                        let temp_mask = shared.posix.read_guest_sigset(&shared.mem, mask_ptr);
                        if let Some(sp) = tctx.safepoint.clone() {
                            match sp.park_in_sigsuspend_masked(
                                temp_mask,
                                &cpu.gpr,
                                &shared.shutdown,
                            ) {
                                SigSuspendWake::Shutdown => {
                                    return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                                }
                                SigSuspendWake::Resumed => {}
                                SigSuspendWake::Signal {
                                    sig,
                                    prev_mask,
                                    temp_mask: active_mask,
                                } => {
                                    match deliver_guest_signal(
                                        shared,
                                        cpu,
                                        interp,
                                        lifter,
                                        tctx,
                                        call_stack,
                                        last_ret,
                                        &mut remaining,
                                        &mut profile,
                                        sig,
                                        Some(active_mask),
                                        Some(prev_mask),
                                    )? {
                                        SignalDelivery::Handled => {}
                                        SignalDelivery::LongJmp => continue,
                                        SignalDelivery::Early(step) => return Ok(step),
                                    }
                                }
                            }
                        }
                        shared.posix.set_errno_for_thread(&shared.mem, tctx, POSIX_EINTR);
                        cpu.gpr[0] = u64::MAX;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "bsearch" => {
                        let key = cpu.gpr[0];
                        let base = cpu.gpr[1];
                        let nmemb = cpu.gpr[2];
                        let size = cpu.gpr[3];
                        let compar = cpu.gpr[4];
                        let bsearch_ret0 = cpu.retired;
                        let bsearch_lr = cpu.gpr[30];
                        let prev_last_ret = *last_ret;
                        let mut found: u64 = 0;
                        if key != 0 && base != 0 && nmemb > 0 && size > 0 && compar != 0 {
                            let mut lo = 0u64;
                            let mut hi = nmemb;
                            while lo < hi {
                                let mid = lo + (hi - lo) / 2;
                                let elem = base.wrapping_add(mid.wrapping_mul(size));
                                let before_cb = cpu.retired;
                                let saved = cpu.clone();
                                let sret = push_host_call_shared(
                                    shared.abi,
                                    cpu,
                                    &shared.mem,
                                    compar,
                                    SENTINEL_RET_PC,
                                    &[WireVal::ptr(key), WireVal::ptr(elem)],
                                    WireValKind::I64,
                                    8,
                                )?;
                                call_stack.push(CallFrame {
                                    saved_cpu: saved,
                                    ret_kind: WireValKind::I64,
                                    ret_size: 8,
                                    sret_addr: sret,
                                    signal_frame_sp: None,
                                });
                                let cmp_val = match run_vcpu_loop(
                                    shared,
                                    cpu,
                                    interp,
                                    lifter,
                                    tctx,
                                    call_stack,
                                    last_ret,
                                    remaining,
                                    profile.as_deref_mut(),
                                )? {
                                    VcpuStep::Outcome(Arm64Outcome::Returned(v)) => {
                                        v.as_u64() as i32
                                    }
                                    other => return Ok(other),
                                };
                                remaining = remaining
                                    .saturating_sub(cpu.retired.saturating_sub(before_cb));
                                if cmp_val == 0 {
                                    found = elem;
                                    break;
                                } else if cmp_val < 0 {
                                    hi = mid;
                                } else {
                                    lo = mid + 1;
                                }
                            }
                        }
                        *last_ret = prev_last_ret;
                        if wire_trace_unwind_enabled() {
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.bsearch_calls += 1;
                            st.bsearch_cb_insns += cpu.retired.saturating_sub(bsearch_ret0);
                            *st.bsearch_lrs.entry(bsearch_lr).or_insert(0) += 1;
                        }
                        cpu.gpr[0] = found;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "qsort" => {
                        let base = cpu.gpr[0];
                        let nmemb = cpu.gpr[1];
                        let size = cpu.gpr[2];
                        let compar = cpu.gpr[3];
                        let prev_last_ret = *last_ret;
                        if base != 0 && nmemb > 1 && size > 0 && size <= 4096 && compar != 0 {
                            let sz = size as usize;
                            let mut buf_a = vec![0u8; sz];
                            let mut buf_b = vec![0u8; sz];
                            let swap_elems = |mem: &GuestMemory,
                                              buf_a: &mut [u8],
                                              buf_b: &mut [u8],
                                              i: u64,
                                              j: u64| {
                                if i == j {
                                    return;
                                }
                                let pa = base.wrapping_add(i.wrapping_mul(size));
                                let pb = base.wrapping_add(j.wrapping_mul(size));
                                if mem.read_bytes(pa, buf_a).is_ok()
                                    && mem.read_bytes(pb, buf_b).is_ok()
                                {
                                    let _ = mem.write_bytes(pa, buf_b);
                                    let _ = mem.write_bytes(pb, buf_a);
                                }
                            };
                            let mut start = nmemb / 2;
                            let mut end = nmemb;
                            while end > 1 {
                                let mut root = if start > 0 {
                                    start -= 1;
                                    start
                                } else {
                                    end -= 1;
                                    swap_elems(&shared.mem, &mut buf_a, &mut buf_b, end, 0);
                                    0
                                };
                                loop {
                                    let child = root * 2 + 1;
                                    if child >= end {
                                        break;
                                    }
                                    let mut largest = child;
                                    if child + 1 < end {
                                        let pa = base.wrapping_add(child.wrapping_mul(size));
                                        let pb = base.wrapping_add((child + 1).wrapping_mul(size));
                                        let before_cb = cpu.retired;
                                        let saved = cpu.clone();
                                        let sret = push_host_call_shared(
                                            shared.abi,
                                            cpu,
                                            &shared.mem,
                                            compar,
                                            SENTINEL_RET_PC,
                                            &[WireVal::ptr(pa), WireVal::ptr(pb)],
                                            WireValKind::I64,
                                            8,
                                        )?;
                                        call_stack.push(CallFrame {
                                            saved_cpu: saved,
                                            ret_kind: WireValKind::I64,
                                            ret_size: 8,
                                            sret_addr: sret,
                                            signal_frame_sp: None,
                                        });
                                        let c = match run_vcpu_loop(
                                            shared,
                                            cpu,
                                            interp,
                                            lifter,
                                            tctx,
                                            call_stack,
                                            last_ret,
                                            remaining,
                                            profile.as_deref_mut(),
                                        )? {
                                            VcpuStep::Outcome(Arm64Outcome::Returned(v)) => {
                                                v.as_u64() as i32
                                            }
                                            other => return Ok(other),
                                        };
                                        remaining = remaining.saturating_sub(
                                            cpu.retired.saturating_sub(before_cb),
                                        );
                                        if c < 0 {
                                            largest = child + 1;
                                        }
                                    }
                                    let pa = base.wrapping_add(root.wrapping_mul(size));
                                    let pb = base.wrapping_add(largest.wrapping_mul(size));
                                    let before_cb = cpu.retired;
                                    let saved = cpu.clone();
                                    let sret = push_host_call_shared(
                                        shared.abi,
                                        cpu,
                                        &shared.mem,
                                        compar,
                                        SENTINEL_RET_PC,
                                        &[WireVal::ptr(pa), WireVal::ptr(pb)],
                                        WireValKind::I64,
                                        8,
                                    )?;
                                    call_stack.push(CallFrame {
                                        saved_cpu: saved,
                                        ret_kind: WireValKind::I64,
                                        ret_size: 8,
                                        sret_addr: sret,
                                        signal_frame_sp: None,
                                    });
                                    let c = match run_vcpu_loop(
                                        shared,
                                        cpu,
                                        interp,
                                        lifter,
                                        tctx,
                                        call_stack,
                                        last_ret,
                                        remaining,
                                        profile.as_deref_mut(),
                                    )? {
                                        VcpuStep::Outcome(Arm64Outcome::Returned(v)) => {
                                            v.as_u64() as i32
                                        }
                                        other => return Ok(other),
                                    };
                                    remaining = remaining
                                        .saturating_sub(cpu.retired.saturating_sub(before_cb));
                                    if c < 0 {
                                        swap_elems(
                                            &shared.mem,
                                            &mut buf_a,
                                            &mut buf_b,
                                            root,
                                            largest,
                                        );
                                        root = largest;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        *last_ret = prev_last_ret;
                        cpu.gpr[0] = 0;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "pthread_once" => {
                        let once_ctrl = cpu.gpr[0];
                        let init_fn = cpu.gpr[1];
                        let mut jumped = false;
                        if once_ctrl != 0 && init_fn != 0 {
                            loop {
                                match shared.posix.begin_once(
                                    once_ctrl,
                                    tctx.safepoint.as_deref(),
                                    &cpu.gpr,
                                ) {
                                    OnceAction::AlreadyDone => break,
                                    OnceAction::Interrupted => {
                                        match deliver_all_pending_signals(
                                            shared,
                                            cpu,
                                            interp,
                                            lifter,
                                            tctx,
                                            call_stack,
                                            last_ret,
                                            &mut remaining,
                                            &mut profile,
                                        )? {
                                            SignalDelivery::Handled => {}
                                            SignalDelivery::LongJmp => {
                                                jumped = true;
                                                break;
                                            }
                                            SignalDelivery::Early(step) => return Ok(step),
                                        }
                                    }
                                    OnceAction::RunInit => {
                                        let saved = cpu.clone();
                                        let prev_last_ret = *last_ret;
                                        let sret = push_host_call_shared(
                                            shared.abi,
                                            cpu,
                                            &shared.mem,
                                            init_fn,
                                            SENTINEL_RET_PC,
                                            &[],
                                            WireValKind::Void,
                                            0,
                                        )?;
                                        call_stack.push(CallFrame {
                                            saved_cpu: saved,
                                            ret_kind: WireValKind::Void,
                                            ret_size: 0,
                                            sret_addr: sret,
                                            signal_frame_sp: None,
                                        });
                                        match run_vcpu_loop(
                                            shared,
                                            cpu,
                                            interp,
                                            lifter,
                                            tctx,
                                            call_stack,
                                            last_ret,
                                            remaining,
                                            profile.as_deref_mut(),
                                        ) {
                                            Ok(VcpuStep::Outcome(Arm64Outcome::Returned(_))) => {
                                                shared.posix.finish_once(once_ctrl, &shared.mem);
                                                *last_ret = prev_last_ret;
                                                break;
                                            }
                                            Ok(other) => {
                                                shared.posix.abort_once(once_ctrl);
                                                return Ok(other);
                                            }
                                            Err(e) => {
                                                shared.posix.abort_once(once_ctrl);
                                                return Err(e);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if jumped {
                            continue;
                        }
                        cpu.gpr[0] = 0;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    "dl_iterate_phdr" if !shared.image.phdrs.is_empty() => {
                        let cb_fn = cpu.gpr[0];
                        let cb_data = cpu.gpr[1];
                        let dl_ret0 = cpu.retired;
                        let dl_lr = cpu.gpr[30];
                        if wire_trace_unwind_enabled() {
                            let bucket = ((dl_ret0 / 10_000_000_000) as usize).min(15);
                            let probed = probe_unwind_exception(&shared.mem, cpu, shared.image.slide);
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.dl_iterate_calls += 1;
                            st.dl_iterate_buckets[bucket] += 1;
                            *st.dl_iterate_lrs.entry(dl_lr).or_insert(0) += 1;
                            *st.dl_iterate_cbs.entry(cb_fn).or_insert(0) += 1;
                            if let Some((exc_addr, cls, msg, stack, raw_hdr)) = probed {
                                let is_new = exc_addr != st.last_exc_addr
                                    || dl_ret0.saturating_sub(st.last_exc_retired) > 500_000;
                                if is_new {
                                    if st.cur_throw_last_retired > st.cur_throw_start_retired {
                                        st.unwind_span_insns += st
                                            .cur_throw_last_retired
                                            .saturating_sub(st.cur_throw_start_retired);
                                    }
                                    st.cur_throw_start_retired = dl_ret0;
                                    st.cur_throw_last_retired = dl_ret0;
                                    st.last_exc_addr = exc_addr;
                                    st.last_exc_retired = dl_ret0;
                                    st.unique_throws += 1;
                                    st.exc_buckets[bucket] += 1;
                                    *st.exc_class_counts.entry(cls.clone()).or_insert(0) += 1;
                                    *st.exc_detail_counts
                                        .entry((cls.clone(), msg.clone()))
                                        .or_insert(0) += 1;
                                    *st.exc_stack_counts.entry(stack.clone()).or_insert(0) += 1;
                                    if st.exc_samples_printed < 10 {
                                        st.exc_samples_printed += 1;
                                        eprintln!(
                                            "[WIRE-TRACE-UNWIND][sample #{}] ret={}M class={} msg=\"{}\" {} stack={}",
                                            st.exc_samples_printed,
                                            dl_ret0 / 1_000_000,
                                            cls,
                                            msg,
                                            raw_hdr,
                                            stack,
                                        );
                                    }
                                } else {
                                    st.last_exc_retired = dl_ret0;
                                    st.cur_throw_last_retired = dl_ret0;
                                }
                            } else if st.dl_iterate_calls <= 5 {
                                // Fallback: print FP chain even when no C++ exception header is on stack
                                // (e.g. `_Unwind_Backtrace` or different unwind class).
                                let mut fp = cpu.gpr[29];
                                let mut frames = vec![format!("{:#x}", dl_lr.wrapping_sub(shared.image.slide))];
                                for _ in 0..16 {
                                    if fp < 0x10000 || (fp & 7) != 0 {
                                        break;
                                    }
                                    let Ok(next_fp) = shared.mem.read_u64(fp) else { break };
                                    let Ok(lr) = shared.mem.read_u64(fp.wrapping_add(8)) else { break };
                                    if lr != 0 {
                                        frames.push(format!("{:#x}", lr.wrapping_sub(shared.image.slide)));
                                    }
                                    if next_fp <= fp || next_fp.wrapping_sub(fp) > 0x100000 {
                                        break;
                                    }
                                    fp = next_fp;
                                }
                                eprintln!(
                                    "[WIRE-TRACE-UNWIND][no-hdr #{}] ret={}M cb={:#x} stack={}",
                                    st.dl_iterate_calls,
                                    dl_ret0 / 1_000_000,
                                    cb_fn.wrapping_sub(shared.image.slide),
                                    frames.join(" <- "),
                                );
                            }
                        }
                        let mut cb_ret: u64 = 0;
                        if cb_fn != 0 {
                            if let Some(info_addr) = shared.get_or_init_dl_phdr_info() {
                                let saved = cpu.clone();
                                let prev_last_ret = *last_ret;
                                let sret = push_host_call_shared(
                                    shared.abi,
                                    cpu,
                                    &shared.mem,
                                    cb_fn,
                                    SENTINEL_RET_PC,
                                    &[
                                        WireVal::ptr(info_addr),
                                        WireVal::u64(32),
                                        WireVal::ptr(cb_data),
                                    ],
                                    WireValKind::I64,
                                    8,
                                )?;
                                call_stack.push(CallFrame {
                                    saved_cpu: saved,
                                    ret_kind: WireValKind::I64,
                                    ret_size: 8,
                                    sret_addr: sret,
                                    signal_frame_sp: None,
                                });
                                match run_vcpu_loop(
                                    shared,
                                    cpu,
                                    interp,
                                    lifter,
                                    tctx,
                                    call_stack,
                                    last_ret,
                                    remaining,
                                    profile.as_deref_mut(),
                                )? {
                                    VcpuStep::Outcome(Arm64Outcome::Returned(v)) => {
                                        cb_ret = v.as_u64()
                                    }
                                    other => return Ok(other),
                                }
                                *last_ret = prev_last_ret;
                            }
                        }
                        if wire_trace_unwind_enabled() {
                            let mut st = unwind_trace_state()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            st.dl_iterate_cb_insns += cpu.retired.saturating_sub(dl_ret0);
                        }
                        cpu.gpr[0] = cb_ret;
                        cpu.pc = cpu.gpr[30];
                        continue;
                    }
                    _ => {}
                }

                match shared.posix.dispatch_stub_for_thread(
                    symbol,
                    cpu,
                    &shared.mem,
                    &shared.image,
                    tctx,
                ) {
                    StubResult::Return(v) => {
                        if shared.shutdown.load(Ordering::Acquire) {
                            return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                        }
                        cpu.gpr[0] = v;
                        cpu.pc = cpu.gpr[30];
                        if matches!(symbol, "longjmp" | "_longjmp" | "siglongjmp") {
                            if let Some(sig_sp) =
                                call_stack.last().and_then(|f| f.signal_frame_sp)
                            {
                                if cpu.gpr[31] > sig_sp {
                                    call_stack.pop();
                                    return Ok(VcpuStep::LongJmp);
                                }
                            }
                        }
                    }
                    StubResult::ReturnF64(f) => {
                        cpu.vec[0] = f.to_bits() as u128;
                        cpu.pc = cpu.gpr[30];
                    }
                    StubResult::Interrupted => {
                        if shared.shutdown.load(Ordering::Acquire) {
                            return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                        }
                        // Deliver pending cooperative signal(s) while `cpu.pc` remains at
                        // the stub address so the blocking POSIX call automatically restarts.
                        match deliver_all_pending_signals(
                            shared,
                            cpu,
                            interp,
                            lifter,
                            tctx,
                            call_stack,
                            last_ret,
                            &mut remaining,
                            &mut profile,
                        )? {
                            SignalDelivery::Handled | SignalDelivery::LongJmp => {}
                            SignalDelivery::Early(step) => return Ok(step),
                        }
                        continue;
                    }
                    StubResult::InterruptedEintr => {
                        if shared.shutdown.load(Ordering::Acquire) {
                            return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                        }
                        // Deliver pending cooperative signal(s) while original guest GPRs
                        // are still intact, then return -1 with `errno = EINTR`.
                        match deliver_all_pending_signals(
                            shared,
                            cpu,
                            interp,
                            lifter,
                            tctx,
                            call_stack,
                            last_ret,
                            &mut remaining,
                            &mut profile,
                        )? {
                            SignalDelivery::Handled => {}
                            SignalDelivery::LongJmp => continue,
                            SignalDelivery::Early(step) => return Ok(step),
                        }
                        shared.posix.set_errno_for_thread(&shared.mem, tctx, POSIX_EINTR);
                        cpu.gpr[0] = u64::MAX;
                        cpu.pc = cpu.gpr[30];
                    }
                    StubResult::Exit(code) => {
                        return Ok(VcpuStep::Outcome(Arm64Outcome::Exited(code)));
                    }
                    StubResult::Unhandled(name) => {
                        eprintln!(
                            "[WIRE-ARM64] t={} unhandled stub '{name}' at {addr:#x} (caller lr={:#x})",
                            tctx.tid, cpu.gpr[30]
                        );
                        return Err(format!(
                            "unhandled POSIX import stub '{name}' at {addr:#x}"
                        ));
                    }
                }
                if remaining == 0 {
                    return Ok(VcpuStep::Outcome(Arm64Outcome::Budget));
                }
            }
            IrOutcome::Syscall(imm) => {
                return Err(format!(
                    "unhandled guest syscall {imm:#x} at pc={:#x}",
                    cpu.pc
                ));
            }
            IrOutcome::Trap(code, pc) => {
                eprintln!(
                    "[WIRE-ARM64] t={} TRAP opcode={code:#010x} pc={pc:#x} (rel={:#x}) lr={:#x}",
                    tctx.tid,
                    pc.wrapping_sub(shared.image.slide),
                    cpu.gpr[30]
                );
                return Err(format!(
                    "guest trap/unsupported AArch64 opcode {code:#010x} at pc={pc:#x}"
                ));
            }
        }
    }
}

/// Deliver a single cooperative guest signal by laying out an ABI-accurate AArch64
/// `ucontext_t` + `siginfo_t` on the guest stack, masking `sa_mask | bit(sig)`,
/// running the registered guest signal handler to completion, and restoring both
/// `cpu` and the previous signal mask.
#[allow(clippy::too_many_arguments)]
fn deliver_guest_signal(
    shared: &Arc<SharedProcessState>,
    cpu: &mut IrCpuState,
    interp: &mut IrInterpreter,
    lifter: &mut Arm64Lifter,
    tctx: &mut ThreadExecContext,
    call_stack: &mut Vec<CallFrame>,
    last_ret: &mut Option<WireVal>,
    remaining: &mut u64,
    profile: &mut Option<&mut Arm64Profile>,
    sig: i32,
    base_mask_override: Option<u64>,
    restore_mask_override: Option<u64>,
) -> Result<SignalDelivery, String> {
    if shared.shutdown.load(Ordering::Acquire) {
        return Ok(SignalDelivery::Early(VcpuStep::Outcome(Arm64Outcome::Exited(0))));
    }
    let action = shared.posix.signal_action(sig);
    let Some(handler_addr) = action.callable_handler() else {
        if let Some(rm) = restore_mask_override {
            if let Some(ref sp) = tctx.safepoint {
                sp.set_signal_mask(rm);
            } else {
                tctx.sigmask = rm;
            }
        }
        return Ok(SignalDelivery::Handled);
    };

    if let Some(ref sp) = tctx.safepoint {
        sp.snapshot_regs(&cpu.gpr);
    }

    let cur_mask = tctx
        .safepoint
        .as_ref()
        .map(|sp| sp.signal_mask())
        .unwrap_or(tctx.sigmask);
    let base_mask = base_mask_override.unwrap_or(cur_mask);
    let restore_mask = restore_mask_override.unwrap_or(cur_mask);
    let mut handler_mask = base_mask | action.mask;
    if !action.is_nodefer(shared.posix.profile().kind) {
        if let Some(bit) = signal_bit(sig) {
            handler_mask |= bit;
        }
    }
    if let Some(ref sp) = tctx.safepoint {
        sp.set_signal_mask(handler_mask);
    } else {
        tctx.sigmask = handler_mask;
    }

    let mut saved_cpu = cpu.clone();
    // ARM64 hardware clears the local exclusive monitor on exception entry/return.
    saved_cpu.exclusive_addr = None;
    cpu.exclusive_addr = None;
    let prev_last_ret = *last_ret;

    let uctx_sp = (cpu.gpr[31] & !15).saturating_sub(GUEST_UCONTEXT_FRAME_BYTES);
    let info_sp = uctx_sp.saturating_sub(GUEST_SIGINFO_FRAME_BYTES);
    let _ = write_guest_ucontext(
        shared.posix.profile().kind,
        &shared.mem,
        uctx_sp,
        &saved_cpu,
        tctx.stack_base,
        tctx.stack_size,
        base_mask,
    );
    let _ = write_guest_siginfo(&shared.mem, info_sp, sig);
    cpu.gpr[31] = info_sp;

    let before_sig = cpu.retired;
    let _ = push_host_call_shared(
        shared.abi,
        cpu,
        &shared.mem,
        handler_addr,
        SENTINEL_RET_PC,
        &[
            WireVal::i64(sig as i64),
            WireVal::ptr(info_sp),
            WireVal::ptr(uctx_sp),
        ],
        WireValKind::Void,
        0,
    )?;
    call_stack.push(CallFrame {
        saved_cpu: saved_cpu.clone(),
        ret_kind: WireValKind::Void,
        ret_size: 0,
        sret_addr: None,
        signal_frame_sp: Some(info_sp),
    });

    let sig_res = loop {
        match run_vcpu_loop(
            shared,
            cpu,
            interp,
            lifter,
            tctx,
            call_stack,
            last_ret,
            10_000_000,
            profile.as_deref_mut(),
        ) {
            Ok(VcpuStep::Outcome(Arm64Outcome::Budget)) => {
                if shared.shutdown.load(Ordering::Acquire) {
                    break Ok(VcpuStep::Outcome(Arm64Outcome::Exited(0)));
                }
                continue;
            }
            other => break other,
        }
    };

    let total_retired = cpu.retired;
    *remaining = remaining.saturating_sub(total_retired.saturating_sub(before_sig));
    *last_ret = prev_last_ret;

    // If the signal handler jumped out via `siglongjmp`/`longjmp`, preserve the restored
    // CPU state and restored signal mask, and keep unwinding if an outer signal frame
    // also sits below the target `sp`.
    if matches!(sig_res, Ok(VcpuStep::LongJmp)) {
        if let Some(outer_sig_sp) = call_stack.last().and_then(|f| f.signal_frame_sp) {
            if cpu.gpr[31] > outer_sig_sp {
                call_stack.pop();
                return Ok(SignalDelivery::Early(VcpuStep::LongJmp));
            }
        }
        return Ok(SignalDelivery::LongJmp);
    }

    if let Some(ref sp) = tctx.safepoint {
        sp.set_signal_mask(restore_mask);
    } else {
        tctx.sigmask = restore_mask;
    }
    *cpu = saved_cpu;
    cpu.retired = total_retired;

    match sig_res {
        Ok(VcpuStep::Outcome(Arm64Outcome::Returned(_))) => Ok(SignalDelivery::Handled),
        Ok(other) => Ok(SignalDelivery::Early(other)),
        Err(e) => Err(e),
    }
}

/// Drain and deliver every currently unmasked pending signal on this vCPU.
#[allow(clippy::too_many_arguments)]
fn deliver_all_pending_signals(
    shared: &Arc<SharedProcessState>,
    cpu: &mut IrCpuState,
    interp: &mut IrInterpreter,
    lifter: &mut Arm64Lifter,
    tctx: &mut ThreadExecContext,
    call_stack: &mut Vec<CallFrame>,
    last_ret: &mut Option<WireVal>,
    remaining: &mut u64,
    profile: &mut Option<&mut Arm64Profile>,
) -> Result<SignalDelivery, String> {
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return Ok(SignalDelivery::Early(VcpuStep::Outcome(Arm64Outcome::Exited(0))));
        }
        let sig = tctx
            .safepoint
            .as_ref()
            .map(|sp| sp.take_pending_signal())
            .unwrap_or(0);
        if sig == 0 {
            return Ok(SignalDelivery::Handled);
        }
        match deliver_guest_signal(
            shared,
            cpu,
            interp,
            lifter,
            tctx,
            call_stack,
            last_ret,
            remaining,
            profile,
            sig,
            None,
            None,
        )? {
            SignalDelivery::Handled => {}
            SignalDelivery::LongJmp => return Ok(SignalDelivery::LongJmp),
            SignalDelivery::Early(step) => return Ok(SignalDelivery::Early(step)),
        }
    }
}

/// Shared-memory variant of `arm64::abi::push_host_call` taking `&GuestMemory`
/// so multiple guest vCPU threads can invoke nested guest calls concurrently.
#[allow(clippy::too_many_arguments)]
fn push_host_call_shared(
    abi: Arm64AbiKind,
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    target: u64,
    ret_pc: u64,
    args: &[WireVal],
    ret_kind: WireValKind,
    ret_size: u32,
) -> Result<Option<u64>, String> {
    let old_sp = cpu.gpr[31] & !15;
    let (sret_addr, sret_base) = if ret_kind == WireValKind::StructIndirect {
        let sret_bytes = align_up(ret_size.max(1) as u64, 16);
        let addr = old_sp
            .checked_sub(sret_bytes)
            .ok_or_else(|| "guest stack underflow allocating sret buffer".to_string())?;
        let zeros = vec![0u8; sret_bytes as usize];
        mem.write_bytes(addr, &zeros)?;
        (Some(addr), addr)
    } else {
        (None, old_sp)
    };

    // Plan slots (mirrors `arm64::abi::plan_args`).
    enum Slot {
        Skip,
        Gpr(usize),
        Fpr(usize),
        Hfa(usize, usize),
        Stack(u64),
    }
    let mut gp = 0usize;
    let mut fp = 0usize;
    let mut sp_off = 0u64;
    let mut slots = Vec::with_capacity(args.len());
    for val in args {
        let kind = val.val_kind();
        let slot = match kind {
            WireValKind::Void => Slot::Skip,
            WireValKind::I64 | WireValKind::U64 | WireValKind::Ptr | WireValKind::StructIndirect => {
                if gp < 8 {
                    let s = Slot::Gpr(gp);
                    gp += 1;
                    s
                } else {
                    let (sz, al) = match (abi, kind, val.size) {
                        (Arm64AbiKind::DarwinArm64, WireValKind::I64 | WireValKind::U64, 1) => {
                            (1u64, 1u64)
                        }
                        (Arm64AbiKind::DarwinArm64, WireValKind::I64 | WireValKind::U64, 2) => {
                            (2u64, 2u64)
                        }
                        (Arm64AbiKind::DarwinArm64, WireValKind::I64 | WireValKind::U64, 4) => {
                            (4u64, 4u64)
                        }
                        _ => (8u64, 8u64),
                    };
                    sp_off = align_up(sp_off, al);
                    let off = sp_off;
                    sp_off += sz;
                    Slot::Stack(off)
                }
            }
            WireValKind::F32 | WireValKind::F64 => {
                if fp < 8 {
                    let s = Slot::Fpr(fp);
                    fp += 1;
                    s
                } else {
                    let (sz, al) = match (abi, kind) {
                        (Arm64AbiKind::DarwinArm64, WireValKind::F32) => (4u64, 4u64),
                        _ => (8u64, 8u64),
                    };
                    sp_off = align_up(sp_off, al);
                    let off = sp_off;
                    sp_off += sz;
                    Slot::Stack(off)
                }
            }
            WireValKind::Vec2 => {
                if fp + 2 <= 8 {
                    let s = Slot::Hfa(fp, 2);
                    fp += 2;
                    s
                } else {
                    fp = 8;
                    sp_off = align_up(sp_off, 8);
                    let off = sp_off;
                    sp_off += 8;
                    Slot::Stack(off)
                }
            }
            WireValKind::Vec3 => {
                if fp + 3 <= 8 {
                    let s = Slot::Hfa(fp, 3);
                    fp += 3;
                    s
                } else {
                    fp = 8;
                    sp_off = align_up(sp_off, 8);
                    let off = sp_off;
                    sp_off += match abi {
                        Arm64AbiKind::Aapcs64 => 16,
                        Arm64AbiKind::DarwinArm64 => 12,
                    };
                    Slot::Stack(off)
                }
            }
            WireValKind::Vec4 => {
                if fp + 4 <= 8 {
                    let s = Slot::Hfa(fp, 4);
                    fp += 4;
                    s
                } else {
                    fp = 8;
                    sp_off = align_up(sp_off, 8);
                    let off = sp_off;
                    sp_off += 16;
                    Slot::Stack(off)
                }
            }
        };
        slots.push(slot);
    }

    let stack_frame = align_up(sp_off, 16);
    let new_sp = sret_base
        .checked_sub(stack_frame)
        .ok_or_else(|| "guest stack underflow allocating call arguments".to_string())?;

    for r in 0..8 {
        cpu.gpr[r] = 0;
        cpu.vec[r] = 0;
    }
    cpu.gpr[8] = sret_addr.unwrap_or(0);

    for (val, slot) in args.iter().zip(slots.iter()) {
        let kind = val.val_kind();
        match *slot {
            Slot::Skip => {}
            Slot::Gpr(r) => cpu.gpr[r] = val.lo,
            Slot::Fpr(v) => {
                cpu.vec[v] = match kind {
                    WireValKind::F32 => (val.lo & 0xFFFF_FFFF) as u128,
                    _ => val.lo as u128,
                };
            }
            Slot::Hfa(start, lanes) => {
                for lane in 0..lanes {
                    cpu.vec[start + lane] = extract_lane_bits(val, lane) as u128;
                }
            }
            Slot::Stack(off) => {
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

pub fn write_callback_ret_state(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    ret_kind: WireValKind,
    ret_size: u32,
    sret_addr: Option<u64>,
    val: &WireVal,
) -> Result<(), String> {
    write_callback_ret_shared(cpu, mem, ret_kind, ret_size, sret_addr, val)
}

fn write_callback_ret_shared(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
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
                .ok_or_else(|| {
                    "missing sret address for StructIndirect callback return".to_string()
                })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_process(code: &[u32], abi: Arm64AbiKind) -> Arm64Process {
        Arm64Process::from_synthetic(code, abi, &[]).unwrap().0
    }

    #[test]
    fn execute_add_and_fp_end_to_end() {
        let mut proc = make_synthetic_process(&[0x8B01_0000, 0xD65F_03C0], Arm64AbiKind::DarwinArm64);
        let entry = proc.find_export("entry").unwrap();
        let sret = proc
            .push_host_call_v2(
                entry,
                &[WireVal::i64(19), WireVal::i64(23)],
                WireValKind::I64,
                8,
            )
            .unwrap();
        assert_eq!(sret, None);
        let out = proc.run_step(1000).unwrap();
        assert_eq!(out, Arm64Outcome::Returned(WireVal::i64(42)));
        assert_eq!(
            proc.read_host_call_ret(WireValKind::I64, 8, sret).unwrap(),
            WireVal::i64(42)
        );
        assert!(proc.retired_instructions() >= 2);
    }

    #[test]
    fn execute_host_callback_with_reentrant_call() {
        let code = [
            0xA9BF_7BFD,
            0xAA00_03E8,
            0xAA01_03E0,
            0xD63F_0100,
            0xA8C1_7BFD,
            0xD65F_03C0,
            0x9101_9000,
            0xD65F_03C0,
        ];
        let mut proc = make_synthetic_process(&code, Arm64AbiKind::Aapcs64);
        let entry = proc.find_export("entry").unwrap();
        let helper = entry + 24;
        let cb = proc.register_host_callback().unwrap();

        proc.push_host_call_v2(
            entry,
            &[WireVal::ptr(cb), WireVal::i64(7)],
            WireValKind::I64,
            8,
        )
        .unwrap();

        assert_eq!(proc.run_step(1000).unwrap(), Arm64Outcome::HostCallback(cb));
        let sig = WireSig::new(WireValKind::I64, 8, vec![(WireValKind::I64, 8)]);
        let (cb_args, cb_sret) = proc.extract_callback_args(&sig).unwrap();
        assert_eq!(cb_args, vec![WireVal::i64(7)]);

        proc.push_host_call_v2(helper, &[cb_args[0]], WireValKind::I64, 8)
            .unwrap();
        assert_eq!(
            proc.run_step(1000).unwrap(),
            Arm64Outcome::Returned(WireVal::i64(107))
        );

        proc.write_callback_ret(WireValKind::I64, 8, cb_sret, &WireVal::i64(214))
            .unwrap();
        assert_eq!(
            proc.run_step(1000).unwrap(),
            Arm64Outcome::Returned(WireVal::i64(214))
        );
        assert!(proc.unregister_host_callback(cb));
    }

    #[test]
    fn jit_fast_tls_pthread_getspecific_and_self() {
        let imports = ["pthread_setspecific", "pthread_getspecific", "pthread_self"];
        // Code layout (entry at +0, uses ELF64-style absolute PLT thunks because
        // IMPORT_STUB_BASE is outside BL's +/-128 MiB reach from code_base):
        //   entry_set_get (+0x00): calls set(key, val), then get(key), returns result.
        //   entry_self    (+0x24): calls pthread_self(), returns tid.
        //   entry_blr     (+0x34): calls blr x1 with x0 preserved.
        //   plt_set       (+0x44): ldr x16, #8; br x16; .quad set_addr
        //   plt_get       (+0x54): ldr x16, #8; br x16; .quad get_addr
        //   plt_self      (+0x64): ldr x16, #8; br x16; .quad self_addr
        let bl = |from: u64, to: u64| -> u32 {
            let diff = (to as i64 - from as i64) >> 2;
            assert!((-(1 << 25)..(1 << 25)).contains(&diff));
            0x9400_0000 | ((diff as u32) & 0x03FF_FFFF)
        };
        let mut code = vec![
            // entry_set_get (0x00)
            0xA9BF_7BFD, // 0x00: stp x29, x30, [sp, #-16]!
            0xAA00_03F3, // 0x04: mov x19, x0
            0xD503_201F, // 0x08: bl plt_set
            0xAA13_03E0, // 0x0C: mov x0, x19
            0xD503_201F, // 0x10: bl plt_get
            0xA8C1_7BFD, // 0x14: ldp x29, x30, [sp], #16
            0xD65F_03C0, // 0x18: ret
            // entry_self (0x1C)
            0xA9BF_7BFD, // 0x1C: stp x29, x30, [sp, #-16]!
            0xD503_201F, // 0x20: bl plt_self
            0xA8C1_7BFD, // 0x24: ldp x29, x30, [sp], #16
            0xD65F_03C0, // 0x28: ret
            // entry_blr (0x2C)
            0xA9BF_7BFD, // 0x2C: stp x29, x30, [sp, #-16]!
            0xD63F_0020, // 0x30: blr x1
            0xA8C1_7BFD, // 0x34: ldp x29, x30, [sp], #16
            0xD65F_03C0, // 0x38: ret
            0xD503_201F, // 0x3C: align pad
            // plt_set (0x40)
            0x5800_0050, // 0x40: ldr x16, #8
            0xD61F_0200, // 0x44: br x16
            0x0000_0000, // 0x48: set_addr lo
            0x0000_0000, // 0x4C: set_addr hi
            // plt_get (0x50)
            0x5800_0050, // 0x50: ldr x16, #8
            0xD61F_0200, // 0x54: br x16
            0x0000_0000, // 0x58: get_addr lo
            0x0000_0000, // 0x5C: get_addr hi
            // plt_self (0x60)
            0x5800_0050, // 0x60: ldr x16, #8
            0xD61F_0200, // 0x64: br x16
            0x0000_0000, // 0x68: self_addr lo
            0x0000_0000, // 0x6C: self_addr hi
        ];
        let (mut proc, code_base, stub_addrs) =
            Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &imports).unwrap();
        let set_addr = stub_addrs["pthread_setspecific"];
        let get_addr = stub_addrs["pthread_getspecific"];
        let self_addr = stub_addrs["pthread_self"];
        code[2] = bl(code_base + 0x08, code_base + 0x40);
        code[4] = bl(code_base + 0x10, code_base + 0x50);
        code[8] = bl(code_base + 0x20, code_base + 0x60);
        code[18] = set_addr as u32;
        code[19] = (set_addr >> 32) as u32;
        code[22] = get_addr as u32;
        code[23] = (get_addr >> 32) as u32;
        code[26] = self_addr as u32;
        code[27] = (self_addr >> 32) as u32;
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        proc.shared.mem.write_bytes_force(code_base, &bytes).unwrap();
        proc.set_jit_enabled(true);

        let entry_set_get = code_base;
        let entry_self = code_base + 0x1C;
        let entry_blr = code_base + 0x2C;

        // 1. Fast hit: key < 128 via ELF-style PLT thunk
        proc.push_host_call_v2(
            entry_set_get,
            &[WireVal::u64(7), WireVal::u64(0x1234_5678_9ABC_DEF0)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(10_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(0x1234_5678_9ABC_DEF0))
        );

        // 2. Overflow key >= 128 falls back cleanly to Rust stub
        proc.push_host_call_v2(
            entry_set_get,
            &[WireVal::u64(130), WireVal::u64(0xDEAD_BEEF_CAFE_BABE)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(10_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(0xDEAD_BEEF_CAFE_BABE))
        );

        // 3. Indirect BLR call to pthread_getspecific (PLT-style dispatch)
        proc.push_host_call_v2(
            entry_blr,
            &[WireVal::u64(7), WireVal::u64(get_addr)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(10_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(0x1234_5678_9ABC_DEF0))
        );

        // 4. pthread_self fast stub (main thread tid == 1)
        proc.push_host_call_v2(entry_self, &[], WireValKind::U64, 8)
            .unwrap();
        assert_eq!(
            proc.run_step(10_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(1))
        );

        // 5. Indirect BLR call to pthread_self
        proc.push_host_call_v2(
            entry_blr,
            &[WireVal::u64(0), WireVal::u64(self_addr)],
            WireValKind::U64,
            8,
        )
        .unwrap();
        assert_eq!(
            proc.run_step(10_000).unwrap(),
            Arm64Outcome::Returned(WireVal::u64(1))
        );
    }

    #[test]
    fn fast_stubs_nojit_and_jit_full_coverage() {
        let imports = [
            "pthread_setspecific",
            "pthread_getspecific",
            "pthread_self",
            "pthread_mutex_lock",
            "pthread_mutex_unlock",
            "pthread_mutex_trylock",
            "malloc",
            "calloc",
            "realloc",
            "free",
            "memset",
            "memcpy",
            "memmove",
            "memcmp",
            "strlen",
            "strcmp",
            "strncmp",
        ];
        // Generic trampoline: `call3(x0, x1, x2, fn_ptr_in_x3)` -> `blr x3; ret`
        let code = vec![
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0060, // blr x3
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ];
        for enable_jit in [false, true] {
            let (mut proc, entry, stubs) =
                Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &imports).unwrap();
            proc.set_jit_enabled(enable_jit);

            let call3 = |proc: &mut Arm64Process, name: &str, a0: u64, a1: u64, a2: u64| -> u64 {
                proc.push_host_call_v2(
                    entry,
                    &[
                        WireVal::u64(a0),
                        WireVal::u64(a1),
                        WireVal::u64(a2),
                        WireVal::u64(stubs[name]),
                    ],
                    WireValKind::U64,
                    8,
                )
                .unwrap();
                match proc.run_step(10_000).unwrap() {
                    Arm64Outcome::Returned(v) => v.as_u64(),
                    other => panic!("unexpected outcome for {name} (jit={enable_jit}): {other:?}"),
                }
            };

            // TLS inline (<128) + overflow (>=128) + pthread_self
            assert_eq!(call3(&mut proc, "pthread_self", 0, 0, 0), 1);
            assert_eq!(call3(&mut proc, "pthread_setspecific", 5, 0xCAFE_1234, 0), 0);
            assert_eq!(call3(&mut proc, "pthread_getspecific", 5, 0, 0), 0xCAFE_1234);
            assert_eq!(call3(&mut proc, "pthread_setspecific", 140, 0xBEEF_5678, 0), 0);
            assert_eq!(call3(&mut proc, "pthread_getspecific", 140, 0, 0), 0xBEEF_5678);

            // Mutex lock / trylock / unlock
            let mtx = proc.alloc_guest(64).unwrap();
            assert_eq!(call3(&mut proc, "pthread_mutex_lock", mtx, 0, 0), 0);
            assert_ne!(call3(&mut proc, "pthread_mutex_trylock", mtx, 0, 0), 0);
            assert_eq!(call3(&mut proc, "pthread_mutex_unlock", mtx, 0, 0), 0);
            assert_eq!(call3(&mut proc, "pthread_mutex_trylock", mtx, 0, 0), 0);
            assert_eq!(call3(&mut proc, "pthread_mutex_unlock", mtx, 0, 0), 0);

            // Allocator + memset + memcpy + memmove + memcmp + strlen + strcmp + strncmp
            let b1 = call3(&mut proc, "calloc", 1, 32, 0);
            assert_ne!(b1, 0);
            assert_eq!(call3(&mut proc, "memset", b1, b'x' as u64, 8), b1);
            let b2 = call3(&mut proc, "malloc", 32, 0, 0);
            assert_ne!(b2, 0);
            assert_eq!(call3(&mut proc, "memcpy", b2, b1, 9), b2);
            assert_eq!(call3(&mut proc, "memcmp", b1, b2, 9), 0);
            assert_eq!(call3(&mut proc, "strlen", b2, 0, 0), 8);
            assert_eq!(call3(&mut proc, "strcmp", b1, b2, 0), 0);

            proc.write_guest(b1, b"abcdef\0").unwrap();
            assert_eq!(call3(&mut proc, "memmove", b1 + 1, b1, 4), b1 + 1);
            let mut got = [0u8; 6];
            proc.read_guest(b1, &mut got).unwrap();
            assert_eq!(&got, b"aabcdf");

            proc.write_guest(b2, b"aabczz\0").unwrap();
            assert_eq!(call3(&mut proc, "strncmp", b1, b2, 4), 0);
            assert_eq!(call3(&mut proc, "strcmp", b1, b2, 0), u64::MAX);

            let b3 = call3(&mut proc, "realloc", b2, 64, 0);
            assert_ne!(b3, 0);
            assert_eq!(call3(&mut proc, "strlen", b3, 0, 0), 6);
            assert_eq!(call3(&mut proc, "free", b1, 0, 0), 0);
            assert_eq!(call3(&mut proc, "free", b3, 0, 0), 0);
            proc.free_guest(mtx).unwrap();
        }
    }

    #[test]
    fn dl_iterate_phdr_caches_static_guest_info_buffer() {
        use crate::loader::LoadedPhdr;
        // entry (+0x00): calls dl_iterate_phdr(x0=cb, x1=data) via x2 stub addr
        // cb    (+0x10): stores info_addr (x0) and size (x1) into [x2+0], [x2+8], returns 77
        let code = vec![
            // entry (+0x00)
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0040, // blr x2
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
            // cb (+0x10): x0=info_addr, x1=size, x2=data
            0xF900_0040, // str x0, [x2, #0]
            0xF900_0441, // str x1, [x2, #8]
            0xD280_09A0, // mov x0, #77
            0xD65F_03C0, // ret
        ];
        let (mut proc, code_base, stubs) =
            Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &["dl_iterate_phdr"])
                .unwrap();
        // Attach synthetic phdrs to the loaded image inside `shared`.
        let mut img = (*proc.shared.image).clone();
        img.slide = 0x0010_0000;
        img.phdrs = vec![
            LoadedPhdr {
                p_type: 1, // PT_LOAD
                p_flags: 5,
                p_offset: 0,
                p_vaddr: 0x1000,
                p_paddr: 0x1000,
                p_filesz: 0x2000,
                p_memsz: 0x3000,
                p_align: 0x1000,
            },
            LoadedPhdr {
                p_type: 7, // PT_TLS
                p_flags: 4,
                p_offset: 0x4000,
                p_vaddr: 0x5000,
                p_paddr: 0x5000,
                p_filesz: 0x40,
                p_memsz: 0x80,
                p_align: 16,
            },
        ];
        Arc::get_mut(&mut proc.shared).unwrap().image = Arc::new(img);

        let cb_addr = code_base + 0x10;
        let dl_addr = stubs["dl_iterate_phdr"];
        let out_buf = proc.alloc_guest(32).unwrap();

        let mut invoke = |jit: bool| -> (u64, u64, u64) {
            proc.set_jit_enabled(jit);
            proc.push_host_call_v2(
                code_base,
                &[
                    WireVal::u64(cb_addr),
                    WireVal::u64(out_buf),
                    WireVal::u64(dl_addr),
                ],
                WireValKind::U64,
                8,
            )
            .unwrap();
            let ret = match proc.run_step(10_000).unwrap() {
                Arm64Outcome::Returned(v) => v.as_u64(),
                other => panic!("unexpected outcome: {other:?}"),
            };
            let mut raw = [0u8; 16];
            proc.read_guest(out_buf, &mut raw).unwrap();
            let info_addr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let size_arg = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            (ret, info_addr, size_arg)
        };

        let (r1, info1, sz1) = invoke(false);
        let (r2, info2, sz2) = invoke(true);
        assert_eq!(r1, 77);
        assert_eq!(r2, 77);
        assert_eq!(sz1, 32);
        assert_eq!(sz2, 32);
        assert_ne!(info1, 0);
        // Same cached guest buffer pointer reused across calls!
        assert_eq!(info1, info2);

        // Verify exact dl_phdr_info + name + Elf64_Phdr layout.
        let mut info_bytes = [0u8; 32];
        proc.read_guest(info1, &mut info_bytes).unwrap();
        let dlpi_addr = u64::from_le_bytes(info_bytes[0..8].try_into().unwrap());
        let dlpi_name = u64::from_le_bytes(info_bytes[8..16].try_into().unwrap());
        let dlpi_phdr = u64::from_le_bytes(info_bytes[16..24].try_into().unwrap());
        let dlpi_phnum = u16::from_le_bytes(info_bytes[24..26].try_into().unwrap());
        assert_eq!(dlpi_addr, 0x0010_0000);
        assert_eq!(dlpi_phnum, 2);

        let mut soname = [0u8; 13];
        proc.read_guest(dlpi_name, &mut soname).unwrap();
        assert_eq!(&soname, b"libil2cpp.so\0");

        let mut p1 = [0u8; 56];
        proc.read_guest(dlpi_phdr + 56, &mut p1).unwrap();
        assert_eq!(u32::from_le_bytes(p1[0..4].try_into().unwrap()), 7);
        assert_eq!(u64::from_le_bytes(p1[16..24].try_into().unwrap()), 0x5000);
        assert_eq!(u64::from_le_bytes(p1[40..48].try_into().unwrap()), 0x80);
    }

    #[test]
    fn bcl_hle_all_kinds_nojit_and_jit_equivalence() {
        use crate::ir::bcl_hle::{BclHleEntry, BclHleKind, BclLayout};

        // Synthetic AArch64 guest program containing:
        //   +0x00: caller(x0..x5, x6=target_fn): `stp x29, x30, [sp, #-16]!; blr x6; ldp x29, x30, [sp], #16; ret`
        //   +0x10..+0x90: 8 guest fallback targets (one per `BclHleKind`, 4 insns each = 16 bytes),
        //                 each returning a unique sentinel `0x7000 + kind` (with a 2-block branch
        //                 so JIT fallback executes entry block in interp + tail block in JIT!).
        //     +0x00: b +8  (jumps over a nop into tail block)
        //     +0x04: nop
        //     +0x08: movz w0, #(0x7000 + kind)
        //     +0x0c: ret
        //   +0x90: direct_caller(x0..x4): `stp x29, x30, [sp, #-16]!; bl target_0 (offset -0x80); ldp ...; ret`
        //          Used to test LATE HLE registration AFTER `target_0` and `direct_caller` were already JIT-compiled!
        let mut code: Vec<u32> = vec![
            0xA9BF_7BFD, // +0x00: stp x29, x30, [sp, #-16]!
            0xD63F_00C0, // +0x04: blr x6
            0xA8C1_7BFD, // +0x08: ldp x29, x30, [sp], #16
            0xD65F_03C0, // +0x0c: ret
        ];
        for kind in 1u32..=8u32 {
            let sentinel = 0x7000u32 + kind;
            code.push(0x1400_0002); // b +8 (2 insns forward)
            code.push(0xD503_201F); // nop
            code.push(0x5280_0000 | (sentinel << 5)); // movz w0, #sentinel
            code.push(0xD65F_03C0); // ret
        }
        // direct_caller at +0x90: `stp; bl -0x84 (to +0x10); ldp; ret`
        // Offset from +0x94 to +0x10 is -0x84 = -33 insns = 0x03FF_FFDF (imm26)
        code.push(0xA9BF_7BFD); // +0x90: stp x29, x30, [sp, #-16]!
        code.push(0x9400_0000 | ((-33i32 as u32) & 0x03FF_FFFF)); // +0x94: bl +0x10
        code.push(0xA8C1_7BFD); // +0x98: ldp x29, x30, [sp], #16
        code.push(0xD65F_03C0); // +0x9c: ret

        let layout = BclLayout::il2cpp_64();
        let alloc_str = |proc: &mut Arm64Process, s: &str| -> u64 {
            let units: Vec<u16> = s.encode_utf16().collect();
            let total = (layout.string_chars_off as usize) + (units.len() + 1) * 2;
            let addr = proc.alloc_guest(total as u64).unwrap();
            let mut buf = vec![0u8; total];
            buf[layout.string_len_off as usize..layout.string_len_off as usize + 4]
                .copy_from_slice(&(units.len() as i32).to_le_bytes());
            for (i, &u) in units.iter().enumerate() {
                let off = layout.string_chars_off as usize + i * 2;
                buf[off..off + 2].copy_from_slice(&u.to_le_bytes());
            }
            proc.write_guest(addr, &buf).unwrap();
            addr
        };

        for enable_jit in [false, true] {
            for register_after_jit in [false, true] {
                if !enable_jit && register_after_jit {
                    continue;
                }
                let (mut proc, base, _) =
                    Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &[]).unwrap();

                let target_pc = |kind: u32| base + 0x10 + ((kind - 1) as u64) * 0x10;
                let direct_caller = base + 0x90;

                if register_after_jit {
                    proc.set_jit_enabled(true);
                    // Warm up `direct_caller` and `target_pc(1)` BEFORE registering HLE!
                    // Both get JIT-compiled and direct-linked; guest returns sentinel 0x7001.
                    proc.push_host_call_v2(
                        direct_caller,
                        &[
                            WireVal::u64(0),
                            WireVal::u64(0),
                            WireVal::u64(0),
                            WireVal::u64(0),
                            WireVal::u64(4),
                        ],
                        WireValKind::U64,
                        8,
                    )
                    .unwrap();
                    let warm = match proc.run_step(10_000).unwrap() {
                        Arm64Outcome::Returned(v) => v.as_u64(),
                        other => panic!("unexpected warm outcome: {other:?}"),
                    };
                    assert_eq!(warm, 0x7001);
                }

                // Register all 8 BCL HLE kinds
                for raw in 1u32..=8u32 {
                    let k = BclHleKind::from_u32(raw).unwrap();
                    proc.register_bcl_hle(target_pc(raw), BclHleEntry::new(k, layout))
                        .unwrap();
                }

                if !register_after_jit {
                    proc.set_jit_enabled(enable_jit);
                }

                let call6 = |proc: &mut Arm64Process, kind: u32, a: [u64; 6]| -> u64 {
                    proc.push_host_call_v2(
                        base,
                        &[
                            WireVal::u64(a[0]),
                            WireVal::u64(a[1]),
                            WireVal::u64(a[2]),
                            WireVal::u64(a[3]),
                            WireVal::u64(a[4]),
                            WireVal::u64(a[5]),
                            WireVal::u64(target_pc(kind)),
                        ],
                        WireValKind::U64,
                        8,
                    )
                    .unwrap();
                    match proc.run_step(10_000).unwrap() {
                        Arm64Outcome::Returned(v) => v.as_u64(),
                        other => panic!(
                            "unexpected outcome kind={kind} jit={enable_jit} late={register_after_jit}: {other:?}"
                        ),
                    }
                };

                let hay = alloc_str(&mut proc, "UnityEngine.GameObject");
                let needle_go = alloc_str(&mut proc, "gameobject");
                let needle_eng = alloc_str(&mut proc, "Engine");
                let hay_cjk = alloc_str(&mut proc, "ab你好🚀cd");
                let needle_cjk = alloc_str(&mut proc, "你好🚀");
                let hay_hyphen = alloc_str(&mut proc, "co-op");
                let needle_op = alloc_str(&mut proc, "op");
                let empty = alloc_str(&mut proc, "");
                let fake_ci = proc.alloc_guest(32).unwrap();

                // Direct-linked caller MUST now hit the newly registered HLE!
                proc.push_host_call_v2(
                    direct_caller,
                    &[
                        WireVal::u64(hay),
                        WireVal::u64(needle_eng),
                        WireVal::u64(0),
                        WireVal::u64(22),
                        WireVal::u64(4), // Ordinal
                    ],
                    WireValKind::U64,
                    8,
                )
                .unwrap();
                let direct_res = match proc.run_step(10_000).unwrap() {
                    Arm64Outcome::Returned(v) => v.as_u64() as u32 as i32,
                    other => panic!("unexpected direct_caller outcome: {other:?}"),
                };
                assert_eq!(direct_res, 5);

                // 1. StrIndexOfValueSc: handled (Ordinal, Culture, CultureIgnoreCase, CJK Ordinal) + fallback (null, hyphen culture, CJK culture)
                assert_eq!(call6(&mut proc, 1, [hay, needle_go, 0, 22, 1, 0]) as u32 as i32, 12);
                assert_eq!(call6(&mut proc, 1, [hay, needle_go, 0, 22, 0, 0]) as u32 as i32, -1);
                assert_eq!(call6(&mut proc, 1, [hay_cjk, needle_cjk, 0, 8, 4, 0]) as u32 as i32, 2);
                assert_eq!(call6(&mut proc, 1, [hay, empty, 9, 5, 0, 0]) as u32 as i32, 9);
                assert_eq!(call6(&mut proc, 1, [0, needle_eng, 0, 5, 4, 0]), 0x7001);
                assert_eq!(call6(&mut proc, 1, [hay_hyphen, needle_op, 0, 5, 0, 0]), 0x7001);
                assert_eq!(call6(&mut proc, 1, [hay_cjk, needle_cjk, 0, 8, 0, 0]), 0x7001);

                // 2. StrIndexOfValueStartSc: handled + fallback
                assert_eq!(call6(&mut proc, 2, [hay, needle_go, 6, 5, 0, 0]) as u32 as i32, 12);
                assert_eq!(call6(&mut proc, 2, [hay, needle_go, 99, 4, 0, 0]), 0x7002);

                // 3. StrIndexOfCharCount: handled + fallback
                assert_eq!(call6(&mut proc, 3, [hay, b'.' as u64, 0, 22, 0, 0]) as u32 as i32, 11);
                assert_eq!(call6(&mut proc, 3, [hay, b'Z' as u64, 0, 22, 0, 0]) as u32 as i32, -1);
                assert_eq!(call6(&mut proc, 3, [hay, b'.' as u64, 0, 23, 0, 0]), 0x7003);

                // 4. StrGetChars: handled + fallback
                assert_eq!(call6(&mut proc, 4, [hay_cjk, 2, 0, 0, 0, 0]), '你' as u64);
                assert_eq!(call6(&mut proc, 4, [hay_cjk, 8, 0, 0, 0, 0]), 0x7004);

                // 5. StrEqualsOrdinal: handled + fallback
                let hay_copy = alloc_str(&mut proc, "UnityEngine.GameObject");
                assert_eq!(call6(&mut proc, 5, [hay, hay_copy, 0, 0, 0, 0]), 1);
                assert_eq!(call6(&mut proc, 5, [hay, needle_eng, 0, 0, 0, 0]), 0);
                assert_eq!(call6(&mut proc, 5, [hay, 0, 0, 0, 0, 0]), 0x7005);

                // 6. StrCompareOrdinal: handled + fallback
                assert_eq!(call6(&mut proc, 6, [hay, 5, needle_eng, 0, 6, 0]) as u32 as i32, 0);
                assert_eq!(call6(&mut proc, 6, [hay, 5, needle_eng, 0, 99, 0]) as u32 as i32, 11);
                assert_eq!(call6(&mut proc, 6, [hay, (-1i32) as u32 as u64, needle_eng, 0, 6, 0]), 0x7006);

                // 7. CompareInfoIndexOf5: handled + fallback
                assert_eq!(call6(&mut proc, 7, [fake_ci, hay, needle_go, 0, 22, 1]) as u32 as i32, 12);
                assert_eq!(call6(&mut proc, 7, [fake_ci, hay_cjk, needle_cjk, 0, 8, 0x4000_0000]) as u32 as i32, 2);
                assert_eq!(call6(&mut proc, 7, [fake_ci, hay, needle_go, 0, 22, 2]), 0x7007); // IgnoreNonSpace

                // 8. SimpleCollatorIndexOf5: handled + fallback
                assert_eq!(call6(&mut proc, 8, [fake_ci, hay, needle_go, 6, 16, 0x1000_0000]) as u32 as i32, 12);
                assert_eq!(call6(&mut proc, 8, [0, hay, needle_go, 0, 22, 0]), 0x7008); // null this

                // Exact hit & fallback counts MUST match across No-JIT, early-JIT, and late-JIT!
                assert_eq!(
                    proc.hle_hits(),
                    16,
                    "hits mismatch for jit={enable_jit} late={register_after_jit}"
                );
                assert_eq!(
                    proc.hle_fallbacks(),
                    10,
                    "fallbacks mismatch for jit={enable_jit} late={register_after_jit}"
                );
            }
        }
    }
}
