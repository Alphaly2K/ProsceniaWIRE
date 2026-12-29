use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::path::Path;
use std::slice;
use wire::x64::process::{Outcome, Process64};

const HOST_CALLBACK_BASE: u64 = 0x7ffe20000000;
const HOST_CALLBACK_STRIDE: u64 = 16;

#[repr(C)]
pub struct WireDllHostCallFrame {
    pub rcx: u64,
    pub rdx: u64,
    pub r8: u64,
    pub r9: u64,
    pub xmm0: u64,
    pub xmm1: u64,
    pub xmm2: u64,
    pub xmm3: u64,
    pub rsp: u64,
    pub ret_rax: u64,
    pub ret_xmm0: u64,
    pub ret_flags: u32,
    pub reserved: u32,
}

pub type WireDllHostCallbackFn = unsafe extern "C" fn(
    host: *mut WireDllHost,
    user_data: *mut c_void,
    frame: *mut WireDllHostCallFrame,
) -> i32;

pub struct WireDllHost {
    proc: Process64,
    callbacks: Vec<Option<(WireDllHostCallbackFn, *mut c_void)>>,
    created_at: std::time::Instant,
}

#[inline(always)]
fn callback_index(addr: u64) -> Option<usize> {
    if addr < HOST_CALLBACK_BASE {
        return None;
    }
    let off = addr - HOST_CALLBACK_BASE;
    if (off & (HOST_CALLBACK_STRIDE - 1)) != 0 {
        return None;
    }
    Some((off / HOST_CALLBACK_STRIDE) as usize)
}

fn write_err(err: *mut c_char, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_abi_version() -> u32 {
    1
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_load(
    dll_path: *const c_char,
    init_budget: u64,
    err: *mut c_char,
    err_cap: usize,
) -> *mut WireDllHost {
    if dll_path.is_null() {
        write_err(err, err_cap, "null dll_path");
        return std::ptr::null_mut();
    }
    let path_str = match CStr::from_ptr(dll_path).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, err_cap, "invalid UTF-8 path");
            return std::ptr::null_mut();
        }
    };
    let mut proc = match Process64::load(Path::new(path_str), true) {
        Ok(p) => p,
        Err(e) => {
            write_err(err, err_cap, &e);
            return std::ptr::null_mut();
        }
    };
    proc.enable_avx_cpuid(true);
    proc.enable_host_fp(true);
    proc.runtime.set_trace_enabled(false);
    match proc.run(init_budget) {
        Ok(Outcome::Returned(_)) => Box::into_raw(Box::new(WireDllHost {
            proc,
            callbacks: Vec::with_capacity(2048),
            created_at: std::time::Instant::now(),
        })),
        Ok(Outcome::Exited(code)) => {
            write_err(err, err_cap, &format!("DLL init exited with code {code}"));
            std::ptr::null_mut()
        }
        Ok(Outcome::Budget) => {
            write_err(err, err_cap, "DLL init exceeded budget");
            std::ptr::null_mut()
        }
        Ok(Outcome::HostCallback(addr)) => {
            write_err(
                err,
                err_cap,
                &format!("unexpected host callback {addr:#x} during DLL init"),
            );
            std::ptr::null_mut()
        }
        Err(e) => {
            write_err(err, err_cap, &e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_set_jit_enabled(host: *mut WireDllHost, enabled: i32) -> i32 {
    if host.is_null() {
        return 0;
    }
    if (*host).proc.set_jit_enabled(enabled != 0) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_destroy(host: *mut WireDllHost) {
    if !host.is_null() {
        let h = Box::from_raw(host);
        if std::env::var_os("WIRE_JIT_STATS").is_some() {
            if let Some(st) = h.proc.jit_stats() {
                eprintln!(
                    "[WIRE-JIT] blocks={} inv={} links={} calls={} chained={} retired={} faults={} tlb_misses={} fail={}",
                    st.blocks_compiled,
                    st.blocks_invalidated,
                    st.patched_links,
                    st.calls,
                    st.chained_calls,
                    st.retired,
                    st.faults,
                    st.tlb_misses,
                    st.compile_failures
                );
                if let Some(hist) = h.proc.jit_fail_histogram() {
                    if !hist.is_empty() {
                        eprintln!("[WIRE-JIT-FAIL] {hist}");
                    }
                }
            }
        }
        if let Some(report) = h.proc.phase_timers_report(h.created_at.elapsed()) {
            eprintln!("{report}");
        }
        drop(h);
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_find_export(
    host: *const WireDllHost,
    name: *const c_char,
) -> u64 {
    if host.is_null() || name.is_null() {
        return 0;
    }
    let Ok(sym) = CStr::from_ptr(name).to_str() else {
        return 0;
    };
    (*host).proc.find_export(sym).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_alloc(host: *mut WireDllHost, size: u64) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).proc.alloc_guest(size).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_free(host: *mut WireDllHost, addr: u64) -> i32 {
    if host.is_null() {
        return -1;
    }
    if (*host).proc.free_guest(addr).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_write(
    host: *mut WireDllHost,
    addr: u64,
    data: *const u8,
    len: usize,
) -> i32 {
    if host.is_null() || (len > 0 && data.is_null()) {
        return -1;
    }
    let buf = if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    };
    if (*host).proc.write_guest(addr, buf).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_read(
    host: *const WireDllHost,
    addr: u64,
    out: *mut u8,
    len: usize,
) -> i32 {
    if host.is_null() || (len > 0 && out.is_null()) {
        return -1;
    }
    let buf = if len == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(out, len)
    };
    if (*host).proc.read_guest(addr, buf).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_register_callback(
    host: *mut WireDllHost,
    cb: Option<WireDllHostCallbackFn>,
    user_data: *mut c_void,
) -> u64 {
    let (Some(cb_fn), false) = (cb, host.is_null()) else {
        return 0;
    };
    let h = &mut *host;
    let Ok(addr) = h.proc.register_host_callback() else {
        return 0;
    };
    if let Some(idx) = callback_index(addr) {
        if idx >= h.callbacks.len() {
            h.callbacks.resize(idx + 1, None);
        }
        h.callbacks[idx] = Some((cb_fn, user_data));
    }
    addr
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_unregister_callback(
    host: *mut WireDllHost,
    guest_addr: u64,
) -> i32 {
    if host.is_null() || guest_addr == 0 {
        return -1;
    }
    let h = &mut *host;
    let removed_stub = h.proc.unregister_host_callback(guest_addr);
    let removed_cb = callback_index(guest_addr)
        .and_then(|idx| h.callbacks.get_mut(idx))
        .and_then(Option::take)
        .is_some();
    if removed_stub || removed_cb {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_call_ex(
    host: *mut WireDllHost,
    target: u64,
    args: *const u64,
    nargs: usize,
    fp_args: *const u64,
    fp_mask: u8,
    budget: u64,
    out_ret: *mut u64,
    out_xmm0: *mut u64,
    err: *mut c_char,
    err_cap: usize,
) -> i32 {
    if host.is_null() || (nargs > 0 && args.is_null()) {
        write_err(err, err_cap, "invalid arguments");
        return -1;
    }
    let arg_slice = if nargs == 0 {
        &[]
    } else {
        slice::from_raw_parts(args, nargs)
    };
    let mut fp = [0u64; 4];
    if !fp_args.is_null() {
        fp.copy_from_slice(slice::from_raw_parts(fp_args, 4));
    }
    if let Err(e) = (*host)
        .proc
        .push_host_call(target, arg_slice, &fp, fp_mask)
    {
        write_err(err, err_cap, &e);
        return -4;
    }
    let mut remaining = budget;
    let run_result: Result<(), (i32, String)> = loop {
        let step_outcome = {
            let proc = &mut (*host).proc;
            let before = proc.cpu.work;
            let res = proc.run(before.saturating_add(remaining));
            let used = proc.cpu.work.saturating_sub(before);
            remaining = remaining.saturating_sub(used);
            res
        };
        match step_outcome {
            Ok(Outcome::Returned(_)) => break Ok(()),
            Ok(Outcome::Exited(code)) => {
                break Err((-2, format!("export exited with code {code}")));
            }
            Ok(Outcome::Budget) => {
                break Err((-3, "export exceeded budget".into()));
            }
            Ok(Outcome::HostCallback(stub_addr)) => {
                let (cb_fn, user_data, mut frame) = {
                    let h = &*host;
                    let Some((cb_fn, user_data)) = callback_index(stub_addr)
                        .and_then(|idx| h.callbacks.get(idx))
                        .and_then(|entry| *entry)
                    else {
                        break Err((-5, format!("unregistered host callback {stub_addr:#x}")));
                    };
                    let snap = h.proc.snapshot_host_callback();
                    let frame = WireDllHostCallFrame {
                        rcx: snap.rcx,
                        rdx: snap.rdx,
                        r8: snap.r8,
                        r9: snap.r9,
                        xmm0: snap.xmm0,
                        xmm1: snap.xmm1,
                        xmm2: snap.xmm2,
                        xmm3: snap.xmm3,
                        rsp: snap.rsp,
                        ret_rax: 0,
                        ret_xmm0: 0,
                        ret_flags: 0,
                        reserved: 0,
                    };
                    (cb_fn, user_data, frame)
                };
                // All Rust borrows of `host` are dropped before invoking the host callback,
                // enabling arbitrary re-entrant `read`/`write`/`alloc`/`free`/`call_ex`.
                let rc = cb_fn(host, user_data, &mut frame);
                if rc != 0 {
                    break Err((
                        -5,
                        format!("host callback {stub_addr:#x} failed with code {rc}"),
                    ));
                }
                if let Err(e) = (*host).proc.complete_host_callback(
                    frame.ret_rax,
                    frame.ret_xmm0,
                    frame.ret_flags,
                ) {
                    break Err((-4, e));
                }
            }
            Err(e) => break Err((-4, e)),
        }
    };
    let (ret_rax, ret_xmm0) = (*host).proc.pop_host_call();
    match run_result {
        Ok(()) => {
            if !out_ret.is_null() {
                *out_ret = ret_rax;
            }
            if !out_xmm0.is_null() {
                *out_xmm0 = ret_xmm0;
            }
            0
        }
        Err((code, msg)) => {
            write_err(err, err_cap, &msg);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_retired_instructions(host: *const WireDllHost) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).proc.cpu.retired
}

#[cfg(test)]
mod tests;
