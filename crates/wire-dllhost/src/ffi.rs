//! Pure C11 `extern "C"` ABI entrypoints matching `include/wire_dllhost.h`.

use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use wire::abi::{WireGuestArch, WireSig, WireVal, WireValKind};
use wire::arm64::Arm64Process;
use wire::ir::bcl_hle::{bcl_hle_disabled, BclHleKind, BclLayout};
use wire::loader::{detect_binary_kind_file, BinaryKind};
use wire::x64::process::{Outcome, Process64};

use crate::backend::{
    callback_index, run_step_loop, CallbackEntry, GuestHost, HostBackend, WireDllHost,
};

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

#[repr(C)]
pub struct WireDllHostSig {
    pub ret_kind: u32,
    pub ret_size: u32,
    pub param_kinds: *const u32,
    pub param_sizes: *const u32,
    pub param_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct WireHleBclLayout {
    pub struct_size: u32,
    pub string_len_off: u32,
    pub string_chars_off: u32,
    pub array_len_off: u32,
    pub array_data_off: u32,
    pub flags: u32,
}

pub type WireDllHostCallbackFn = unsafe extern "C" fn(
    host: *mut WireDllHost,
    user_data: *mut c_void,
    frame: *mut WireDllHostCallFrame,
) -> i32;

pub type WireDllHostCallbackV2Fn = unsafe extern "C" fn(
    host: *mut WireDllHost,
    user_data: *mut c_void,
    args: *const WireVal,
    nargs: usize,
    out_ret: *mut WireVal,
) -> i32;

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

fn default_val_size(kind: WireValKind) -> u32 {
    match kind {
        WireValKind::Void => 0,
        WireValKind::F32 => 4,
        WireValKind::Vec3 => 12,
        WireValKind::Vec4 => 16,
        _ => 8,
    }
}

unsafe fn parse_sig(sig_ptr: *const WireDllHostSig) -> Result<WireSig, String> {
    if sig_ptr.is_null() {
        return Err("null sig pointer".to_string());
    }
    let sig = &*sig_ptr;
    let ret_kind = WireValKind::from_u32(sig.ret_kind)
        .ok_or_else(|| format!("invalid ret_kind {}", sig.ret_kind))?;
    let ret_size = if sig.ret_size != 0 {
        sig.ret_size
    } else {
        default_val_size(ret_kind)
    };
    if sig.param_count > 0 && sig.param_kinds.is_null() {
        return Err("null param_kinds with non-zero param_count".to_string());
    }
    let mut params = Vec::with_capacity(sig.param_count);
    for i in 0..sig.param_count {
        let k_raw = *sig.param_kinds.add(i);
        let pk = WireValKind::from_u32(k_raw)
            .ok_or_else(|| format!("invalid param_kind {k_raw} at index {i}"))?;
        let psz = if !sig.param_sizes.is_null() {
            let s = *sig.param_sizes.add(i);
            if s != 0 {
                s
            } else {
                default_val_size(pk)
            }
        } else {
            default_val_size(pk)
        };
        params.push((pk, psz));
    }
    Ok(WireSig::new(ret_kind, ret_size, params))
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_abi_version() -> u32 {
    2
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_guest_arch(host: *const WireDllHost) -> u32 {
    if host.is_null() {
        return WireGuestArch::Unknown as u32;
    }
    (*host).backend.guest_arch() as u32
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
    let path = Path::new(path_str);
    let kind = match detect_binary_kind_file(path) {
        Ok(k) => k,
        Err(e) => {
            write_err(err, err_cap, &e);
            return std::ptr::null_mut();
        }
    };

    match kind {
        BinaryKind::Pe64X64 => {
            let mut proc = match Process64::load(path, true) {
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
                Ok(Outcome::Returned(_)) => WireDllHost::from_backend(HostBackend::Win64X64(proc)),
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
        BinaryKind::Elf64Arm64 | BinaryKind::MachO64Arm64 => match Arm64Process::load(path) {
            Ok(proc) => WireDllHost::from_backend(HostBackend::Arm64Ir(proc)),
            Err(e) => {
                write_err(err, err_cap, &e);
                std::ptr::null_mut()
            }
        },
        other => {
            write_err(
                err,
                err_cap,
                &format!("unsupported guest binary format: {other:?}"),
            );
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_set_jit_enabled(host: *mut WireDllHost, enabled: i32) -> i32 {
    if host.is_null() {
        return 0;
    }
    if (*host).backend.set_jit_enabled(enabled != 0) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_destroy(host: *mut WireDllHost) {
    if !host.is_null() {
        (*host).backend.before_destroy();
        let h = Box::from_raw(host);
        h.backend.log_destroy_stats(h.created_at.elapsed());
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
    (*host).backend.find_export(sym).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_alloc(host: *mut WireDllHost, size: u64) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).backend.alloc_guest(size).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_free(host: *mut WireDllHost, addr: u64) -> i32 {
    if host.is_null() {
        return -1;
    }
    if (*host).backend.free_guest(addr).is_ok() {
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
    if (*host).backend.write_guest(addr, buf).is_ok() {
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
    if (*host).backend.read_guest(addr, buf).is_ok() {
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
    if !h.backend.supports_v1_callbacks() {
        // v1 raw x64 register callbacks are Win64-only; use register_callback_v2 on ARM64.
        return 0;
    }
    let Ok(addr) = h.backend.register_host_callback() else {
        return 0;
    };
    if let Some(idx) = callback_index(addr) {
        let mut tbl = h.callbacks.write().unwrap_or_else(|e| e.into_inner());
        if idx >= tbl.len() {
            tbl.resize(idx + 1, None);
        }
        tbl[idx] = Some(CallbackEntry::V1(cb_fn, user_data));
    }
    addr
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_register_callback_v2(
    host: *mut WireDllHost,
    sig: *const WireDllHostSig,
    cb: Option<WireDllHostCallbackV2Fn>,
    user_data: *mut c_void,
) -> u64 {
    let (Some(cb_fn), false) = (cb, host.is_null()) else {
        return 0;
    };
    let Ok(parsed_sig) = parse_sig(sig) else {
        return 0;
    };
    let h = &mut *host;
    let Ok(addr) = h.backend.register_host_callback() else {
        return 0;
    };
    if let Some(idx) = callback_index(addr) {
        let mut tbl = h.callbacks.write().unwrap_or_else(|e| e.into_inner());
        if idx >= tbl.len() {
            tbl.resize(idx + 1, None);
        }
        tbl[idx] = Some(CallbackEntry::V2(parsed_sig, cb_fn, user_data));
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
    let removed_stub = h.backend.unregister_host_callback(guest_addr);
    let removed_cb = {
        let mut tbl = h.callbacks.write().unwrap_or_else(|e| e.into_inner());
        callback_index(guest_addr)
            .and_then(|idx| tbl.get_mut(idx))
            .and_then(Option::take)
            .is_some()
    };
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
    if let Err((code, msg)) = { (*host).backend.push_call_ex(target, arg_slice, &fp, fp_mask) } {
        write_err(err, err_cap, &msg);
        return code;
    }
    let run_result = run_step_loop(host, budget);
    let (ret_rax, ret_xmm0) = match { (*host).backend.pop_call_ex() } {
        Ok(pair) => pair,
        Err((code, msg)) => {
            write_err(err, err_cap, &msg);
            return code;
        }
    };
    match run_result {
        Ok(_) => {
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
pub unsafe extern "C" fn wire_dllhost_call_v2(
    host: *mut WireDllHost,
    target: u64,
    args: *const WireVal,
    nargs: usize,
    ret_kind: u32,
    ret_size: u32,
    budget: u64,
    out_ret: *mut WireVal,
    err: *mut c_char,
    err_cap: usize,
) -> i32 {
    if host.is_null() || (nargs > 0 && args.is_null()) {
        write_err(err, err_cap, "invalid arguments");
        return -1;
    }
    let Some(rk) = WireValKind::from_u32(ret_kind) else {
        write_err(err, err_cap, "invalid ret_kind");
        return -1;
    };
    let rs = if ret_size != 0 {
        ret_size
    } else {
        default_val_size(rk)
    };
    let arg_slice = if nargs == 0 {
        &[]
    } else {
        slice::from_raw_parts(args, nargs)
    };
    let caller_sret = if !out_ret.is_null() {
        (*out_ret).lo
    } else {
        0
    };

    let frame = match {
        (*host)
            .backend
            .begin_call_v2(target, arg_slice, rk, rs, caller_sret)
    } {
        Ok(f) => f,
        Err(e) => {
            write_err(err, err_cap, &e);
            return -4;
        }
    };

    let run_result = run_step_loop(host, budget);
    let want_ret = !out_ret.is_null();
    let (rc, decoded_ret) = match run_result {
        Ok(step_val) => {
            let rv = { (*host).backend.finish_call_v2(frame, Some(step_val), want_ret) };
            (0, rv)
        }
        Err((code, msg)) => {
            let _ = { (*host).backend.finish_call_v2(frame, None, false) };
            write_err(err, err_cap, &msg);
            (code, None)
        }
    };
    if rc == 0 {
        if let (Some(rv), false) = (decoded_ret, out_ret.is_null()) {
            *out_ret = rv;
        }
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_retired_instructions(host: *const WireDllHost) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).backend.retired_instructions()
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_register_hle(
    host: *mut WireDllHost,
    guest_pc: u64,
    hle_kind: u32,
    layout: *const WireHleBclLayout,
) -> i32 {
    if host.is_null() || guest_pc == 0 || layout.is_null() {
        return -1;
    }
    let raw_layout = &*layout;
    if raw_layout.struct_size as usize != std::mem::size_of::<WireHleBclLayout>() {
        return -1;
    }
    let Some(kind) = BclHleKind::from_u32(hle_kind) else {
        return -1;
    };
    let Some(bcl_layout) = BclLayout::from_raw(
        raw_layout.string_len_off,
        raw_layout.string_chars_off,
        raw_layout.array_len_off,
        raw_layout.array_data_off,
        raw_layout.flags,
    ) else {
        return -1;
    };
    if bcl_hle_disabled() {
        return 0;
    }
    if (*host)
        .backend
        .register_bcl_hle(guest_pc, kind, bcl_layout)
        .is_ok()
    {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_hle_hits(host: *const WireDllHost) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).backend.hle_hits()
}

#[no_mangle]
pub unsafe extern "C" fn wire_dllhost_hle_fallbacks(host: *const WireDllHost) -> u64 {
    if host.is_null() {
        return 0;
    }
    (*host).backend.hle_fallbacks()
}
