//! Backend abstraction (`GuestHost` trait) unifying Win64 x86-64 (`Process64`)
//! and ARM64 WireIR (`Arm64Process`) behind a single host execution contract.

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use wire::abi::{WireGuestArch, WireSig, WireVal, WireValKind};
use wire::arm64::{Arm64AbiKind, Arm64Outcome, Arm64Process};
use wire::ir::bcl_hle::{BclAbi, BclHleEntry, BclHleKind, BclLayout};
use wire::x64::process::{HostCallbackSnapshot, Outcome, Process64};

use crate::ffi::{WireDllHostCallFrame, WireDllHostCallbackFn, WireDllHostCallbackV2Fn};

pub(crate) const HOST_CALLBACK_BASE: u64 = 0x7ffe20000000;
pub(crate) const HOST_CALLBACK_STRIDE: u64 = 16;

const WIRE_RET_FLAG_XMM0: u32 = 1u32 << 0;

#[inline(always)]
pub(crate) fn callback_index(addr: u64) -> Option<usize> {
    if addr < HOST_CALLBACK_BASE {
        return None;
    }
    let off = addr - HOST_CALLBACK_BASE;
    if (off & (HOST_CALLBACK_STRIDE - 1)) != 0 {
        return None;
    }
    Some((off / HOST_CALLBACK_STRIDE) as usize)
}

#[derive(Clone)]
pub(crate) enum CallbackEntry {
    V1(WireDllHostCallbackFn, *mut c_void),
    V2(WireSig, WireDllHostCallbackV2Fn, *mut c_void),
}

// SAFETY: Host callback invocations are serialized behind `WireDllHost::callback_lock`,
// preserving the C11 ABI v2 single-threaded engine callback contract across guest vCPUs.
unsafe impl Send for CallbackEntry {}
unsafe impl Sync for CallbackEntry {}

pub(crate) struct ReentrantCallbackLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    cv: Condvar,
}

pub(crate) struct ReentrantCallbackGuard<'a> {
    lock: &'a ReentrantCallbackLock,
}

impl ReentrantCallbackLock {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new((None, 0)),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn lock(&self) -> ReentrantCallbackGuard<'_> {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match st.0 {
                None => {
                    st.0 = Some(me);
                    st.1 = 1;
                    return ReentrantCallbackGuard { lock: self };
                }
                Some(owner) if owner == me => {
                    st.1 += 1;
                    return ReentrantCallbackGuard { lock: self };
                }
                Some(_) => {
                    st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }
}

impl Drop for ReentrantCallbackGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.1 == 0 {
            st.0 = None;
            self.lock.cv.notify_one();
        }
    }
}

/// Opaque guest DLL/shared-library host exposed across the C11 FFI boundary.
pub struct WireDllHost {
    pub(crate) backend: HostBackend,
    pub(crate) callbacks: Arc<RwLock<Vec<Option<CallbackEntry>>>>,
    pub(crate) callback_lock: Arc<ReentrantCallbackLock>,
    pub(crate) created_at: Instant,
}

impl WireDllHost {
    pub(crate) fn from_backend(backend: HostBackend) -> *mut Self {
        let raw = Box::into_raw(Box::new(Self {
            backend,
            callbacks: Arc::new(RwLock::new(Vec::with_capacity(2048))),
            callback_lock: Arc::new(ReentrantCallbackLock::new()),
            created_at: Instant::now(),
        }));
        unsafe {
            install_worker_callbacks(raw);
        }
        raw
    }
}

/// Single step outcome from a guest execution backend.
pub(crate) enum InvokeStep {
    Returned(Option<WireVal>),
    Exited(i64),
    Budget,
    HostCallback(u64),
}

/// Host callback payload extracted from guest registers/stack before dropping backend borrows.
pub(crate) enum PreparedCallback {
    V1 {
        cb_fn: WireDllHostCallbackFn,
        user_data: *mut c_void,
        frame: WireDllHostCallFrame,
    },
    V2 {
        cb_fn: WireDllHostCallbackV2Fn,
        user_data: *mut c_void,
        args: Vec<WireVal>,
        ret_kind: WireValKind,
        ret_size: u32,
        sret_addr: Option<u64>,
    },
}

/// Host callback result written back to guest registers/stack after the host callback returns.
pub(crate) enum CompletedCallback {
    V1 {
        ret_rax: u64,
        ret_xmm0: u64,
        ret_flags: u32,
    },
    V2 {
        ret_kind: WireValKind,
        ret_size: u32,
        sret_addr: Option<u64>,
        val: WireVal,
    },
}

/// Saved per-call marshaling frame for Win64 x86-64 `wire_dllhost_call_v2`.
pub(crate) struct Win64CallV2Frame {
    ret_kind: WireValKind,
    ret_size: u32,
    sret_addr: Option<u64>,
    temp_allocs: Vec<u64>,
}

/// Backend-tagged v2 call frame.
pub(crate) enum HostCallV2Frame {
    Win64(Win64CallV2Frame),
    Arm64(()),
}

/// Architecture-agnostic guest host backend contract implemented by both
/// `Process64` (Win64 x86-64) and `Arm64Process` (ARM64 WireIR).
pub(crate) trait GuestHost {
    type CallV2Frame;

    fn guest_arch(&self) -> WireGuestArch;
    fn bcl_abi(&self) -> BclAbi;
    fn set_jit_enabled(&mut self, enabled: bool) -> bool;
    fn find_export(&self, name: &str) -> Option<u64>;
    fn alloc_guest(&mut self, size: u64) -> Result<u64, String>;
    fn free_guest(&mut self, addr: u64) -> Result<(), String>;
    fn write_guest(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String>;
    fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String>;
    fn retired_instructions(&self) -> u64;

    fn supports_v1_callbacks(&self) -> bool;
    fn register_host_callback(&mut self) -> Result<u64, String>;
    fn unregister_host_callback(&mut self, guest_addr: u64) -> bool;

    fn register_bcl_hle_entry(&mut self, guest_pc: u64, entry: BclHleEntry) -> Result<(), String>;
    fn register_bcl_hle(
        &mut self,
        guest_pc: u64,
        kind: BclHleKind,
        layout: BclLayout,
    ) -> Result<(), String> {
        let entry = BclHleEntry::new_with_abi(kind, layout, self.bcl_abi());
        self.register_bcl_hle_entry(guest_pc, entry)
    }
    fn hle_hits(&self) -> u64;
    fn hle_fallbacks(&self) -> u64;

    fn begin_call_v2(
        &mut self,
        target: u64,
        args: &[WireVal],
        ret_kind: WireValKind,
        ret_size: u32,
        caller_sret: u64,
    ) -> Result<Self::CallV2Frame, String>;
    fn step_call(&mut self, remaining_budget: &mut u64) -> Result<InvokeStep, String>;
    fn prepare_callback(
        &self,
        stub_addr: u64,
        entry: &CallbackEntry,
    ) -> Result<PreparedCallback, (i32, String)>;
    fn finish_callback(&mut self, completed: CompletedCallback) -> Result<(), String>;
    fn finish_call_v2(
        &mut self,
        frame: Self::CallV2Frame,
        step_val: Option<Option<WireVal>>,
        want_ret: bool,
    ) -> Option<WireVal>;

    fn before_destroy(&mut self) {}
    fn log_destroy_stats(&self, _elapsed: Duration) {}
}

pub(crate) enum HostBackend {
    Win64X64(Process64),
    Arm64Ir(Arm64Process),
}

impl HostBackend {
    pub(crate) fn push_call_ex(
        &mut self,
        target: u64,
        args: &[u64],
        fp_args: &[u64; 4],
        fp_mask: u8,
    ) -> Result<(), (i32, String)> {
        let Self::Win64X64(proc) = self else {
            return Err((
                -1,
                "wire_dllhost_call_ex requires Win64 x86-64 guest; use wire_dllhost_call_v2".into(),
            ));
        };
        proc.push_host_call(target, args, fp_args, fp_mask)
            .map_err(|e| (-4, e))
    }

    pub(crate) fn pop_call_ex(&mut self) -> Result<(u64, u64), (i32, String)> {
        let Self::Win64X64(proc) = self else {
            return Err((-4, "internal backend mismatch".into()));
        };
        Ok(proc.pop_host_call())
    }
}

impl GuestHost for HostBackend {
    type CallV2Frame = HostCallV2Frame;

    fn guest_arch(&self) -> WireGuestArch {
        match self {
            Self::Win64X64(p) => p.guest_arch(),
            Self::Arm64Ir(p) => p.guest_arch(),
        }
    }

    fn bcl_abi(&self) -> BclAbi {
        match self {
            Self::Win64X64(p) => p.bcl_abi(),
            Self::Arm64Ir(p) => p.bcl_abi(),
        }
    }

    fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        match self {
            Self::Win64X64(p) => GuestHost::set_jit_enabled(p, enabled),
            Self::Arm64Ir(p) => GuestHost::set_jit_enabled(p, enabled),
        }
    }

    fn find_export(&self, name: &str) -> Option<u64> {
        match self {
            Self::Win64X64(p) => GuestHost::find_export(p, name),
            Self::Arm64Ir(p) => GuestHost::find_export(p, name),
        }
    }

    fn alloc_guest(&mut self, size: u64) -> Result<u64, String> {
        match self {
            Self::Win64X64(p) => GuestHost::alloc_guest(p, size),
            Self::Arm64Ir(p) => GuestHost::alloc_guest(p, size),
        }
    }

    fn free_guest(&mut self, addr: u64) -> Result<(), String> {
        match self {
            Self::Win64X64(p) => GuestHost::free_guest(p, addr),
            Self::Arm64Ir(p) => GuestHost::free_guest(p, addr),
        }
    }

    fn write_guest(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        match self {
            Self::Win64X64(p) => GuestHost::write_guest(p, addr, bytes),
            Self::Arm64Ir(p) => GuestHost::write_guest(p, addr, bytes),
        }
    }

    fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        match self {
            Self::Win64X64(p) => GuestHost::read_guest(p, addr, out),
            Self::Arm64Ir(p) => GuestHost::read_guest(p, addr, out),
        }
    }

    fn retired_instructions(&self) -> u64 {
        match self {
            Self::Win64X64(p) => GuestHost::retired_instructions(p),
            Self::Arm64Ir(p) => GuestHost::retired_instructions(p),
        }
    }

    fn supports_v1_callbacks(&self) -> bool {
        match self {
            Self::Win64X64(p) => p.supports_v1_callbacks(),
            Self::Arm64Ir(p) => p.supports_v1_callbacks(),
        }
    }

    fn register_host_callback(&mut self) -> Result<u64, String> {
        match self {
            Self::Win64X64(p) => GuestHost::register_host_callback(p),
            Self::Arm64Ir(p) => GuestHost::register_host_callback(p),
        }
    }

    fn unregister_host_callback(&mut self, guest_addr: u64) -> bool {
        match self {
            Self::Win64X64(p) => GuestHost::unregister_host_callback(p, guest_addr),
            Self::Arm64Ir(p) => GuestHost::unregister_host_callback(p, guest_addr),
        }
    }

    fn register_bcl_hle_entry(&mut self, guest_pc: u64, entry: BclHleEntry) -> Result<(), String> {
        match self {
            Self::Win64X64(p) => p.register_bcl_hle_entry(guest_pc, entry),
            Self::Arm64Ir(p) => p.register_bcl_hle_entry(guest_pc, entry),
        }
    }

    fn hle_hits(&self) -> u64 {
        match self {
            Self::Win64X64(p) => GuestHost::hle_hits(p),
            Self::Arm64Ir(p) => GuestHost::hle_hits(p),
        }
    }

    fn hle_fallbacks(&self) -> u64 {
        match self {
            Self::Win64X64(p) => GuestHost::hle_fallbacks(p),
            Self::Arm64Ir(p) => GuestHost::hle_fallbacks(p),
        }
    }

    fn begin_call_v2(
        &mut self,
        target: u64,
        args: &[WireVal],
        ret_kind: WireValKind,
        ret_size: u32,
        caller_sret: u64,
    ) -> Result<Self::CallV2Frame, String> {
        match self {
            Self::Win64X64(p) => p
                .begin_call_v2(target, args, ret_kind, ret_size, caller_sret)
                .map(HostCallV2Frame::Win64),
            Self::Arm64Ir(p) => p
                .begin_call_v2(target, args, ret_kind, ret_size, caller_sret)
                .map(HostCallV2Frame::Arm64),
        }
    }

    fn step_call(&mut self, remaining_budget: &mut u64) -> Result<InvokeStep, String> {
        match self {
            Self::Win64X64(p) => p.step_call(remaining_budget),
            Self::Arm64Ir(p) => p.step_call(remaining_budget),
        }
    }

    fn prepare_callback(
        &self,
        stub_addr: u64,
        entry: &CallbackEntry,
    ) -> Result<PreparedCallback, (i32, String)> {
        match self {
            Self::Win64X64(p) => p.prepare_callback(stub_addr, entry),
            Self::Arm64Ir(p) => p.prepare_callback(stub_addr, entry),
        }
    }

    fn finish_callback(&mut self, completed: CompletedCallback) -> Result<(), String> {
        match self {
            Self::Win64X64(p) => p.finish_callback(completed),
            Self::Arm64Ir(p) => p.finish_callback(completed),
        }
    }

    fn finish_call_v2(
        &mut self,
        frame: Self::CallV2Frame,
        step_val: Option<Option<WireVal>>,
        want_ret: bool,
    ) -> Option<WireVal> {
        match (self, frame) {
            (Self::Win64X64(p), HostCallV2Frame::Win64(f)) => {
                p.finish_call_v2(f, step_val, want_ret)
            }
            (Self::Arm64Ir(p), HostCallV2Frame::Arm64(f)) => {
                p.finish_call_v2(f, step_val, want_ret)
            }
            _ => unreachable!("HostBackend / HostCallV2Frame mismatch"),
        }
    }

    fn before_destroy(&mut self) {
        match self {
            Self::Win64X64(p) => p.before_destroy(),
            Self::Arm64Ir(p) => p.before_destroy(),
        }
    }

    fn log_destroy_stats(&self, elapsed: Duration) {
        match self {
            Self::Win64X64(p) => p.log_destroy_stats(elapsed),
            Self::Arm64Ir(p) => p.log_destroy_stats(elapsed),
        }
    }
}

// ---------------------------------------------------------------------------
// Win64 x86-64 (`Process64`) implementation of `GuestHost`
// ---------------------------------------------------------------------------

fn win64_extract_v2_args(
    proc: &Process64,
    sig: &WireSig,
    snap: &HostCallbackSnapshot,
) -> Result<(Vec<WireVal>, Option<u64>), String> {
    let gps = [snap.rcx, snap.rdx, snap.r8, snap.r9];
    let xmms = [snap.xmm0, snap.xmm1, snap.xmm2, snap.xmm3];
    let read_slot = |slot: usize, is_fp: bool| -> Result<u64, String> {
        if slot < 4 {
            Ok(if is_fp { xmms[slot] } else { gps[slot] })
        } else {
            let addr = snap.rsp.wrapping_add(0x28 + (slot as u64 - 4) * 8);
            let mut b = [0u8; 8];
            proc.read_guest(addr, &mut b)?;
            Ok(u64::from_le_bytes(b))
        }
    };

    let mut slot = 0usize;
    let sret_addr = match sig.ret_kind {
        WireValKind::Vec3 | WireValKind::Vec4 | WireValKind::StructIndirect => {
            let a = read_slot(slot, false)?;
            slot += 1;
            Some(a)
        }
        _ => None,
    };

    let mut out = Vec::with_capacity(sig.params.len());
    for &(pk, psz) in &sig.params {
        let is_fp = matches!(pk, WireValKind::F32 | WireValKind::F64);
        let raw = read_slot(slot, is_fp)?;
        slot += 1;
        let v = match pk {
            WireValKind::Void => WireVal::void(),
            WireValKind::I64 => WireVal::i64(raw as i64),
            WireValKind::U64 => WireVal::u64(raw),
            WireValKind::Ptr => WireVal::ptr(raw),
            WireValKind::F32 => WireVal {
                kind: WireValKind::F32 as u32,
                size: 4,
                lo: raw & 0xFFFF_FFFF,
                hi: 0,
            },
            WireValKind::F64 => WireVal {
                kind: WireValKind::F64 as u32,
                size: 8,
                lo: raw,
                hi: 0,
            },
            WireValKind::Vec2 => WireVal {
                kind: WireValKind::Vec2 as u32,
                size: 8,
                lo: raw,
                hi: 0,
            },
            WireValKind::Vec3 => {
                if raw != 0 {
                    let mut b = [0u8; 12];
                    proc.read_guest(raw, &mut b)?;
                    WireVal {
                        kind: WireValKind::Vec3 as u32,
                        size: 12,
                        lo: u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        hi: u32::from_le_bytes(b[8..12].try_into().unwrap()) as u64,
                    }
                } else {
                    WireVal::vec3(0.0, 0.0, 0.0)
                }
            }
            WireValKind::Vec4 => {
                if raw != 0 {
                    let mut b = [0u8; 16];
                    proc.read_guest(raw, &mut b)?;
                    WireVal {
                        kind: WireValKind::Vec4 as u32,
                        size: 16,
                        lo: u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        hi: u64::from_le_bytes(b[8..16].try_into().unwrap()),
                    }
                } else {
                    WireVal::vec4(0.0, 0.0, 0.0, 0.0)
                }
            }
            WireValKind::StructIndirect => WireVal::struct_indirect(raw, psz),
        };
        out.push(v);
    }
    Ok((out, sret_addr))
}

fn win64_encode_v2_ret(
    proc: &mut Process64,
    ret_kind: WireValKind,
    sret_addr: Option<u64>,
    val: &WireVal,
) -> Result<(u64, u64, u32), String> {
    match ret_kind {
        WireValKind::Void => Ok((0, 0, 0)),
        WireValKind::I64 | WireValKind::U64 | WireValKind::Ptr | WireValKind::Vec2 => {
            Ok((val.lo, 0, 0))
        }
        WireValKind::F32 => Ok((0, val.lo & 0xFFFF_FFFF, WIRE_RET_FLAG_XMM0)),
        WireValKind::F64 => Ok((0, val.lo, WIRE_RET_FLAG_XMM0)),
        WireValKind::Vec3 => {
            let addr = sret_addr.unwrap_or(0);
            if addr != 0 {
                let mut b = [0u8; 12];
                b[0..8].copy_from_slice(&val.lo.to_le_bytes());
                b[8..12].copy_from_slice(&(val.hi as u32).to_le_bytes());
                proc.write_guest(addr, &b)?;
            }
            Ok((addr, 0, 0))
        }
        WireValKind::Vec4 => {
            let addr = sret_addr.unwrap_or(0);
            if addr != 0 {
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&val.lo.to_le_bytes());
                b[8..16].copy_from_slice(&val.hi.to_le_bytes());
                proc.write_guest(addr, &b)?;
            }
            Ok((addr, 0, 0))
        }
        WireValKind::StructIndirect => {
            let addr = sret_addr.unwrap_or(0);
            if addr != 0 && val.lo != 0 && val.lo != addr && val.size > 0 {
                let mut tmp = vec![0u8; val.size as usize];
                proc.read_guest(val.lo, &mut tmp)?;
                proc.write_guest(addr, &tmp)?;
            }
            Ok((addr, 0, 0))
        }
    }
}

impl GuestHost for Process64 {
    type CallV2Frame = Win64CallV2Frame;

    fn guest_arch(&self) -> WireGuestArch {
        WireGuestArch::X64Win64
    }

    fn bcl_abi(&self) -> BclAbi {
        BclAbi::Win64X64
    }

    fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        Process64::set_jit_enabled(self, enabled)
    }

    fn find_export(&self, name: &str) -> Option<u64> {
        Process64::find_export(self, name)
    }

    fn alloc_guest(&mut self, size: u64) -> Result<u64, String> {
        Process64::alloc_guest(self, size)
    }

    fn free_guest(&mut self, addr: u64) -> Result<(), String> {
        Process64::free_guest(self, addr)
    }

    fn write_guest(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        Process64::write_guest(self, addr, bytes)
    }

    fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        Process64::read_guest(self, addr, out)
    }

    fn retired_instructions(&self) -> u64 {
        self.cpu.retired
    }

    fn supports_v1_callbacks(&self) -> bool {
        true
    }

    fn register_host_callback(&mut self) -> Result<u64, String> {
        Process64::register_host_callback(self)
    }

    fn unregister_host_callback(&mut self, guest_addr: u64) -> bool {
        Process64::unregister_host_callback(self, guest_addr)
    }

    fn register_bcl_hle_entry(&mut self, guest_pc: u64, entry: BclHleEntry) -> Result<(), String> {
        if guest_pc == 0 {
            return Err("guest_pc must be non-zero".to_string());
        }
        Process64::register_bcl_hle(self, guest_pc, entry);
        Ok(())
    }

    fn hle_hits(&self) -> u64 {
        Process64::hle_hits(self)
    }

    fn hle_fallbacks(&self) -> u64 {
        Process64::hle_fallbacks(self)
    }

    fn begin_call_v2(
        &mut self,
        target: u64,
        args: &[WireVal],
        ret_kind: WireValKind,
        ret_size: u32,
        caller_sret: u64,
    ) -> Result<Self::CallV2Frame, String> {
        let mut temp_allocs: Vec<u64> = Vec::new();
        let mut gp_args: Vec<u64> = Vec::with_capacity(args.len() + 1);
        let mut fp_args = [0u64; 4];
        let mut fp_mask: u8 = 0;

        let sret_addr = match ret_kind {
            WireValKind::Vec3 | WireValKind::Vec4 => {
                let sz = if ret_kind == WireValKind::Vec3 { 12 } else { 16 };
                let a = Process64::alloc_guest(self, sz)?;
                temp_allocs.push(a);
                gp_args.push(a);
                Some(a)
            }
            WireValKind::StructIndirect => {
                let a = if caller_sret != 0 {
                    caller_sret
                } else {
                    let alloc = Process64::alloc_guest(self, ret_size.max(1) as u64)?;
                    temp_allocs.push(alloc);
                    alloc
                };
                gp_args.push(a);
                Some(a)
            }
            _ => None,
        };

        for v in args {
            let slot = gp_args.len();
            match v.val_kind() {
                WireValKind::Void => gp_args.push(0),
                WireValKind::I64
                | WireValKind::U64
                | WireValKind::Ptr
                | WireValKind::Vec2
                | WireValKind::StructIndirect => gp_args.push(v.lo),
                WireValKind::F32 => {
                    let bits = v.lo & 0xFFFF_FFFF;
                    if slot < 4 {
                        fp_args[slot] = bits;
                        fp_mask |= 1u8 << slot;
                    }
                    gp_args.push(bits);
                }
                WireValKind::F64 => {
                    if slot < 4 {
                        fp_args[slot] = v.lo;
                        fp_mask |= 1u8 << slot;
                    }
                    gp_args.push(v.lo);
                }
                WireValKind::Vec3 => {
                    let a = match Process64::alloc_guest(self, 12) {
                        Ok(a) => a,
                        Err(e) => {
                            for ta in temp_allocs {
                                let _ = Process64::free_guest(self, ta);
                            }
                            return Err(e);
                        }
                    };
                    let mut b = [0u8; 12];
                    b[0..8].copy_from_slice(&v.lo.to_le_bytes());
                    b[8..12].copy_from_slice(&(v.hi as u32).to_le_bytes());
                    let _ = Process64::write_guest(self, a, &b);
                    temp_allocs.push(a);
                    gp_args.push(a);
                }
                WireValKind::Vec4 => {
                    let a = match Process64::alloc_guest(self, 16) {
                        Ok(a) => a,
                        Err(e) => {
                            for ta in temp_allocs {
                                let _ = Process64::free_guest(self, ta);
                            }
                            return Err(e);
                        }
                    };
                    let mut b = [0u8; 16];
                    b[0..8].copy_from_slice(&v.lo.to_le_bytes());
                    b[8..16].copy_from_slice(&v.hi.to_le_bytes());
                    let _ = Process64::write_guest(self, a, &b);
                    temp_allocs.push(a);
                    gp_args.push(a);
                }
            }
        }

        if let Err(e) = self.push_host_call(target, &gp_args, &fp_args, fp_mask) {
            for ta in temp_allocs {
                let _ = Process64::free_guest(self, ta);
            }
            return Err(e);
        }

        Ok(Win64CallV2Frame {
            ret_kind,
            ret_size,
            sret_addr,
            temp_allocs,
        })
    }

    fn step_call(&mut self, remaining_budget: &mut u64) -> Result<InvokeStep, String> {
        let before = self.cpu.work;
        let res = self.run(before.saturating_add(*remaining_budget));
        let used = self.cpu.work.saturating_sub(before);
        *remaining_budget = remaining_budget.saturating_sub(used);
        res.map(|outcome| match outcome {
            Outcome::Returned(_) => InvokeStep::Returned(None),
            Outcome::Exited(code) => InvokeStep::Exited(code as i64),
            Outcome::Budget => InvokeStep::Budget,
            Outcome::HostCallback(addr) => InvokeStep::HostCallback(addr),
        })
    }

    fn prepare_callback(
        &self,
        _stub_addr: u64,
        entry: &CallbackEntry,
    ) -> Result<PreparedCallback, (i32, String)> {
        let snap = self.snapshot_host_callback();
        match entry {
            CallbackEntry::V1(cb_fn, user_data) => Ok(PreparedCallback::V1 {
                cb_fn: *cb_fn,
                user_data: *user_data,
                frame: WireDllHostCallFrame {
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
                },
            }),
            CallbackEntry::V2(sig, cb_fn, user_data) => {
                let (args, sret_addr) =
                    win64_extract_v2_args(self, sig, &snap).map_err(|e| (-4, e))?;
                Ok(PreparedCallback::V2 {
                    cb_fn: *cb_fn,
                    user_data: *user_data,
                    args,
                    ret_kind: sig.ret_kind,
                    ret_size: sig.ret_size,
                    sret_addr,
                })
            }
        }
    }

    fn finish_callback(&mut self, completed: CompletedCallback) -> Result<(), String> {
        match completed {
            CompletedCallback::V1 {
                ret_rax,
                ret_xmm0,
                ret_flags,
            } => self.complete_host_callback(ret_rax, ret_xmm0, ret_flags),
            CompletedCallback::V2 {
                ret_kind,
                ret_size: _,
                sret_addr,
                val,
            } => {
                let (rax, xmm0, flags) = win64_encode_v2_ret(self, ret_kind, sret_addr, &val)?;
                self.complete_host_callback(rax, xmm0, flags)
            }
        }
    }

    fn finish_call_v2(
        &mut self,
        frame: Self::CallV2Frame,
        step_val: Option<Option<WireVal>>,
        want_ret: bool,
    ) -> Option<WireVal> {
        let (ret_rax, ret_xmm0) = self.pop_host_call();
        let rv = if step_val.is_some() && want_ret {
            Some(match frame.ret_kind {
                WireValKind::Void => WireVal::void(),
                WireValKind::I64 => WireVal::i64(ret_rax as i64),
                WireValKind::U64 => WireVal::u64(ret_rax),
                WireValKind::Ptr => WireVal::ptr(ret_rax),
                WireValKind::F32 => WireVal {
                    kind: WireValKind::F32 as u32,
                    size: 4,
                    lo: ret_xmm0 & 0xFFFF_FFFF,
                    hi: 0,
                },
                WireValKind::F64 => WireVal {
                    kind: WireValKind::F64 as u32,
                    size: 8,
                    lo: ret_xmm0,
                    hi: 0,
                },
                WireValKind::Vec2 => WireVal {
                    kind: WireValKind::Vec2 as u32,
                    size: 8,
                    lo: ret_rax,
                    hi: 0,
                },
                WireValKind::Vec3 => {
                    let mut b = [0u8; 12];
                    if let Some(a) = frame.sret_addr {
                        let _ = Process64::read_guest(self, a, &mut b);
                    }
                    WireVal {
                        kind: WireValKind::Vec3 as u32,
                        size: 12,
                        lo: u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        hi: u32::from_le_bytes(b[8..12].try_into().unwrap()) as u64,
                    }
                }
                WireValKind::Vec4 => {
                    let mut b = [0u8; 16];
                    if let Some(a) = frame.sret_addr {
                        let _ = Process64::read_guest(self, a, &mut b);
                    }
                    WireVal {
                        kind: WireValKind::Vec4 as u32,
                        size: 16,
                        lo: u64::from_le_bytes(b[0..8].try_into().unwrap()),
                        hi: u64::from_le_bytes(b[8..16].try_into().unwrap()),
                    }
                }
                WireValKind::StructIndirect => {
                    WireVal::struct_indirect(frame.sret_addr.unwrap_or(ret_rax), frame.ret_size)
                }
            })
        } else {
            None
        };
        for ta in frame.temp_allocs {
            // Keep StructIndirect buffer alive if caller didn't supply one.
            if frame.ret_kind == WireValKind::StructIndirect && Some(ta) == frame.sret_addr {
                continue;
            }
            let _ = Process64::free_guest(self, ta);
        }
        rv
    }

    fn log_destroy_stats(&self, elapsed: Duration) {
        if std::env::var_os("WIRE_JIT_STATS").is_some() {
            if let Some(st) = self.jit_stats() {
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
                if let Some(hist) = self.jit_fail_histogram() {
                    if !hist.is_empty() {
                        eprintln!("[WIRE-JIT-FAIL] {hist}");
                    }
                }
            }
        }
        if let Some(report) = self.phase_timers_report(elapsed) {
            eprintln!("{report}");
        }
    }
}

// ---------------------------------------------------------------------------
// ARM64 WireIR (`Arm64Process`) implementation of `GuestHost`
// ---------------------------------------------------------------------------

impl GuestHost for Arm64Process {
    type CallV2Frame = ();

    fn guest_arch(&self) -> WireGuestArch {
        match self.abi_kind() {
            Arm64AbiKind::Aapcs64 => WireGuestArch::Arm64Aapcs64,
            Arm64AbiKind::DarwinArm64 => WireGuestArch::Arm64Darwin,
        }
    }

    fn bcl_abi(&self) -> BclAbi {
        BclAbi::Arm64
    }

    fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        Arm64Process::set_jit_enabled(self, enabled)
    }

    fn find_export(&self, name: &str) -> Option<u64> {
        Arm64Process::find_export(self, name)
    }

    fn alloc_guest(&mut self, size: u64) -> Result<u64, String> {
        Arm64Process::alloc_guest(self, size)
    }

    fn free_guest(&mut self, addr: u64) -> Result<(), String> {
        Arm64Process::free_guest(self, addr)
    }

    fn write_guest(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        Arm64Process::write_guest(self, addr, bytes)
    }

    fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        Arm64Process::read_guest(self, addr, out)
    }

    fn retired_instructions(&self) -> u64 {
        Arm64Process::retired_instructions(self)
    }

    fn supports_v1_callbacks(&self) -> bool {
        false
    }

    fn register_host_callback(&mut self) -> Result<u64, String> {
        Arm64Process::register_host_callback(self)
    }

    fn unregister_host_callback(&mut self, guest_addr: u64) -> bool {
        Arm64Process::unregister_host_callback(self, guest_addr)
    }

    fn register_bcl_hle_entry(&mut self, guest_pc: u64, entry: BclHleEntry) -> Result<(), String> {
        Arm64Process::register_bcl_hle(self, guest_pc, entry)
    }

    fn hle_hits(&self) -> u64 {
        Arm64Process::hle_hits(self)
    }

    fn hle_fallbacks(&self) -> u64 {
        Arm64Process::hle_fallbacks(self)
    }

    fn begin_call_v2(
        &mut self,
        target: u64,
        args: &[WireVal],
        ret_kind: WireValKind,
        ret_size: u32,
        _caller_sret: u64,
    ) -> Result<Self::CallV2Frame, String> {
        self.push_host_call_v2(target, args, ret_kind, ret_size)
            .map(|_| ())
    }

    fn step_call(&mut self, remaining_budget: &mut u64) -> Result<InvokeStep, String> {
        let before = Arm64Process::retired_instructions(self);
        let res = self.run_step(*remaining_budget);
        let used = Arm64Process::retired_instructions(self).saturating_sub(before);
        *remaining_budget = remaining_budget.saturating_sub(used);
        res.map(|outcome| match outcome {
            Arm64Outcome::Returned(val) => InvokeStep::Returned(Some(val)),
            Arm64Outcome::Exited(code) => InvokeStep::Exited(code as i64),
            Arm64Outcome::Budget => InvokeStep::Budget,
            Arm64Outcome::HostCallback(addr) => InvokeStep::HostCallback(addr),
        })
    }

    fn prepare_callback(
        &self,
        stub_addr: u64,
        entry: &CallbackEntry,
    ) -> Result<PreparedCallback, (i32, String)> {
        match entry {
            CallbackEntry::V1(_, _) => Err((
                -5,
                format!("unregistered v2 host callback {stub_addr:#x}"),
            )),
            CallbackEntry::V2(sig, cb_fn, user_data) => {
                let (args, sret_addr) = self.extract_callback_args(sig).map_err(|e| (-4, e))?;
                Ok(PreparedCallback::V2 {
                    cb_fn: *cb_fn,
                    user_data: *user_data,
                    args,
                    ret_kind: sig.ret_kind,
                    ret_size: sig.ret_size,
                    sret_addr,
                })
            }
        }
    }

    fn finish_callback(&mut self, completed: CompletedCallback) -> Result<(), String> {
        match completed {
            CompletedCallback::V1 { .. } => {
                Err("v1 raw x64 host callback is not supported on ARM64".to_string())
            }
            CompletedCallback::V2 {
                ret_kind,
                ret_size,
                sret_addr,
                val,
            } => self.write_callback_ret(ret_kind, ret_size, sret_addr, &val),
        }
    }

    fn finish_call_v2(
        &mut self,
        _frame: Self::CallV2Frame,
        step_val: Option<Option<WireVal>>,
        want_ret: bool,
    ) -> Option<WireVal> {
        if want_ret {
            step_val.flatten()
        } else {
            None
        }
    }

    fn before_destroy(&mut self) {
        self.set_worker_callback_handler(None);
    }
}

// ---------------------------------------------------------------------------
// Unified re-entrant step loop & background worker callback bridge
// ---------------------------------------------------------------------------

/// Runs the active guest call until return, exit, budget exhaustion, or error,
/// dispatching any registered v1/v2 host callbacks without holding any active
/// `&mut` borrow of `(*host).backend` across re-entrant host calls.
pub(crate) unsafe fn run_step_loop(
    host: *mut WireDllHost,
    budget: u64,
) -> Result<Option<WireVal>, (i32, String)> {
    let mut remaining = budget;
    loop {
        let step = { (*host).backend.step_call(&mut remaining) };
        match step {
            Ok(InvokeStep::Returned(val)) => return Ok(val),
            Ok(InvokeStep::Exited(code)) => {
                return Err((-2, format!("export exited with code {code}")));
            }
            Ok(InvokeStep::Budget) => {
                return Err((-3, "export exceeded budget".into()));
            }
            Ok(InvokeStep::HostCallback(stub_addr)) => {
                let entry = {
                    let tbl = (*host)
                        .callbacks
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    callback_index(stub_addr)
                        .and_then(|idx| tbl.get(idx))
                        .and_then(|e| e.clone())
                };
                let Some(entry) = entry else {
                    return Err((-5, format!("unregistered host callback {stub_addr:#x}")));
                };
                let prepared = { (*host).backend.prepare_callback(stub_addr, &entry)? };
                let completed = match prepared {
                    PreparedCallback::V1 {
                        cb_fn,
                        user_data,
                        mut frame,
                    } => {
                        let rc = {
                            let _cb_guard = (*host).callback_lock.lock();
                            cb_fn(host, user_data, &mut frame)
                        };
                        if rc != 0 {
                            return Err((
                                -5,
                                format!("host callback {stub_addr:#x} failed with code {rc}"),
                            ));
                        }
                        CompletedCallback::V1 {
                            ret_rax: frame.ret_rax,
                            ret_xmm0: frame.ret_xmm0,
                            ret_flags: frame.ret_flags,
                        }
                    }
                    PreparedCallback::V2 {
                        cb_fn,
                        user_data,
                        args,
                        ret_kind,
                        ret_size,
                        sret_addr,
                    } => {
                        let mut ret_val = WireVal::void();
                        let rc = {
                            let _cb_guard = (*host).callback_lock.lock();
                            cb_fn(
                                host,
                                user_data,
                                if args.is_empty() {
                                    std::ptr::null()
                                } else {
                                    args.as_ptr()
                                },
                                args.len(),
                                &mut ret_val,
                            )
                        };
                        if rc != 0 {
                            return Err((
                                -5,
                                format!("host callback v2 {stub_addr:#x} failed with code {rc}"),
                            ));
                        }
                        CompletedCallback::V2 {
                            ret_kind,
                            ret_size,
                            sret_addr,
                            val: ret_val,
                        }
                    }
                };
                {
                    (*host)
                        .backend
                        .finish_callback(completed)
                        .map_err(|e| (-4, e))?;
                }
            }
            Err(e) => return Err((-4, e)),
        }
    }
}

/// Installs the serialized background-vCPU host callback handler when backed by `Arm64Ir`.
unsafe fn install_worker_callbacks(host: *mut WireDllHost) {
    let host_addr = host as usize;
    let callbacks = Arc::clone(&(*host).callbacks);
    let callback_lock = Arc::clone(&(*host).callback_lock);
    let HostBackend::Arm64Ir(proc) = &(*host).backend else {
        return;
    };
    proc.set_worker_callback_handler(Some(Arc::new(move |stub_addr, abi, cpu, mem| {
        let entry = {
            let tbl = callbacks.read().unwrap_or_else(|e| e.into_inner());
            callback_index(stub_addr)
                .and_then(|idx| tbl.get(idx))
                .and_then(|e| e.clone())
        };
        let Some(entry) = entry else {
            return Err(format!("unregistered host callback {stub_addr:#x}"));
        };
        match entry {
            CallbackEntry::V1(_, _) => Err(format!(
                "v1 raw x64 host callback {stub_addr:#x} is not supported on ARM64 worker"
            )),
            CallbackEntry::V2(sig, cb_fn, user_data) => {
                let (cb_args, cb_sret) =
                    wire::arm64::abi::extract_callback_args(abi, cpu, mem, &sig)?;
                let mut ret_val = WireVal::void();
                let rc = {
                    let _cb_guard = callback_lock.lock();
                    cb_fn(
                        host_addr as *mut WireDllHost,
                        user_data,
                        if cb_args.is_empty() {
                            std::ptr::null()
                        } else {
                            cb_args.as_ptr()
                        },
                        cb_args.len(),
                        &mut ret_val,
                    )
                };
                if rc != 0 {
                    return Err(format!(
                        "host callback v2 {stub_addr:#x} failed with code {rc}"
                    ));
                }
                wire::arm64::process::write_callback_ret_state(
                    cpu,
                    mem,
                    sig.ret_kind,
                    sig.ret_size,
                    cb_sret,
                    &ret_val,
                )
            }
        }
    })));
}
