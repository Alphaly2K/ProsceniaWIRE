//! Native AArch64 JIT compiler (`WireIR -> ARM64`) for non-iOS ARM64 hosts.
//!
//! Strict No-JIT gate:
//! - Executable memory (`MAP_JIT`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`,
//!   `mprotect(PROT_EXEC)`) is compiled ONLY under:
//!   `#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux", target_os = "android")))]`
//! - On iOS (`target_os = "ios"`) and non-AArch64 hosts, `SharedJitCache` and `JitExecutor`
//!   are zero-cost stubs reporting `is_supported() == false`, guaranteeing zero runtime codegen.
//! - When `jit_enabled == false` (`forbid_jit == 1`), no `MAP_JIT` / executable slabs are ever allocated.

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
use crate::ir::interp::{IrCpuState, IrOutcome};
#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
use crate::ir::memory::GuestMemory;
#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
use crate::ir::ops::IrBlock;
#[cfg(test)]
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
use std::sync::Arc;

/// Exit codes returned by the JIT entry trampoline.
pub const JIT_EXIT_DISPATCH: u32 = 0;
pub const JIT_EXIT_BUDGET: u32 = 1;
pub const JIT_EXIT_SAFEPOINT: u32 = 2;
pub const JIT_EXIT_FAULT: u32 = 3;
pub const JIT_EXIT_HOST_STUB: u32 = 4;
pub const JIT_EXIT_HLE_FALLBACK: u32 = 5;

pub const TLB_ENTRIES: usize = 512;
pub const TLB_INVALID_TAG: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JitTlbSlot {
    pub tag_rd: u64,
    pub tag_wr: u64,
    pub page_ptr: *mut u8,
    pub _pad: u64,
}

impl Default for JitTlbSlot {
    fn default() -> Self {
        Self {
            tag_rd: TLB_INVALID_TAG,
            tag_wr: TLB_INVALID_TAG,
            page_ptr: std::ptr::null_mut(),
            _pad: 0,
        }
    }
}

#[repr(C)]
pub struct JitHelpers {
    pub mem_read_slow: extern "C" fn(*mut std::ffi::c_void, u64, u32, u32, *mut u64) -> i32,
    pub mem_write_slow: extern "C" fn(*mut std::ffi::c_void, u64, u32, u64) -> i32,
    pub mem_read_u128_slow: extern "C" fn(*mut std::ffi::c_void, u64, *mut u128) -> i32,
    pub mem_write_u128_slow: extern "C" fn(*mut std::ffi::c_void, u64, u64, u64) -> i32,
    pub tlb_fill_rd: extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, u64) -> i32,
    pub tlb_fill_wr: extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, u64) -> i32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_failed: u64,
    pub blocks_invalidated: u64,
    pub patched_links: u64,
    pub entries: u64,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use super::{
        JitHelpers, JitStats, JitTlbSlot, JIT_EXIT_BUDGET, JIT_EXIT_DISPATCH, JIT_EXIT_FAULT,
        JIT_EXIT_HLE_FALLBACK, JIT_EXIT_HOST_STUB, JIT_EXIT_SAFEPOINT, TLB_ENTRIES,
        TLB_INVALID_TAG,
    };
    use crate::ir::bcl_hle::BclHleStats;
    use crate::ir::interp::{IrCpuState, IrOutcome};
    use crate::ir::memory::{GuestMemory, PageCell, FLAT_ARENA_SIZE, PAGE_SIZE};
    use crate::ir::ops::{
        AtomicRmwKind, BlockTerm, Cond, FaultSite, IrBlock, RegId, SysReg, VecOpKind, Width,
        WireOp, FP_BASE, TMP_BASE, ZERO_REG,
    };
    use crate::ir::FxBuildHasher;

    const TLB_MASK: usize = TLB_ENTRIES - 1;

    const DISPATCH_BITS: u32 = 18;
    const DISPATCH_ENTRIES: usize = 1 << DISPATCH_BITS; // 262144 (2 MiB)
    const DISPATCH_MASK: usize = DISPATCH_ENTRIES - 1;

    const DEFAULT_CNTFRQ_EL0: u64 = 24_000_000;
    const SLAB_SIZE: usize = 64 * 1024 * 1024;
    const _PAGE_SIZE_CHECK: () = assert!(PAGE_SIZE == 4096);
    const PAGE_MASK: u64 = PAGE_SIZE - 1;
    const MAX_BLOCK_OPS: usize = 256;
    const FLAT_ARENA_SHIFT: u32 = FLAT_ARENA_SIZE.trailing_zeros();
    const FLAT_PERM_TABLE_LEN: usize = (FLAT_ARENA_SIZE / PAGE_SIZE) as usize;
    const _: () = assert!(FLAT_ARENA_SIZE.is_power_of_two() && FLAT_ARENA_SIZE >= PAGE_SIZE);

    /// Shared read-only zero-filled permission table (zero physical RSS, zero PROT_EXEC)
    /// installed in `X_PERM_BASE` when `frame.flat_arena_size == 0` (e.g. Win64 `Memory64`
    /// or sparse-only mode), so flat-arena fast paths observe perm=0 and branch cleanly to
    /// the out-of-line L1 TLB / slow-helper fallback with zero extra hot-path instructions.
    fn zero_perm_table_ptr() -> *const u8 {
        static PTR: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *PTR.get_or_init(|| {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    FLAT_PERM_TABLE_LEN,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            assert!(
                ptr != libc::MAP_FAILED && !ptr.is_null(),
                "WireIR JIT zero perm table mmap failed"
            );
            ptr as usize
        }) as *const u8
    }

    // -----------------------------------------------------------------------
    // Fixed C-ABI structures shared between Rust and emitted AArch64 code
    // -----------------------------------------------------------------------

    /// Per-vCPU TLB table with `Arc<PageCell>` pins so concurrent `unmap_region`
    /// on another thread can never free memory underneath an executing JIT block.
    pub struct JitTlbState {
        pub slots: Box<[JitTlbSlot; TLB_ENTRIES]>,
        pub pins: Box<[Option<Arc<PageCell>>; TLB_ENTRIES]>,
        pub epoch: u64,
    }

    impl JitTlbState {
        pub fn new() -> Self {
            Self {
                slots: vec![JitTlbSlot::default(); TLB_ENTRIES]
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .expect("TLB size"),
                pins: (0..TLB_ENTRIES)
                    .map(|_| None)
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .ok()
                    .expect("TLB pins size"),
                epoch: 0,
            }
        }

        pub fn clear(&mut self) {
            for s in self.slots.iter_mut() {
                *s = JitTlbSlot::default();
            }
            for p in self.pins.iter_mut() {
                *p = None;
            }
        }

        #[inline]
        pub fn sync_epoch(&mut self, mem: &GuestMemory) {
            let cur = mem.epoch();
            if cur != self.epoch {
                self.clear();
                self.epoch = cur;
            }
        }
    }

    #[repr(C)]
    pub struct JitCpuFrame {
        pub gpr: [u64; 32],                    // 0
        pub vec: [u128; 32],                   // 256
        pub tmp: [u64; 16],                    // 768
        pub pc: u64,                           // 896
        pub nzcv: u32,                         // 904
        pub fpcr: u32,                         // 908
        pub fpsr: u32,                         // 912
        pub exit_code: u32,                    // 916
        pub tpidr_el0: u64,                    // 920
        pub tpidrro_el0: u64,                  // 928
        pub retired: u64,                      // 936
        pub budget_limit: u64,                 // 944
        pub fault_pc: u64,                     // 952
        pub fault_addr: u64,                   // 960
        pub fault_is_write: u32,               // 968
        pub _pad0: u32,                        // 972
        pub safepoint_ptr: *const AtomicI32,   // 976
        pub tlb_slots_ptr: *mut JitTlbSlot,    // 984
        pub tlb_state_ptr: *mut c_void,        // 992
        pub dispatch_ptr: *const AtomicPtr<u8>,// 1000
        pub helpers_ptr: *const JitHelpers,    // 1008
        pub mem_ctx: *mut c_void,              // 1016
        pub sentinel_ret_pc: u64,              // 1024
        pub stub_lo: u64,                      // 1032
        pub stub_len: u64,                     // 1040
        pub chained: u64,                      // 1048
        pub tls_row_ptr: *const AtomicU64,     // 1056
        pub tls_inline_keys: u64,              // 1064
        pub guest_tid: u64,                    // 1072
        pub flat_mem_base: *mut u8,            // 1080
        pub flat_perm_base: *const u8,         // 1088
        pub flat_arena_size: u64,              // 1096
        pub flat_guest_base: u64,              // 1104
        pub hle_sparse_read: Option<crate::ir::bcl_hle::SparseReadFn>, // 1112
        pub hle_sparse_ctx: *const c_void,     // 1120
    }

    impl JitCpuFrame {
        #[inline]
        pub fn zeroed() -> Self {
            Self {
                gpr: [0; 32],
                vec: [0; 32],
                tmp: [0; 16],
                pc: 0,
                nzcv: 0,
                fpcr: 0,
                fpsr: 0,
                exit_code: JIT_EXIT_DISPATCH,
                tpidr_el0: 0,
                tpidrro_el0: 0,
                retired: 0,
                budget_limit: 0,
                fault_pc: 0,
                fault_addr: 0,
                fault_is_write: 0,
                _pad0: 0,
                safepoint_ptr: &ZERO_SAFEPOINT,
                tlb_slots_ptr: std::ptr::null_mut(),
                tlb_state_ptr: std::ptr::null_mut(),
                dispatch_ptr: std::ptr::null(),
                helpers_ptr: std::ptr::null(),
                mem_ctx: std::ptr::null_mut(),
                sentinel_ret_pc: 0,
                stub_lo: 0,
                stub_len: 0,
                chained: 0,
                tls_row_ptr: std::ptr::null(),
                tls_inline_keys: 0,
                guest_tid: 0,
                flat_mem_base: std::ptr::null_mut(),
                flat_perm_base: std::ptr::null(),
                flat_arena_size: 0,
                flat_guest_base: 0,
                hle_sparse_read: None,
                hle_sparse_ctx: std::ptr::null(),
            }
        }
    }

    const OFF_GPR: u32 = 0;
    const OFF_VEC: u32 = 256;
    const OFF_TMP: u32 = 768;
    const OFF_PC: u32 = 896;
    const OFF_NZCV: u32 = 904;
    const OFF_FPCR: u32 = 908;
    const OFF_FPSR: u32 = 912;
    const OFF_EXIT_CODE: u32 = 916;
    const OFF_TPIDR_EL0: u32 = 920;
    const OFF_TPIDRRO_EL0: u32 = 928;
    const OFF_RETIRED: u32 = 936;
    const OFF_BUDGET_LIMIT: u32 = 944;
    const OFF_FAULT_PC: u32 = 952;
    const OFF_FAULT_ADDR: u32 = 960;
    const OFF_FAULT_IS_WRITE: u32 = 968;
    const OFF_SAFEPOINT_PTR: u32 = 976;
    const OFF_TLB_SLOTS_PTR: u32 = 984;
    const OFF_TLB_STATE_PTR: u32 = 992;
    const OFF_DISPATCH_PTR: u32 = 1000;
    const OFF_HELPERS_PTR: u32 = 1008;
    const OFF_MEM_CTX: u32 = 1016;
    #[allow(dead_code)]
    const OFF_SENTINEL_RET_PC: u32 = 1024;
    const OFF_STUB_LO: u32 = 1032;
    const OFF_STUB_LEN: u32 = 1040;
    const OFF_TLS_ROW_PTR: u32 = 1056;
    const OFF_TLS_INLINE_KEYS: u32 = 1064;
    const OFF_GUEST_TID: u32 = 1072;
    const OFF_FLAT_MEM_BASE: u32 = 1080;
    const OFF_FLAT_PERM_BASE: u32 = 1088;
    const OFF_FLAT_ARENA_SIZE: u32 = 1096;
    const OFF_FLAT_GUEST_BASE: u32 = 1104;

    const OFF_H_READ_SLOW: u32 = 0;
    const OFF_H_WRITE_SLOW: u32 = 8;
    const OFF_H_READ128_SLOW: u32 = 16;
    const OFF_H_WRITE128_SLOW: u32 = 24;
    const OFF_H_TLB_FILL_RD: u32 = 32;
    const OFF_H_TLB_FILL_WR: u32 = 40;

    const _: () = assert!(std::mem::size_of::<JitTlbSlot>() == 32);
    const _: () = assert!(std::mem::offset_of!(JitTlbSlot, tag_rd) == 0);
    const _: () = assert!(std::mem::offset_of!(JitTlbSlot, tag_wr) == 8);
    const _: () = assert!(std::mem::offset_of!(JitTlbSlot, page_ptr) == 16);

    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, gpr) == OFF_GPR as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, vec) == OFF_VEC as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, tmp) == OFF_TMP as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, pc) == OFF_PC as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, nzcv) == OFF_NZCV as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, fpcr) == OFF_FPCR as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, fpsr) == OFF_FPSR as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, exit_code) == OFF_EXIT_CODE as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, tpidr_el0) == OFF_TPIDR_EL0 as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, tpidrro_el0) == OFF_TPIDRRO_EL0 as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, retired) == OFF_RETIRED as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, budget_limit) == OFF_BUDGET_LIMIT as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, fault_pc) == OFF_FAULT_PC as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, fault_addr) == OFF_FAULT_ADDR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, fault_is_write) == OFF_FAULT_IS_WRITE as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, safepoint_ptr) == OFF_SAFEPOINT_PTR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, tlb_slots_ptr) == OFF_TLB_SLOTS_PTR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, tlb_state_ptr) == OFF_TLB_STATE_PTR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, dispatch_ptr) == OFF_DISPATCH_PTR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, helpers_ptr) == OFF_HELPERS_PTR as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, mem_ctx) == OFF_MEM_CTX as usize);
    const _: () = assert!(
        std::mem::offset_of!(JitCpuFrame, sentinel_ret_pc) == OFF_SENTINEL_RET_PC as usize
    );
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, stub_lo) == OFF_STUB_LO as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, stub_len) == OFF_STUB_LEN as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, tls_row_ptr) == OFF_TLS_ROW_PTR as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, tls_inline_keys) == OFF_TLS_INLINE_KEYS as usize);
    const _: () = assert!(std::mem::offset_of!(JitCpuFrame, guest_tid) == OFF_GUEST_TID as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, flat_mem_base) == OFF_FLAT_MEM_BASE as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitCpuFrame, flat_perm_base) == OFF_FLAT_PERM_BASE as usize);
    const _: () = assert!(
        std::mem::offset_of!(JitCpuFrame, flat_arena_size) == OFF_FLAT_ARENA_SIZE as usize
    );
    const _: () = assert!(
        std::mem::offset_of!(JitCpuFrame, flat_guest_base) == OFF_FLAT_GUEST_BASE as usize
    );

    const _: () = assert!(std::mem::offset_of!(JitHelpers, mem_read_slow) == OFF_H_READ_SLOW as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitHelpers, mem_write_slow) == OFF_H_WRITE_SLOW as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitHelpers, mem_read_u128_slow) == OFF_H_READ128_SLOW as usize);
    const _: () = assert!(
        std::mem::offset_of!(JitHelpers, mem_write_u128_slow) == OFF_H_WRITE128_SLOW as usize
    );
    const _: () =
        assert!(std::mem::offset_of!(JitHelpers, tlb_fill_rd) == OFF_H_TLB_FILL_RD as usize);
    const _: () =
        assert!(std::mem::offset_of!(JitHelpers, tlb_fill_wr) == OFF_H_TLB_FILL_WR as usize);

    static ZERO_SAFEPOINT: AtomicI32 = AtomicI32::new(0);

    pub(super) static JIT_HELPERS: JitHelpers = JitHelpers {
        mem_read_slow: helper_mem_read_slow,
        mem_write_slow: helper_mem_write_slow,
        mem_read_u128_slow: helper_mem_read_u128_slow,
        mem_write_u128_slow: helper_mem_write_u128_slow,
        tlb_fill_rd: helper_tlb_fill_rd,
        tlb_fill_wr: helper_tlb_fill_wr,
    };

    // -----------------------------------------------------------------------
    // Slow-path C-ABI memory & TLB helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn tlb_index(addr: u64) -> usize {
        ((addr >> 12) as usize) & TLB_MASK
    }

    #[inline]
    pub(super) fn dispatch_index(pc: u64) -> usize {
        (((pc >> 2) ^ (pc >> 20)) as usize) & DISPATCH_MASK
    }

    extern "C" fn helper_mem_read_slow(
        mem: *mut c_void,
        addr: u64,
        width: u32,
        signed: u32,
        out: *mut u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let res = match width {
            1 => mem.read_u8(addr).map(|v| {
                if signed != 0 {
                    (v as i8 as i64) as u64
                } else {
                    v as u64
                }
            }),
            2 => mem.read_u16(addr).map(|v| {
                if signed != 0 {
                    (v as i16 as i64) as u64
                } else {
                    v as u64
                }
            }),
            4 => mem.read_u32(addr).map(|v| {
                if signed != 0 {
                    (v as i32 as i64) as u64
                } else {
                    v as u64
                }
            }),
            8 => mem.read_u64(addr),
            _ => return 0,
        };
        match res {
            Ok(v) => {
                unsafe { *out = v };
                1
            }
            Err(_) => 0,
        }
    }

    extern "C" fn helper_mem_write_slow(
        mem: *mut c_void,
        addr: u64,
        width: u32,
        val: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let res = match width {
            1 => mem.write_u8(addr, val as u8),
            2 => mem.write_u16(addr, val as u16),
            4 => mem.write_u32(addr, val as u32),
            8 => mem.write_u64(addr, val),
            _ => return 0,
        };
        if res.is_ok() {
            1
        } else {
            0
        }
    }

    extern "C" fn helper_mem_read_u128_slow(
        mem: *mut c_void,
        addr: u64,
        out: *mut u128,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        match mem.read_u128(addr) {
            Ok(v) => {
                unsafe { *out = v };
                1
            }
            Err(_) => 0,
        }
    }

    extern "C" fn helper_mem_write_u128_slow(
        mem: *mut c_void,
        addr: u64,
        val_lo: u64,
        val_hi: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let val = (val_lo as u128) | ((val_hi as u128) << 64);
        if mem.write_u128(addr, val).is_ok() {
            1
        } else {
            0
        }
    }

    extern "C" fn helper_tlb_fill_rd(
        mem: *mut c_void,
        tlb: *mut c_void,
        addr: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let tlb = unsafe { &mut *(tlb as *mut JitTlbState) };
        tlb.sync_epoch(mem);
        let page_base = addr & !PAGE_MASK;
        let Some(page) = mem.lookup_page(page_base) else {
            return 0;
        };
        let perm = page.perm();
        if !perm.can_read() {
            return 0;
        }
        let idx = tlb_index(addr);
        let ptr = page.as_ptr();
        tlb.slots[idx] = JitTlbSlot {
            tag_rd: page_base,
            tag_wr: if perm.can_write() {
                page_base
            } else {
                TLB_INVALID_TAG
            },
            page_ptr: ptr,
            _pad: 0,
        };
        tlb.pins[idx] = Some(page);
        1
    }

    extern "C" fn helper_tlb_fill_wr(
        mem: *mut c_void,
        tlb: *mut c_void,
        addr: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let tlb = unsafe { &mut *(tlb as *mut JitTlbState) };
        tlb.sync_epoch(mem);
        let page_base = addr & !PAGE_MASK;
        let Some(page) = mem.lookup_page(page_base) else {
            return 0;
        };
        let perm = page.perm();
        if !perm.can_write() {
            return 0;
        }
        let idx = tlb_index(addr);
        let ptr = page.as_ptr();
        tlb.slots[idx] = JitTlbSlot {
            tag_rd: if perm.can_read() {
                page_base
            } else {
                TLB_INVALID_TAG
            },
            tag_wr: page_base,
            page_ptr: ptr,
            _pad: 0,
        };
        tlb.pins[idx] = Some(page);
        1
    }

    // -----------------------------------------------------------------------
    // W^X Executable Code Buffer (macOS MAP_JIT + APRR, Linux/Android RW->RX)
    // -----------------------------------------------------------------------

    #[cfg(target_os = "macos")]
    extern "C" {
        fn pthread_jit_write_protect_np(enabled: libc::c_int);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    #[cfg(target_os = "macos")]
    struct JitWriteGuard;
    #[cfg(target_os = "macos")]
    impl JitWriteGuard {
        #[inline]
        fn enter() -> Self {
            unsafe { pthread_jit_write_protect_np(0) };
            Self
        }
    }
    #[cfg(target_os = "macos")]
    impl Drop for JitWriteGuard {
        #[inline]
        fn drop(&mut self) {
            unsafe { pthread_jit_write_protect_np(1) };
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn flush_icache_aarch64(ptr: *const u8, len: usize) {
        let step = 64usize;
        let mut p = (ptr as usize) & !(step - 1);
        let end = (ptr as usize) + len;
        while p < end {
            core::arch::asm!("dc cvau, {p}", p = in(reg) p, options(nostack, preserves_flags));
            p += step;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        p = (ptr as usize) & !(step - 1);
        while p < end {
            core::arch::asm!("ic ivau, {p}", p = in(reg) p, options(nostack, preserves_flags));
            p += step;
        }
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }

    struct CodeSlab {
        ptr: *mut u8,
        len: usize,
        used: usize,
    }

    unsafe impl Send for CodeSlab {}
    unsafe impl Sync for CodeSlab {}

    impl Drop for CodeSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    libc::munmap(self.ptr.cast::<c_void>(), self.len);
                }
            }
        }
    }

    struct CodeBuffer {
        slabs: Vec<CodeSlab>,
        /// Retired slabs kept alive until `SharedJitCache` is dropped so concurrent
        /// vCPU threads never experience UAF / overwritten code during invalidations.
        retired_slabs: Vec<CodeSlab>,
        default_slab_size: usize,
    }

    impl CodeBuffer {
        fn with_slab_size(default_slab_size: usize) -> Self {
            Self {
                slabs: Vec::new(),
                retired_slabs: Vec::new(),
                default_slab_size,
            }
        }

        fn retire_all(&mut self) {
            self.retired_slabs.append(&mut self.slabs);
        }

        fn alloc_slab(&mut self, min_bytes: usize) -> Result<(), String> {
            let len = min_bytes.max(self.default_slab_size).next_multiple_of(4096);
            #[cfg(target_os = "macos")]
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err("WireIR AArch64 JIT mmap failed".into());
            }
            self.slabs.push(CodeSlab {
                ptr: ptr.cast::<u8>(),
                len,
                used: 0,
            });
            Ok(())
        }

        /// Emit a compiled block with a 16-byte header `[epoch: u64, guest_pc: u64]`
        /// immediately before the 16-byte aligned entry point.
        /// Returns the entry pointer (`header + 16`).
        fn emit_block(
            &mut self,
            epoch: u64,
            guest_pc: u64,
            words: &[u32],
        ) -> Result<*const u8, String> {
            let header_bytes = 16usize;
            let code_bytes = words.len() * 4;
            let total = (header_bytes + code_bytes).next_multiple_of(16);
            if self
                .slabs
                .last()
                .is_none_or(|s| s.used.saturating_add(total) > s.len)
            {
                self.alloc_slab(total)?;
            }
            let slab = self.slabs.last_mut().unwrap();
            let base = unsafe { slab.ptr.add(slab.used) };
            let entry = unsafe { base.add(header_bytes) };

            let hdr: [u64; 2] = [epoch, guest_pc];

            #[cfg(target_os = "macos")]
            {
                let _guard = JitWriteGuard::enter();
                unsafe {
                    std::ptr::copy_nonoverlapping(hdr.as_ptr() as *const u8, base, header_bytes);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, entry, code_bytes);
                    sys_icache_invalidate(base.cast::<c_void>(), total);
                }
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            unsafe {
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
                std::ptr::copy_nonoverlapping(hdr.as_ptr() as *const u8, base, header_bytes);
                std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, entry, code_bytes);
                flush_icache_aarch64(base, total);
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_EXEC,
                );
            }
            slab.used += total;
            Ok(entry)
        }

        fn emit_raw_words(&mut self, words: &[u32]) -> Result<*const u8, String> {
            let nbytes = words.len() * 4;
            let aligned = nbytes.next_multiple_of(16);
            if self
                .slabs
                .last()
                .is_none_or(|s| s.used.saturating_add(aligned) > s.len)
            {
                self.alloc_slab(aligned)?;
            }
            let slab = self.slabs.last_mut().unwrap();
            let dst = unsafe { slab.ptr.add(slab.used) };
            #[cfg(target_os = "macos")]
            {
                let _guard = JitWriteGuard::enter();
                unsafe {
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, dst, nbytes);
                    sys_icache_invalidate(dst.cast::<c_void>(), nbytes);
                }
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            unsafe {
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
                std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, dst, nbytes);
                flush_icache_aarch64(dst, nbytes);
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_EXEC,
                );
            }
            slab.used += aligned;
            Ok(dst)
        }

        /// Patch an emitted `NOP` / `B` instruction to an unconditional `B target` (macOS only;
        /// on Linux/Android we avoid toggling `mprotect` on live slabs executed by peer threads).
        #[cfg(target_os = "macos")]
        fn patch_branch(&self, branch_ptr: *mut u32, target: *const u8) -> bool {
            let diff_bytes = (target as isize).wrapping_sub(branch_ptr as isize);
            if (diff_bytes & 3) != 0 {
                return false;
            }
            let diff_words = diff_bytes >> 2;
            if !(-(1 << 25)..(1 << 25)).contains(&diff_words) {
                return false;
            }
            let insn: u32 = 0x1400_0000 | ((diff_words as u32) & 0x03ff_ffff);
            let _guard = JitWriteGuard::enter();
            unsafe {
                branch_ptr.write(insn);
                sys_icache_invalidate(branch_ptr.cast::<c_void>(), 4);
            }
            true
        }

        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn patch_branch(&self, _branch_ptr: *mut u32, _target: *const u8) -> bool {
            false
        }

        #[cfg(target_os = "macos")]
        fn unpatch_branch(&self, branch_ptr: *mut u32) {
            let _guard = JitWriteGuard::enter();
            unsafe {
                branch_ptr.write(0xD503_201F); // NOP
                sys_icache_invalidate(branch_ptr.cast::<c_void>(), 4);
            }
        }

        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn unpatch_branch(&self, _branch_ptr: *mut u32) {}
    }

    // -----------------------------------------------------------------------
    // AArch64 Instruction Emitter
    // -----------------------------------------------------------------------

    // Fixed callee-saved registers inside emitted JIT code:
    const X_FRAME: u32 = 19; // *mut JitCpuFrame
    const X_MEM_BASE: u32 = 20; // *mut u8 flat-arena base (0 when flat_arena_size == 0)
    const X_PIN_SP: u32 = 21; // globally pinned guest gpr[31] (SP), callee-saved
    const X_RET: u32 = 22; // retired counter (u64)
    const X_BUD: u32 = 23; // budget limit (u64)
    const X_PIN_20: u32 = 24; // globally pinned guest gpr[20] (X20), callee-saved
    const X_DISP: u32 = 25; // *const AtomicPtr<u8> (262144 entries)
    const X_PIN_LR: u32 = 26; // globally pinned guest gpr[30] (LR), callee-saved
    const X_PERM_BASE: u32 = 27; // *const u8 flat-arena perm_table (or zero_perm_table_ptr())
    const X_PIN_19: u32 = 28; // globally pinned guest gpr[19] (X19), callee-saved
    const X_ZR: u32 = 31;
    const X_SP: u32 = 31;

    // Scratch registers (caller-saved; X0..X3 are also helper C-ABI args/returns)
    const T0: u32 = 9;
    const T1: u32 = 10;
    const T2: u32 = 11;
    const T3: u32 = 12;
    const T_EX0: u32 = 16;
    const T_EX1: u32 = 17;

    // Per-block GPR cache pool for non-pinned guest registers (3 caller-saved host regs).
    // Guest gpr[0..=4] (X4..X8), gpr[19] (X28), gpr[20] (X24), gpr[30]/LR (X26), and
    // gpr[31]/SP (X21) are globally pinned across ALL compiled blocks, eliminating
    // cross-block JitCpuFrame spills/reloads!
    const CACHE_POOL: [u32; 3] = [13, 14, 15];

    /// Globally pinned guest GPR -> host register mapping (valid across all blocks).
    #[inline]
    fn pinned_host_reg(guest: RegId) -> Option<u32> {
        match guest {
            0 => Some(4),
            1 => Some(5),
            2 => Some(6),
            3 => Some(7),
            4 => Some(8),
            19 => Some(X_PIN_19),
            20 => Some(X_PIN_20),
            30 => Some(X_PIN_LR),
            31 => Some(X_PIN_SP),
            _ => None,
        }
    }

    #[inline]
    fn emit_load_pinned_all(a: &mut Asm) {
        a.ldp_x(4, 5, X_FRAME, 0);
        a.ldp_x(6, 7, X_FRAME, 16);
        a.ldr_x(8, X_FRAME, 32);
        a.ldp_x(X_PIN_19, X_PIN_20, X_FRAME, 152);
        a.ldp_x(X_PIN_LR, X_PIN_SP, X_FRAME, 240);
    }

    #[inline]
    fn emit_store_pinned_all(a: &mut Asm) {
        a.stp_x(4, 5, X_FRAME, 0);
        a.stp_x(6, 7, X_FRAME, 16);
        a.str_x(8, X_FRAME, 32);
        a.stp_x(X_PIN_19, X_PIN_20, X_FRAME, 152);
        a.stp_x(X_PIN_LR, X_PIN_SP, X_FRAME, 240);
    }

    #[inline]
    fn emit_store_pinned_caller_saved(a: &mut Asm) {
        a.stp_x(4, 5, X_FRAME, 0);
        a.stp_x(6, 7, X_FRAME, 16);
        a.str_x(8, X_FRAME, 32);
    }

    #[inline]
    fn emit_reload_pinned_caller_saved(a: &mut Asm) {
        a.ldp_x(4, 5, X_FRAME, 0);
        a.ldp_x(6, 7, X_FRAME, 16);
        a.ldr_x(8, X_FRAME, 32);
    }

    struct Asm {
        code: Vec<u32>,
        overflow: bool,
    }

    impl Asm {
        fn new() -> Self {
            Self {
                code: Vec::with_capacity(128),
                overflow: false,
            }
        }
        #[inline]
        fn pos(&self) -> usize {
            self.code.len()
        }
        #[inline]
        fn emit(&mut self, insn: u32) {
            self.code.push(insn);
        }
        fn nop(&mut self) {
            self.emit(0xD503_201F);
        }
        fn ret(&mut self) {
            self.emit(0xD65F_03C0);
        }
        fn br(&mut self, rn: u32) {
            self.emit(0xD61F_0000 | ((rn & 31) << 5));
        }
        fn blr(&mut self, rn: u32) {
            self.emit(0xD63F_0000 | ((rn & 31) << 5));
        }
        fn b_placeholder(&mut self) -> usize {
            let idx = self.pos();
            self.emit(0x1400_0000);
            idx
        }
        fn b_cond_placeholder(&mut self, cond: u32) -> usize {
            let idx = self.pos();
            self.emit(0x5400_0000 | (cond & 0xF));
            idx
        }
        fn cbz_placeholder(&mut self, sf: u32, rt: u32) -> usize {
            let idx = self.pos();
            self.emit((sf << 31) | 0x3400_0000 | (rt & 31));
            idx
        }
        fn cbnz_placeholder(&mut self, sf: u32, rt: u32) -> usize {
            let idx = self.pos();
            self.emit((sf << 31) | 0x3500_0000 | (rt & 31));
            idx
        }
        fn tbz_placeholder(&mut self, rt: u32, bit: u32) -> usize {
            let idx = self.pos();
            let b5 = (bit >> 5) & 1;
            let b40 = bit & 0x1F;
            self.emit((b5 << 31) | 0x3600_0000 | (b40 << 19) | (rt & 31));
            idx
        }
        fn tbnz_placeholder(&mut self, rt: u32, bit: u32) -> usize {
            let idx = self.pos();
            let b5 = (bit >> 5) & 1;
            let b40 = bit & 0x1F;
            self.emit((b5 << 31) | 0x3700_0000 | (b40 << 19) | (rt & 31));
            idx
        }
        fn patch_b(&mut self, idx: usize, target: usize) {
            let diff = (target as isize) - (idx as isize);
            if !(-(1 << 25)..(1 << 25)).contains(&diff) {
                self.overflow = true;
                return;
            }
            self.code[idx] = 0x1400_0000 | ((diff as u32) & 0x03FF_FFFF);
        }
        fn patch_cond_or_cb(&mut self, idx: usize, target: usize) {
            let diff = (target as isize) - (idx as isize);
            if !(-(1 << 18)..(1 << 18)).contains(&diff) {
                self.overflow = true;
                return;
            }
            let imm19 = ((diff as u32) & 0x7_FFFF) << 5;
            self.code[idx] = (self.code[idx] & 0xFF00_001F) | imm19;
        }
        fn patch_tb(&mut self, idx: usize, target: usize) {
            let diff = (target as isize) - (idx as isize);
            if !(-(1 << 13)..(1 << 13)).contains(&diff) {
                self.overflow = true;
                return;
            }
            let imm14 = ((diff as u32) & 0x3FFF) << 5;
            self.code[idx] = (self.code[idx] & 0xFFF8_001F) | imm14;
        }

        // --- NZCV ---
        fn mrs_nzcv(&mut self, rd: u32) {
            self.emit(0xD53B_4200 | (rd & 31));
        }
        fn msr_nzcv(&mut self, rn: u32) {
            self.emit(0xD51B_4200 | (rn & 31));
        }

        // --- Moves / immediates ---
        fn movz(&mut self, sf: u32, rd: u32, imm16: u16, hw: u32) {
            self.emit((sf << 31) | 0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
        }
        fn movk(&mut self, sf: u32, rd: u32, imm16: u16, hw: u32) {
            self.emit((sf << 31) | 0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
        }
        fn mov_imm64(&mut self, rd: u32, val: u64) {
            if val == 0 {
                self.mov_reg(1, rd, X_ZR);
                return;
            }
            let h0 = (val & 0xFFFF) as u16;
            let h1 = ((val >> 16) & 0xFFFF) as u16;
            let h2 = ((val >> 32) & 0xFFFF) as u16;
            let h3 = ((val >> 48) & 0xFFFF) as u16;
            let mut emitted = false;
            for (hw, h) in [(0, h0), (1, h1), (2, h2), (3, h3)] {
                if h != 0 {
                    if !emitted {
                        self.movz(1, rd, h, hw);
                        emitted = true;
                    } else {
                        self.movk(1, rd, h, hw);
                    }
                }
            }
        }
        fn mov_imm32(&mut self, rd: u32, val: u32) {
            if val == 0 {
                self.mov_reg(0, rd, X_ZR);
                return;
            }
            let lo = (val & 0xFFFF) as u16;
            let hi = (val >> 16) as u16;
            if lo != 0 {
                self.movz(0, rd, lo, 0);
                if hi != 0 {
                    self.movk(0, rd, hi, 1);
                }
            } else {
                self.movz(0, rd, hi, 1);
            }
        }
        fn mov_reg(&mut self, sf: u32, rd: u32, rm: u32) {
            // ORR rd, XZR, rm
            self.emit((sf << 31) | 0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31));
        }

        // --- Load / Store ---
        fn ldr_x(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 8 == 0 && off / 8 < 4096);
            self.emit(0xF940_0000 | ((off / 8) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_b(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off < 4096);
            self.emit(0x3940_0000 | (off << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sb(&mut self, sf: u32, rt: u32, rn: u32, off: u32) {
            debug_assert!(off < 4096);
            let op = if sf != 0 { 0x3980_0000 } else { 0x39C0_0000 };
            self.emit(op | (off << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_h(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 2 == 0 && off / 2 < 4096);
            self.emit(0x7940_0000 | ((off / 2) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sh(&mut self, sf: u32, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 2 == 0 && off / 2 < 4096);
            let op = if sf != 0 { 0x7980_0000 } else { 0x79C0_0000 };
            self.emit(op | ((off / 2) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sw(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 4 == 0 && off / 4 < 4096);
            self.emit(0xB980_0000 | ((off / 4) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_x(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 8 == 0 && off / 8 < 4096);
            self.emit(0xF900_0000 | ((off / 8) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_w(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 4 == 0 && off / 4 < 4096);
            self.emit(0xB940_0000 | ((off / 4) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_w(&mut self, rt: u32, rn: u32, off: u32) {
            debug_assert!(off % 4 == 0 && off / 4 < 4096);
            self.emit(0xB900_0000 | ((off / 4) << 10) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_q(&mut self, vt: u32, rn: u32, off: u32) {
            debug_assert!(off % 16 == 0 && off / 16 < 4096);
            self.emit(0x3DC0_0000 | ((off / 16) << 10) | ((rn & 31) << 5) | (vt & 31));
        }
        fn str_q(&mut self, vt: u32, rn: u32, off: u32) {
            debug_assert!(off % 16 == 0 && off / 16 < 4096);
            self.emit(0x3D80_0000 | ((off / 16) << 10) | ((rn & 31) << 5) | (vt & 31));
        }
        fn ldr_s(&mut self, vt: u32, rn: u32, off: u32) {
            debug_assert!(off % 4 == 0 && off / 4 < 4096);
            self.emit(0xBD40_0000 | ((off / 4) << 10) | ((rn & 31) << 5) | (vt & 31));
        }
        fn ldr_d(&mut self, vt: u32, rn: u32, off: u32) {
            debug_assert!(off % 8 == 0 && off / 8 < 4096);
            self.emit(0xFD40_0000 | ((off / 8) << 10) | ((rn & 31) << 5) | (vt & 31));
        }
        fn ldur_x(&mut self, rt: u32, rn: u32, imm9: i32) {
            debug_assert!((-256..=255).contains(&imm9));
            let uimm9 = ((imm9 as u32) & 0x1FF) << 12;
            self.emit(0xF840_0000 | uimm9 | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_x_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
            // LDR rt, [rn, rm, LSL #3]
            self.emit(0xF860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        // Raw indexed memory ops `[base, off_reg]`
        fn ldr_b_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0x3860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sb_reg(&mut self, sf: u32, rt: u32, rn: u32, rm: u32) {
            let opc = if sf != 0 { 0b10 } else { 0b11 };
            self.emit(0x3820_6800 | (opc << 22) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_h_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0x7860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sh_reg(&mut self, sf: u32, rt: u32, rn: u32, rm: u32) {
            let opc = if sf != 0 { 0b10 } else { 0b11 };
            self.emit(0x7820_6800 | (opc << 22) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_w_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0xB860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_sw_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0xB8A0_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_x_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0xF860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn ldr_q_reg(&mut self, vt: u32, rn: u32, rm: u32) {
            self.emit(0x3CE0_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vt & 31));
        }
        fn str_b_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0x3820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_h_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0x7820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_w_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0xB820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_x_reg(&mut self, rt: u32, rn: u32, rm: u32) {
            self.emit(0xF820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
        }
        fn str_q_reg(&mut self, vt: u32, rn: u32, rm: u32) {
            self.emit(0x3CA0_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vt & 31));
        }
        fn stp_x(&mut self, rt1: u32, rt2: u32, rn: u32, off: i32) {
            let imm7 = ((off / 8) as u32) & 0x7F;
            self.emit(0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
        }
        fn ldp_x(&mut self, rt1: u32, rt2: u32, rn: u32, off: i32) {
            let imm7 = ((off / 8) as u32) & 0x7F;
            self.emit(0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
        }
        fn stp_w(&mut self, rt1: u32, rt2: u32, rn: u32, off: i32) {
            let imm7 = ((off / 4) as u32) & 0x7F;
            self.emit(0x2900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
        }
        fn ldp_w(&mut self, rt1: u32, rt2: u32, rn: u32, off: i32) {
            let imm7 = ((off / 4) as u32) & 0x7F;
            self.emit(0x2940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
        }
        // --- NEON Vector Arithmetic ---
        fn neon_int_bin(&mut self, is_sub: bool, is_128: bool, elem: Width, vd: u32, vn: u32, vm: u32) {
            let size = match elem {
                Width::W8 => 0u32,
                Width::W16 => 1u32,
                Width::W32 => 2u32,
                Width::W64 => 3u32,
                Width::W128 => unreachable!(),
            };
            let base = if is_sub { 0x2E20_8400 } else { 0x0E20_8400 };
            self.emit(
                base | (u32::from(is_128) << 30)
                    | (size << 22)
                    | ((vm & 31) << 16)
                    | ((vn & 31) << 5)
                    | (vd & 31),
            );
        }
        fn neon_fp_bin(&mut self, kind: VecOpKind, is_128: bool, is_64: bool, vd: u32, vn: u32, vm: u32) {
            let base = match kind {
                VecOpKind::Fadd => 0x0E20_D400,
                VecOpKind::Fsub => 0x0EA0_D400,
                VecOpKind::Fmul => 0x2E20_DC00,
                VecOpKind::Fdiv => 0x2E20_FC00,
                _ => unreachable!(),
            };
            self.emit(
                base | (u32::from(is_128) << 30)
                    | (u32::from(is_64) << 22)
                    | ((vm & 31) << 16)
                    | ((vn & 31) << 5)
                    | (vd & 31),
            );
        }
        fn neon_fmul_elem(&mut self, is_128: bool, is_64: bool, index: u8, vd: u32, vn: u32, vm: u32) {
            let m = (vm >> 4) & 1;
            let rm_lo = vm & 0xF;
            if is_64 {
                let h = (index & 1) as u32;
                self.emit(0x4FC0_9000 | (m << 20) | (rm_lo << 16) | (h << 11) | ((vn & 31) << 5) | (vd & 31));
            } else {
                let l = (index & 1) as u32;
                let h = ((index >> 1) & 1) as u32;
                self.emit(
                    0x0F80_9000
                        | (u32::from(is_128) << 30)
                        | (l << 21)
                        | (m << 20)
                        | (rm_lo << 16)
                        | (h << 11)
                        | ((vn & 31) << 5)
                        | (vd & 31),
                );
            }
        }
        fn neon_fcvtl_f32_to_f64(&mut self, is_128: bool, vd: u32, vn: u32) {
            // FCVTL Vd.2D, Vn.2S (0x0E61_7800) / FCVTL2 Vd.2D, Vn.4S (0x4E61_7800)
            let base = if is_128 { 0x4E61_7800 } else { 0x0E61_7800 };
            self.emit(base | ((vn & 31) << 5) | (vd & 31));
        }
        // --- Integer ALU ---
        fn add_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x0B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn adds_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x2B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sub_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x4B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn subs_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x6B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn adc(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn adcs(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x3A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sbc(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x5A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sbcs(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x7A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn add_imm(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit((sf << 31) | 0x1100_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sub_imm(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit((sf << 31) | 0x5100_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn cmp_reg(&mut self, sf: u32, rn: u32, rm: u32) {
            self.subs_reg(sf, X_ZR, rn, rm);
        }
        fn cmp_imm(&mut self, sf: u32, rn: u32, imm12: u32) {
            debug_assert!(imm12 < 4096);
            self.emit((sf << 31) | 0x7100_0000 | (imm12 << 10) | ((rn & 31) << 5) | X_ZR);
        }
        fn and_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x0A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn ands_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x6A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn orr_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x2A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn eor_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x4A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn bic_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x0A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn orn_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x2A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn eon_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x4A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn and_imm_0xfff(&mut self, sf: u32, rd: u32, rn: u32) {
            // AND rd, rn, #0xfff (N=sf, immr=0, imms=11)
            self.emit((sf << 31) | 0x1200_2C00 | (sf << 22) | ((rn & 31) << 5) | (rd & 31));
        }
        fn and_imm_4095(&mut self, sf: u32, rd: u32, rn: u32) {
            self.and_imm_0xfff(sf, rd, rn);
        }
        fn and_imm_tlb_mask(&mut self, rd: u32, rn: u32) {
            // AND Xd, Xn, #0x1ff000 (N=1, immr=52, imms=8 -> 9 ones rotated left by 12)
            self.emit(0x9274_2000 | ((rn & 31) << 5) | (rd & 31));
        }
        fn add_reg_lsr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, shift: u32) {
            // ADD rd, rn, rm, LSR #shift
            self.emit(
                (sf << 31)
                    | 0x0B40_0000
                    | ((rm & 31) << 16)
                    | ((shift & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn eor_reg_lsr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, shift: u32) {
            // EOR rd, rn, rm, LSR #shift
            self.emit(
                (sf << 31)
                    | 0x4A40_0000
                    | ((rm & 31) << 16)
                    | ((shift & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn emit_dispatch_index(&mut self, rd: u32, pc_reg: u32) {
            // rd = ((pc_reg >> 2) ^ (pc_reg >> 20)) & DISPATCH_MASK
            debug_assert!(rd != pc_reg);
            self.lsr_imm_64(rd, pc_reg, 20);
            self.eor_reg_lsr(1, rd, rd, pc_reg, 2);
            // AND Xd, Xd, #(2^DISPATCH_BITS - 1) (N=1, immr=0, imms=DISPATCH_BITS-1)
            self.emit(0x9240_0000 | ((DISPATCH_BITS - 1) << 10) | ((rd & 31) << 5) | (rd & 31));
        }
        fn and_imm_not_0xfff(&mut self, rd: u32, rn: u32) {
            // AND Xd, Xn, #!0xfff (N=1, immr=52, imms=51)
            self.emit(0x9274_CC00 | ((rn & 31) << 5) | (rd & 31));
        }
        fn and_imm_pow2_mask(&mut self, rd: u32, rn: u32, imms: u32) {
            // AND Xd, Xn, #(2^(imms+1) - 1) (N=1, immr=0; does NOT touch NZCV)
            debug_assert!(imms < 63);
            self.emit(0x9240_0000 | (imms << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn and_imm_bit1(&mut self, rd: u32, rn: u32) {
            // AND Xd, Xn, #2 (N=1, immr=63, imms=0; does NOT touch NZCV)
            self.emit(0x927F_0000 | ((rn & 31) << 5) | (rd & 31));
        }
        fn eor_imm_bit32(&mut self, rd: u32, rn: u32) {
            // EOR Xd, Xn, #0x1_0000_0000 (N=1, immr=32, imms=0; does NOT touch NZCV)
            debug_assert!(rd != X_ZR && rn != X_ZR);
            self.emit(0xD260_0000 | ((rn & 31) << 5) | (rd & 31));
        }
        fn orr_reg_lsr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, shift: u32) {
            // ORR rd, rn, rm, LSR #shift (does NOT touch NZCV)
            self.emit(
                (sf << 31)
                    | 0x2A40_0000
                    | ((rm & 31) << 16)
                    | ((shift & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn ands_imm_pow2_mask(&mut self, rn: u32, imms: u32) {
            // ANDS XZR, Xn, #(2^(imms+1) - 1) (N=1, immr=0)
            debug_assert!(imms < 63);
            self.emit(0xF240_001F | (imms << 10) | ((rn & 31) << 5));
        }
        fn ldaxr(&mut self, size: u32, rt: u32, rn: u32) {
            debug_assert!(size <= 3);
            self.emit((size << 30) | 0x085F_FC00 | ((rn & 31) << 5) | (rt & 31));
        }
        fn stlxr(&mut self, size: u32, rs: u32, rt: u32, rn: u32) {
            debug_assert!(size <= 3 && rs != rt && rs != rn);
            self.emit(
                (size << 30)
                    | 0x0800_FC00
                    | ((rs & 31) << 16)
                    | ((rn & 31) << 5)
                    | (rt & 31),
            );
        }
        fn clrex(&mut self) {
            self.emit(0xD503_3F5F);
        }
        fn dmb_ish(&mut self) {
            self.emit(0xD503_3BBF);
        }
        fn lsl_imm_64(&mut self, rd: u32, rn: u32, shift: u32) {
            debug_assert!(shift > 0 && shift < 64);
            let immr = 64 - shift;
            let imms = 63 - shift;
            self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn lsr_imm_64(&mut self, rd: u32, rn: u32, shift: u32) {
            debug_assert!(shift < 64);
            self.emit(0xD340_FC00 | (shift << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn lslv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn lsrv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn asrv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn rorv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_2C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn madd(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(
                (sf << 31)
                    | 0x1B00_0000
                    | ((rm & 31) << 16)
                    | ((ra & 31) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn msub(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(
                (sf << 31)
                    | 0x1B00_8000
                    | ((rm & 31) << 16)
                    | ((ra & 31) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn smaddl(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(0x9B20_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn smsubl(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(0x9B20_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn umaddl(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(0x9BA0_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn umsubl(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
            self.emit(0x9BA0_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn smulh(&mut self, rd: u32, rn: u32, rm: u32) {
            self.emit(0x9B40_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
            self.emit(0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn udiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sdiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
            self.emit((sf << 31) | 0x1AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
        }
        fn clz(&mut self, sf: u32, rd: u32, rn: u32) {
            self.emit((sf << 31) | 0x5AC0_1000 | ((rn & 31) << 5) | (rd & 31));
        }
        fn rbit(&mut self, sf: u32, rd: u32, rn: u32) {
            self.emit((sf << 31) | 0x5AC0_0000 | ((rn & 31) << 5) | (rd & 31));
        }
        fn rev16(&mut self, sf: u32, rd: u32, rn: u32) {
            self.emit((sf << 31) | 0x5AC0_0400 | ((rn & 31) << 5) | (rd & 31));
        }
        fn rev32(&mut self, rd: u32, rn: u32) {
            self.emit(0xDAC0_0800 | ((rn & 31) << 5) | (rd & 31));
        }
        fn rev(&mut self, sf: u32, rd: u32, rn: u32) {
            let opc = if sf != 0 { 0b11 } else { 0b10 };
            self.emit((sf << 31) | 0x5AC0_0000 | (opc << 10) | ((rn & 31) << 5) | (rd & 31));
        }
        fn sbfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
            self.emit(
                (sf << 31)
                    | 0x1300_0000
                    | (sf << 22)
                    | ((immr & 63) << 16)
                    | ((imms & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn ubfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
            self.emit(
                (sf << 31)
                    | 0x5300_0000
                    | (sf << 22)
                    | ((immr & 63) << 16)
                    | ((imms & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn bfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
            self.emit(
                (sf << 31)
                    | 0x3300_0000
                    | (sf << 22)
                    | ((immr & 63) << 16)
                    | ((imms & 63) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn extr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, lsb: u32) {
            let mask = if sf != 0 { 63 } else { 31 };
            self.emit(
                (sf << 31)
                    | 0x1380_0000
                    | (sf << 22)
                    | ((rm & 31) << 16)
                    | ((lsb & mask) << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn cset(&mut self, sf: u32, rd: u32, cond: u32) {
            self.emit((sf << 31) | 0x1A9F_07E0 | (((cond & 0xF) ^ 1) << 12) | (rd & 31));
        }
        fn csel(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
            self.emit(
                (sf << 31)
                    | 0x1A80_0000
                    | ((rm & 31) << 16)
                    | ((cond & 0xF) << 12)
                    | ((rn & 31) << 5)
                    | (rd & 31),
            );
        }
        fn ccmp_reg(&mut self, sf: u32, rn: u32, rm: u32, nzcv: u32, cond: u32) {
            self.emit(
                (sf << 31)
                    | 0x7A40_0000
                    | ((rm & 31) << 16)
                    | ((cond & 0xF) << 12)
                    | ((rn & 31) << 5)
                    | (nzcv & 0xF),
            );
        }

        // --- Scalar Floating-Point ---
        fn fmov_fp_to_gpr(&mut self, is_64: bool, rd: u32, vn: u32) {
            let (sf, ftype) = if is_64 { (1u32, 1u32) } else { (0u32, 0u32) };
            self.emit((sf << 31) | 0x1E26_0000 | (ftype << 22) | ((vn & 31) << 5) | (rd & 31));
        }
        fn fmov_gpr_to_fp(&mut self, is_64: bool, vd: u32, rn: u32) {
            let (sf, ftype) = if is_64 { (1u32, 1u32) } else { (0u32, 0u32) };
            self.emit((sf << 31) | 0x1E27_0000 | (ftype << 22) | ((rn & 31) << 5) | (vd & 31));
        }
        fn fmov_zero_to_fp(&mut self, is_64: bool, vd: u32) {
            self.fmov_gpr_to_fp(is_64, vd, X_ZR);
        }
        fn fadd(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_2800 | (ftype << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fsub(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_3800 | (ftype << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fmul(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_0800 | (ftype << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fdiv(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_1800 | (ftype << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fsqrt(&mut self, is_64: bool, vd: u32, vn: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E21_C000 | (ftype << 22) | ((vn & 31) << 5) | (vd & 31));
        }
        fn frint(&mut self, is_64: bool, mode: u8, vd: u32, vn: u32) {
            let ftype = u32::from(is_64);
            let op = (8 + (mode as u32).min(4)) & 0x3F;
            self.emit(0x1E20_4000 | (ftype << 22) | (op << 15) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fmadd(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32, va: u32) {
            let ftype = u32::from(is_64);
            self.emit(
                0x1F00_0000
                    | (ftype << 22)
                    | ((vm & 31) << 16)
                    | ((va & 31) << 10)
                    | ((vn & 31) << 5)
                    | (vd & 31),
            );
        }
        fn fmsub(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32, va: u32) {
            let ftype = u32::from(is_64);
            self.emit(
                0x1F00_8000
                    | (ftype << 22)
                    | ((vm & 31) << 16)
                    | ((va & 31) << 10)
                    | ((vn & 31) << 5)
                    | (vd & 31),
            );
        }
        fn fneg(&mut self, is_64: bool, vd: u32, vn: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E21_4000 | (ftype << 22) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fabs(&mut self, is_64: bool, vd: u32, vn: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_C000 | (ftype << 22) | ((vn & 31) << 5) | (vd & 31));
        }
        fn fcmp(&mut self, is_64: bool, vn: u32, vm: u32) {
            let ftype = u32::from(is_64);
            self.emit(0x1E20_2000 | (ftype << 22) | ((vm & 31) << 16) | ((vn & 31) << 5));
        }
        fn fcsel(&mut self, is_64: bool, vd: u32, vn: u32, vm: u32, cond: u32) {
            let ftype = u32::from(is_64);
            self.emit(
                0x1E20_0C00
                    | (ftype << 22)
                    | ((vm & 31) << 16)
                    | ((cond & 0xF) << 12)
                    | ((vn & 31) << 5)
                    | (vd & 31),
            );
        }
        fn fcvt(&mut self, dst_is_64: bool, src_is_64: bool, vd: u32, vn: u32) {
            let ftype = u32::from(src_is_64);
            let opc = u32::from(dst_is_64);
            self.emit(0x1E22_4000 | (ftype << 22) | (opc << 15) | ((vn & 31) << 5) | (vd & 31));
        }
        fn int_to_float(
            &mut self,
            signed: bool,
            float_is_64: bool,
            int_is_64: bool,
            vd: u32,
            rn: u32,
        ) {
            let sf = u32::from(int_is_64);
            let ftype = u32::from(float_is_64);
            let op = if signed { 0x1E22_0000 } else { 0x1E23_0000 };
            self.emit((sf << 31) | op | (ftype << 22) | ((rn & 31) << 5) | (vd & 31));
        }
        fn float_to_int(
            &mut self,
            signed: bool,
            float_is_64: bool,
            int_is_64: bool,
            rd: u32,
            vn: u32,
        ) {
            let sf = u32::from(int_is_64);
            let ftype = u32::from(float_is_64);
            let op = if signed { 0x1E38_0000 } else { 0x1E39_0000 };
            self.emit((sf << 31) | op | (ftype << 22) | ((vn & 31) << 5) | (rd & 31));
        }
    }

    // -----------------------------------------------------------------------
    // Entry trampoline: fn(frame: *mut JitCpuFrame, entry_ptr: *const u8) -> u32
    // -----------------------------------------------------------------------

    type JitEnterFn = extern "C" fn(*mut JitCpuFrame, *const u8) -> u32;

    fn emit_trampoline(expected_guest_base: u64) -> Vec<u32> {
        let mut a = Asm::new();
        // Save X19..X28, X29, X30 (12 regs = 96 bytes) + 48-byte scratch buffer at [SP, #0..48]:
        //   [SP, #0..16]   = saved addr/val across slow-path helper calls
        //   [SP, #16..32]  = 16-byte aligned out buffer for 128-bit slow read helper
        //   [SP, #32..48]  = saved host X30 / NZCV across slow-path helper BLR calls
        //   [SP, #48..128] = saved X19..X28
        //   [SP, #128..144]= saved X29, X30
        //   [SP, #144..152]= saved exclusive addr (same-block LoadExclusive/StoreExclusive)
        //   [SP, #152..160]= saved exclusive val  (same-block LoadExclusive/StoreExclusive)
        a.sub_imm(1, X_SP, X_SP, 160);
        a.stp_x(29, 30, X_SP, 128);
        a.stp_x(19, 20, X_SP, 48);
        a.stp_x(21, 22, X_SP, 64);
        a.stp_x(23, 24, X_SP, 80);
        a.stp_x(25, 26, X_SP, 96);
        a.stp_x(27, 28, X_SP, 112);
        // X0 = frame, X1 = entry_ptr
        a.mov_reg(1, X_FRAME, 0);
        a.ldr_x(X_RET, X_FRAME, OFF_RETIRED);
        a.ldr_x(X_BUD, X_FRAME, OFF_BUDGET_LIMIT);
        a.ldr_x(X_DISP, X_FRAME, OFF_DISPATCH_PTR);
        // Load flat-arena base/perm pointers when `flat_arena_size == FLAT_ARENA_SIZE`,
        // `flat_guest_base == expected_guest_base`, and both pointers are non-null.
        // Otherwise bind `X_MEM_BASE = 0` and `X_PERM_BASE = zero_perm_table_ptr()` so flat-arena
        // perm checks fall through cleanly to the out-of-line L1 TLB / slow-helper fallback.
        a.ldr_x(T0, X_FRAME, OFF_FLAT_ARENA_SIZE);
        a.mov_imm64(T1, FLAT_ARENA_SIZE);
        a.cmp_reg(1, T0, T1);
        let j_no_flat_sz = a.b_cond_placeholder(Cond::Ne as u32);
        a.ldr_x(T0, X_FRAME, OFF_FLAT_GUEST_BASE);
        let j_no_flat_base = if expected_guest_base == 0 {
            a.cbnz_placeholder(1, T0)
        } else {
            a.mov_imm64(T1, expected_guest_base);
            a.cmp_reg(1, T0, T1);
            a.b_cond_placeholder(Cond::Ne as u32)
        };
        a.ldr_x(X_MEM_BASE, X_FRAME, OFF_FLAT_MEM_BASE);
        let j_no_flat_mem = a.cbz_placeholder(1, X_MEM_BASE);
        a.ldr_x(X_PERM_BASE, X_FRAME, OFF_FLAT_PERM_BASE);
        let j_no_flat_perm = a.cbz_placeholder(1, X_PERM_BASE);
        let j_flat_ok = a.b_placeholder();
        let no_flat_pos = a.pos();
        a.patch_cond_or_cb(j_no_flat_sz, no_flat_pos);
        a.patch_cond_or_cb(j_no_flat_base, no_flat_pos);
        a.patch_cond_or_cb(j_no_flat_mem, no_flat_pos);
        a.patch_cond_or_cb(j_no_flat_perm, no_flat_pos);
        a.mov_reg(1, X_MEM_BASE, X_ZR);
        a.mov_imm64(X_PERM_BASE, zero_perm_table_ptr() as u64);
        let flat_ok_pos = a.pos();
        a.patch_b(j_flat_ok, flat_ok_pos);
        // Load globally pinned guest registers (gpr[0..=4], x19, x20, LR, SP) once per trampoline run.
        // Note: X1 (`entry_ptr`) is untouched.
        emit_load_pinned_all(&mut a);
        // Load guest NZCV into host PSTATE
        a.ldr_w(T0, X_FRAME, OFF_NZCV);
        a.msr_nzcv(T0);
        // Jump into first compiled block; every block exits directly to `RET` via X30!
        a.blr(1);
        // Block returned via `RET` (BLR above sets X30 = here): store globally pinned regs.
        emit_store_pinned_all(&mut a);
        a.str_x(X_RET, X_FRAME, OFF_RETIRED);
        a.ldr_w(0, X_FRAME, OFF_EXIT_CODE);
        a.ldp_x(27, 28, X_SP, 112);
        a.ldp_x(25, 26, X_SP, 96);
        a.ldp_x(23, 24, X_SP, 80);
        a.ldp_x(21, 22, X_SP, 64);
        a.ldp_x(19, 20, X_SP, 48);
        a.ldp_x(29, 30, X_SP, 128);
        a.add_imm(1, X_SP, X_SP, 160);
        a.ret();
        a.code
    }

    // -----------------------------------------------------------------------
    // Block Compiler (WireIR -> AArch64)
    // -----------------------------------------------------------------------

    #[derive(Clone, Copy)]
    pub(super) struct DirectExitPatch {
        pub(super) word_idx: usize,
        pub(super) target_pc: u64,
    }

    pub(super) struct CompiledBlock {
        pub(super) words: Vec<u32>,
        pub(super) direct_exits: Vec<DirectExitPatch>,
    }

    #[derive(Clone, Copy)]
    struct CachedSlot {
        guest: RegId,
        host: u32,
        dirty: bool,
        loaded: bool,
    }

    #[derive(Clone, Copy)]
    enum SlowBranch {
        Tb(usize),
        Cb(usize),
    }

    impl SlowBranch {
        #[inline]
        fn patch(self, a: &mut Asm, target: usize) {
            match self {
                SlowBranch::Tb(idx) => a.patch_tb(idx, target),
                SlowBranch::Cb(idx) => a.patch_cond_or_cb(idx, target),
            }
        }
    }

    struct SlowPath {
        at: usize,
        kind: SlowKind,
    }

    enum SlowKind {
        ExitBudget {
            target_pc: u64,
        },
        ExitSafepoint {
            target_pc: u64,
        },
        ExitBudgetFlush {
            target_pc: u64,
            dirty_mask: u32,
            save_nzcv: bool,
        },
        ExitSafepointFlush {
            target_pc: u64,
            dirty_mask: u32,
            save_nzcv: bool,
        },
        ExitFault {
            fault_pc: u64,
            addr_host: u32,
            is_write: bool,
            dirty_mask: u32,
            add_retired: Option<u32>,
            save_nzcv: bool,
        },
        MemReadSlow {
            bounds_at: usize,
            perm_at: SlowBranch,
            done_pos: usize,
            addr_host: u32,
            width: Width,
            signed: bool,
            is_64: bool,
            out_host: u32,
            is_fp: bool,
            dirty_mask: u32,
            loaded_mask: u32,
            fault_pc: u64,
            fault_add_retired: Option<u32>,
            save_nzcv: bool,
        },
        MemWriteSlow {
            bounds_at: usize,
            perm_at: SlowBranch,
            done_pos: usize,
            addr_host: u32,
            width: Width,
            val_host: u32,
            fp_src_idx: Option<u32>,
            dirty_mask: u32,
            loaded_mask: u32,
            fault_pc: u64,
            fault_add_retired: Option<u32>,
            save_nzcv: bool,
        },
        MemReadPairSlow {
            bounds_at: usize,
            perm_at: SlowBranch,
            done_pos: usize,
            addr_host: u32,
            width: Width,
            dst1: RegId,
            dst2: RegId,
            dirty_mask: u32,
            loaded_mask: u32,
            fault_pc: u64,
            fault_add_retired: Option<u32>,
            save_nzcv: bool,
        },
        MemWritePairSlow {
            bounds_at: usize,
            perm_at: SlowBranch,
            done_pos: usize,
            addr_host: u32,
            width: Width,
            src1: RegId,
            src2: RegId,
            dirty_mask: u32,
            loaded_mask: u32,
            fault_pc: u64,
            fault_add_retired: Option<u32>,
            save_nzcv: bool,
        },
    }

    fn is_gpr_or_tmp(reg: RegId) -> bool {
        reg < 32 || (reg >= TMP_BASE && reg < TMP_BASE + 16)
    }

    fn is_fp_reg(reg: RegId) -> bool {
        reg >= FP_BASE && reg < FP_BASE + 32
    }

    fn reg_offset_bytes(reg: RegId) -> Option<u32> {
        if reg < 32 {
            Some(OFF_GPR + (reg as u32) * 8)
        } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
            Some(OFF_TMP + ((reg - TMP_BASE) as u32) * 8)
        } else if reg >= FP_BASE && reg < FP_BASE + 32 {
            Some(OFF_VEC + ((reg - FP_BASE) as u32) * 16)
        } else {
            None
        }
    }

    fn is_int_reg(reg: RegId) -> bool {
        reg == ZERO_REG || is_gpr_or_tmp(reg)
    }

    fn replicate_lane64(val: u64, elem: Width) -> u64 {
        match elem {
            Width::W8 => (val as u8 as u64).wrapping_mul(0x0101_0101_0101_0101),
            Width::W16 => (val as u16 as u64).wrapping_mul(0x0001_0001_0001_0001),
            Width::W32 => {
                let v = val as u32 as u64;
                v | (v << 32)
            }
            Width::W64 | Width::W128 => val,
        }
    }

    fn vec_op_is_supported(
        kind: VecOpKind,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        elem: Width,
        is_128: bool,
        imm: u64,
        index: u8,
    ) -> bool {
        match kind {
            VecOpKind::MovI => {
                is_fp_reg(dst) && matches!(elem, Width::W8 | Width::W16 | Width::W32 | Width::W64)
            }
            VecOpKind::Dup => {
                is_fp_reg(dst)
                    && (is_int_reg(lhs) || is_fp_reg(lhs))
                    && matches!(elem, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && (!is_fp_reg(lhs) || ((index as usize) + 1) * elem.bytes() <= 16)
            }
            VecOpKind::Umov | VecOpKind::Smov => {
                is_int_reg(dst)
                    && is_fp_reg(lhs)
                    && matches!(elem, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && ((index as usize) + 1) * elem.bytes() <= 16
            }
            VecOpKind::Ins => {
                is_128
                    && is_fp_reg(dst)
                    && ((is_fp_reg(lhs)
                        && match elem {
                            Width::W32 => imm < 4 && index < 4,
                            Width::W64 => imm < 2 && index < 2,
                            _ => false,
                        })
                        || (is_int_reg(lhs)
                            && match elem {
                                Width::W32 => index < 4,
                                Width::W64 => index < 2,
                                _ => false,
                            }))
            }
            VecOpKind::Add | VecOpKind::Sub => {
                is_fp_reg(dst)
                    && is_fp_reg(lhs)
                    && is_fp_reg(rhs)
                    && matches!(elem, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && (is_128 || elem != Width::W64)
            }
            VecOpKind::Fadd | VecOpKind::Fsub | VecOpKind::Fmul | VecOpKind::Fdiv => {
                is_fp_reg(dst)
                    && is_fp_reg(lhs)
                    && is_fp_reg(rhs)
                    && matches!(elem, Width::W32 | Width::W64)
                    && (is_128 || elem == Width::W32)
            }
            VecOpKind::FmulElem => {
                is_fp_reg(dst)
                    && is_fp_reg(lhs)
                    && is_fp_reg(rhs)
                    && match elem {
                        Width::W32 => index < 4,
                        Width::W64 => is_128 && index < 2,
                        _ => false,
                    }
            }
            VecOpKind::Fcvtl => is_fp_reg(dst) && is_fp_reg(lhs) && elem == Width::W32,
            _ => {
                if !is_128 || !is_fp_reg(dst) || !is_fp_reg(lhs) {
                    return false;
                }
                match kind {
                    VecOpKind::And | VecOpKind::Or | VecOpKind::Xor => is_fp_reg(rhs),
                    VecOpKind::Zip1 => is_fp_reg(rhs) && matches!(elem, Width::W32 | Width::W64),
                    VecOpKind::Zip2 => is_fp_reg(rhs) && elem == Width::W64,
                    VecOpKind::Ext => {
                        is_fp_reg(rhs) && elem == Width::W8 && (1..=15).contains(&index)
                    }
                    _ => false,
                }
            }
        }
    }

    fn block_unsupported_reason(block: &IrBlock) -> Option<String> {
        if block.ops.len() > MAX_BLOCK_OPS {
            return Some(format!("ops>{MAX_BLOCK_OPS} ({})", block.ops.len()));
        }
        let mut active_ex = false;
        for &op in &block.ops {
            match op {
                WireOp::MemoryBarrier => {}
                WireOp::VecOp {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    elem,
                    is_128,
                    imm,
                    index,
                } if vec_op_is_supported(kind, dst, lhs, rhs, elem, is_128, imm, index) => {}
                WireOp::LoadExclusive { dst, addr, width } => {
                    if active_ex {
                        return Some("nested_ldx".into());
                    }
                    if !matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                        || !is_int_reg(dst)
                        || !is_int_reg(addr)
                    {
                        return Some(format!("ldx_shape({width:?})"));
                    }
                    active_ex = true;
                }
                WireOp::StoreExclusive {
                    status,
                    src,
                    addr,
                    width,
                } => {
                    if !active_ex {
                        return Some("unpaired_stx".into());
                    }
                    if !matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                        || !is_int_reg(status)
                        || !is_int_reg(src)
                        || !is_int_reg(addr)
                    {
                        return Some(format!("stx_shape({width:?})"));
                    }
                    active_ex = false;
                }
                WireOp::Store { .. } | WireOp::StorePair { .. } => {
                    if active_ex {
                        return Some("store_inside_ex".into());
                    }
                }
                WireOp::AtomicCas {
                    dst,
                    expected,
                    desired,
                    addr,
                    width,
                } if !active_ex
                    && matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && is_int_reg(dst)
                    && is_int_reg(expected)
                    && is_int_reg(desired)
                    && is_int_reg(addr) => {}
                WireOp::AtomicRmw {
                    dst,
                    value,
                    addr,
                    width,
                    ..
                } if !active_ex
                    && matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && is_int_reg(dst)
                    && is_int_reg(value)
                    && is_int_reg(addr) => {}
                WireOp::VecOp {
                    kind,
                    elem,
                    is_128,
                    ..
                } => return Some(format!("vec({kind:?},e={elem:?},128={is_128})")),
                WireOp::AtomicCas { width, .. } => {
                    return Some(format!("cas(ex={active_ex},{width:?})"))
                }
                WireOp::AtomicRmw { kind, width, .. } => {
                    return Some(format!("rmw({kind:?},ex={active_ex},{width:?})"))
                }
                WireOp::Syscall(_) => return Some("syscall".into()),
                WireOp::HostCall(_) => return Some("host_call".into()),
                WireOp::WriteSysReg { reg, .. } => {
                    return Some(format!("write_sysreg({reg:?})"))
                }
                WireOp::Trap(_) => return Some("trap_op".into()),
                _ => {}
            }
        }
        if active_ex {
            return Some("dangling_ldx".into());
        }
        match block.term {
            BlockTerm::HostStub(_) => Some("term_host_stub".into()),
            BlockTerm::Trap(_) => Some("term_trap".into()),
            _ => None,
        }
    }

    fn block_is_supported(block: &IrBlock) -> bool {
        if block.ops.len() > MAX_BLOCK_OPS {
            return false;
        }
        let mut active_ex = false;
        for &op in &block.ops {
            match op {
                WireOp::MemoryBarrier => {}
                WireOp::VecOp {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    elem,
                    is_128,
                    imm,
                    index,
                } if vec_op_is_supported(kind, dst, lhs, rhs, elem, is_128, imm, index) => {}
                WireOp::LoadExclusive { dst, addr, width } => {
                    if active_ex
                        || !matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                        || !is_int_reg(dst)
                        || !is_int_reg(addr)
                    {
                        return false;
                    }
                    active_ex = true;
                }
                WireOp::StoreExclusive {
                    status,
                    src,
                    addr,
                    width,
                } => {
                    if !active_ex
                        || !matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                        || !is_int_reg(status)
                        || !is_int_reg(src)
                        || !is_int_reg(addr)
                    {
                        return false;
                    }
                    active_ex = false;
                }
                WireOp::Store { .. } | WireOp::StorePair { .. } => {
                    if active_ex {
                        return false;
                    }
                }
                WireOp::AtomicCas {
                    dst,
                    expected,
                    desired,
                    addr,
                    width,
                } if !active_ex
                    && matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && is_int_reg(dst)
                    && is_int_reg(expected)
                    && is_int_reg(desired)
                    && is_int_reg(addr) => {}
                WireOp::AtomicRmw {
                    dst,
                    value,
                    addr,
                    width,
                    ..
                } if !active_ex
                    && matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                    && is_int_reg(dst)
                    && is_int_reg(value)
                    && is_int_reg(addr) => {}
                WireOp::VecOp { .. }
                | WireOp::AtomicCas { .. }
                | WireOp::AtomicRmw { .. }
                | WireOp::Syscall(_)
                | WireOp::HostCall(_)
                | WireOp::WriteSysReg { .. }
                | WireOp::Trap(_) => return false,
                _ => {}
            }
        }
        if active_ex {
            return false;
        }
        !matches!(block.term, BlockTerm::HostStub(_) | BlockTerm::Trap(_))
    }

    fn analyze_nzcv(block: &IrBlock) -> (bool, bool) {
        let mut reads_before_write = false;
        let mut written = false;
        let mut any_writes = false;
        for &op in &block.ops {
            match op {
                WireOp::Adc { .. }
                | WireOp::Sbc { .. }
                | WireOp::Cset { .. }
                | WireOp::Csel { .. }
                | WireOp::Fcsel { .. } => {
                    if !written {
                        reads_before_write = true;
                    }
                }
                WireOp::Adcs { .. } | WireOp::Sbcs { .. } | WireOp::Ccmp { .. } => {
                    if !written {
                        reads_before_write = true;
                    }
                    written = true;
                    any_writes = true;
                }
                WireOp::Adds { .. }
                | WireOp::Subs { .. }
                | WireOp::Ands { .. }
                | WireOp::Fcmp { .. }
                | WireOp::SetNzcv { .. } => {
                    written = true;
                    any_writes = true;
                }
                _ => {}
            }
        }
        match block.term {
            BlockTerm::BranchCond { .. } => {
                if !written {
                    reads_before_write = true;
                }
            }
            BlockTerm::CmpBranch { .. } | BlockTerm::TstBranch { .. } => {
                any_writes = true;
            }
            _ => {}
        }
        (reads_before_write, any_writes)
    }

    fn count_reg_uses(block: &IrBlock) -> Vec<(RegId, u32)> {
        let mut counts: [u32; 80] = [0; 80];
        let mut bump = |r: RegId| {
            if (r as usize) < 80 && is_gpr_or_tmp(r) && pinned_host_reg(r).is_none() {
                counts[r as usize] += 1;
            }
        };
        for &op in &block.ops {
            match op {
                WireOp::MovImm { dst, .. } => bump(dst),
                WireOp::MovReg { dst, src, .. } => {
                    bump(dst);
                    bump(src);
                }
                WireOp::Add { dst, lhs, rhs, .. }
                | WireOp::Sub { dst, lhs, rhs, .. }
                | WireOp::Mul { dst, lhs, rhs, .. }
                | WireOp::Smulh { dst, lhs, rhs }
                | WireOp::Umulh { dst, lhs, rhs }
                | WireOp::Sdiv { dst, lhs, rhs, .. }
                | WireOp::Udiv { dst, lhs, rhs, .. }
                | WireOp::And { dst, lhs, rhs, .. }
                | WireOp::Or { dst, lhs, rhs, .. }
                | WireOp::Xor { dst, lhs, rhs, .. }
                | WireOp::Bic { dst, lhs, rhs, .. }
                | WireOp::Orn { dst, lhs, rhs, .. }
                | WireOp::Eon { dst, lhs, rhs, .. }
                | WireOp::Adds { dst, lhs, rhs, .. }
                | WireOp::Subs { dst, lhs, rhs, .. }
                | WireOp::Adc { dst, lhs, rhs, .. }
                | WireOp::Adcs { dst, lhs, rhs, .. }
                | WireOp::Sbc { dst, lhs, rhs, .. }
                | WireOp::Sbcs { dst, lhs, rhs, .. }
                | WireOp::Ands { dst, lhs, rhs, .. }
                | WireOp::Lsl { dst, lhs, rhs, .. }
                | WireOp::Lsr { dst, lhs, rhs, .. }
                | WireOp::Asr { dst, lhs, rhs, .. }
                | WireOp::Ror { dst, lhs, rhs, .. } => {
                    bump(dst);
                    bump(lhs);
                    bump(rhs);
                }
                WireOp::AddImm { dst, lhs, .. } | WireOp::SubImm { dst, lhs, .. } => {
                    bump(dst);
                    bump(lhs);
                }
                WireOp::Madd {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                    ..
                }
                | WireOp::Msub {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                    ..
                }
                | WireOp::Smaddl {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                }
                | WireOp::Smsubl {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                }
                | WireOp::Umaddl {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                }
                | WireOp::Umsubl {
                    dst,
                    mul_a,
                    mul_b,
                    acc,
                } => {
                    bump(dst);
                    bump(mul_a);
                    bump(mul_b);
                    bump(acc);
                }
                WireOp::Clz { dst, src, .. }
                | WireOp::Rbit { dst, src, .. }
                | WireOp::Rev { dst, src, .. }
                | WireOp::Sxt { dst, src, .. }
                | WireOp::Zxt { dst, src, .. }
                | WireOp::Bfm { dst, src, .. } => {
                    bump(dst);
                    bump(src);
                }
                WireOp::Extr { dst, hi, lo, .. } => {
                    bump(dst);
                    bump(hi);
                    bump(lo);
                }
                WireOp::Cset { dst, .. } => bump(dst),
                WireOp::Csel {
                    dst,
                    when_true,
                    when_false,
                    ..
                } => {
                    bump(dst);
                    bump(when_true);
                    bump(when_false);
                }
                WireOp::Ccmp { lhs, rhs, .. } => {
                    bump(lhs);
                    bump(rhs);
                }
                WireOp::Load { dst, addr, .. }
                | WireOp::LoadSigned { dst, addr, .. } => {
                    bump(dst);
                    bump(addr);
                }
                WireOp::LoadPair {
                    dst1, dst2, addr, ..
                } => {
                    bump(dst1);
                    bump(dst2);
                    bump(addr);
                }
                WireOp::LoadAbs { dst, .. } => bump(dst),
                WireOp::Store { src, addr, .. } => {
                    bump(src);
                    bump(addr);
                }
                WireOp::StorePair {
                    src1, src2, addr, ..
                } => {
                    bump(src1);
                    bump(src2);
                    bump(addr);
                }
                WireOp::AtomicCas {
                    dst,
                    expected,
                    desired,
                    addr,
                    ..
                } => {
                    bump(dst);
                    bump(expected);
                    bump(desired);
                    bump(addr);
                }
                WireOp::AtomicRmw {
                    dst, value, addr, ..
                } => {
                    bump(dst);
                    bump(value);
                    bump(addr);
                }
                WireOp::LoadExclusive { dst, addr, .. } => {
                    bump(dst);
                    bump(addr);
                }
                WireOp::StoreExclusive {
                    status, src, addr, ..
                } => {
                    bump(status);
                    bump(src);
                    bump(addr);
                }
                WireOp::VecOp {
                    kind: VecOpKind::Dup,
                    lhs,
                    ..
                } => {
                    if is_int_reg(lhs) {
                        bump(lhs);
                    }
                }
                WireOp::VecOp {
                    kind: VecOpKind::Umov | VecOpKind::Smov,
                    dst,
                    ..
                } => bump(dst),
                WireOp::FmovGprToFp { src, .. } | WireOp::IntToFloat { src, .. } => bump(src),
                WireOp::FmovFpToGpr { dst, .. } | WireOp::FloatToInt { dst, .. } => bump(dst),
                WireOp::ReadSysReg { dst, .. } => bump(dst),
                WireOp::SetNzcv { src } => bump(src),
                WireOp::SetLazyFlags {
                    is_imm_b,
                    a,
                    b,
                    res,
                    ..
                } => {
                    // Do NOT count write-only gpr[16..=19] so CACHE_POOL stays dedicated
                    // to real guest x64 GPRs.
                    bump(a);
                    if !is_imm_b {
                        bump(b);
                    }
                    bump(res);
                }
                _ => {}
            }
        }
        match block.term {
            BlockTerm::BranchZero { reg, .. }
            | BlockTerm::BranchBit { reg, .. }
            | BlockTerm::IndirectJump(reg)
            | BlockTerm::Return(reg) => bump(reg),
            BlockTerm::CmpBranch {
                lhs, rhs, is_imm, ..
            }
            | BlockTerm::TstBranch {
                lhs, rhs, is_imm, ..
            } => {
                bump(lhs);
                if !is_imm {
                    bump(rhs);
                }
            }
            BlockTerm::LoadBranchZero { reg, addr, .. } => {
                bump(reg);
                bump(addr);
            }
            BlockTerm::CallDirect { link_reg, .. } => bump(link_reg),
            BlockTerm::CallIndirect { reg, link_reg, .. } => {
                bump(reg);
                bump(link_reg);
            }
            _ => {}
        }
        let mut out: Vec<(RegId, u32)> = counts
            .iter()
            .enumerate()
            .filter_map(|(r, &c)| if c > 0 { Some((r as RegId, c)) } else { None })
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn block_is_self_loop(block: &IrBlock) -> bool {
        let pc = block.start_pc;
        match block.term {
            BlockTerm::Jump(t) | BlockTerm::Fallthrough(t) => t == pc,
            BlockTerm::BranchCond {
                target,
                fallthrough,
                ..
            }
            | BlockTerm::BranchZero {
                target,
                fallthrough,
                ..
            }
            | BlockTerm::BranchBit {
                target,
                fallthrough,
                ..
            }
            | BlockTerm::CmpBranch {
                target,
                fallthrough,
                ..
            }
            | BlockTerm::TstBranch {
                target,
                fallthrough,
                ..
            } => target == pc || fallthrough == pc,
            _ => false,
        }
    }

    fn compute_self_loop_written_mask(block: &IrBlock, cache: &[CachedSlot]) -> u32 {
        let mut written_mask = 0u32;
        let mut mark_wr = |r: RegId| {
            if r != ZERO_REG {
                if let Some(i) = cache.iter().position(|s| s.guest == r) {
                    written_mask |= 1 << i;
                }
            }
        };
        for &op in &block.ops {
            match op {
                WireOp::MovImm { dst, .. }
                | WireOp::MovReg { dst, .. }
                | WireOp::Add { dst, .. }
                | WireOp::AddImm { dst, .. }
                | WireOp::Sub { dst, .. }
                | WireOp::SubImm { dst, .. }
                | WireOp::Mul { dst, .. }
                | WireOp::Madd { dst, .. }
                | WireOp::Msub { dst, .. }
                | WireOp::Smaddl { dst, .. }
                | WireOp::Smsubl { dst, .. }
                | WireOp::Umaddl { dst, .. }
                | WireOp::Umsubl { dst, .. }
                | WireOp::Smulh { dst, .. }
                | WireOp::Umulh { dst, .. }
                | WireOp::Sdiv { dst, .. }
                | WireOp::Udiv { dst, .. }
                | WireOp::And { dst, .. }
                | WireOp::Or { dst, .. }
                | WireOp::Xor { dst, .. }
                | WireOp::Bic { dst, .. }
                | WireOp::Orn { dst, .. }
                | WireOp::Eon { dst, .. }
                | WireOp::Adds { dst, .. }
                | WireOp::Subs { dst, .. }
                | WireOp::Adc { dst, .. }
                | WireOp::Adcs { dst, .. }
                | WireOp::Sbc { dst, .. }
                | WireOp::Sbcs { dst, .. }
                | WireOp::Ands { dst, .. }
                | WireOp::Lsl { dst, .. }
                | WireOp::Lsr { dst, .. }
                | WireOp::Asr { dst, .. }
                | WireOp::Ror { dst, .. }
                | WireOp::Clz { dst, .. }
                | WireOp::Rbit { dst, .. }
                | WireOp::Rev { dst, .. }
                | WireOp::Sxt { dst, .. }
                | WireOp::Zxt { dst, .. }
                | WireOp::Bfm { dst, .. }
                | WireOp::Extr { dst, .. }
                | WireOp::Cset { dst, .. }
                | WireOp::Csel { dst, .. }
                | WireOp::FmovFpToGpr { dst, .. }
                | WireOp::FloatToInt { dst, .. }
                | WireOp::ReadSysReg { dst, .. } => mark_wr(dst),
                WireOp::Load { dst, .. }
                | WireOp::LoadSigned { dst, .. }
                | WireOp::LoadAbs { dst, .. } => {
                    mark_wr(dst);
                }
                WireOp::LoadPair { dst1, dst2, .. } => {
                    mark_wr(dst1);
                    mark_wr(dst2);
                }
                WireOp::Store { .. } | WireOp::StorePair { .. } => {}
                WireOp::LoadExclusive { dst, .. } => {
                    mark_wr(dst);
                }
                WireOp::StoreExclusive { status, .. } => {
                    mark_wr(status);
                }
                WireOp::AtomicCas { dst, .. } | WireOp::AtomicRmw { dst, .. } => {
                    mark_wr(dst);
                }
                WireOp::VecOp {
                    kind: VecOpKind::Umov | VecOpKind::Smov,
                    dst,
                    ..
                } => mark_wr(dst),
                WireOp::FmovGprToFp { dst, .. }
                | WireOp::Fadd { dst, .. }
                | WireOp::Fsub { dst, .. }
                | WireOp::Fmul { dst, .. }
                | WireOp::Fdiv { dst, .. }
                | WireOp::Fsqrt { dst, .. }
                | WireOp::Frint { dst, .. }
                | WireOp::Fmadd { dst, .. }
                | WireOp::Fmsub { dst, .. }
                | WireOp::Fneg { dst, .. }
                | WireOp::Fabs { dst, .. }
                | WireOp::Fcsel { dst, .. }
                | WireOp::Fcvt { dst, .. }
                | WireOp::IntToFloat { dst, .. } => mark_wr(dst),
                WireOp::SetLazyFlags { .. } => {
                    mark_wr(16);
                    mark_wr(17);
                    mark_wr(18);
                    mark_wr(19);
                }
                _ => {}
            }
        }
        if let BlockTerm::LoadBranchZero { reg, .. } = block.term {
            mark_wr(reg);
        }
        written_mask
    }

    struct Compiler<'a> {
        a: Asm,
        cache: Vec<CachedSlot>,
        flat_guest_base: u64,
        reads_nzcv: bool,
        writes_nzcv: bool,
        nzcv_written_before: Vec<bool>,
        use_tbz_for_slow: bool,
        block_pc: u64,
        block_insns: u32,
        fault_sites: Option<&'a [FaultSite]>,
        cur_op_idx: usize,
        is_self_loop: bool,
        loop_entry_pos: usize,
        self_loop_written_mask: u32,
        direct_exits: Vec<DirectExitPatch>,
        slow_paths: Vec<SlowPath>,
    }

    impl<'a> Compiler<'a> {
        fn new(block: &'a IrBlock, flat_guest_base: u64) -> Self {
            let uses = count_reg_uses(block);
            let mut cache = Vec::with_capacity(CACHE_POOL.len());
            for (i, &(guest, _)) in uses.iter().take(CACHE_POOL.len()).enumerate() {
                cache.push(CachedSlot {
                    guest,
                    host: CACHE_POOL[i],
                    dirty: false,
                    loaded: false,
                });
            }
            let (reads_nzcv, writes_nzcv) = analyze_nzcv(block);
            let written_mask = compute_self_loop_written_mask(block, &cache);
            let is_self_loop = block_is_self_loop(block) && !reads_nzcv;
            let mut nzcv_written_before = Vec::with_capacity(block.ops.len() + 1);
            let mut written = reads_nzcv;
            for &op in &block.ops {
                nzcv_written_before.push(written);
                if matches!(
                    op,
                    WireOp::Adds { .. }
                        | WireOp::Subs { .. }
                        | WireOp::Ands { .. }
                        | WireOp::Adcs { .. }
                        | WireOp::Sbcs { .. }
                        | WireOp::Ccmp { .. }
                        | WireOp::Fcmp { .. }
                        | WireOp::SetNzcv { .. }
                ) {
                    written = true;
                }
            }
            nzcv_written_before.push(written);
            Self {
                a: Asm::new(),
                cache,
                flat_guest_base,
                reads_nzcv,
                writes_nzcv,
                nzcv_written_before,
                use_tbz_for_slow: block.ops.len() <= 80,
                block_pc: block.start_pc,
                block_insns: block.guest_insns.max(1),
                fault_sites: block.fault_sites.as_deref(),
                cur_op_idx: 0,
                is_self_loop,
                loop_entry_pos: 0,
                self_loop_written_mask: if is_self_loop { written_mask } else { 0 },
                direct_exits: Vec::new(),
                slow_paths: Vec::new(),
            }
        }

        fn emit_prologue(&mut self) {
            if self.reads_nzcv {
                self.a.ldr_w(T0, X_FRAME, OFF_NZCV);
                self.a.msr_nzcv(T0);
            }
            if self.is_self_loop {
                for s in &mut self.cache {
                    if let Some(off) = reg_offset_bytes(s.guest) {
                        self.a.ldr_x(s.host, X_FRAME, off);
                        s.loaded = true;
                    }
                }
                self.loop_entry_pos = self.a.pos();
            }
        }

        #[inline]
        fn nzcv_live(&self) -> bool {
            self.reads_nzcv || self.writes_nzcv
        }

        #[inline]
        fn nzcv_live_at_cur(&self) -> bool {
            self.nzcv_written_before
                .get(self.cur_op_idx)
                .copied()
                .unwrap_or(self.nzcv_live())
        }

        #[inline]
        fn current_fault_info(&self) -> (u64, Option<u32>) {
            if let Some(sites) = self.fault_sites {
                let idx = self.cur_op_idx as u32;
                if let Ok(pos) = sites.binary_search_by_key(&idx, |s| s.op_idx) {
                    return (sites[pos].guest_pc, Some(sites[pos].insns_before));
                }
                return (self.block_pc, Some(0));
            }
            (self.block_pc, None)
        }

        fn find_slot(&self, guest: RegId) -> Option<usize> {
            self.cache.iter().position(|s| s.guest == guest)
        }

        fn ensure_loaded(&mut self, guest: RegId) -> Option<u32> {
            if let Some(h) = pinned_host_reg(guest) {
                return Some(h);
            }
            let i = self.find_slot(guest)?;
            if !self.cache[i].loaded {
                let off = reg_offset_bytes(guest)?;
                self.a.ldr_x(self.cache[i].host, X_FRAME, off);
                self.cache[i].loaded = true;
            }
            Some(self.cache[i].host)
        }

        /// Read a guest register into a host register.
        /// If globally pinned or cached, returns the host register directly without copying.
        fn read_reg(&mut self, guest: RegId, scratch: u32) -> u32 {
            if guest == ZERO_REG {
                return X_ZR;
            }
            if let Some(h) = self.ensure_loaded(guest) {
                return h;
            }
            let off = reg_offset_bytes(guest).expect("valid reg");
            self.a.ldr_x(scratch, X_FRAME, off);
            scratch
        }

        /// Choose host register to write `guest` into (pinned/cached slot if present, else `scratch`).
        fn dst_reg(&mut self, guest: RegId, scratch: u32) -> u32 {
            if guest == ZERO_REG {
                return X_ZR;
            }
            if let Some(h) = pinned_host_reg(guest) {
                return h;
            }
            if let Some(i) = self.find_slot(guest) {
                return self.cache[i].host;
            }
            scratch
        }

        /// Commit a write to `guest` from `src_host`. Globally pinned registers stay in their
        /// fixed host registers with zero frame stores; cached slots mark dirty & loaded.
        fn commit_dst(&mut self, guest: RegId, src_host: u32) {
            if guest == ZERO_REG {
                return;
            }
            if let Some(h) = pinned_host_reg(guest) {
                if src_host != h {
                    self.a.mov_reg(1, h, src_host);
                }
                return;
            }
            if let Some(i) = self.find_slot(guest) {
                let h = self.cache[i].host;
                if src_host != h {
                    self.a.mov_reg(1, h, src_host);
                }
                self.cache[i].loaded = true;
                self.cache[i].dirty = true;
                return;
            }
            if is_fp_reg(guest) {
                let off = reg_offset_bytes(guest).expect("valid fp reg");
                // Zero-extend low 64-bit write into full 128-bit vector register.
                self.a.str_x(src_host, X_FRAME, off);
                self.a.str_x(X_ZR, X_FRAME, off + 8);
            } else {
                let off = reg_offset_bytes(guest).expect("valid reg");
                self.a.str_x(src_host, X_FRAME, off);
            }
        }

        fn flush_dirty(&mut self) {
            for s in &self.cache {
                if s.dirty {
                    if let Some(off) = reg_offset_bytes(s.guest) {
                        self.a.str_x(s.host, X_FRAME, off);
                    }
                }
            }
        }

        fn flush_dirty_snapshot(cache: &[CachedSlot], a: &mut Asm, dirty_mask: u32) {
            for (i, s) in cache.iter().enumerate() {
                if (dirty_mask & (1 << i)) != 0 {
                    if let Some(off) = reg_offset_bytes(s.guest) {
                        a.str_x(s.host, X_FRAME, off);
                    }
                }
            }
        }

        fn dirty_mask(&self) -> u32 {
            let mut m = 0u32;
            for (i, s) in self.cache.iter().enumerate() {
                if s.dirty {
                    m |= 1 << i;
                }
            }
            m | self.self_loop_written_mask
        }

        fn loaded_mask(&self) -> u32 {
            let mut m = 0u32;
            for (i, s) in self.cache.iter().enumerate() {
                if s.loaded {
                    m |= 1 << i;
                }
            }
            m
        }

        fn emit_helper_call_snapshot(
            cache: &[CachedSlot],
            a: &mut Asm,
            dirty_mask: u32,
            loaded_mask: u32,
            save_nzcv: bool,
            mut emit_call: impl FnMut(&mut Asm),
        ) {
            emit_store_pinned_all(a);
            Self::flush_dirty_snapshot(cache, a, dirty_mask);
            if save_nzcv {
                a.mrs_nzcv(T0);
                a.str_w(T0, X_FRAME, OFF_NZCV);
            }
            a.str_x(30, X_SP, 32);
            emit_call(a);
            a.ldr_x(30, X_SP, 32);
            if save_nzcv {
                a.ldr_w(T0, X_FRAME, OFF_NZCV);
                a.msr_nzcv(T0);
            }
            emit_reload_pinned_caller_saved(a);
            for (i, s) in cache.iter().enumerate() {
                if (loaded_mask & (1 << i)) != 0 && s.host < 19 {
                    if let Some(off) = reg_offset_bytes(s.guest) {
                        a.ldr_x(s.host, X_FRAME, off);
                    }
                }
            }
        }

        fn dst_reg_in_cache(cache: &[CachedSlot], guest: RegId, scratch: u32) -> u32 {
            if guest == ZERO_REG {
                return X_ZR;
            }
            if let Some(h) = pinned_host_reg(guest) {
                return h;
            }
            if let Some(s) = cache.iter().find(|s| s.guest == guest) {
                return s.host;
            }
            scratch
        }

        fn read_reg_in_cache(cache: &[CachedSlot], a: &mut Asm, guest: RegId, scratch: u32) -> u32 {
            if guest == ZERO_REG {
                return X_ZR;
            }
            if let Some(h) = pinned_host_reg(guest) {
                return h;
            }
            if let Some(s) = cache.iter().find(|s| s.guest == guest) {
                return s.host;
            }
            let off = reg_offset_bytes(guest).expect("valid reg");
            a.ldr_x(scratch, X_FRAME, off);
            scratch
        }

        /// Translate guest EA `src` to arena offset `off = src - flat_guest_base` without
        /// clobbering NZCV or `src`:
        /// - `flat_guest_base == 0` (ARM64): **0 instructions**, returns `src` directly.
        /// - `flat_guest_base == 0x1_0000_0000` (Win64X64 4 GiB window): **1 instruction**
        ///   (`EOR dst, src, #0x1_0000_0000`), exact in `[0x1_0000_0000, 0x2_0000_0000)` and
        ///   guaranteed `(dst >> 32) != 0` everywhere outside.
        /// - Arbitrary 4 KiB-aligned `flat_guest_base`: `mov_imm64(tmp, base); sub dst, src, tmp`.
        #[inline]
        fn emit_flat_offset_asm(
            a: &mut Asm,
            flat_guest_base: u64,
            dst: u32,
            src: u32,
            tmp: u32,
        ) -> u32 {
            if flat_guest_base == 0 {
                src
            } else if flat_guest_base == 0x1_0000_0000 && FLAT_ARENA_SIZE == 0x1_0000_0000 {
                a.eor_imm_bit32(dst, src);
                dst
            } else {
                debug_assert!(tmp != src && dst != tmp);
                a.mov_imm64(tmp, flat_guest_base);
                a.sub_reg(1, dst, src, tmp);
                dst
            }
        }

        #[inline]
        fn emit_flat_offset(&mut self, dst: u32, src: u32, tmp: u32) -> u32 {
            Self::emit_flat_offset_asm(&mut self.a, self.flat_guest_base, dst, src, tmp)
        }

        /// Emit a zero-NZCV-clobber flat-arena permission test on `T_EX0` (already loaded from
        /// `[X_PERM_BASE, T3]`), branching out-of-line if `bit` (`0 = READ`, `1 = WRITE`) is 0.
        #[inline]
        fn emit_flat_perm_branch(&mut self, is_write: bool) -> SlowBranch {
            if self.use_tbz_for_slow {
                SlowBranch::Tb(self.a.tbz_placeholder(T_EX0, u32::from(is_write)))
            } else {
                if is_write {
                    self.a.and_imm_bit1(T_EX0, T_EX0);
                } else {
                    self.a.and_imm_pow2_mask(T_EX0, T_EX0, 0);
                }
                SlowBranch::Cb(self.a.cbz_placeholder(0, T_EX0))
            }
        }

        /// Emit zero-NZCV-clobber bounds (`addr < FLAT_ARENA_SIZE`) + natural alignment check
        /// for `width`-byte accesses; returns the `cbnz` placeholder branching to slow path.
        #[inline]
        fn emit_flat_bounds_align_check(&mut self, addr_host: u32, width: Width) -> usize {
            match width {
                Width::W8 => self.a.lsr_imm_64(T_EX0, addr_host, FLAT_ARENA_SHIFT),
                Width::W16 => {
                    self.a.and_imm_pow2_mask(T_EX0, addr_host, 0);
                    self.a.orr_reg_lsr(1, T_EX0, T_EX0, addr_host, FLAT_ARENA_SHIFT);
                }
                Width::W32 => {
                    self.a.and_imm_pow2_mask(T_EX0, addr_host, 1);
                    self.a.orr_reg_lsr(1, T_EX0, T_EX0, addr_host, FLAT_ARENA_SHIFT);
                }
                Width::W64 => {
                    self.a.and_imm_pow2_mask(T_EX0, addr_host, 2);
                    self.a.orr_reg_lsr(1, T_EX0, T_EX0, addr_host, FLAT_ARENA_SHIFT);
                }
                Width::W128 => {
                    self.a.and_imm_pow2_mask(T_EX0, addr_host, 3);
                    self.a.orr_reg_lsr(1, T_EX0, T_EX0, addr_host, FLAT_ARENA_SHIFT);
                }
            }
            self.a.cbnz_placeholder(1, T_EX0)
        }

        fn emit_store_fp_result(a: &mut Asm, base_ptr: u32, off_reg: u32, width: Width, vidx: u32) {
            match width {
                Width::W8 => a.ldr_b_reg(T3, base_ptr, off_reg),
                Width::W16 => a.ldr_h_reg(T3, base_ptr, off_reg),
                Width::W32 => a.ldr_w_reg(T3, base_ptr, off_reg),
                Width::W64 => a.ldr_x_reg(T3, base_ptr, off_reg),
                Width::W128 => {
                    a.ldr_q_reg(0, base_ptr, off_reg);
                    a.str_q(0, X_FRAME, OFF_VEC + (vidx * 16));
                    return;
                }
            }
            let v_off = OFF_VEC + (vidx * 16);
            if v_off <= 504 {
                a.stp_x(T3, X_ZR, X_FRAME, v_off as i32);
            } else {
                a.str_x(T3, X_FRAME, v_off);
                a.str_x(X_ZR, X_FRAME, v_off + 8);
            }
        }

        fn emit_load_int_result(
            a: &mut Asm,
            base_ptr: u32,
            off_reg: u32,
            width: Width,
            signed: bool,
            is_64: bool,
            out_host: u32,
        ) {
            let sf = u32::from(is_64);
            match (width, signed) {
                (Width::W8, false) => a.ldr_b_reg(out_host, base_ptr, off_reg),
                (Width::W8, true) => a.ldr_sb_reg(sf, out_host, base_ptr, off_reg),
                (Width::W16, false) => a.ldr_h_reg(out_host, base_ptr, off_reg),
                (Width::W16, true) => a.ldr_sh_reg(sf, out_host, base_ptr, off_reg),
                (Width::W32, false) => a.ldr_w_reg(out_host, base_ptr, off_reg),
                (Width::W32, true) => {
                    if is_64 {
                        a.ldr_sw_reg(out_host, base_ptr, off_reg);
                    } else {
                        a.ldr_w_reg(out_host, base_ptr, off_reg);
                    }
                }
                (Width::W64, _) => a.ldr_x_reg(out_host, base_ptr, off_reg),
                (Width::W128, _) => {
                    a.ldr_x_reg(out_host, base_ptr, off_reg);
                    if !is_64 {
                        a.mov_reg(0, out_host, out_host);
                    }
                }
            }
        }

        fn emit_store_from_fp(a: &mut Asm, base_ptr: u32, off_reg: u32, width: Width, vidx: u32) {
            let v_off = OFF_VEC + vidx * 16;
            match width {
                Width::W8 => {
                    a.ldr_x(T3, X_FRAME, v_off);
                    a.str_b_reg(T3, base_ptr, off_reg);
                }
                Width::W16 => {
                    a.ldr_x(T3, X_FRAME, v_off);
                    a.str_h_reg(T3, base_ptr, off_reg);
                }
                Width::W32 => {
                    a.ldr_x(T3, X_FRAME, v_off);
                    a.str_w_reg(T3, base_ptr, off_reg);
                }
                Width::W64 => {
                    a.ldr_x(T3, X_FRAME, v_off);
                    a.str_x_reg(T3, base_ptr, off_reg);
                }
                Width::W128 => {
                    a.ldr_q(0, X_FRAME, v_off);
                    a.str_q_reg(0, base_ptr, off_reg);
                }
            }
        }

        fn emit_store_from_int(a: &mut Asm, base_ptr: u32, off_reg: u32, width: Width, val_host: u32) {
            match width {
                Width::W8 => a.str_b_reg(val_host, base_ptr, off_reg),
                Width::W16 => a.str_h_reg(val_host, base_ptr, off_reg),
                Width::W32 => a.str_w_reg(val_host, base_ptr, off_reg),
                Width::W64 | Width::W128 => a.str_x_reg(val_host, base_ptr, off_reg),
            }
        }

        fn read_fp_into(&mut self, reg: RegId, vd: u32, is_64: bool) {
            if reg == ZERO_REG {
                self.a.fmov_zero_to_fp(is_64, vd);
                return;
            }
            if let Some(h) = pinned_host_reg(reg) {
                self.a.fmov_gpr_to_fp(is_64, vd, h);
                return;
            }
            let off = reg_offset_bytes(reg).expect("valid fp/gpr");
            if is_64 {
                self.a.ldr_d(vd, X_FRAME, off);
            } else {
                self.a.ldr_s(vd, X_FRAME, off);
            }
        }

        fn write_fp_from(&mut self, reg: RegId, vs: u32, is_64: bool) {
            if reg == ZERO_REG {
                return;
            }
            if is_fp_reg(reg) {
                let off = reg_offset_bytes(reg).expect("valid fp/gpr");
                // All AArch64 scalar FP ops producing `S`/`D` architecturally zero upper bits of `V`.
                self.a.str_q(vs, X_FRAME, off);
            } else {
                if is_64 {
                    self.a.fmov_fp_to_gpr(true, T0, vs);
                } else {
                    self.a.fmov_fp_to_gpr(false, T0, vs);
                }
                self.commit_dst(reg, T0);
            }
        }

        fn emit_mov_imm(&mut self, rd: u32, val: u64) {
            self.a.mov_imm64(rd, val);
        }

        fn emit_add_sub_imm(&mut self, is_add: bool, is_64: bool, dst: RegId, lhs: RegId, imm: u64) {
            if dst == ZERO_REG {
                return;
            }
            if lhs == ZERO_REG {
                let raw = if is_add {
                    imm
                } else {
                    0u64.wrapping_sub(imm)
                };
                let val = if is_64 { raw } else { raw as u32 as u64 };
                let rd = self.dst_reg(dst, T1);
                self.emit_mov_imm(rd, val);
                self.commit_dst(dst, rd);
                return;
            }
            let sf = u32::from(is_64);
            let rn = self.read_reg(lhs, T0);
            let rd = self.dst_reg(dst, T1);
            if imm < 4096 {
                debug_assert!(rn != X_ZR && rd != X_ZR);
                if is_add {
                    self.a.add_imm(sf, rd, rn, imm as u32);
                } else {
                    self.a.sub_imm(sf, rd, rn, imm as u32);
                }
            } else {
                self.emit_mov_imm(T2, if is_64 { imm } else { imm as u32 as u64 });
                if is_add {
                    self.a.add_reg(sf, rd, rn, T2);
                } else {
                    self.a.sub_reg(sf, rd, rn, T2);
                }
            }
            self.commit_dst(dst, rd);
        }

        /// Emit a single-address flat-arena zero-NZCV-clobber fast-path read into `out_host`
        /// (integer) or `vt` (FP/128-bit). Leaves `addr_host` unmodified for fault reporting.
        /// Cold unaligned / cross-page / sparse / Win64-TLB / perm-fault stubs are emitted
        /// out-of-line in `emit_slow_paths`.
        fn emit_mem_read(
            &mut self,
            addr_host: u32,
            width: Width,
            signed: bool,
            is_64: bool,
            out_host: u32,
            is_fp: bool,
            add_retired_on_fault: Option<u32>,
        ) {
            let save_nzcv = self.nzcv_live_at_cur();

            // 1. Translate EA -> arena offset (0 insns when flat_guest_base == 0, 1 EOR on Win64X64),
            //    check bounds (< FLAT_ARENA_SIZE) + natural alignment (ZERO NZCV clobber!), and
            //    compute `T3 = off >> 12` in parallel for `ldrb [X_PERM_BASE, T3]`.
            let off_reg = self.emit_flat_offset(T_EX1, addr_host, T_EX0);
            self.a.lsr_imm_64(T3, off_reg, 12);
            let bounds_at = self.emit_flat_bounds_align_check(off_reg, width);

            // 2. Live 4 KiB page permission check: bit 0 = Perm::READ (ZERO NZCV clobber!).
            self.a.ldr_b_reg(T_EX0, X_PERM_BASE, T3);
            let perm_at = self.emit_flat_perm_branch(false);

            // 3. Direct flat-arena memory read: [X_MEM_BASE, off_reg] (ZERO NZCV clobber!).
            if is_fp {
                Self::emit_store_fp_result(&mut self.a, X_MEM_BASE, off_reg, width, out_host);
            } else {
                Self::emit_load_int_result(
                    &mut self.a,
                    X_MEM_BASE,
                    off_reg,
                    width,
                    signed,
                    is_64,
                    out_host,
                );
            }
            let done_pos = self.a.pos();

            let (fault_pc, default_add_retired) = self.current_fault_info();
            let fault_add_retired = add_retired_on_fault.or(default_add_retired);
            self.slow_paths.push(SlowPath {
                at: 0,
                kind: SlowKind::MemReadSlow {
                    bounds_at,
                    perm_at,
                    done_pos,
                    addr_host,
                    width,
                    signed,
                    is_64,
                    out_host,
                    is_fp,
                    dirty_mask: self.dirty_mask(),
                    loaded_mask: self.loaded_mask(),
                    fault_pc,
                    fault_add_retired,
                    save_nzcv,
                },
            });
        }

        fn emit_mem_write(
            &mut self,
            addr_host: u32,
            width: Width,
            val_host: u32,
            fp_src_idx: Option<u32>,
        ) {
            let save_nzcv = self.nzcv_live_at_cur();

            // 1. Translate EA -> arena offset (0 insns when flat_guest_base == 0, 1 EOR on Win64X64),
            //    check bounds (< FLAT_ARENA_SIZE) + natural alignment (ZERO NZCV clobber!), and
            //    compute `T3 = off >> 12` in parallel for `ldrb [X_PERM_BASE, T3]`.
            let off_reg = self.emit_flat_offset(T_EX1, addr_host, T_EX0);
            self.a.lsr_imm_64(T3, off_reg, 12);
            let bounds_at = self.emit_flat_bounds_align_check(off_reg, width);

            // 2. Live 4 KiB page permission check: bit 1 = Perm::WRITE (ZERO NZCV clobber!).
            self.a.ldr_b_reg(T_EX0, X_PERM_BASE, T3);
            let perm_at = self.emit_flat_perm_branch(true);

            // 3. Direct flat-arena memory write: [X_MEM_BASE, off_reg] (ZERO NZCV clobber!).
            if let Some(vidx) = fp_src_idx {
                Self::emit_store_from_fp(&mut self.a, X_MEM_BASE, off_reg, width, vidx);
            } else {
                Self::emit_store_from_int(&mut self.a, X_MEM_BASE, off_reg, width, val_host);
            }
            let done_pos = self.a.pos();

            let (fault_pc, fault_add_retired) = self.current_fault_info();
            self.slow_paths.push(SlowPath {
                at: 0,
                kind: SlowKind::MemWriteSlow {
                    bounds_at,
                    perm_at,
                    done_pos,
                    addr_host,
                    width,
                    val_host,
                    fp_src_idx,
                    dirty_mask: self.dirty_mask(),
                    loaded_mask: self.loaded_mask(),
                    fault_pc,
                    fault_add_retired,
                    save_nzcv,
                },
            });
        }

        fn emit_mem_read_pair_int(
            &mut self,
            addr_host: u32,
            width: Width,
            dst1: RegId,
            dst2: RegId,
        ) {
            let pair_bytes = (width.bytes() * 2) as u32;
            let save_nzcv = self.nzcv_live_at_cur();

            // 1. Same-4K-page + < FLAT_ARENA_SIZE check (ZERO NZCV clobber; supports 16B, 8B,
            //    4B, and unaligned same-page LDP without cross-page faults):
            //    T3 = off >> 12 (reused directly for `perm_table[T3]`)
            //    ((T3 ^ ((off + pair_bytes - 1) >> 12)) | (off >> FLAT_ARENA_SHIFT)) == 0
            let off_reg = self.emit_flat_offset(T_EX1, addr_host, T_EX0);
            self.a.add_imm(1, T_EX0, off_reg, pair_bytes - 1);
            self.a.lsr_imm_64(T3, off_reg, 12);
            self.a.eor_reg_lsr(1, T_EX0, T3, T_EX0, 12);
            self.a
                .orr_reg_lsr(1, T_EX0, T_EX0, off_reg, FLAT_ARENA_SHIFT);
            let bounds_at = self.a.cbnz_placeholder(1, T_EX0);

            // 2. Live 4 KiB page permission check: bit 0 = Perm::READ (ZERO NZCV clobber!).
            self.a.ldr_b_reg(T_EX0, X_PERM_BASE, T3);
            let perm_at = self.emit_flat_perm_branch(false);

            // 3. Direct flat-arena LDP from [X_MEM_BASE + off_reg] (ZERO NZCV clobber!).
            self.a.add_reg(1, T2, X_MEM_BASE, off_reg);
            let r1 = self.dst_reg(dst1, T0);
            let r2 = self.dst_reg(dst2, T1);
            debug_assert!(r1 != r2 && r1 != T2 && r2 != T2);
            match width {
                Width::W32 => self.a.ldp_w(r1, r2, T2, 0),
                Width::W64 => self.a.ldp_x(r1, r2, T2, 0),
                _ => unreachable!(),
            }
            if pinned_host_reg(dst1).is_none() && self.find_slot(dst1).is_none() {
                let off1 = reg_offset_bytes(dst1).expect("valid reg");
                self.a.str_x(r1, X_FRAME, off1);
            }
            if pinned_host_reg(dst2).is_none() && self.find_slot(dst2).is_none() {
                let off2 = reg_offset_bytes(dst2).expect("valid reg");
                self.a.str_x(r2, X_FRAME, off2);
            }
            let done_pos = self.a.pos();

            // Record dirty/loaded for cached dst1/dst2 AFTER emitting slow path masks so
            // slow/fault paths see pre-load state (except self_loop_written_mask which is exact).
            let dirty_mask = self.dirty_mask();
            let loaded_mask = self.loaded_mask();
            if let Some(i) = self.find_slot(dst1) {
                self.cache[i].loaded = true;
                self.cache[i].dirty = true;
            }
            if let Some(i) = self.find_slot(dst2) {
                self.cache[i].loaded = true;
                self.cache[i].dirty = true;
            }

            let (fault_pc, fault_add_retired) = self.current_fault_info();
            self.slow_paths.push(SlowPath {
                at: 0,
                kind: SlowKind::MemReadPairSlow {
                    bounds_at,
                    perm_at,
                    done_pos,
                    addr_host,
                    width,
                    dst1,
                    dst2,
                    dirty_mask,
                    loaded_mask,
                    fault_pc,
                    fault_add_retired,
                    save_nzcv,
                },
            });
        }

        fn emit_mem_write_pair_int(
            &mut self,
            addr_host: u32,
            width: Width,
            src1: RegId,
            src2: RegId,
        ) {
            let pair_bytes = (width.bytes() * 2) as u32;
            let save_nzcv = self.nzcv_live_at_cur();

            // Ensure any cached sources are loaded BEFORE branching into slow paths so
            // `cache[i].loaded` stays sound on all paths.
            if src1 != ZERO_REG {
                let _ = self.ensure_loaded(src1);
            }
            if src2 != ZERO_REG {
                let _ = self.ensure_loaded(src2);
            }

            // 1. Same-4K-page + < FLAT_ARENA_SIZE check (ZERO NZCV clobber; reuses `T3 = off >> 12`).
            let off_reg = self.emit_flat_offset(T_EX1, addr_host, T_EX0);
            self.a.add_imm(1, T_EX0, off_reg, pair_bytes - 1);
            self.a.lsr_imm_64(T3, off_reg, 12);
            self.a.eor_reg_lsr(1, T_EX0, T3, T_EX0, 12);
            self.a
                .orr_reg_lsr(1, T_EX0, T_EX0, off_reg, FLAT_ARENA_SHIFT);
            let bounds_at = self.a.cbnz_placeholder(1, T_EX0);

            // 2. Live 4 KiB page permission check: bit 1 = Perm::WRITE (ZERO NZCV clobber!).
            self.a.ldr_b_reg(T_EX0, X_PERM_BASE, T3);
            let perm_at = self.emit_flat_perm_branch(true);

            // 3. Direct flat-arena STP to [X_MEM_BASE + off_reg] (ZERO NZCV clobber!).
            self.a.add_reg(1, T2, X_MEM_BASE, off_reg);
            let r1 = self.read_reg(src1, T0);
            let r2 = self.read_reg(src2, T1);
            match width {
                Width::W32 => self.a.stp_w(r1, r2, T2, 0),
                Width::W64 => self.a.stp_x(r1, r2, T2, 0),
                _ => unreachable!(),
            }
            let done_pos = self.a.pos();

            let (fault_pc, fault_add_retired) = self.current_fault_info();
            self.slow_paths.push(SlowPath {
                at: 0,
                kind: SlowKind::MemWritePairSlow {
                    bounds_at,
                    perm_at,
                    done_pos,
                    addr_host,
                    width,
                    src1,
                    src2,
                    dirty_mask: self.dirty_mask(),
                    loaded_mask: self.loaded_mask(),
                    fault_pc,
                    fault_add_retired,
                    save_nzcv,
                },
            });
        }

        /// Alignment check + writable flat-arena / L1-TLB lookup for an atomic op at `addr_host` (X3).
        /// Falls through with `T2 = aligned host ptr`, `addr_host` intact, and guest NZCV preserved
        /// (ZERO NZCV clobber on the flat-arena fast path!).
        /// On unaligned, unmapped, or non-writable page (e.g. `PAGE_GUARD`/SMC), branches
        /// to cold `ExitFault` (with live NZCV restored) so callers handle/fall back cleanly.
        fn emit_atomic_prepare(&mut self, addr_host: u32, width: Width) {
            let save_nzcv = self.nzcv_live_at_cur();

            // 1. Translate EA -> arena offset + natural alignment + < FLAT_ARENA_SIZE check (ZERO NZCV clobber!).
            //    Compute `T3 = off >> 12` in parallel for `ldrb [X_PERM_BASE, T3]`.
            let off_reg = self.emit_flat_offset(T_EX1, addr_host, T_EX0);
            self.a.lsr_imm_64(T3, off_reg, 12);
            let j_slow_bounds = self.emit_flat_bounds_align_check(off_reg, width);

            // 2. Live perm check: atomics require BOTH READ (bit 0) AND WRITE (bit 1).
            //    `slow_pos` sits right after `j_ready` (~4 insns away), so `tbz` is always in range.
            self.a.ldr_b_reg(T_EX0, X_PERM_BASE, T3);
            let j_slow_perm_r = self.a.tbz_placeholder(T_EX0, 0);
            let j_slow_perm_w = self.a.tbz_placeholder(T_EX0, 1);

            // 3. Fast-path hit: direct flat-arena aligned host pointer T2 = X_MEM_BASE + off_reg.
            self.a.add_reg(1, T2, X_MEM_BASE, off_reg);
            let j_fast_ready = self.a.b_placeholder();

            // Slow / fallback path (sparse >= FLAT_ARENA_SIZE, Win64 flat_arena_size == 0,
            // unaligned, or permission fault).
            let slow_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_slow_bounds, slow_pos);
            self.a.patch_tb(j_slow_perm_r, slow_pos);
            self.a.patch_tb(j_slow_perm_w, slow_pos);

            if save_nzcv {
                self.a.mrs_nzcv(T_EX0);
                self.a.str_x(T_EX0, X_SP, 40);
            }

            let j_align_fault = match width {
                Width::W8 => None,
                Width::W16 => {
                    self.a.ands_imm_pow2_mask(addr_host, 0);
                    Some(self.a.b_cond_placeholder(Cond::Ne as u32))
                }
                Width::W32 => {
                    self.a.ands_imm_pow2_mask(addr_host, 1);
                    Some(self.a.b_cond_placeholder(Cond::Ne as u32))
                }
                Width::W64 => {
                    self.a.ands_imm_pow2_mask(addr_host, 2);
                    Some(self.a.b_cond_placeholder(Cond::Ne as u32))
                }
                Width::W128 => unreachable!(),
            };

            // If flat-arena is active (`X_MEM_BASE != 0`) AND `addr` lies inside
            // `[flat_guest_base, flat_guest_base + FLAT_ARENA_SIZE)`, we only reached here
            // because `perm_table` denied RW: fault immediately without touching L1 TLB!
            let j_no_flat = self.a.cbz_placeholder(1, X_MEM_BASE);
            let flat_chk = self.emit_flat_offset(T_EX0, addr_host, T_EX1);
            self.a.lsr_imm_64(T_EX0, flat_chk, FLAT_ARENA_SHIFT);
            let j_flat_perm_fault = self.a.cbz_placeholder(1, T_EX0);

            let retry_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_no_flat, retry_pos);
            self.a.ldr_x(T_EX1, X_FRAME, OFF_TLB_SLOTS_PTR);
            self.a.and_imm_tlb_mask(T2, addr_host);
            self.a.add_reg_lsr(1, T2, T_EX1, T2, 7);
            self.a.and_imm_not_0xfff(T3, addr_host);
            self.a.ldr_x(T_EX0, T2, 8); // tag_wr
            self.a.cmp_reg(1, T_EX0, T3);
            let j_miss = self.a.b_cond_placeholder(Cond::Ne as u32);

            // L1 TLB hit: compute exact aligned host pointer T2 = page_ptr + page_off.
            self.a.and_imm_4095(1, T1, addr_host);
            self.a.ldr_x(T2, T2, 16);
            self.a.add_reg(1, T2, T2, T1);
            if save_nzcv {
                self.a.ldr_x(T_EX0, X_SP, 40);
                self.a.msr_nzcv(T_EX0);
            }
            let j_slow_ready = self.a.b_placeholder();

            // Miss path: call tlb_fill_wr(mem, tlb_state, addr).
            let miss_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_miss, miss_pos);
            self.a.str_x(addr_host, X_SP, 0);
            let dirty_mask = self.dirty_mask();
            let loaded_mask = self.loaded_mask();
            Self::emit_helper_call_snapshot(
                &self.cache,
                &mut self.a,
                dirty_mask,
                loaded_mask,
                false,
                |a| {
                    a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                    a.ldr_x(1, X_FRAME, OFF_TLB_STATE_PTR);
                    a.ldr_x(2, X_SP, 0);
                    a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                    a.ldr_x(T_EX0, T_EX0, OFF_H_TLB_FILL_WR);
                    a.blr(T_EX0);
                },
            );
            self.a.ldr_x(addr_host, X_SP, 0);
            let j_fill_fault = self.a.cbz_placeholder(0, 0);
            let j_retry = self.a.b_placeholder();
            self.a.patch_b(j_retry, retry_pos);

            // Fault / fallback path.
            let fault_pos = self.a.pos();
            if let Some(jf) = j_align_fault {
                self.a.patch_cond_or_cb(jf, fault_pos);
            }
            self.a.patch_cond_or_cb(j_flat_perm_fault, fault_pos);
            self.a.patch_cond_or_cb(j_fill_fault, fault_pos);
            if save_nzcv {
                self.a.ldr_x(T_EX0, X_SP, 40);
                self.a.msr_nzcv(T_EX0);
            }
            let (fault_pc, fault_add_retired) = self.current_fault_info();
            self.slow_paths.push(SlowPath {
                at: self.a.b_placeholder(),
                kind: SlowKind::ExitFault {
                    fault_pc,
                    addr_host,
                    is_write: true,
                    dirty_mask: self.dirty_mask(),
                    add_retired: fault_add_retired,
                    save_nzcv,
                },
            });

            let ready_pos = self.a.pos();
            self.a.patch_b(j_fast_ready, ready_pos);
            self.a.patch_b(j_slow_ready, ready_pos);
        }

        fn emit_atomic_cas(
            &mut self,
            dst: RegId,
            expected: RegId,
            desired: RegId,
            addr: RegId,
            width: Width,
        ) -> bool {
            let (size, cmp_sf) = match width {
                Width::W8 => (0u32, 0u32),
                Width::W16 => (1u32, 0u32),
                Width::W32 => (2u32, 0u32),
                Width::W64 => (3u32, 1u32),
                Width::W128 => return false,
            };
            self.emit_effective_addr(addr, 0, 3);
            self.emit_atomic_prepare(3, width);
            // T2 = aligned host_ptr. Load expected -> T0 (masked), desired -> T1.
            let r_exp = self.read_reg(expected, T0);
            match width {
                Width::W8 => self.a.ubfm(0, T0, r_exp, 0, 7),
                Width::W16 => self.a.ubfm(0, T0, r_exp, 0, 15),
                Width::W32 => self.a.mov_reg(0, T0, r_exp),
                Width::W64 => {
                    if r_exp != T0 {
                        self.a.mov_reg(1, T0, r_exp);
                    }
                }
                Width::W128 => return false,
            }
            let r_des = self.read_reg(desired, T1);
            if r_des != T1 {
                self.a.mov_reg(1, T1, r_des);
            }
            // Native ARMv8 CAS loop without touching host NZCV (EOR + CBNZ).
            let loop_pos = self.a.pos();
            self.a.ldaxr(size, T3, T2);
            self.a.eor_reg(cmp_sf, T_EX0, T3, T0);
            let j_mismatch = self.a.cbnz_placeholder(cmp_sf, T_EX0);
            self.a.stlxr(size, T_EX0, T1, T2);
            let j_retry = self.a.cbnz_placeholder(0, T_EX0);
            self.a.patch_cond_or_cb(j_retry, loop_pos);
            let j_done = self.a.b_placeholder();
            let mismatch_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_mismatch, mismatch_pos);
            self.a.clrex();
            let done_pos = self.a.pos();
            self.a.patch_b(j_done, done_pos);
            self.commit_dst(dst, T3);
            true
        }

        fn emit_atomic_rmw(
            &mut self,
            kind: AtomicRmwKind,
            dst: RegId,
            value: RegId,
            addr: RegId,
            width: Width,
        ) -> bool {
            let (size, op_sf) = match width {
                Width::W8 => (0u32, 0u32),
                Width::W16 => (1u32, 0u32),
                Width::W32 => (2u32, 0u32),
                Width::W64 => (3u32, 1u32),
                Width::W128 => return false,
            };
            self.emit_effective_addr(addr, 0, 3);
            self.emit_atomic_prepare(3, width);
            // T2 = aligned host_ptr. Load value -> T0.
            let r_val = self.read_reg(value, T0);
            if r_val != T0 {
                self.a.mov_reg(1, T0, r_val);
            }
            let loop_pos = self.a.pos();
            self.a.ldaxr(size, T3, T2);
            match kind {
                AtomicRmwKind::Add => self.a.add_reg(op_sf, T1, T3, T0),
                AtomicRmwKind::And => self.a.and_reg(op_sf, T1, T3, T0),
                AtomicRmwKind::Or => self.a.orr_reg(op_sf, T1, T3, T0),
                AtomicRmwKind::Xor => self.a.eor_reg(op_sf, T1, T3, T0),
                AtomicRmwKind::Swp => self.a.mov_reg(op_sf, T1, T0),
            }
            self.a.stlxr(size, T_EX0, T1, T2);
            let j_retry = self.a.cbnz_placeholder(0, T_EX0);
            self.a.patch_cond_or_cb(j_retry, loop_pos);
            self.commit_dst(dst, T3);
            true
        }

        fn emit_load_exclusive(&mut self, dst: RegId, addr: RegId, width: Width) -> bool {
            if !matches!(width, Width::W8 | Width::W16 | Width::W32 | Width::W64) {
                return false;
            }
            self.emit_effective_addr(addr, 0, 3);
            // Save original ea BEFORE emit_mem_read so dst == addr aliasing is safe.
            self.a.str_x(3, X_SP, 144);
            self.emit_mem_read(3, width, false, true, T0, false, None);
            self.a.str_x(T0, X_SP, 152);
            self.commit_dst(dst, T0);
            true
        }

        fn emit_store_exclusive(
            &mut self,
            status: RegId,
            src: RegId,
            addr: RegId,
            width: Width,
        ) -> bool {
            let (size, cmp_sf) = match width {
                Width::W8 => (0u32, 0u32),
                Width::W16 => (1u32, 0u32),
                Width::W32 => (2u32, 0u32),
                Width::W64 => (3u32, 1u32),
                Width::W128 => return false,
            };
            self.emit_effective_addr(addr, 0, 3);
            // Load cached `src` unconditionally before the branch so `cache[i].loaded` stays sound.
            if src != ZERO_REG {
                let _ = self.ensure_loaded(src);
            }
            // Verify ea == saved_ea without clobbering NZCV (no memory access if mismatched).
            self.a.ldr_x(T0, X_SP, 144);
            self.a.eor_reg(1, T0, 3, T0);
            let j_addr_mismatch = self.a.cbnz_placeholder(1, T0);

            // Alignment check + writable flat-arena/TLB lookup (preserves NZCV!).
            self.emit_atomic_prepare(3, width);
            // T2 = aligned host_ptr. Load saved_val (masked to store width) -> T0, src -> T1.
            self.a.ldr_x(T0, X_SP, 152);
            match width {
                Width::W8 => self.a.ubfm(0, T0, T0, 0, 7),
                Width::W16 => self.a.ubfm(0, T0, T0, 0, 15),
                Width::W32 => self.a.mov_reg(0, T0, T0),
                Width::W64 => {}
                Width::W128 => return false,
            }
            let r_src = self.read_reg(src, T1);
            if r_src != T1 {
                self.a.mov_reg(1, T1, r_src);
            }

            // Native ARMv8 CAS loop without touching host NZCV (EOR + CBNZ).
            let loop_pos = self.a.pos();
            self.a.ldaxr(size, T3, T2);
            self.a.eor_reg(cmp_sf, T_EX0, T3, T0);
            let j_val_mismatch = self.a.cbnz_placeholder(cmp_sf, T_EX0);
            self.a.stlxr(size, T_EX0, T1, T2);
            let j_retry = self.a.cbnz_placeholder(0, T_EX0);
            self.a.patch_cond_or_cb(j_retry, loop_pos);
            // STLXR succeeded: T_EX0 == 0.
            let j_done_ok = self.a.b_placeholder();

            let val_mismatch_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_val_mismatch, val_mismatch_pos);
            self.a.clrex();

            let addr_mismatch_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_addr_mismatch, addr_mismatch_pos);
            self.a.mov_imm32(T_EX0, 1);

            let done_pos = self.a.pos();
            self.a.patch_b(j_done_ok, done_pos);
            self.commit_dst(status, T_EX0);
            true
        }

        fn emit_effective_addr(&mut self, addr: RegId, offset: i64, dst_host: u32) {
            if addr == ZERO_REG {
                self.a.mov_imm64(dst_host, offset as u64);
                return;
            }
            let base = self.read_reg(addr, if offset == 0 { dst_host } else { T0 });
            if offset == 0 {
                if base != dst_host {
                    self.a.mov_reg(1, dst_host, base);
                }
            } else if offset > 0 && (offset as u64) < 4096 {
                debug_assert!(base != X_ZR && dst_host != X_ZR);
                self.a.add_imm(1, dst_host, base, offset as u32);
            } else if offset < 0 && ((-offset) as u64) < 4096 {
                debug_assert!(base != X_ZR && dst_host != X_ZR);
                self.a.sub_imm(1, dst_host, base, (-offset) as u32);
            } else {
                self.a.mov_imm64(T_EX1, offset as u64);
                self.a.add_reg(1, dst_host, base, T_EX1);
            }
        }

        fn emit_op(&mut self, op: WireOp) -> bool {
            match op {
                WireOp::Nop => {}
                WireOp::MovImm { dst, imm } => {
                    let rd = self.dst_reg(dst, T0);
                    self.emit_mov_imm(rd, imm);
                    self.commit_dst(dst, rd);
                }
                WireOp::MovReg { dst, src, is_64 } => {
                    let sf = u32::from(is_64);
                    let rs = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    self.a.mov_reg(sf, rd, rs);
                    self.commit_dst(dst, rd);
                }
                WireOp::Add { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.add_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::AddImm { dst, lhs, imm, is_64 } => {
                    self.emit_add_sub_imm(true, is_64, dst, lhs, imm);
                }
                WireOp::Sub { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.sub_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::SubImm { dst, lhs, imm, is_64 } => {
                    self.emit_add_sub_imm(false, is_64, dst, lhs, imm);
                }
                WireOp::Mul { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.madd(u32::from(is_64), rd, rn, rm, X_ZR);
                    self.commit_dst(dst, rd);
                }
                WireOp::Madd { dst, mul_a, mul_b, acc, is_64 } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.madd(u32::from(is_64), rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Msub { dst, mul_a, mul_b, acc, is_64 } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.msub(u32::from(is_64), rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Smaddl { dst, mul_a, mul_b, acc } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.smaddl(rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Smsubl { dst, mul_a, mul_b, acc } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.smsubl(rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Umaddl { dst, mul_a, mul_b, acc } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.umaddl(rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Umsubl { dst, mul_a, mul_b, acc } => {
                    let rn = self.read_reg(mul_a, T0);
                    let rm = self.read_reg(mul_b, T1);
                    let ra = self.read_reg(acc, T2);
                    let rd = self.dst_reg(dst, T3);
                    self.a.umsubl(rd, rn, rm, ra);
                    self.commit_dst(dst, rd);
                }
                WireOp::Smulh { dst, lhs, rhs } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.smulh(rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Umulh { dst, lhs, rhs } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.umulh(rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Sdiv { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.sdiv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Udiv { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.udiv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::And { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.and_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Or { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.orr_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Xor { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.eor_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Bic { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.bic_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Orn { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.orn_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Eon { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.eon_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Adds { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.adds_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Subs { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.subs_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Adc { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.adc(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Adcs { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.adcs(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Sbc { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.sbc(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Sbcs { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.sbcs(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Ands { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.ands_reg(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Lsl { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.lslv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Lsr { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.lsrv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Asr { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.asrv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Ror { dst, lhs, rhs, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.rorv(u32::from(is_64), rd, rn, rm);
                    self.commit_dst(dst, rd);
                }
                WireOp::Clz { dst, src, is_64 } => {
                    let rn = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    self.a.clz(u32::from(is_64), rd, rn);
                    self.commit_dst(dst, rd);
                }
                WireOp::Rbit { dst, src, is_64 } => {
                    let rn = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    self.a.rbit(u32::from(is_64), rd, rn);
                    self.commit_dst(dst, rd);
                }
                WireOp::Rev { dst, src, kind, is_64 } => {
                    let rn = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    let sf = u32::from(is_64);
                    match (kind, is_64) {
                        (Width::W16, _) => self.a.rev16(sf, rd, rn),
                        (Width::W32, true) => self.a.rev32(rd, rn),
                        (Width::W32, false) | (Width::W64, false) => self.a.rev(0, rd, rn),
                        (Width::W64, true) => self.a.rev(1, rd, rn),
                        _ => self.a.mov_reg(sf, rd, rn),
                    }
                    self.commit_dst(dst, rd);
                }
                WireOp::Sxt { dst, src, from, is_64 } => {
                    let rn = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    let sf = u32::from(is_64);
                    match from {
                        Width::W8 => self.a.sbfm(sf, rd, rn, 0, 7),
                        Width::W16 => self.a.sbfm(sf, rd, rn, 0, 15),
                        Width::W32 => {
                            if is_64 {
                                self.a.sbfm(1, rd, rn, 0, 31);
                            } else {
                                self.a.mov_reg(0, rd, rn);
                            }
                        }
                        Width::W64 | Width::W128 => self.a.mov_reg(sf, rd, rn),
                    }
                    self.commit_dst(dst, rd);
                }
                WireOp::Zxt { dst, src, from, is_64 } => {
                    let rn = self.read_reg(src, T0);
                    let rd = self.dst_reg(dst, T1);
                    let sf = u32::from(is_64);
                    match from {
                        Width::W8 => self.a.ubfm(sf, rd, rn, 0, 7),
                        Width::W16 => self.a.ubfm(sf, rd, rn, 0, 15),
                        Width::W32 => self.a.mov_reg(0, rd, rn),
                        Width::W64 | Width::W128 => self.a.mov_reg(sf, rd, rn),
                    }
                    self.commit_dst(dst, rd);
                }
                WireOp::Extr { dst, hi, lo, lsb, is_64 } => {
                    let rn = self.read_reg(hi, T0);
                    let rm = self.read_reg(lo, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.extr(u32::from(is_64), rd, rn, rm, lsb as u32);
                    self.commit_dst(dst, rd);
                }
                WireOp::Bfm { dst, src, immr, imms, is_64 } => {
                    let sf = u32::from(is_64);
                    let mask = if is_64 { 63 } else { 31 };
                    // BFM preserves unselected bits of `dst`, so ensure `dst` is loaded first!
                    let rd = if dst == ZERO_REG {
                        X_ZR
                    } else if let Some(h) = self.ensure_loaded(dst) {
                        h
                    } else {
                        let off = reg_offset_bytes(dst).expect("valid reg");
                        self.a.ldr_x(T1, X_FRAME, off);
                        T1
                    };
                    let rn = self.read_reg(src, T0);
                    self.a.bfm(sf, rd, rn, (immr as u32) & mask, (imms as u32) & mask);
                    self.commit_dst(dst, rd);
                }
                WireOp::Cset { dst, cond, is_64 } => {
                    let rd = self.dst_reg(dst, T0);
                    self.a.cset(u32::from(is_64), rd, cond as u32);
                    self.commit_dst(dst, rd);
                }
                WireOp::Csel { dst, cond, when_true, when_false, is_64 } => {
                    let rn = self.read_reg(when_true, T0);
                    let rm = self.read_reg(when_false, T1);
                    let rd = self.dst_reg(dst, T2);
                    self.a.csel(u32::from(is_64), rd, rn, rm, cond as u32);
                    self.commit_dst(dst, rd);
                }
                WireOp::Ccmp { cond, lhs, rhs, nzcv_imm, is_64 } => {
                    let rn = self.read_reg(lhs, T0);
                    let rm = self.read_reg(rhs, T1);
                    self.a.ccmp_reg(u32::from(is_64), rn, rm, nzcv_imm as u32, cond as u32);
                }
                WireOp::Load { dst, addr, offset, width } => {
                    self.emit_effective_addr(addr, offset, 3); // X3 = ea (preserved across miss/fault)
                    if is_fp_reg(dst) {
                        let vidx = (dst - FP_BASE) as u32;
                        self.emit_mem_read(3, width, false, true, vidx, true, None);
                    } else {
                        let rd = self.dst_reg(dst, T0);
                        self.emit_mem_read(3, width, false, true, rd, false, None);
                        self.commit_dst(dst, rd);
                    }
                }
                WireOp::LoadSigned { dst, addr, offset, width, is_64 } => {
                    self.emit_effective_addr(addr, offset, 3);
                    let rd = self.dst_reg(dst, T0);
                    self.emit_mem_read(3, width, true, is_64, rd, false, None);
                    self.commit_dst(dst, rd);
                }
                WireOp::LoadAbs { dst, addr, width, signed, is_64 } => {
                    self.a.mov_imm64(3, addr);
                    if !signed && is_fp_reg(dst) {
                        let vidx = (dst - FP_BASE) as u32;
                        self.emit_mem_read(3, width, false, true, vidx, true, None);
                    } else {
                        let rd = self.dst_reg(dst, T0);
                        self.emit_mem_read(3, width, signed, is_64, rd, false, None);
                        self.commit_dst(dst, rd);
                    }
                }
                WireOp::LoadPair { dst1, dst2, addr, offset, width } => {
                    let stride = width.bytes() as i64;
                    let any_fp = is_fp_reg(dst1) || is_fp_reg(dst2);
                    if any_fp {
                        if !is_fp_reg(dst1) || !is_fp_reg(dst2) || dst1 == dst2 {
                            return false;
                        }
                        let d1 = (dst1 - FP_BASE) as u32;
                        let d2 = (dst2 - FP_BASE) as u32;
                        self.emit_effective_addr(addr, offset, 3);
                        self.emit_mem_read(3, width, false, true, d1, true, None);
                        self.emit_effective_addr(addr, offset.wrapping_add(stride), 3);
                        self.emit_mem_read(3, width, false, true, d2, true, None);
                    } else if matches!(width, Width::W32 | Width::W64)
                        && dst1 != dst2
                        && dst1 != ZERO_REG
                        && dst2 != ZERO_REG
                    {
                        self.emit_effective_addr(addr, offset, 3);
                        self.emit_mem_read_pair_int(3, width, dst1, dst2);
                    } else {
                        self.emit_effective_addr(addr, offset, 3);
                        self.emit_mem_read(3, width, false, true, T0, false, None);
                        self.a.str_x(T0, X_SP, 8);
                        self.emit_effective_addr(addr, offset.wrapping_add(stride), 3);
                        self.emit_mem_read(3, width, false, true, T0, false, None);
                        self.a.ldr_x(T3, X_SP, 8);
                        self.commit_dst(dst1, T3);
                        self.commit_dst(dst2, T0);
                    }
                }
                WireOp::Store { src, addr, offset, width } => {
                    self.emit_effective_addr(addr, offset, 3);
                    if is_fp_reg(src) {
                        let vidx = (src - FP_BASE) as u32;
                        self.emit_mem_write(3, width, 0, Some(vidx));
                    } else {
                        let val_r = self.read_reg(src, T0);
                        self.emit_mem_write(3, width, val_r, None);
                    }
                }
                WireOp::StorePair { src1, src2, addr, offset, width } => {
                    let stride = width.bytes() as i64;
                    let any_fp = is_fp_reg(src1) || is_fp_reg(src2);
                    self.emit_effective_addr(addr, offset, 3);
                    if any_fp {
                        if !is_fp_reg(src1) || !is_fp_reg(src2) {
                            return false;
                        }
                        self.emit_mem_write(3, width, 0, Some((src1 - FP_BASE) as u32));
                        self.emit_effective_addr(addr, offset.wrapping_add(stride), 3);
                        self.emit_mem_write(3, width, 0, Some((src2 - FP_BASE) as u32));
                    } else if matches!(width, Width::W32 | Width::W64) {
                        self.emit_mem_write_pair_int(3, width, src1, src2);
                    } else {
                        let v1 = self.read_reg(src1, T0);
                        self.emit_mem_write(3, width, v1, None);
                        self.emit_effective_addr(addr, offset.wrapping_add(stride), 3);
                        let v2 = self.read_reg(src2, T0);
                        self.emit_mem_write(3, width, v2, None);
                    }
                }
                WireOp::FmovGprToFp { dst, src, width } => {
                    let is_64 = matches!(width, Width::W64 | Width::W128);
                    let rs = self.read_reg(src, T0);
                    let masked = match width {
                        Width::W8 => {
                            self.a.ubfm(1, T1, rs, 0, 7);
                            T1
                        }
                        Width::W16 => {
                            self.a.ubfm(1, T1, rs, 0, 15);
                            T1
                        }
                        Width::W32 => {
                            self.a.mov_reg(0, T1, rs);
                            T1
                        }
                        Width::W64 | Width::W128 => rs,
                    };
                    if is_fp_reg(dst) {
                        let off = reg_offset_bytes(dst).expect("valid fp");
                        self.a.str_x(masked, X_FRAME, off);
                        self.a.str_x(X_ZR, X_FRAME, off + 8);
                    } else {
                        let _ = is_64;
                        self.commit_dst(dst, masked);
                    }
                }
                WireOp::FmovFpToGpr { dst, src, width } => {
                    let rs = if let Some(h) = pinned_host_reg(src) {
                        h
                    } else {
                        let off = reg_offset_bytes(src).expect("valid src");
                        self.a.ldr_x(T0, X_FRAME, off);
                        T0
                    };
                    let rd = self.dst_reg(dst, T1);
                    match width {
                        Width::W8 => self.a.ubfm(0, rd, rs, 0, 7),
                        Width::W16 => self.a.ubfm(0, rd, rs, 0, 15),
                        Width::W32 => self.a.mov_reg(0, rd, rs),
                        Width::W64 | Width::W128 => self.a.mov_reg(1, rd, rs),
                    }
                    self.commit_dst(dst, rd);
                }
                WireOp::Fadd { dst, lhs, rhs, is_64 } => {
                    self.read_fp_into(lhs, 0, is_64);
                    self.read_fp_into(rhs, 1, is_64);
                    self.a.fadd(is_64, 0, 0, 1);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fsub { dst, lhs, rhs, is_64 } => {
                    self.read_fp_into(lhs, 0, is_64);
                    self.read_fp_into(rhs, 1, is_64);
                    self.a.fsub(is_64, 0, 0, 1);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fmul { dst, lhs, rhs, is_64 } => {
                    self.read_fp_into(lhs, 0, is_64);
                    self.read_fp_into(rhs, 1, is_64);
                    self.a.fmul(is_64, 0, 0, 1);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fdiv { dst, lhs, rhs, is_64 } => {
                    self.read_fp_into(lhs, 0, is_64);
                    self.read_fp_into(rhs, 1, is_64);
                    self.a.fdiv(is_64, 0, 0, 1);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fsqrt { dst, src, is_64 } => {
                    self.read_fp_into(src, 0, is_64);
                    self.a.fsqrt(is_64, 0, 0);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Frint { dst, src, is_64, mode } => {
                    self.read_fp_into(src, 0, is_64);
                    self.a.frint(is_64, mode, 0, 0);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fmadd { dst, mul_a, mul_b, acc, is_64 } => {
                    self.read_fp_into(mul_a, 0, is_64);
                    self.read_fp_into(mul_b, 1, is_64);
                    self.read_fp_into(acc, 2, is_64);
                    self.a.fmadd(is_64, 0, 0, 1, 2);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fmsub { dst, mul_a, mul_b, acc, is_64 } => {
                    self.read_fp_into(mul_a, 0, is_64);
                    self.read_fp_into(mul_b, 1, is_64);
                    self.read_fp_into(acc, 2, is_64);
                    self.a.fmsub(is_64, 0, 0, 1, 2);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fneg { dst, src, is_64 } => {
                    self.read_fp_into(src, 0, is_64);
                    self.a.fneg(is_64, 0, 0);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fabs { dst, src, is_64 } => {
                    self.read_fp_into(src, 0, is_64);
                    self.a.fabs(is_64, 0, 0);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fcmp { lhs, rhs, is_64 } => {
                    self.read_fp_into(lhs, 0, is_64);
                    self.read_fp_into(rhs, 1, is_64);
                    self.a.fcmp(is_64, 0, 1);
                }
                WireOp::Fcsel { dst, cond, when_true, when_false, is_64 } => {
                    self.read_fp_into(when_true, 0, is_64);
                    self.read_fp_into(when_false, 1, is_64);
                    self.a.fcsel(is_64, 0, 0, 1, cond as u32);
                    self.write_fp_from(dst, 0, is_64);
                }
                WireOp::Fcvt { dst, src, dst_is_64, src_is_64 } => {
                    self.read_fp_into(src, 0, src_is_64);
                    if dst_is_64 != src_is_64 {
                        self.a.fcvt(dst_is_64, src_is_64, 0, 0);
                    }
                    self.write_fp_from(dst, 0, dst_is_64);
                }
                WireOp::IntToFloat {
                    dst,
                    src,
                    signed,
                    float_is_64,
                    int_is_64,
                } => {
                    let rn = self.read_reg(src, T0);
                    self.a.int_to_float(signed, float_is_64, int_is_64, 0, rn);
                    self.write_fp_from(dst, 0, float_is_64);
                }
                WireOp::FloatToInt {
                    dst,
                    src,
                    signed,
                    float_is_64,
                    int_is_64,
                } => {
                    self.read_fp_into(src, 0, float_is_64);
                    let rd = self.dst_reg(dst, T0);
                    self.a.float_to_int(signed, float_is_64, int_is_64, rd, 0);
                    self.commit_dst(dst, rd);
                }
                WireOp::ReadSysReg { dst, reg } => {
                    let rd = self.dst_reg(dst, T0);
                    match reg {
                        SysReg::TpidrEl0 => self.a.ldr_x(rd, X_FRAME, OFF_TPIDR_EL0),
                        SysReg::TpidrroEl0 => self.a.ldr_x(rd, X_FRAME, OFF_TPIDRRO_EL0),
                        SysReg::CntvctEl0 => self.a.mov_reg(1, rd, X_RET),
                        SysReg::CntfrqEl0 => self.a.mov_imm64(rd, DEFAULT_CNTFRQ_EL0),
                        SysReg::Fpcr => self.a.ldr_w(rd, X_FRAME, OFF_FPCR),
                        SysReg::Fpsr => self.a.ldr_w(rd, X_FRAME, OFF_FPSR),
                    }
                    self.commit_dst(dst, rd);
                }
                WireOp::SetLazyFlags {
                    op_code,
                    is_imm_b,
                    a,
                    b,
                    res,
                    imm_b,
                } => {
                    // Safely snapshot sources before writing gpr[16..=19] in case any aliases them.
                    let ra = self.read_reg(a, T0);
                    if ra != T0 {
                        self.a.mov_reg(1, T0, ra);
                    }
                    if is_imm_b {
                        self.emit_mov_imm(T1, imm_b);
                    } else {
                        let rb = self.read_reg(b, T1);
                        if rb != T1 {
                            self.a.mov_reg(1, T1, rb);
                        }
                    }
                    let rres = self.read_reg(res, T2);
                    if rres != T2 {
                        self.a.mov_reg(1, T2, rres);
                    }
                    let op_src = if op_code == 0 {
                        X_ZR
                    } else {
                        self.a.mov_imm32(T3, op_code as u32);
                        T3
                    };
                    self.commit_dst(16, op_src);
                    self.commit_dst(17, T0);
                    self.commit_dst(18, T1);
                    self.commit_dst(19, T2);
                }
                WireOp::SetNzcv { src } => {
                    let rs = self.read_reg(src, T0);
                    self.a.msr_nzcv(rs);
                }
                WireOp::VecOp {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    elem,
                    is_128,
                    imm,
                    index,
                } if vec_op_is_supported(kind, dst, lhs, rhs, elem, is_128, imm, index) => {
                    match kind {
                        VecOpKind::MovI => {
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let lane64 = replicate_lane64(imm, elem);
                            if lane64 == 0 {
                                if d_off <= 504 {
                                    self.a.stp_x(X_ZR, X_ZR, X_FRAME, d_off as i32);
                                } else {
                                    self.a.str_x(X_ZR, X_FRAME, d_off);
                                    self.a.str_x(X_ZR, X_FRAME, d_off + 8);
                                }
                            } else {
                                self.a.mov_imm64(T0, lane64);
                                self.a.str_x(T0, X_FRAME, d_off);
                                self.a.str_x(if is_128 { T0 } else { X_ZR }, X_FRAME, d_off + 8);
                            }
                        }
                        VecOpKind::Dup => {
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let src = if is_fp_reg(lhs) {
                                let s_off = reg_offset_bytes(lhs).expect("valid fp lhs")
                                    + (index as u32) * (elem.bytes() as u32);
                                match elem {
                                    Width::W8 => self.a.ldr_b(T0, X_FRAME, s_off),
                                    Width::W16 => self.a.ldr_h(T0, X_FRAME, s_off),
                                    Width::W32 => self.a.ldr_w(T0, X_FRAME, s_off),
                                    Width::W64 => self.a.ldr_x(T0, X_FRAME, s_off),
                                    Width::W128 => return false,
                                }
                                T0
                            } else {
                                self.read_reg(lhs, T0)
                            };
                            if src == X_ZR {
                                if d_off <= 504 {
                                    self.a.stp_x(X_ZR, X_ZR, X_FRAME, d_off as i32);
                                } else {
                                    self.a.str_x(X_ZR, X_FRAME, d_off);
                                    self.a.str_x(X_ZR, X_FRAME, d_off + 8);
                                }
                            } else {
                                let rep = match elem {
                                    Width::W8 => {
                                        self.a.ubfm(1, T0, src, 0, 7);
                                        self.a.mov_imm64(T1, 0x0101_0101_0101_0101);
                                        self.a.madd(1, T0, T0, T1, X_ZR);
                                        T0
                                    }
                                    Width::W16 => {
                                        self.a.ubfm(1, T0, src, 0, 15);
                                        self.a.mov_imm64(T1, 0x0001_0001_0001_0001);
                                        self.a.madd(1, T0, T0, T1, X_ZR);
                                        T0
                                    }
                                    Width::W32 => {
                                        self.a.mov_reg(0, T0, src);
                                        self.a.lsl_imm_64(T1, T0, 32);
                                        self.a.orr_reg(1, T0, T0, T1);
                                        T0
                                    }
                                    Width::W64 => src,
                                    Width::W128 => return false,
                                };
                                self.a.str_x(rep, X_FRAME, d_off);
                                self.a.str_x(if is_128 { rep } else { X_ZR }, X_FRAME, d_off + 8);
                            }
                        }
                        VecOpKind::Umov => {
                            if dst != ZERO_REG {
                                let s_off = reg_offset_bytes(lhs).expect("valid fp lhs")
                                    + (index as u32) * (elem.bytes() as u32);
                                let rd = self.dst_reg(dst, T0);
                                match elem {
                                    Width::W8 => self.a.ldr_b(rd, X_FRAME, s_off),
                                    Width::W16 => self.a.ldr_h(rd, X_FRAME, s_off),
                                    Width::W32 => self.a.ldr_w(rd, X_FRAME, s_off),
                                    Width::W64 => self.a.ldr_x(rd, X_FRAME, s_off),
                                    Width::W128 => return false,
                                }
                                self.commit_dst(dst, rd);
                            }
                        }
                        VecOpKind::Smov => {
                            if dst != ZERO_REG {
                                let s_off = reg_offset_bytes(lhs).expect("valid fp lhs")
                                    + (index as u32) * (elem.bytes() as u32);
                                let sf = u32::from(is_128);
                                let rd = self.dst_reg(dst, T0);
                                match elem {
                                    Width::W8 => self.a.ldr_sb(sf, rd, X_FRAME, s_off),
                                    Width::W16 => self.a.ldr_sh(sf, rd, X_FRAME, s_off),
                                    Width::W32 => {
                                        if is_128 {
                                            self.a.ldr_sw(rd, X_FRAME, s_off);
                                        } else {
                                            self.a.ldr_w(rd, X_FRAME, s_off);
                                        }
                                    }
                                    Width::W64 => {
                                        if is_128 {
                                            self.a.ldr_x(rd, X_FRAME, s_off);
                                        } else {
                                            self.a.ldr_w(rd, X_FRAME, s_off);
                                        }
                                    }
                                    Width::W128 => return false,
                                }
                                self.commit_dst(dst, rd);
                            }
                        }
                        VecOpKind::And | VecOpKind::Or | VecOpKind::Xor => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            if lhs == rhs {
                                match kind {
                                    VecOpKind::Or | VecOpKind::And => {
                                        if dst != lhs {
                                            self.a.ldr_x(T0, X_FRAME, a_off);
                                            self.a.ldr_x(T1, X_FRAME, a_off + 8);
                                            self.a.str_x(T0, X_FRAME, d_off);
                                            self.a.str_x(T1, X_FRAME, d_off + 8);
                                        }
                                    }
                                    VecOpKind::Xor => {
                                        self.a.str_x(X_ZR, X_FRAME, d_off);
                                        self.a.str_x(X_ZR, X_FRAME, d_off + 8);
                                    }
                                    _ => return false,
                                }
                            } else {
                                self.a.ldr_x(T0, X_FRAME, a_off);
                                self.a.ldr_x(T1, X_FRAME, b_off);
                                self.a.ldr_x(T2, X_FRAME, a_off + 8);
                                self.a.ldr_x(T3, X_FRAME, b_off + 8);
                                match kind {
                                    VecOpKind::And => {
                                        self.a.and_reg(1, T0, T0, T1);
                                        self.a.and_reg(1, T2, T2, T3);
                                    }
                                    VecOpKind::Or => {
                                        self.a.orr_reg(1, T0, T0, T1);
                                        self.a.orr_reg(1, T2, T2, T3);
                                    }
                                    VecOpKind::Xor => {
                                        self.a.eor_reg(1, T0, T0, T1);
                                        self.a.eor_reg(1, T2, T2, T3);
                                    }
                                    _ => return false,
                                }
                                self.a.str_x(T0, X_FRAME, d_off);
                                self.a.str_x(T2, X_FRAME, d_off + 8);
                            }
                        }
                        VecOpKind::Ins => {
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            if is_fp_reg(lhs) {
                                let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                                match elem {
                                    Width::W32 => {
                                        let src_off = a_off + (imm as u32) * 4;
                                        let dst_off = d_off + (index as u32) * 4;
                                        if src_off != dst_off {
                                            self.a.ldr_w(T0, X_FRAME, src_off);
                                            self.a.str_w(T0, X_FRAME, dst_off);
                                        }
                                    }
                                    Width::W64 => {
                                        let src_off = a_off + (imm as u32) * 8;
                                        let dst_off = d_off + (index as u32) * 8;
                                        if src_off != dst_off {
                                            self.a.ldr_x(T0, X_FRAME, src_off);
                                            self.a.str_x(T0, X_FRAME, dst_off);
                                        }
                                    }
                                    _ => return false,
                                }
                            } else {
                                let src_r = self.read_reg(lhs, T0);
                                match elem {
                                    Width::W32 => {
                                        let dst_off = d_off + (index as u32) * 4;
                                        self.a.str_w(src_r, X_FRAME, dst_off);
                                    }
                                    Width::W64 => {
                                        let dst_off = d_off + (index as u32) * 8;
                                        self.a.str_x(src_r, X_FRAME, dst_off);
                                    }
                                    _ => return false,
                                }
                            }
                        }
                        VecOpKind::Zip1 => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            match elem {
                                Width::W32 => {
                                    self.a.ldr_w(T0, X_FRAME, a_off);
                                    self.a.ldr_w(T1, X_FRAME, b_off);
                                    self.a.ldr_w(T2, X_FRAME, a_off + 4);
                                    self.a.ldr_w(T3, X_FRAME, b_off + 4);
                                    self.a.str_w(T0, X_FRAME, d_off);
                                    self.a.str_w(T1, X_FRAME, d_off + 4);
                                    self.a.str_w(T2, X_FRAME, d_off + 8);
                                    self.a.str_w(T3, X_FRAME, d_off + 12);
                                }
                                Width::W64 => {
                                    self.a.ldr_x(T0, X_FRAME, a_off);
                                    self.a.ldr_x(T1, X_FRAME, b_off);
                                    self.a.str_x(T0, X_FRAME, d_off);
                                    self.a.str_x(T1, X_FRAME, d_off + 8);
                                }
                                _ => return false,
                            }
                        }
                        VecOpKind::Zip2 => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            match elem {
                                Width::W64 => {
                                    self.a.ldr_x(T0, X_FRAME, a_off + 8);
                                    self.a.ldr_x(T1, X_FRAME, b_off + 8);
                                    self.a.str_x(T0, X_FRAME, d_off);
                                    self.a.str_x(T1, X_FRAME, d_off + 8);
                                }
                                _ => return false,
                            }
                        }
                        VecOpKind::Add | VecOpKind::Sub => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            self.a.ldr_q(0, X_FRAME, a_off);
                            if lhs == rhs {
                                self.a.neon_int_bin(kind == VecOpKind::Sub, is_128, elem, 0, 0, 0);
                            } else {
                                self.a.ldr_q(1, X_FRAME, b_off);
                                self.a.neon_int_bin(kind == VecOpKind::Sub, is_128, elem, 0, 0, 1);
                            }
                            self.a.str_q(0, X_FRAME, d_off);
                        }
                        VecOpKind::Fadd
                        | VecOpKind::Fsub
                        | VecOpKind::Fmul
                        | VecOpKind::Fdiv => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let is_64 = elem == Width::W64;
                            self.a.ldr_q(0, X_FRAME, a_off);
                            if lhs == rhs {
                                self.a.neon_fp_bin(kind, is_128, is_64, 0, 0, 0);
                            } else {
                                self.a.ldr_q(1, X_FRAME, b_off);
                                self.a.neon_fp_bin(kind, is_128, is_64, 0, 0, 1);
                            }
                            self.a.str_q(0, X_FRAME, d_off);
                        }
                        VecOpKind::FmulElem => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let is_64 = elem == Width::W64;
                            self.a.ldr_q(0, X_FRAME, a_off);
                            if lhs == rhs {
                                self.a.neon_fmul_elem(is_128, is_64, index, 0, 0, 0);
                            } else {
                                self.a.ldr_q(1, X_FRAME, b_off);
                                self.a.neon_fmul_elem(is_128, is_64, index, 0, 0, 1);
                            }
                            self.a.str_q(0, X_FRAME, d_off);
                        }
                        VecOpKind::Fcvtl => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            self.a.ldr_q(0, X_FRAME, a_off);
                            self.a.neon_fcvtl_f32_to_f64(is_128, 0, 0);
                            self.a.str_q(0, X_FRAME, d_off);
                        }
                        VecOpKind::Ext => {
                            let a_off = reg_offset_bytes(lhs).expect("valid fp lhs");
                            let d_off = reg_offset_bytes(dst).expect("valid fp dst");
                            let b_off = reg_offset_bytes(rhs).expect("valid fp rhs");
                            let shift = index as u32;
                            if shift < 8 {
                                self.a.ldr_x(T0, X_FRAME, a_off);
                                self.a.ldr_x(T1, X_FRAME, a_off + 8);
                                self.a.ldr_x(T2, X_FRAME, b_off);
                                self.a.extr(1, T_EX0, T1, T0, shift * 8);
                                self.a.extr(1, T_EX1, T2, T1, shift * 8);
                                self.a.str_x(T_EX0, X_FRAME, d_off);
                                self.a.str_x(T_EX1, X_FRAME, d_off + 8);
                            } else if shift == 8 {
                                self.a.ldr_x(T0, X_FRAME, a_off + 8);
                                self.a.ldr_x(T1, X_FRAME, b_off);
                                self.a.str_x(T0, X_FRAME, d_off);
                                self.a.str_x(T1, X_FRAME, d_off + 8);
                            } else {
                                let s2 = shift - 8;
                                self.a.ldr_x(T0, X_FRAME, a_off + 8);
                                self.a.ldr_x(T1, X_FRAME, b_off);
                                self.a.ldr_x(T2, X_FRAME, b_off + 8);
                                self.a.extr(1, T_EX0, T1, T0, s2 * 8);
                                self.a.extr(1, T_EX1, T2, T1, s2 * 8);
                                self.a.str_x(T_EX0, X_FRAME, d_off);
                                self.a.str_x(T_EX1, X_FRAME, d_off + 8);
                            }
                        }
                        _ => return false,
                    }
                }
                WireOp::MemoryBarrier => {
                    self.a.dmb_ish();
                }
                WireOp::LoadExclusive { dst, addr, width } => {
                    if !self.emit_load_exclusive(dst, addr, width) {
                        return false;
                    }
                }
                WireOp::StoreExclusive {
                    status,
                    src,
                    addr,
                    width,
                } => {
                    if !self.emit_store_exclusive(status, src, addr, width) {
                        return false;
                    }
                }
                WireOp::AtomicCas {
                    dst,
                    expected,
                    desired,
                    addr,
                    width,
                } => {
                    if !self.emit_atomic_cas(dst, expected, desired, addr, width) {
                        return false;
                    }
                }
                WireOp::AtomicRmw {
                    kind,
                    dst,
                    value,
                    addr,
                    width,
                } => {
                    if !self.emit_atomic_rmw(kind, dst, value, addr, width) {
                        return false;
                    }
                }
                WireOp::VecOp { .. }
                | WireOp::Syscall(_)
                | WireOp::HostCall(_)
                | WireOp::WriteSysReg { .. }
                | WireOp::Trap(_) => return false,
            }
            true
        }

        /// Emit common budget + (optional) safepoint check before chaining/dispatch.
        /// Forward non-call static branches (`!is_call && target_pc > self.block_pc`) skip
        /// safepoint polling; safepoints remain active on all back-edges, calls, indirect
        /// exits, and host stubs.
        fn emit_checks_and_static_exit(&mut self, target_pc: u64, is_call: bool) {
            // Check budget: X_RET >= X_BUD
            self.a.cmp_reg(1, X_RET, X_BUD);
            let j_bud = self.a.b_cond_placeholder(Cond::Cs as u32);
            self.slow_paths.push(SlowPath {
                at: j_bud,
                kind: SlowKind::ExitBudget { target_pc },
            });

            // Check safepoint on calls and back-edges (`target_pc <= self.block_pc`).
            if is_call || target_pc <= self.block_pc {
                self.a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
                self.a.ldr_w(T0, T0, 0);
                let j_safe = self.a.cbnz_placeholder(0, T0);
                self.slow_paths.push(SlowPath {
                    at: j_safe,
                    kind: SlowKind::ExitSafepoint { target_pc },
                });
            }

            // Self-loop direct branch: zero dispatch overhead, zero patch needed.
            if target_pc == self.block_pc {
                let j_self = self.a.b_placeholder();
                self.a.patch_b(j_self, 0);
                return;
            }

            // Patchable direct-branch fast path (starts as NOP, patched to `B target_entry`
            // on macOS only when `target_pc` is a real compiled block in `SharedJitCache`).
            let patch_idx = self.a.pos();
            self.a.nop();
            self.direct_exits.push(DirectExitPatch {
                word_idx: patch_idx,
                target_pc,
            });

            // Inline lock-free dispatch table lookup (`X0 = target_pc`).
            // `sentinel_ret_pc` is never inserted into `X_DISP`, so it misses cleanly into
            // `JIT_EXIT_DISPATCH` without a redundant `OFF_SENTINEL_RET_PC` memory load.
            self.a.mov_imm64(0, target_pc);
            self.a.emit_dispatch_index(T0, 0);
            self.a.ldr_x_reg_lsl3(T1, X_DISP, T0);
            let j_miss_null = self.a.cbz_placeholder(1, T1);
            self.a.ldur_x(T2, T1, -8); // header.guest_pc
            self.a.cmp_reg(1, T2, 0);
            let j_miss_tag = self.a.b_cond_placeholder(Cond::Ne as u32);
            self.a.br(T1);

            let miss_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_miss_null, miss_pos);
            self.a.patch_cond_or_cb(j_miss_tag, miss_pos);
            self.a.str_x(0, X_FRAME, OFF_PC);
            self.a.mov_imm32(T0, JIT_EXIT_DISPATCH);
            self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
            self.a.ret();
        }

        /// Emit dynamic dispatch for `target_pc` in `target_reg` (after dirty regs + NZCV already flushed!).
        fn emit_dynamic_exit(&mut self, target_reg: u32) {
            // `cmp_reg` treats register 31 as SP, so normalize XZR into T3.
            let target = if target_reg == X_ZR {
                self.a.mov_imm32(T3, 0);
                T3
            } else {
                target_reg
            };

            // Check budget
            self.a.cmp_reg(1, X_RET, X_BUD);
            let j_bud = self.a.b_cond_placeholder(Cond::Cs as u32);

            // Check safepoint
            debug_assert_ne!(target, T0);
            self.a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
            self.a.ldr_w(T0, T0, 0);
            let j_safe = self.a.cbnz_placeholder(0, T0);

            // Inline lock-free dispatch table lookup (`sentinel_ret_pc` is absent from `X_DISP`).
            self.a.emit_dispatch_index(T0, target);
            self.a.ldr_x_reg_lsl3(T1, X_DISP, T0);
            let j_miss_null = self.a.cbz_placeholder(1, T1);
            self.a.ldur_x(T2, T1, -8);
            self.a.cmp_reg(1, T2, target);
            let j_miss_tag = self.a.b_cond_placeholder(Cond::Ne as u32);
            self.a.br(T1);

            let miss_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_miss_null, miss_pos);
            self.a.patch_cond_or_cb(j_miss_tag, miss_pos);
            self.a.str_x(target, X_FRAME, OFF_PC);
            self.a.mov_imm32(T0, JIT_EXIT_DISPATCH);
            self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
            self.a.ret();

            let bud_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_bud, bud_pos);
            self.a.str_x(target, X_FRAME, OFF_PC);
            self.a.mov_imm32(T0, JIT_EXIT_BUDGET);
            self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
            self.a.ret();

            let safe_pos = self.a.pos();
            self.a.patch_cond_or_cb(j_safe, safe_pos);
            self.a.str_x(target, X_FRAME, OFF_PC);
            self.a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
            self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
            self.a.ret();
        }

        fn emit_add_retired(&mut self) {
            if self.block_insns < 4096 {
                self.a.add_imm(1, X_RET, X_RET, self.block_insns);
            } else {
                self.a.mov_imm64(T_EX0, self.block_insns as u64);
                self.a.add_reg(1, X_RET, X_RET, T_EX0);
            }
        }

        fn flush_state_for_exit(&mut self) {
            self.flush_dirty();
            if self.writes_nzcv {
                self.a.mrs_nzcv(T_EX0);
                self.a.str_w(T_EX0, X_FRAME, OFF_NZCV);
            }
        }

        fn emit_self_loop_exit(&mut self, target_pc: u64) {
            // Save live guest NZCV into T_EX0 before `cmp X_RET, X_BUD` clobbers flags.
            // On the hot back-edge we skip ALL GPR stores, GPR reloads, and OFF_NZCV store!
            if self.writes_nzcv {
                self.a.mrs_nzcv(T_EX0);
            }
            let dirty_mask = self.dirty_mask() | self.self_loop_written_mask;
            self.a.cmp_reg(1, X_RET, X_BUD);
            let j_bud = self.a.b_cond_placeholder(Cond::Cs as u32);
            self.slow_paths.push(SlowPath {
                at: j_bud,
                kind: SlowKind::ExitBudgetFlush {
                    target_pc,
                    dirty_mask,
                    save_nzcv: self.writes_nzcv,
                },
            });

            self.a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
            self.a.ldr_w(T0, T0, 0);
            let j_safe = self.a.cbnz_placeholder(0, T0);
            self.slow_paths.push(SlowPath {
                at: j_safe,
                kind: SlowKind::ExitSafepointFlush {
                    target_pc,
                    dirty_mask,
                    save_nzcv: self.writes_nzcv,
                },
            });

            let j_self = self.a.b_placeholder();
            self.a.patch_b(j_self, self.loop_entry_pos);
        }

        fn emit_term(&mut self, term: BlockTerm) -> bool {
            match term {
                BlockTerm::Fallthrough(next) | BlockTerm::Jump(next) => {
                    if self.is_self_loop && next == self.block_pc {
                        self.emit_add_retired();
                        self.emit_self_loop_exit(next);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(next, false);
                    }
                }
                BlockTerm::BranchCond {
                    cond,
                    target,
                    fallthrough,
                } => {
                    if matches!(cond, Cond::Al | Cond::Nv) {
                        if self.is_self_loop && target == self.block_pc {
                            self.emit_add_retired();
                            self.emit_self_loop_exit(target);
                        } else {
                            self.flush_state_for_exit();
                            self.emit_add_retired();
                            self.emit_checks_and_static_exit(target, false);
                        }
                    } else if self.is_self_loop && target == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(target);
                    } else if self.is_self_loop && fallthrough == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(fallthrough);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(target, false);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        // Note: `emit_checks_and_static_exit` clobbers NZCV via `CMP`!
                        // We already saved guest NZCV in `frame.nzcv` above, and branch RIGHT NOW
                        // while host PSTATE still holds the exact guest NZCV!
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_checks_and_static_exit(target, false);
                    }
                }
                BlockTerm::BranchZero {
                    reg,
                    is_64,
                    nonzero,
                    target,
                    fallthrough,
                } => {
                    let r = self.read_reg(reg, T0);
                    let sf = u32::from(is_64);
                    if self.is_self_loop && target == self.block_pc {
                        let j_taken = if nonzero {
                            self.a.cbnz_placeholder(sf, r)
                        } else {
                            self.a.cbz_placeholder(sf, r)
                        };
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(target);
                    } else if self.is_self_loop && fallthrough == self.block_pc {
                        let j_taken = if nonzero {
                            self.a.cbnz_placeholder(sf, r)
                        } else {
                            self.a.cbz_placeholder(sf, r)
                        };
                        self.emit_add_retired();
                        self.emit_self_loop_exit(fallthrough);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(target, false);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        let j_taken = if nonzero {
                            self.a.cbnz_placeholder(sf, r)
                        } else {
                            self.a.cbz_placeholder(sf, r)
                        };
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_checks_and_static_exit(target, false);
                    }
                }
                BlockTerm::BranchBit {
                    reg,
                    bit,
                    nonzero,
                    target,
                    fallthrough,
                } => {
                    let r = self.read_reg(reg, T0);
                    let b = (bit & 63) as u32;
                    if self.is_self_loop && target == self.block_pc {
                        let j_taken = if nonzero {
                            self.a.tbnz_placeholder(r, b)
                        } else {
                            self.a.tbz_placeholder(r, b)
                        };
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_tb(j_taken, taken_pos);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(target);
                    } else if self.is_self_loop && fallthrough == self.block_pc {
                        let j_taken = if nonzero {
                            self.a.tbnz_placeholder(r, b)
                        } else {
                            self.a.tbz_placeholder(r, b)
                        };
                        self.emit_add_retired();
                        self.emit_self_loop_exit(fallthrough);
                        let taken_pos = self.a.pos();
                        self.a.patch_tb(j_taken, taken_pos);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(target, false);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        let j_taken = if nonzero {
                            self.a.tbnz_placeholder(r, b)
                        } else {
                            self.a.tbz_placeholder(r, b)
                        };
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_tb(j_taken, taken_pos);
                        self.emit_checks_and_static_exit(target, false);
                    }
                }
                BlockTerm::CmpBranch {
                    lhs,
                    rhs,
                    imm,
                    is_imm,
                    is_64,
                    cond,
                    target,
                    fallthrough,
                } => {
                    let sf = u32::from(is_64);
                    let rn = self.read_reg(lhs, T0);
                    if is_imm {
                        if imm < 4096 && rn != X_ZR {
                            self.a.cmp_imm(sf, rn, imm as u32);
                        } else {
                            self.emit_mov_imm(T1, if is_64 { imm } else { imm as u32 as u64 });
                            self.a.cmp_reg(sf, rn, T1);
                        }
                    } else {
                        let rm = self.read_reg(rhs, T1);
                        self.a.cmp_reg(sf, rn, rm);
                    }
                    if self.is_self_loop && target == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(target);
                    } else if self.is_self_loop && fallthrough == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(fallthrough);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(target, false);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        let j_taken = self.a.b_cond_placeholder(cond as u32);
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_checks_and_static_exit(target, false);
                    }
                }
                BlockTerm::TstBranch {
                    lhs,
                    rhs,
                    imm,
                    is_imm,
                    is_64,
                    nonzero,
                    target,
                    fallthrough,
                } => {
                    let sf = u32::from(is_64);
                    let rn = self.read_reg(lhs, T0);
                    let rm = if is_imm {
                        self.emit_mov_imm(T1, if is_64 { imm } else { imm as u32 as u64 });
                        T1
                    } else {
                        self.read_reg(rhs, T1)
                    };
                    self.a.ands_reg(sf, X_ZR, rn, rm);
                    let bcond = if nonzero {
                        Cond::Ne as u32
                    } else {
                        Cond::Eq as u32
                    };
                    if self.is_self_loop && target == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(bcond);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(target);
                    } else if self.is_self_loop && fallthrough == self.block_pc {
                        let j_taken = self.a.b_cond_placeholder(bcond);
                        self.emit_add_retired();
                        self.emit_self_loop_exit(fallthrough);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        self.emit_checks_and_static_exit(target, false);
                    } else {
                        self.flush_state_for_exit();
                        self.emit_add_retired();
                        let j_taken = self.a.b_cond_placeholder(bcond);
                        self.emit_checks_and_static_exit(fallthrough, false);
                        let taken_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_taken, taken_pos);
                        self.emit_checks_and_static_exit(target, false);
                    }
                }
                BlockTerm::LoadBranchZero {
                    reg,
                    addr,
                    offset,
                    width,
                    is_64,
                    nonzero,
                    target,
                    fallthrough,
                } => {
                    self.emit_effective_addr(addr, offset, 3);
                    // Per `IrInterpreter`, `cpu.retired` is already incremented when LoadBranchZero faults.
                    let rd = if reg == ZERO_REG {
                        T0
                    } else {
                        self.dst_reg(reg, T0)
                    };
                    self.emit_mem_read(3, width, false, true, rd, false, Some(self.block_insns));
                    self.commit_dst(reg, rd);
                    let r = if reg == ZERO_REG {
                        T0
                    } else {
                        self.read_reg(reg, T0)
                    };
                    self.flush_state_for_exit();
                    self.emit_add_retired();
                    let sf = u32::from(is_64);
                    let j_taken = if nonzero {
                        self.a.cbnz_placeholder(sf, r)
                    } else {
                        self.a.cbz_placeholder(sf, r)
                    };
                    self.emit_checks_and_static_exit(fallthrough, false);
                    let taken_pos = self.a.pos();
                    self.a.patch_cond_or_cb(j_taken, taken_pos);
                    self.emit_checks_and_static_exit(target, false);
                }
                BlockTerm::IndirectJump(reg) | BlockTerm::Return(reg) => {
                    let r = self.read_reg(reg, T3);
                    self.flush_state_for_exit();
                    self.emit_add_retired();
                    self.emit_dynamic_exit(r);
                }
                BlockTerm::CallDirect {
                    target,
                    ret_pc,
                    link_reg,
                } => {
                    if link_reg != ZERO_REG {
                        let rd = self.dst_reg(link_reg, T0);
                        self.emit_mov_imm(rd, ret_pc);
                        self.commit_dst(link_reg, rd);
                    }
                    self.flush_state_for_exit();
                    self.emit_add_retired();
                    self.emit_checks_and_static_exit(target, true);
                }
                BlockTerm::CallIndirect {
                    reg,
                    ret_pc,
                    link_reg,
                } => {
                    // Read target BEFORE writing link_reg (handles BLR X30 cleanly!).
                    let r = if reg == link_reg && link_reg != ZERO_REG {
                        let src = self.read_reg(reg, T3);
                        if src != T3 {
                            self.a.mov_reg(1, T3, src);
                        }
                        T3
                    } else {
                        self.read_reg(reg, T3)
                    };
                    if link_reg != ZERO_REG {
                        let rd = self.dst_reg(link_reg, T0);
                        self.emit_mov_imm(rd, ret_pc);
                        self.commit_dst(link_reg, rd);
                    }
                    self.flush_state_for_exit();
                    self.emit_add_retired();
                    self.emit_dynamic_exit(r);
                }
                BlockTerm::HostStub(_) | BlockTerm::Trap(_) => return false,
            }
            true
        }

        fn emit_exit_fault_body(
            cache: &[CachedSlot],
            a: &mut Asm,
            fault_pc: u64,
            addr_host: u32,
            is_write: bool,
            dirty_mask: u32,
            add_retired: Option<u32>,
            save_nzcv: bool,
        ) {
            Self::flush_dirty_snapshot(cache, a, dirty_mask);
            if save_nzcv {
                a.ldr_x(T_EX0, X_SP, 40);
                a.str_w(T_EX0, X_FRAME, OFF_NZCV);
            }
            if let Some(add_n) = add_retired {
                if add_n == 0 {
                    // no-op
                } else if add_n < 4096 {
                    a.add_imm(1, X_RET, X_RET, add_n);
                } else {
                    a.mov_imm64(T0, add_n as u64);
                    a.add_reg(1, X_RET, X_RET, T0);
                }
            }
            a.str_x(addr_host, X_FRAME, OFF_FAULT_ADDR);
            a.mov_imm64(T0, fault_pc);
            a.str_x(T0, X_FRAME, OFF_FAULT_PC);
            a.str_x(T0, X_FRAME, OFF_PC);
            a.mov_imm32(T0, u32::from(is_write));
            a.str_w(T0, X_FRAME, OFF_FAULT_IS_WRITE);
            a.mov_imm32(T0, JIT_EXIT_FAULT);
            a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
            a.ret();
        }

        fn emit_slow_paths(&mut self) {
            let paths = std::mem::take(&mut self.slow_paths);
            for sp in paths {
                let here = self.a.pos();
                match sp.kind {
                    SlowKind::ExitBudget { target_pc } => {
                        self.a.patch_cond_or_cb(sp.at, here);
                        self.a.mov_imm64(T0, target_pc);
                        self.a.str_x(T0, X_FRAME, OFF_PC);
                        self.a.mov_imm32(T0, JIT_EXIT_BUDGET);
                        self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
                        self.a.ret();
                    }
                    SlowKind::ExitSafepoint { target_pc } => {
                        self.a.patch_cond_or_cb(sp.at, here);
                        self.a.mov_imm64(T0, target_pc);
                        self.a.str_x(T0, X_FRAME, OFF_PC);
                        self.a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
                        self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
                        self.a.ret();
                    }
                    SlowKind::ExitBudgetFlush {
                        target_pc,
                        dirty_mask,
                        save_nzcv,
                    } => {
                        self.a.patch_cond_or_cb(sp.at, here);
                        Self::flush_dirty_snapshot(&self.cache, &mut self.a, dirty_mask);
                        if save_nzcv {
                            self.a.str_w(T_EX0, X_FRAME, OFF_NZCV);
                        }
                        self.a.mov_imm64(T0, target_pc);
                        self.a.str_x(T0, X_FRAME, OFF_PC);
                        self.a.mov_imm32(T0, JIT_EXIT_BUDGET);
                        self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
                        self.a.ret();
                    }
                    SlowKind::ExitSafepointFlush {
                        target_pc,
                        dirty_mask,
                        save_nzcv,
                    } => {
                        self.a.patch_cond_or_cb(sp.at, here);
                        Self::flush_dirty_snapshot(&self.cache, &mut self.a, dirty_mask);
                        if save_nzcv {
                            self.a.str_w(T_EX0, X_FRAME, OFF_NZCV);
                        }
                        self.a.mov_imm64(T0, target_pc);
                        self.a.str_x(T0, X_FRAME, OFF_PC);
                        self.a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
                        self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
                        self.a.ret();
                    }
                    SlowKind::ExitFault {
                        fault_pc,
                        addr_host,
                        is_write,
                        dirty_mask,
                        add_retired,
                        save_nzcv,
                    } => {
                        self.a.patch_b(sp.at, here);
                        Self::flush_dirty_snapshot(&self.cache, &mut self.a, dirty_mask);
                        if save_nzcv {
                            self.a.mrs_nzcv(T0);
                            self.a.str_w(T0, X_FRAME, OFF_NZCV);
                        }
                        if let Some(add_n) = add_retired {
                            if add_n == 0 {
                                // no-op
                            } else if add_n < 4096 {
                                self.a.add_imm(1, X_RET, X_RET, add_n);
                            } else {
                                self.a.mov_imm64(T0, add_n as u64);
                                self.a.add_reg(1, X_RET, X_RET, T0);
                            }
                        }
                        self.a.str_x(addr_host, X_FRAME, OFF_FAULT_ADDR);
                        self.a.mov_imm64(T0, fault_pc);
                        self.a.str_x(T0, X_FRAME, OFF_FAULT_PC);
                        self.a.str_x(T0, X_FRAME, OFF_PC);
                        self.a.mov_imm32(T0, u32::from(is_write));
                        self.a.str_w(T0, X_FRAME, OFF_FAULT_IS_WRITE);
                        self.a.mov_imm32(T0, JIT_EXIT_FAULT);
                        self.a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
                        self.a.ret();
                    }
                    SlowKind::MemReadSlow {
                        bounds_at,
                        perm_at,
                        done_pos,
                        addr_host,
                        width,
                        signed,
                        is_64,
                        out_host,
                        is_fp,
                        dirty_mask,
                        loaded_mask,
                        fault_pc,
                        fault_add_retired,
                        save_nzcv,
                    } => {
                        let bytes = width.bytes() as u32;
                        let page_limit = (PAGE_SIZE as u32) - bytes;

                        let slow_entry = self.a.pos();
                        self.a.patch_cond_or_cb(bounds_at, slow_entry);
                        perm_at.patch(&mut self.a, slow_entry);

                        if save_nzcv {
                            self.a.mrs_nzcv(T_EX0);
                            self.a.str_x(T_EX0, X_SP, 40);
                        }

                        // Flat-arena active (`X_MEM_BASE != 0`) AND `addr` inside `[flat_guest_base, +FLAT_ARENA_SIZE)`:
                        // go straight to `mem_read_slow` (handles unaligned, cross-page, and live perm faults).
                        // For sparse addresses outside the flat window (e.g. Win64 high stack/TEB or low < base) or
                        // when flat-arena is disabled (`X_MEM_BASE == 0`), use the fast L1 TLB probe first.
                        let j_no_flat = self.a.cbz_placeholder(1, X_MEM_BASE);
                        let flat_chk = Self::emit_flat_offset_asm(
                            &mut self.a,
                            self.flat_guest_base,
                            T_EX0,
                            addr_host,
                            T_EX1,
                        );
                        self.a.lsr_imm_64(T_EX0, flat_chk, FLAT_ARENA_SHIFT);
                        let j_flat_helper = self.a.cbz_placeholder(1, T_EX0);
                        let tlb_entry_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_no_flat, tlb_entry_pos);

                        // Fast L1 TLB probe for same-page accesses, `mem_read_slow` for cross-page.
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_cross = if width != Width::W8 {
                            self.a.cmp_imm(0, T1, page_limit);
                            Some(self.a.b_cond_placeholder(Cond::Hi as u32))
                        } else {
                            None
                        };

                        let probe_pos = self.a.pos();
                        self.a.ldr_x(T_EX1, X_FRAME, OFF_TLB_SLOTS_PTR);
                        self.a.and_imm_tlb_mask(T2, addr_host);
                        self.a.add_reg_lsr(1, T2, T_EX1, T2, 7);
                        self.a.and_imm_not_0xfff(T3, addr_host);
                        self.a.ldr_x(T_EX0, T2, 0); // tag_rd
                        self.a.cmp_reg(1, T_EX0, T3);
                        let j_miss = self.a.b_cond_placeholder(Cond::Ne as u32);
                        self.a.ldr_x(T2, T2, 16); // page_ptr
                        if is_fp {
                            Self::emit_store_fp_result(&mut self.a, T2, T1, width, out_host);
                        } else {
                            Self::emit_load_int_result(
                                &mut self.a,
                                T2,
                                T1,
                                width,
                                signed,
                                is_64,
                                out_host,
                            );
                        }
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_tlb_ok = self.a.b_placeholder();
                        self.a.patch_b(j_tlb_ok, done_pos);

                        let miss_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_miss, miss_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_FRAME, OFF_TLB_STATE_PTR);
                                a.ldr_x(2, X_SP, 0);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_TLB_FILL_RD);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_fill_fault = self.a.cbz_placeholder(0, 0);
                        let j_retry = self.a.b_placeholder();
                        self.a.patch_b(j_retry, probe_pos);

                        let helper_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_flat_helper, helper_pos);
                        if let Some(jc) = j_cross {
                            self.a.patch_cond_or_cb(jc, helper_pos);
                        }
                        self.a.str_x(addr_host, X_SP, 0);
                        let j_slow_fault = if is_fp && width == Width::W128 {
                            Self::emit_helper_call_snapshot(
                                &self.cache,
                                &mut self.a,
                                dirty_mask,
                                loaded_mask,
                                false,
                                |a| {
                                    a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                    a.ldr_x(1, X_SP, 0);
                                    a.add_imm(1, 2, X_SP, 16);
                                    a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                    a.ldr_x(T_EX0, T_EX0, OFF_H_READ128_SLOW);
                                    a.blr(T_EX0);
                                },
                            );
                            self.a.ldr_x(addr_host, X_SP, 0);
                            let jf = self.a.cbz_placeholder(0, 0);
                            self.a.ldr_q(0, X_SP, 16);
                            self.a.str_q(0, X_FRAME, OFF_VEC + (out_host * 16));
                            jf
                        } else {
                            Self::emit_helper_call_snapshot(
                                &self.cache,
                                &mut self.a,
                                dirty_mask,
                                loaded_mask,
                                false,
                                |a| {
                                    a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                    a.ldr_x(1, X_SP, 0);
                                    a.mov_imm32(2, bytes.min(8));
                                    a.mov_imm32(3, u32::from(signed));
                                    a.add_imm(1, 4, X_FRAME, OFF_FAULT_ADDR);
                                    a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                    a.ldr_x(T_EX0, T_EX0, OFF_H_READ_SLOW);
                                    a.blr(T_EX0);
                                },
                            );
                            self.a.ldr_x(addr_host, X_SP, 0);
                            let jf = self.a.cbz_placeholder(0, 0);
                            if is_fp {
                                self.a.ldr_x(T0, X_FRAME, OFF_FAULT_ADDR);
                                let v_off = OFF_VEC + (out_host * 16);
                                if v_off <= 504 {
                                    self.a.stp_x(T0, X_ZR, X_FRAME, v_off as i32);
                                } else {
                                    self.a.str_x(T0, X_FRAME, v_off);
                                    self.a.str_x(X_ZR, X_FRAME, v_off + 8);
                                }
                            } else {
                                self.a.ldr_x(out_host, X_FRAME, OFF_FAULT_ADDR);
                                if !is_64 {
                                    self.a.mov_reg(0, out_host, out_host);
                                }
                            }
                            jf
                        };
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_ok = self.a.b_placeholder();
                        self.a.patch_b(j_ok, done_pos);

                        let fault_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_fill_fault, fault_pos);
                        self.a.patch_cond_or_cb(j_slow_fault, fault_pos);
                        Self::emit_exit_fault_body(
                            &self.cache,
                            &mut self.a,
                            fault_pc,
                            addr_host,
                            false,
                            dirty_mask,
                            fault_add_retired,
                            save_nzcv,
                        );
                    }
                    SlowKind::MemWriteSlow {
                        bounds_at,
                        perm_at,
                        done_pos,
                        addr_host,
                        width,
                        val_host,
                        fp_src_idx,
                        dirty_mask,
                        loaded_mask,
                        fault_pc,
                        fault_add_retired,
                        save_nzcv,
                    } => {
                        let bytes = width.bytes() as u32;
                        let page_limit = (PAGE_SIZE as u32) - bytes;

                        let slow_entry = self.a.pos();
                        self.a.patch_cond_or_cb(bounds_at, slow_entry);
                        perm_at.patch(&mut self.a, slow_entry);

                        if save_nzcv {
                            self.a.mrs_nzcv(T_EX0);
                            self.a.str_x(T_EX0, X_SP, 40);
                        }

                        // Flat-arena active (`X_MEM_BASE != 0`) AND `addr` inside `[flat_guest_base, +FLAT_ARENA_SIZE)`:
                        // go straight to `mem_write_slow` (unaligned, cross-page, perm/guard/SMC faults).
                        // Sparse addresses outside the flat window (e.g. Win64 high stack) use the L1 TLB probe.
                        let j_no_flat = self.a.cbz_placeholder(1, X_MEM_BASE);
                        let flat_chk = Self::emit_flat_offset_asm(
                            &mut self.a,
                            self.flat_guest_base,
                            T_EX0,
                            addr_host,
                            T_EX1,
                        );
                        self.a.lsr_imm_64(T_EX0, flat_chk, FLAT_ARENA_SHIFT);
                        let j_flat_helper = self.a.cbz_placeholder(1, T_EX0);
                        let tlb_entry_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_no_flat, tlb_entry_pos);

                        // L1 TLB probe (same-page writable non-code pages).
                        // Note: load `OFF_TLB_SLOTS_PTR` into `T_EX1` so `val_host == T0` is untouched.
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_cross = if width != Width::W8 {
                            self.a.cmp_imm(0, T1, page_limit);
                            Some(self.a.b_cond_placeholder(Cond::Hi as u32))
                        } else {
                            None
                        };

                        let probe_pos = self.a.pos();
                        self.a.ldr_x(T_EX1, X_FRAME, OFF_TLB_SLOTS_PTR);
                        self.a.and_imm_tlb_mask(T2, addr_host);
                        self.a.add_reg_lsr(1, T2, T_EX1, T2, 7);
                        self.a.and_imm_not_0xfff(T3, addr_host);
                        self.a.ldr_x(T_EX0, T2, 8); // tag_wr
                        self.a.cmp_reg(1, T_EX0, T3);
                        let j_miss = self.a.b_cond_placeholder(Cond::Ne as u32);
                        self.a.ldr_x(T2, T2, 16); // page_ptr
                        if let Some(vidx) = fp_src_idx {
                            Self::emit_store_from_fp(&mut self.a, T2, T1, width, vidx);
                        } else {
                            Self::emit_store_from_int(&mut self.a, T2, T1, width, val_host);
                        }
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_tlb_ok = self.a.b_placeholder();
                        self.a.patch_b(j_tlb_ok, done_pos);

                        let miss_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_miss, miss_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        if fp_src_idx.is_none() && val_host != X_ZR {
                            self.a.str_x(val_host, X_SP, 8);
                        }
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_FRAME, OFF_TLB_STATE_PTR);
                                a.ldr_x(2, X_SP, 0);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_TLB_FILL_WR);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        if fp_src_idx.is_none() && val_host != X_ZR {
                            self.a.ldr_x(val_host, X_SP, 8);
                        }
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_fill_fault = self.a.cbz_placeholder(0, 0);
                        let j_retry = self.a.b_placeholder();
                        self.a.patch_b(j_retry, probe_pos);

                        let helper_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_flat_helper, helper_pos);
                        if let Some(jc) = j_cross {
                            self.a.patch_cond_or_cb(jc, helper_pos);
                        }
                        self.a.str_x(addr_host, X_SP, 0);
                        if let Some(vidx) = fp_src_idx {
                            if width == Width::W128 {
                                Self::emit_helper_call_snapshot(
                                    &self.cache,
                                    &mut self.a,
                                    dirty_mask,
                                    loaded_mask,
                                    false,
                                    |a| {
                                        a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                        a.ldr_x(1, X_SP, 0);
                                        a.ldr_x(2, X_FRAME, OFF_VEC + vidx * 16);
                                        a.ldr_x(3, X_FRAME, OFF_VEC + vidx * 16 + 8);
                                        a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                        a.ldr_x(T_EX0, T_EX0, OFF_H_WRITE128_SLOW);
                                        a.blr(T_EX0);
                                    },
                                );
                            } else {
                                Self::emit_helper_call_snapshot(
                                    &self.cache,
                                    &mut self.a,
                                    dirty_mask,
                                    loaded_mask,
                                    false,
                                    |a| {
                                        a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                        a.ldr_x(1, X_SP, 0);
                                        a.mov_imm32(2, bytes);
                                        a.ldr_x(3, X_FRAME, OFF_VEC + vidx * 16);
                                        a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                        a.ldr_x(T_EX0, T_EX0, OFF_H_WRITE_SLOW);
                                        a.blr(T_EX0);
                                    },
                                );
                            }
                        } else {
                            self.a.str_x(val_host, X_SP, 8);
                            Self::emit_helper_call_snapshot(
                                &self.cache,
                                &mut self.a,
                                dirty_mask,
                                loaded_mask,
                                false,
                                |a| {
                                    a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                    a.ldr_x(1, X_SP, 0);
                                    a.mov_imm32(2, bytes.min(8));
                                    a.ldr_x(3, X_SP, 8);
                                    a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                    a.ldr_x(T_EX0, T_EX0, OFF_H_WRITE_SLOW);
                                    a.blr(T_EX0);
                                },
                            );
                        }
                        self.a.ldr_x(addr_host, X_SP, 0);
                        let j_slow_fault = self.a.cbz_placeholder(0, 0);
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_ok = self.a.b_placeholder();
                        self.a.patch_b(j_ok, done_pos);

                        let fault_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_fill_fault, fault_pos);
                        self.a.patch_cond_or_cb(j_slow_fault, fault_pos);
                        Self::emit_exit_fault_body(
                            &self.cache,
                            &mut self.a,
                            fault_pc,
                            addr_host,
                            true,
                            dirty_mask,
                            fault_add_retired,
                            save_nzcv,
                        );
                    }
                    SlowKind::MemReadPairSlow {
                        bounds_at,
                        perm_at,
                        done_pos,
                        addr_host,
                        width,
                        dst1,
                        dst2,
                        dirty_mask,
                        loaded_mask,
                        fault_pc,
                        fault_add_retired,
                        save_nzcv,
                    } => {
                        let bytes = width.bytes() as u32;
                        let pair_bytes = bytes * 2;
                        let page_limit = (PAGE_SIZE as u32) - pair_bytes;

                        let slow_entry = self.a.pos();
                        self.a.patch_cond_or_cb(bounds_at, slow_entry);
                        perm_at.patch(&mut self.a, slow_entry);

                        if save_nzcv {
                            self.a.mrs_nzcv(T_EX0);
                            self.a.str_x(T_EX0, X_SP, 40);
                        }

                        let j_no_flat = self.a.cbz_placeholder(1, X_MEM_BASE);
                        let flat_chk = Self::emit_flat_offset_asm(
                            &mut self.a,
                            self.flat_guest_base,
                            T_EX0,
                            addr_host,
                            T_EX1,
                        );
                        self.a.lsr_imm_64(T_EX0, flat_chk, FLAT_ARENA_SHIFT);
                        let j_flat_helper = self.a.cbz_placeholder(1, T_EX0);
                        let tlb_entry_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_no_flat, tlb_entry_pos);

                        // Sparse / non-flat-arena fallback: L1 TLB probe.
                        self.a.and_imm_4095(1, T1, addr_host);
                        self.a.cmp_imm(0, T1, page_limit);
                        let j_cross = self.a.b_cond_placeholder(Cond::Hi as u32);

                        let probe_pos = self.a.pos();
                        self.a.ldr_x(T_EX1, X_FRAME, OFF_TLB_SLOTS_PTR);
                        self.a.and_imm_tlb_mask(T2, addr_host);
                        self.a.add_reg_lsr(1, T2, T_EX1, T2, 7);
                        self.a.and_imm_not_0xfff(T3, addr_host);
                        self.a.ldr_x(T_EX0, T2, 0); // tag_rd
                        self.a.cmp_reg(1, T_EX0, T3);
                        let j_miss = self.a.b_cond_placeholder(Cond::Ne as u32);
                        self.a.ldr_x(T2, T2, 16);
                        self.a.add_reg(1, T2, T2, T1);
                        let r1 = Self::dst_reg_in_cache(&self.cache, dst1, T0);
                        let r2 = Self::dst_reg_in_cache(&self.cache, dst2, T1);
                        debug_assert!(r1 != r2 && r1 != T2 && r2 != T2);
                        match width {
                            Width::W32 => self.a.ldp_w(r1, r2, T2, 0),
                            Width::W64 => self.a.ldp_x(r1, r2, T2, 0),
                            _ => unreachable!(),
                        }
                        if pinned_host_reg(dst1).is_none()
                            && !self.cache.iter().any(|s| s.guest == dst1)
                        {
                            let off1 = reg_offset_bytes(dst1).expect("valid reg");
                            self.a.str_x(r1, X_FRAME, off1);
                        }
                        if pinned_host_reg(dst2).is_none()
                            && !self.cache.iter().any(|s| s.guest == dst2)
                        {
                            let off2 = reg_offset_bytes(dst2).expect("valid reg");
                            self.a.str_x(r2, X_FRAME, off2);
                        }
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_tlb_ok = self.a.b_placeholder();
                        self.a.patch_b(j_tlb_ok, done_pos);

                        let miss_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_miss, miss_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_FRAME, OFF_TLB_STATE_PTR);
                                a.ldr_x(2, X_SP, 0);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_TLB_FILL_RD);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_fill_fault = self.a.cbz_placeholder(0, 0);
                        let j_retry = self.a.b_placeholder();
                        self.a.patch_b(j_retry, probe_pos);

                        // Slow helper fallback: read first half into [SP, #16], second into OFF_FAULT_ADDR.
                        let helper_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_flat_helper, helper_pos);
                        self.a.patch_cond_or_cb(j_cross, helper_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_SP, 0);
                                a.mov_imm32(2, bytes);
                                a.mov_imm32(3, 0);
                                a.add_imm(1, 4, X_SP, 16);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_READ_SLOW);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        let j_f1 = self.a.cbz_placeholder(0, 0);
                        self.a.add_imm(1, addr_host, addr_host, bytes);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_SP, 0);
                                a.mov_imm32(2, bytes);
                                a.mov_imm32(3, 0);
                                a.add_imm(1, 4, X_FRAME, OFF_FAULT_ADDR);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_READ_SLOW);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        let j_f2 = self.a.cbz_placeholder(0, 0);
                        // Both halves succeeded! Commit dst1 then dst2.
                        self.a.ldr_x(T0, X_SP, 16);
                        if width == Width::W32 {
                            self.a.mov_reg(0, T0, T0);
                        }
                        if let Some(h) = pinned_host_reg(dst1) {
                            self.a.mov_reg(1, h, T0);
                        } else if let Some(s) = self.cache.iter().find(|s| s.guest == dst1) {
                            self.a.mov_reg(1, s.host, T0);
                        } else if let Some(off) = reg_offset_bytes(dst1) {
                            self.a.str_x(T0, X_FRAME, off);
                        }
                        self.a.ldr_x(T0, X_FRAME, OFF_FAULT_ADDR);
                        if width == Width::W32 {
                            self.a.mov_reg(0, T0, T0);
                        }
                        if let Some(h) = pinned_host_reg(dst2) {
                            self.a.mov_reg(1, h, T0);
                        } else if let Some(s) = self.cache.iter().find(|s| s.guest == dst2) {
                            self.a.mov_reg(1, s.host, T0);
                        } else if let Some(off) = reg_offset_bytes(dst2) {
                            self.a.str_x(T0, X_FRAME, off);
                        }
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_ok = self.a.b_placeholder();
                        self.a.patch_b(j_ok, done_pos);

                        let fault_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_fill_fault, fault_pos);
                        self.a.patch_cond_or_cb(j_f1, fault_pos);
                        self.a.patch_cond_or_cb(j_f2, fault_pos);
                        Self::emit_exit_fault_body(
                            &self.cache,
                            &mut self.a,
                            fault_pc,
                            addr_host,
                            false,
                            dirty_mask,
                            fault_add_retired,
                            save_nzcv,
                        );
                    }
                    SlowKind::MemWritePairSlow {
                        bounds_at,
                        perm_at,
                        done_pos,
                        addr_host,
                        width,
                        src1,
                        src2,
                        dirty_mask,
                        loaded_mask,
                        fault_pc,
                        fault_add_retired,
                        save_nzcv,
                    } => {
                        let bytes = width.bytes() as u32;
                        let pair_bytes = bytes * 2;
                        let page_limit = (PAGE_SIZE as u32) - pair_bytes;

                        let slow_entry = self.a.pos();
                        self.a.patch_cond_or_cb(bounds_at, slow_entry);
                        perm_at.patch(&mut self.a, slow_entry);

                        if save_nzcv {
                            self.a.mrs_nzcv(T_EX0);
                            self.a.str_x(T_EX0, X_SP, 40);
                        }

                        let j_no_flat = self.a.cbz_placeholder(1, X_MEM_BASE);
                        let flat_chk = Self::emit_flat_offset_asm(
                            &mut self.a,
                            self.flat_guest_base,
                            T_EX0,
                            addr_host,
                            T_EX1,
                        );
                        self.a.lsr_imm_64(T_EX0, flat_chk, FLAT_ARENA_SHIFT);
                        let j_flat_helper = self.a.cbz_placeholder(1, T_EX0);
                        let tlb_entry_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_no_flat, tlb_entry_pos);

                        // Sparse / non-flat-arena fallback: L1 TLB probe.
                        self.a.and_imm_4095(1, T1, addr_host);
                        self.a.cmp_imm(0, T1, page_limit);
                        let j_cross = self.a.b_cond_placeholder(Cond::Hi as u32);

                        let probe_pos = self.a.pos();
                        self.a.ldr_x(T_EX1, X_FRAME, OFF_TLB_SLOTS_PTR);
                        self.a.and_imm_tlb_mask(T2, addr_host);
                        self.a.add_reg_lsr(1, T2, T_EX1, T2, 7);
                        self.a.and_imm_not_0xfff(T3, addr_host);
                        self.a.ldr_x(T_EX0, T2, 8); // tag_wr
                        self.a.cmp_reg(1, T_EX0, T3);
                        let j_miss = self.a.b_cond_placeholder(Cond::Ne as u32);
                        self.a.ldr_x(T2, T2, 16);
                        self.a.add_reg(1, T2, T2, T1);
                        let r1 = Self::read_reg_in_cache(&self.cache, &mut self.a, src1, T0);
                        let r2 = Self::read_reg_in_cache(&self.cache, &mut self.a, src2, T1);
                        match width {
                            Width::W32 => self.a.stp_w(r1, r2, T2, 0),
                            Width::W64 => self.a.stp_x(r1, r2, T2, 0),
                            _ => unreachable!(),
                        }
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_tlb_ok = self.a.b_placeholder();
                        self.a.patch_b(j_tlb_ok, done_pos);

                        let miss_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_miss, miss_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_FRAME, OFF_TLB_STATE_PTR);
                                a.ldr_x(2, X_SP, 0);
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_TLB_FILL_WR);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        self.a.and_imm_4095(1, T1, addr_host);
                        let j_fill_fault = self.a.cbz_placeholder(0, 0);
                        let j_retry = self.a.b_placeholder();
                        self.a.patch_b(j_retry, probe_pos);

                        let helper_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_flat_helper, helper_pos);
                        self.a.patch_cond_or_cb(j_cross, helper_pos);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_SP, 0);
                                a.mov_imm32(2, bytes);
                                if src1 == ZERO_REG {
                                    a.mov_reg(1, 3, X_ZR);
                                } else {
                                    let off1 = reg_offset_bytes(src1).expect("valid reg");
                                    a.ldr_x(3, X_FRAME, off1);
                                }
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_WRITE_SLOW);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        let j_f1 = self.a.cbz_placeholder(0, 0);
                        self.a.add_imm(1, addr_host, addr_host, bytes);
                        self.a.str_x(addr_host, X_SP, 0);
                        Self::emit_helper_call_snapshot(
                            &self.cache,
                            &mut self.a,
                            dirty_mask,
                            loaded_mask,
                            false,
                            |a| {
                                a.ldr_x(0, X_FRAME, OFF_MEM_CTX);
                                a.ldr_x(1, X_SP, 0);
                                a.mov_imm32(2, bytes);
                                if src2 == ZERO_REG {
                                    a.mov_reg(1, 3, X_ZR);
                                } else {
                                    let off2 = reg_offset_bytes(src2).expect("valid reg");
                                    a.ldr_x(3, X_FRAME, off2);
                                }
                                a.ldr_x(T_EX0, X_FRAME, OFF_HELPERS_PTR);
                                a.ldr_x(T_EX0, T_EX0, OFF_H_WRITE_SLOW);
                                a.blr(T_EX0);
                            },
                        );
                        self.a.ldr_x(addr_host, X_SP, 0);
                        let j_f2 = self.a.cbz_placeholder(0, 0);
                        if save_nzcv {
                            self.a.ldr_x(T_EX0, X_SP, 40);
                            self.a.msr_nzcv(T_EX0);
                        }
                        let j_ok = self.a.b_placeholder();
                        self.a.patch_b(j_ok, done_pos);

                        let fault_pos = self.a.pos();
                        self.a.patch_cond_or_cb(j_fill_fault, fault_pos);
                        self.a.patch_cond_or_cb(j_f1, fault_pos);
                        self.a.patch_cond_or_cb(j_f2, fault_pos);
                        Self::emit_exit_fault_body(
                            &self.cache,
                            &mut self.a,
                            fault_pc,
                            addr_host,
                            true,
                            dirty_mask,
                            fault_add_retired,
                            save_nzcv,
                        );
                    }
                }
            }
        }
    }

    /// Callback invoked by pinned native host-stub trampolines.
    /// Returns `1` on handled fast path (with `(*frame).gpr[0]` updated), or `0` to fall back
    /// cleanly to `JIT_EXIT_HOST_STUB`.
    pub type FastHostStubFn = unsafe extern "C" fn(kind: u32, frame: *mut JitCpuFrame) -> u32;

    /// Callback invoked by pinned standard `.NET BCL` native HLE trampolines.
    /// Returns `1` on handled fast path (with `(*frame).gpr[0]` updated), or `0` to fall back
    /// cleanly to `JIT_EXIT_HLE_FALLBACK` with all guest registers untouched.
    pub type BclHleStubFn = unsafe extern "C" fn(
        packed_entry: u64,
        frame: *mut JitCpuFrame,
        stats_ptr: *const BclHleStats,
    ) -> u32;

    /// Emit a slim native trampoline for a registered standard `.NET BCL` HLE method at `guest_pc`.
    ///
    /// Slim AAPCS64 register discipline:
    /// - Callee-saved pinned guest regs (`X_PIN_19`/`X28`, `X_PIN_20`/`X24`, `X_PIN_LR`/`X26`,
    ///   `X_PIN_SP`/`X21`) are preserved automatically across `BLR` and are NEVER read/written by
    ///   `bcl_hle`, eliminating 3 pair spills/reloads on every HLE call!
    /// - Only caller-saved pinned regs `gpr[0..=4]` (`X4..X8`) plus host `x30` are synced around
    ///   `BLR`; canonical guest `frame.nzcv` is left untouched across all paths.
    /// - On ARM64 (`abi == 0`), chains directly to callee-saved `X_PIN_LR` without loading `frame.pc`.
    /// - On Win64X64 (`abi == 1`), loads popped `[RSP]` from `frame.pc` (`gpr[4]` already reloaded).
    /// - On fail-closed fallback (`w0 == 0`), executes a patchable `NOP` (patched to
    ///   `B real_guest_entry` via `compile_hle_fallback_target`), falling through to
    ///   `JIT_EXIT_HLE_FALLBACK` only before the fallback block is compiled.
    ///
    /// Returns `(words, fallback_patch_word_idx)`.
    fn emit_bcl_hle_stub(
        guest_pc: u64,
        packed_entry: u64,
        stats_addr: u64,
        fn_addr: u64,
    ) -> (Vec<u32>, usize) {
        let is_win64 = ((packed_entry >> 6) & 0x03) == 1;
        let mut a = Asm::new();

        // Note: Canonical guest NZCV lives in `[X_FRAME, OFF_NZCV]` across all block
        // boundaries (caller exits clobber host PSTATE.NZCV via `cmp X_RET, X_BUD`, and
        // any callee/return block with `reads_nzcv` reloads `[X_FRAME, OFF_NZCV]` in its
        // prologue). Leaving `OFF_NZCV` untouched preserves exact guest flags on all paths.

        // Budget check.
        a.cmp_reg(1, X_RET, X_BUD);
        let j_bud = a.b_cond_placeholder(Cond::Cs as u32);

        // Safepoint check.
        a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
        a.ldr_w(T0, T0, 0);
        let j_safe = a.cbnz_placeholder(0, T0);

        // Invoke pure-Rust C-ABI HLE dispatcher syncing ONLY caller-saved pinned gpr[0..=4]
        // plus host X30. AAPCS64 preserves callee-saved X19..X28 automatically!
        emit_store_pinned_caller_saved(&mut a);
        a.str_x(30, X_SP, 32);
        a.mov_imm64(0, packed_entry);
        a.mov_reg(1, 1, X_FRAME);
        a.mov_imm64(2, stats_addr);
        a.mov_imm64(T0, fn_addr);
        a.blr(T0);
        a.ldr_x(30, X_SP, 32);
        emit_reload_pinned_caller_saved(&mut a);

        // Fall back cleanly to the real guest entry block if HLE returned 0.
        let j_fallback = a.cbz_placeholder(0, 0);

        // Handled: ARM64 returns to callee-saved `X_PIN_LR` directly (0 memory loads);
        // Win64X64 reads popped `[RSP]` written into `frame.pc` by `bcl_hle_jit_trampoline`.
        let ret_reg = if is_win64 {
            a.ldr_x(T3, X_FRAME, OFF_PC);
            T3
        } else {
            X_PIN_LR
        };
        a.add_imm(1, X_RET, X_RET, 1);

        // Inline lock-free dispatch lookup for `ret_reg` (`sentinel_ret_pc` is absent from `X_DISP`).
        a.emit_dispatch_index(T0, ret_reg);
        a.ldr_x_reg_lsl3(T1, X_DISP, T0);
        let j_miss_null = a.cbz_placeholder(1, T1);
        a.ldur_x(T2, T1, -8);
        a.cmp_reg(1, T2, ret_reg);
        let j_miss_tag = a.b_cond_placeholder(Cond::Ne as u32);
        a.br(T1);

        let miss_pos = a.pos();
        a.patch_cond_or_cb(j_miss_null, miss_pos);
        a.patch_cond_or_cb(j_miss_tag, miss_pos);
        a.str_x(ret_reg, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_DISPATCH);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.ret();

        let fb_pos = a.pos();
        a.patch_cond_or_cb(j_fallback, fb_pos);
        // Patchable direct branch to compiled real guest entry block (bypasses JIT_EXIT_HLE_FALLBACK).
        let fb_patch_idx = a.pos();
        a.nop();
        a.mov_imm64(T3, guest_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_HLE_FALLBACK);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.ret();

        let bud_pos = a.pos();
        a.patch_cond_or_cb(j_bud, bud_pos);
        a.mov_imm64(T3, guest_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_BUDGET);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.ret();

        let safe_pos = a.pos();
        a.patch_cond_or_cb(j_safe, safe_pos);
        a.mov_imm64(T3, guest_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.ret();

        (a.code, fb_patch_idx)
    }

    /// Emit a native trampoline for a hot POSIX leaf stub that invokes `fn_addr(kind, frame)`
    /// via C ABI without leaving the JIT trampoline, then chains directly to `frame.gpr[30]`.
    fn emit_fast_host_stub(stub_pc: u64, kind: u32, fn_addr: u64) -> Vec<u32> {
        let mut a = Asm::new();
        a.mrs_nzcv(T_EX0);

        // Budget check.
        a.cmp_reg(1, X_RET, X_BUD);
        let j_bud = a.b_cond_placeholder(Cond::Cs as u32);

        // Safepoint check.
        a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
        a.ldr_w(T0, T0, 0);
        let j_safe = a.cbnz_placeholder(0, T0);

        // Invoke Rust C-ABI callback preserving trampoline X30, guest NZCV, and pinned regs.
        emit_store_pinned_all(&mut a);
        a.str_x(30, X_SP, 32);
        a.str_x(T_EX0, X_SP, 40);
        a.mov_imm32(0, kind);
        a.mov_reg(1, 1, X_FRAME);
        a.mov_imm64(T0, fn_addr);
        a.blr(T0);
        a.ldr_x(T_EX0, X_SP, 40);
        a.ldr_x(30, X_SP, 32);
        emit_reload_pinned_caller_saved(&mut a);
        a.ldp_x(X_PIN_19, X_PIN_20, X_FRAME, 152);

        // Fall back cleanly if callback returned 0.
        let j_host = a.cbz_placeholder(0, 0);

        // Guest LR is already in callee-saved X_PIN_LR; retire 1 guest stub instruction.
        a.mov_reg(1, T3, X_PIN_LR);
        a.add_imm(1, X_RET, X_RET, 1);

        // Inline lock-free dispatch lookup for LR (`sentinel_ret_pc` is absent from `X_DISP`).
        a.emit_dispatch_index(T0, T3);
        a.ldr_x_reg_lsl3(T1, X_DISP, T0);
        let j_miss_null = a.cbz_placeholder(1, T1);
        a.ldur_x(T2, T1, -8);
        a.cmp_reg(1, T2, T3);
        let j_miss_tag = a.b_cond_placeholder(Cond::Ne as u32);
        a.msr_nzcv(T_EX0);
        a.br(T1);

        let miss_pos = a.pos();
        a.patch_cond_or_cb(j_miss_null, miss_pos);
        a.patch_cond_or_cb(j_miss_tag, miss_pos);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_DISPATCH);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let host_pos = a.pos();
        a.patch_cond_or_cb(j_host, host_pos);
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_HOST_STUB);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let bud_pos = a.pos();
        a.patch_cond_or_cb(j_bud, bud_pos);
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_BUDGET);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let safe_pos = a.pos();
        a.patch_cond_or_cb(j_safe, safe_pos);
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        a.code
    }

    /// Emit a native leaf fast stub for `pthread_getspecific(key)` or `pthread_self()`.
    ///
    /// Preserves all callee-saved JIT registers and guest PSTATE `NZCV`, enforces
    /// budget/safepoint checks, increments `X_RET` by 1 on fast hit, and chains
    /// directly to `frame.gpr[30]` via `dispatch`. Falls back with `JIT_EXIT_HOST_STUB`
    /// and `frame.pc = stub_pc` on overflow key (`>= tls_inline_keys`), null
    /// `tls_row_ptr`, or unset `guest_tid` (`0`).
    fn emit_fast_leaf_tls_stub(stub_pc: u64, is_getspecific: bool) -> Vec<u32> {
        let mut a = Asm::new();
        // Save guest PSTATE NZCV across our comparisons.
        a.mrs_nzcv(T_EX0);

        // Budget check: X_RET >= X_BUD -> exit BUDGET with pc = stub_pc.
        a.cmp_reg(1, X_RET, X_BUD);
        let j_bud = a.b_cond_placeholder(Cond::Cs as u32);

        // Safepoint check: *safepoint_ptr != 0 -> exit SAFEPOINT with pc = stub_pc.
        a.ldr_x(T0, X_FRAME, OFF_SAFEPOINT_PTR);
        a.ldr_w(T0, T0, 0);
        let j_safe = a.cbnz_placeholder(0, T0);

        let j_host_oob;
        let j_host_null;
        if is_getspecific {
            // key = globally pinned gpr[0] (X4); limit = frame.tls_inline_keys (0 when row is null).
            a.ldr_x(T1, X_FRAME, OFF_TLS_INLINE_KEYS);
            a.cmp_reg(1, 4, T1);
            j_host_oob = Some(a.b_cond_placeholder(Cond::Cs as u32));

            // Aligned 64-bit LDR is single-copy atomic on ARM64; write straight into pinned X4.
            a.ldr_x(T2, X_FRAME, OFF_TLS_ROW_PTR);
            j_host_null = Some(a.cbz_placeholder(1, T2));
            a.ldr_x_reg_lsl3(4, T2, 4);
        } else {
            // pthread_self(): return frame.guest_tid into pinned X4 (fall back if 0 / unset).
            a.ldr_x(T0, X_FRAME, OFF_GUEST_TID);
            j_host_oob = None;
            j_host_null = Some(a.cbz_placeholder(1, T0));
            a.mov_reg(1, 4, T0);
        }

        // Guest LR is already in callee-saved X_PIN_LR; retire 1 instruction.
        a.mov_reg(1, T3, X_PIN_LR);
        a.add_imm(1, X_RET, X_RET, 1);

        // Inline lock-free dispatch table lookup for LR (`sentinel_ret_pc` is absent from `X_DISP`).
        a.emit_dispatch_index(T0, T3);
        a.ldr_x_reg_lsl3(T1, X_DISP, T0);
        let j_miss_null = a.cbz_placeholder(1, T1);
        a.ldur_x(T2, T1, -8);
        a.cmp_reg(1, T2, T3);
        let j_miss_tag = a.b_cond_placeholder(Cond::Ne as u32);
        a.msr_nzcv(T_EX0);
        a.br(T1);

        let miss_pos = a.pos();
        a.patch_cond_or_cb(j_miss_null, miss_pos);
        a.patch_cond_or_cb(j_miss_tag, miss_pos);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_DISPATCH);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let host_pos = a.pos();
        if let Some(j) = j_host_oob {
            a.patch_cond_or_cb(j, host_pos);
        }
        if let Some(j) = j_host_null {
            a.patch_cond_or_cb(j, host_pos);
        }
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_HOST_STUB);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let bud_pos = a.pos();
        a.patch_cond_or_cb(j_bud, bud_pos);
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_BUDGET);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        let safe_pos = a.pos();
        a.patch_cond_or_cb(j_safe, safe_pos);
        a.mov_imm64(T3, stub_pc);
        a.str_x(T3, X_FRAME, OFF_PC);
        a.mov_imm32(T0, JIT_EXIT_SAFEPOINT);
        a.str_w(T0, X_FRAME, OFF_EXIT_CODE);
        a.msr_nzcv(T_EX0);
        a.ret();

        a.code
    }

    fn compile_block_diagnose(block: &IrBlock, flat_guest_base: u64) -> String {
        if let Some(reason) = block_unsupported_reason(block) {
            return reason;
        }
        let mut c = Compiler::new(block, flat_guest_base);
        c.emit_prologue();
        for (idx, &op) in block.ops.iter().enumerate() {
            c.cur_op_idx = idx;
            if !c.emit_op(op) {
                return format!("emit_op({op:?})");
            }
        }
        c.cur_op_idx = block.ops.len();
        if !c.emit_term(block.term) {
            return format!("emit_term({:?})", block.term);
        }
        c.emit_slow_paths();
        if c.a.overflow {
            return "branch_range_overflow".into();
        }
        if c.a.code.len() > 32_768 {
            return format!("code_len>32768 ({})", c.a.code.len());
        }
        "unknown".into()
    }

    pub(super) fn compile_block_with_base(
        block: &IrBlock,
        flat_guest_base: u64,
    ) -> Option<CompiledBlock> {
        if !block_is_supported(block) {
            return None;
        }
        let mut c = Compiler::new(block, flat_guest_base);
        c.emit_prologue();
        for (idx, &op) in block.ops.iter().enumerate() {
            c.cur_op_idx = idx;
            if !c.emit_op(op) {
                return None;
            }
        }
        c.cur_op_idx = block.ops.len();
        if !c.emit_term(block.term) {
            return None;
        }
        c.emit_slow_paths();
        // Ensure no branch immediate overflowed and block size stays bounded.
        if c.a.overflow || c.a.code.len() > 32_768 {
            return None;
        }
        Some(CompiledBlock {
            words: c.a.code,
            direct_exits: c.direct_exits,
        })
    }

    #[cfg(test)]
    pub(super) fn compile_block(block: &IrBlock) -> Option<CompiledBlock> {
        compile_block_with_base(block, 0)
    }

    // -----------------------------------------------------------------------
    // SharedJitCache (thread-safe across all vCPUs in a process)
    // -----------------------------------------------------------------------

    struct CompiledEntry {
        start_pc: u64,
        end_pc: u64,
        entry_ptr: *const u8,
        direct_sites: Vec<(*mut u32, u64)>, // (branch_insn_ptr, target_pc)
    }

    unsafe impl Send for CompiledEntry {}
    unsafe impl Sync for CompiledEntry {}

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum FastLeafStubKind {
        PthreadGetSpecific,
        PthreadSelf,
        HostCall {
            kind: u32,
            fn_addr: u64,
        },
        BclHle {
            packed_entry: u64,
            stats_addr: u64,
            fn_addr: u64,
        },
    }

    fn exit_audit_env_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let is_on = |k: &str| match std::env::var(k) {
                Ok(v) => !v.is_empty() && v != "0",
                Err(_) => false,
            };
            is_on("WIRE_ARM64_EXIT_AUDIT") || is_on("WIRE_ARM64_TLS_AUDIT")
        })
    }

    #[derive(Default)]
    struct ExitAuditMaps {
        stub_counts: HashMap<u64, u64, FxBuildHasher>,
        host_stub_counts: HashMap<u64, u64, FxBuildHasher>,
        stub_lr_counts: HashMap<u64, u64, FxBuildHasher>,
        failed_hit_counts: HashMap<u64, u64, FxBuildHasher>,
        collision_pc_counts: HashMap<u64, u64, FxBuildHasher>,
        fail_reasons: HashMap<u64, String, FxBuildHasher>,
        fail_reason_hist: HashMap<String, u64, FxBuildHasher>,
    }

    struct ExitAudit {
        seen: AtomicU64,
        next_dump: AtomicU64,
        dispatch_sentinel: AtomicU64,
        dispatch_stub: AtomicU64,
        dispatch_tag_mismatch: AtomicU64,
        dispatch_slot_null: AtomicU64,
        dispatch_hit_weird: AtomicU64,
        sample_failed_hit: AtomicU64,
        sample_coll_compiled: AtomicU64,
        sample_coll_pinned: AtomicU64,
        sample_compiled_null: AtomicU64,
        sample_uncompiled: AtomicU64,
        sample_total: AtomicU64,
        host_stub: AtomicU64,
        budget: AtomicU64,
        safepoint: AtomicU64,
        fault: AtomicU64,
        other: AtomicU64,
        patch_fail: AtomicU64,
        maps: Mutex<ExitAuditMaps>,
    }

    impl ExitAudit {
        fn new() -> Self {
            Self {
                seen: AtomicU64::new(0),
                next_dump: AtomicU64::new(10_000_000),
                dispatch_sentinel: AtomicU64::new(0),
                dispatch_stub: AtomicU64::new(0),
                dispatch_tag_mismatch: AtomicU64::new(0),
                dispatch_slot_null: AtomicU64::new(0),
                dispatch_hit_weird: AtomicU64::new(0),
                sample_failed_hit: AtomicU64::new(0),
                sample_coll_compiled: AtomicU64::new(0),
                sample_coll_pinned: AtomicU64::new(0),
                sample_compiled_null: AtomicU64::new(0),
                sample_uncompiled: AtomicU64::new(0),
                sample_total: AtomicU64::new(0),
                host_stub: AtomicU64::new(0),
                budget: AtomicU64::new(0),
                safepoint: AtomicU64::new(0),
                fault: AtomicU64::new(0),
                other: AtomicU64::new(0),
                patch_fail: AtomicU64::new(0),
                maps: Mutex::new(ExitAuditMaps::default()),
            }
        }
    }

    struct JitCacheInner {
        _tramp_buf: CodeBuffer,
        codebuf: CodeBuffer,
        blocks: HashMap<u64, CompiledEntry, FxBuildHasher>,
        failed: HashSet<u64, FxBuildHasher>,
        pending_links: HashMap<u64, Vec<*mut u32>, FxBuildHasher>,
        pinned_stubs: HashMap<u64, FastLeafStubKind, FxBuildHasher>,
        pinned_dispatch: HashSet<usize, FxBuildHasher>,
        hle_fallback_sites: HashMap<u64, *mut u32, FxBuildHasher>,
        hle_fallback_blocks: HashMap<u64, CompiledEntry, FxBuildHasher>,
        hle_fallback_failed: HashSet<u64, FxBuildHasher>,
        hle_stats_keepalive: Vec<Arc<BclHleStats>>,
        stats: JitStats,
    }

    unsafe impl Send for JitCacheInner {}

    pub struct SharedJitCache {
        inner: Mutex<JitCacheInner>,
        enter_fn: JitEnterFn,
        flat_guest_base: u64,
        entries: AtomicU64,
        dispatch: Box<[AtomicPtr<u8>; DISPATCH_ENTRIES]>,
        epoch: AtomicU64,
        exit_audit: Option<ExitAudit>,
    }

    impl Default for SharedJitCache {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SharedJitCache {
        #[inline]
        pub fn is_supported() -> bool {
            true
        }

        pub fn new() -> Self {
            Self::with_flat_guest_base(0)
        }

        /// Construct a `SharedJitCache` configured for a flat arena rooted at `flat_guest_base`
        /// (`0` for ARM64 zero-overhead fast paths, `0x1_0000_0000` for Win64X64 high-address window).
        pub fn with_flat_guest_base(flat_guest_base: u64) -> Self {
            debug_assert!(
                (flat_guest_base & PAGE_MASK) == 0,
                "flat_guest_base must be 4 KiB aligned"
            );
            let mut tramp_buf = CodeBuffer::with_slab_size(4096);
            let tramp_words = emit_trampoline(flat_guest_base);
            let tramp_ptr = tramp_buf
                .emit_raw_words(&tramp_words)
                .expect("JIT trampoline mmap failed");
            let enter_fn = unsafe { std::mem::transmute::<*const u8, JitEnterFn>(tramp_ptr) };

            let dispatch_vec: Vec<AtomicPtr<u8>> = (0..DISPATCH_ENTRIES)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect();
            let dispatch: Box<[AtomicPtr<u8>; DISPATCH_ENTRIES]> = dispatch_vec
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("dispatch table size");

            Self {
                inner: Mutex::new(JitCacheInner {
                    _tramp_buf: tramp_buf,
                    codebuf: CodeBuffer::with_slab_size(SLAB_SIZE),
                    blocks: HashMap::with_hasher(FxBuildHasher),
                    failed: HashSet::with_hasher(FxBuildHasher),
                    pending_links: HashMap::with_hasher(FxBuildHasher),
                    pinned_stubs: HashMap::with_hasher(FxBuildHasher),
                    pinned_dispatch: HashSet::with_hasher(FxBuildHasher),
                    hle_fallback_sites: HashMap::with_hasher(FxBuildHasher),
                    hle_fallback_blocks: HashMap::with_hasher(FxBuildHasher),
                    hle_fallback_failed: HashSet::with_hasher(FxBuildHasher),
                    hle_stats_keepalive: Vec::new(),
                    stats: JitStats::default(),
                }),
                enter_fn,
                flat_guest_base,
                entries: AtomicU64::new(0),
                dispatch,
                epoch: AtomicU64::new(0),
                exit_audit: if exit_audit_env_enabled() {
                    Some(ExitAudit::new())
                } else {
                    None
                },
            }
        }

        #[inline]
        pub fn flat_guest_base(&self) -> u64 {
            self.flat_guest_base
        }

        #[inline]
        pub fn epoch(&self) -> u64 {
            self.epoch.load(Ordering::Acquire)
        }

        #[inline]
        pub fn stats(&self) -> JitStats {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner()).stats;
            s.entries = self.entries.load(Ordering::Relaxed);
            s
        }

        #[inline]
        pub fn lookup_fast(&self, pc: u64) -> Option<*const u8> {
            let idx = dispatch_index(pc);
            let ptr = self.dispatch[idx].load(Ordering::Acquire);
            if ptr.is_null() {
                return None;
            }
            // SAFETY: header sits immutably at `ptr - 8` inside a slab kept alive until Drop.
            let tag = unsafe { (ptr as *const u64).offset(-1).read() };
            if tag == pc {
                Some(ptr)
            } else {
                None
            }
        }

        pub fn get_or_compile(&self, block: &IrBlock) -> Option<*const u8> {
            let pc = block.start_pc;
            if let Some(ptr) = self.lookup_fast(pc) {
                return Some(ptr);
            }

            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.blocks.get(&pc) {
                let ptr = entry.entry_ptr;
                let idx = dispatch_index(pc);
                if guard.pinned_stubs.contains_key(&pc) || !guard.pinned_dispatch.contains(&idx) {
                    self.dispatch[idx].store(ptr as *mut u8, Ordering::Release);
                }
                return Some(ptr);
            }
            if guard.failed.contains(&pc) {
                return None;
            }

            let compiled = match compile_block_with_base(block, self.flat_guest_base) {
                Some(c) => c,
                None => {
                    guard.failed.insert(pc);
                    guard.stats.blocks_failed += 1;
                    if let Some(ref a) = self.exit_audit {
                        let reason = compile_block_diagnose(block, self.flat_guest_base);
                        let mut m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
                        *m.fail_reason_hist.entry(reason.clone()).or_insert(0) += 1;
                        m.fail_reasons.insert(pc, reason);
                    }
                    return None;
                }
            };

            let epoch = self.epoch.load(Ordering::Relaxed);
            let entry_ptr = match guard.codebuf.emit_block(epoch, pc, &compiled.words) {
                Ok(p) => p,
                Err(_) => {
                    guard.failed.insert(pc);
                    guard.stats.blocks_failed += 1;
                    return None;
                }
            };

            let mut direct_sites = Vec::with_capacity(compiled.direct_exits.len());
            for exit in compiled.direct_exits {
                let branch_ptr = unsafe { (entry_ptr as *mut u32).add(exit.word_idx) };
                direct_sites.push((branch_ptr, exit.target_pc));
                if let Some(target_entry) = guard.blocks.get(&exit.target_pc) {
                    if guard.codebuf.patch_branch(branch_ptr, target_entry.entry_ptr) {
                        guard.stats.patched_links += 1;
                    } else if let Some(ref a) = self.exit_audit {
                        a.patch_fail.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    guard
                        .pending_links
                        .entry(exit.target_pc)
                        .or_default()
                        .push(branch_ptr);
                }
            }

            // Back-patch any previously compiled blocks waiting to chain into `pc`.
            if let Some(waiters) = guard.pending_links.remove(&pc) {
                for branch_ptr in waiters {
                    if guard.codebuf.patch_branch(branch_ptr, entry_ptr) {
                        guard.stats.patched_links += 1;
                    } else if let Some(ref a) = self.exit_audit {
                        a.patch_fail.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            guard.blocks.insert(
                pc,
                CompiledEntry {
                    start_pc: block.start_pc,
                    end_pc: block.end_pc,
                    entry_ptr,
                    direct_sites,
                },
            );
            guard.stats.blocks_compiled += 1;

            // Publish to lock-free dispatch table AFTER header/code/links are initialized.
            // Never evict a pinned fast-stub dispatch slot.
            let idx = dispatch_index(pc);
            if !guard.pinned_dispatch.contains(&idx) {
                self.dispatch[idx].store(entry_ptr as *mut u8, Ordering::Release);
            }
            Some(entry_ptr)
        }

        fn install_fast_leaf_stub_locked(
            &self,
            guard: &mut JitCacheInner,
            stub_pc: u64,
            kind: FastLeafStubKind,
            words: &[u32],
        ) -> bool {
            if stub_pc == 0 {
                return false;
            }
            let idx = dispatch_index(stub_pc);
            let slot_owned_by_other = guard
                .pinned_stubs
                .iter()
                .any(|(&other_pc, _)| other_pc != stub_pc && dispatch_index(other_pc) == idx);
            if let Some(entry) = guard.blocks.get(&stub_pc) {
                let ptr = entry.entry_ptr;
                guard.pinned_stubs.insert(stub_pc, kind);
                guard.pinned_dispatch.insert(idx);
                if !slot_owned_by_other {
                    self.dispatch[idx].store(ptr as *mut u8, Ordering::Release);
                }
                return true;
            }
            let epoch = self.epoch.load(Ordering::Relaxed);
            let entry_ptr = match guard.codebuf.emit_block(epoch, stub_pc, words) {
                Ok(p) => p,
                Err(_) => return false,
            };
            if let Some(waiters) = guard.pending_links.remove(&stub_pc) {
                for branch_ptr in waiters {
                    if guard.codebuf.patch_branch(branch_ptr, entry_ptr) {
                        guard.stats.patched_links += 1;
                    }
                }
            }
            guard.blocks.insert(
                stub_pc,
                CompiledEntry {
                    start_pc: stub_pc,
                    end_pc: stub_pc.saturating_add(4),
                    entry_ptr,
                    direct_sites: Vec::new(),
                },
            );
            guard.pinned_stubs.insert(stub_pc, kind);
            guard.pinned_dispatch.insert(idx);
            guard.stats.blocks_compiled += 1;
            if !slot_owned_by_other {
                self.dispatch[idx].store(entry_ptr as *mut u8, Ordering::Release);
            }
            true
        }

        fn install_fast_leaf_stub(&self, stub_pc: u64, kind: FastLeafStubKind, words: &[u32]) -> bool {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            self.install_fast_leaf_stub_locked(&mut guard, stub_pc, kind, words)
        }

        /// Install a native ARM64 fast stub for `pthread_getspecific(key)` at `stub_pc`.
        pub fn install_pthread_getspecific_stub(&self, stub_pc: u64) -> bool {
            let words = emit_fast_leaf_tls_stub(stub_pc, true);
            self.install_fast_leaf_stub(stub_pc, FastLeafStubKind::PthreadGetSpecific, &words)
        }

        /// Install a native ARM64 fast stub for `pthread_self()` at `stub_pc`.
        pub fn install_pthread_self_stub(&self, stub_pc: u64) -> bool {
            let words = emit_fast_leaf_tls_stub(stub_pc, false);
            self.install_fast_leaf_stub(stub_pc, FastLeafStubKind::PthreadSelf, &words)
        }

        /// Install a pinned native ARM64 trampoline calling `fn_ptr(kind, frame)` at `stub_pc`.
        pub fn install_host_fast_stub(
            &self,
            stub_pc: u64,
            kind: u32,
            fn_ptr: FastHostStubFn,
        ) -> bool {
            let fn_addr = fn_ptr as usize as u64;
            let words = emit_fast_host_stub(stub_pc, kind, fn_addr);
            self.install_fast_leaf_stub(
                stub_pc,
                FastLeafStubKind::HostCall { kind, fn_addr },
                &words,
            )
        }

        /// Install (or replace) a pinned native ARM64 BCL HLE trampoline at `guest_pc`.
        ///
        /// Unlike `install_fast_leaf_stub`, this cleanly supersedes any previously compiled
        /// guest block at `guest_pc` and re-patches existing direct branches targeting `guest_pc`
        /// so late HLE registration takes effect immediately across all callers.
        pub fn install_bcl_hle_stub(
            &self,
            guest_pc: u64,
            packed_entry: u64,
            stats: Arc<BclHleStats>,
            fn_ptr: BclHleStubFn,
        ) -> bool {
            if guest_pc == 0 {
                return false;
            }
            let stats_addr = Arc::as_ptr(&stats) as usize as u64;
            let fn_addr = fn_ptr as usize as u64;
            let (words, fb_patch_idx) =
                emit_bcl_hle_stub(guest_pc, packed_entry, stats_addr, fn_addr);
            let kind = FastLeafStubKind::BclHle {
                packed_entry,
                stats_addr,
                fn_addr,
            };

            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !guard
                .hle_stats_keepalive
                .iter()
                .any(|s| Arc::ptr_eq(s, &stats))
            {
                guard.hle_stats_keepalive.push(stats);
            }
            // If the real guest block at `guest_pc` was already compiled before this HLE
            // registration, retain it as the direct fallback target!
            if !guard.pinned_stubs.contains_key(&guest_pc) {
                if let Some(prev_real) = guard.blocks.remove(&guest_pc) {
                    guard.hle_fallback_blocks.insert(guest_pc, prev_real);
                }
            }
            let idx = dispatch_index(guest_pc);
            let slot_owned_by_other = guard
                .pinned_stubs
                .iter()
                .any(|(&other_pc, _)| other_pc != guest_pc && dispatch_index(other_pc) == idx);
            let epoch = self.epoch.load(Ordering::Relaxed);
            let entry_ptr = match guard.codebuf.emit_block(epoch, guest_pc, &words) {
                Ok(p) => p,
                Err(_) => return false,
            };
            guard.failed.remove(&guest_pc);

            let fb_branch_ptr = unsafe { (entry_ptr as *mut u32).add(fb_patch_idx) };
            guard.hle_fallback_sites.insert(guest_pc, fb_branch_ptr);
            if let Some(fb_ptr) = guard.hle_fallback_blocks.get(&guest_pc).map(|e| e.entry_ptr) {
                if guard.codebuf.patch_branch(fb_branch_ptr, fb_ptr) {
                    guard.stats.patched_links += 1;
                }
            }

            // Re-patch any already-compiled blocks whose direct branch targeted `guest_pc`.
            let mut caller_sites: Vec<*mut u32> = Vec::new();
            for (&pc, entry) in guard.blocks.iter() {
                if pc == guest_pc {
                    continue;
                }
                for &(bp, tgt) in &entry.direct_sites {
                    if tgt == guest_pc {
                        caller_sites.push(bp);
                    }
                }
            }
            for (&pc, entry) in guard.hle_fallback_blocks.iter() {
                if pc == guest_pc {
                    continue;
                }
                for &(bp, tgt) in &entry.direct_sites {
                    if tgt == guest_pc {
                        caller_sites.push(bp);
                    }
                }
            }
            for bp in caller_sites {
                if !guard.codebuf.patch_branch(bp, entry_ptr) {
                    guard.codebuf.unpatch_branch(bp);
                }
            }
            if let Some(waiters) = guard.pending_links.remove(&guest_pc) {
                for branch_ptr in waiters {
                    if guard.codebuf.patch_branch(branch_ptr, entry_ptr) {
                        guard.stats.patched_links += 1;
                    }
                }
            }
            guard.blocks.insert(
                guest_pc,
                CompiledEntry {
                    start_pc: guest_pc,
                    end_pc: guest_pc.saturating_add(4),
                    entry_ptr,
                    direct_sites: Vec::new(),
                },
            );
            guard.pinned_stubs.insert(guest_pc, kind);
            guard.pinned_dispatch.insert(idx);
            guard.stats.blocks_compiled += 1;
            if !slot_owned_by_other {
                self.dispatch[idx].store(entry_ptr as *mut u8, Ordering::Release);
            }
            true
        }

        /// Compile the real guest entry block for a registered BCL HLE address `block.start_pc`
        /// and patch the HLE stub's `FallbackToGuest` site directly to it (`B real_guest_entry`),
        /// eliminating the `JIT_EXIT_HLE_FALLBACK` interpreter roundtrip on all subsequent fallbacks.
        pub fn compile_hle_fallback_target(&self, block: &IrBlock) -> Option<*const u8> {
            let pc = block.start_pc;
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let &fb_branch_ptr = guard.hle_fallback_sites.get(&pc)?;
            if let Some(existing) = guard.hle_fallback_blocks.get(&pc) {
                return Some(existing.entry_ptr);
            }
            if guard.hle_fallback_failed.contains(&pc) {
                return None;
            }
            let compiled = match compile_block_with_base(block, self.flat_guest_base) {
                Some(c) => c,
                None => {
                    guard.hle_fallback_failed.insert(pc);
                    guard.stats.blocks_failed += 1;
                    return None;
                }
            };
            let epoch = self.epoch.load(Ordering::Relaxed);
            let entry_ptr = match guard.codebuf.emit_block(epoch, pc, &compiled.words) {
                Ok(p) => p,
                Err(_) => {
                    guard.hle_fallback_failed.insert(pc);
                    guard.stats.blocks_failed += 1;
                    return None;
                }
            };
            let mut direct_sites = Vec::with_capacity(compiled.direct_exits.len());
            for exit in compiled.direct_exits {
                let branch_ptr = unsafe { (entry_ptr as *mut u32).add(exit.word_idx) };
                direct_sites.push((branch_ptr, exit.target_pc));
                if let Some(target_entry) = guard.blocks.get(&exit.target_pc) {
                    if guard.codebuf.patch_branch(branch_ptr, target_entry.entry_ptr) {
                        guard.stats.patched_links += 1;
                    }
                } else {
                    guard
                        .pending_links
                        .entry(exit.target_pc)
                        .or_default()
                        .push(branch_ptr);
                }
            }
            guard.hle_fallback_blocks.insert(
                pc,
                CompiledEntry {
                    start_pc: block.start_pc,
                    end_pc: block.end_pc,
                    entry_ptr,
                    direct_sites,
                },
            );
            guard.stats.blocks_compiled += 1;
            if guard.codebuf.patch_branch(fb_branch_ptr, entry_ptr) {
                guard.stats.patched_links += 1;
            }
            Some(entry_ptr)
        }

        pub fn invalidate_all(&self) {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            for slot in self.dispatch.iter() {
                slot.store(std::ptr::null_mut(), Ordering::Release);
            }
            for (_, entry) in guard.blocks.iter() {
                for &(bp, _) in &entry.direct_sites {
                    guard.codebuf.unpatch_branch(bp);
                }
            }
            for (_, entry) in guard.hle_fallback_blocks.iter() {
                for &(bp, _) in &entry.direct_sites {
                    guard.codebuf.unpatch_branch(bp);
                }
            }
            guard.stats.blocks_invalidated +=
                (guard.blocks.len() + guard.hle_fallback_blocks.len()) as u64;
            guard.blocks.clear();
            guard.failed.clear();
            guard.pending_links.clear();
            guard.pinned_dispatch.clear();
            guard.hle_fallback_sites.clear();
            guard.hle_fallback_blocks.clear();
            guard.hle_fallback_failed.clear();
            guard.codebuf.retire_all();
            self.epoch.fetch_add(1, Ordering::Release);

            // Re-install pinned native fast stubs on the fresh slab epoch so they stay resident.
            let pinned: Vec<(u64, FastLeafStubKind)> =
                guard.pinned_stubs.iter().map(|(&pc, &k)| (pc, k)).collect();
            guard.pinned_stubs.clear();
            for (stub_pc, kind) in pinned {
                match kind {
                    FastLeafStubKind::PthreadGetSpecific => {
                        let words = emit_fast_leaf_tls_stub(stub_pc, true);
                        self.install_fast_leaf_stub_locked(&mut guard, stub_pc, kind, &words);
                    }
                    FastLeafStubKind::PthreadSelf => {
                        let words = emit_fast_leaf_tls_stub(stub_pc, false);
                        self.install_fast_leaf_stub_locked(&mut guard, stub_pc, kind, &words);
                    }
                    FastLeafStubKind::HostCall { kind: k, fn_addr } => {
                        let words = emit_fast_host_stub(stub_pc, k, fn_addr);
                        self.install_fast_leaf_stub_locked(&mut guard, stub_pc, kind, &words);
                    }
                    FastLeafStubKind::BclHle {
                        packed_entry,
                        stats_addr,
                        fn_addr,
                    } => {
                        let (words, fb_patch_idx) =
                            emit_bcl_hle_stub(stub_pc, packed_entry, stats_addr, fn_addr);
                        if self.install_fast_leaf_stub_locked(&mut guard, stub_pc, kind, &words) {
                            if let Some(entry) = guard.blocks.get(&stub_pc) {
                                let fb_bp =
                                    unsafe { (entry.entry_ptr as *mut u32).add(fb_patch_idx) };
                                guard.hle_fallback_sites.insert(stub_pc, fb_bp);
                            }
                        }
                    }
                }
            }
        }

        pub fn invalidate_range(&self, start: u64, len: u64) {
            if len == 0 {
                return;
            }
            let end = start.saturating_add(len);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed_pcs = HashSet::with_hasher(FxBuildHasher);
            for (&pc, entry) in guard.blocks.iter() {
                if guard.pinned_stubs.contains_key(&pc) {
                    continue;
                }
                if entry.start_pc < end && entry.end_pc > start {
                    removed_pcs.insert(pc);
                }
            }
            let mut removed_fb_pcs = HashSet::with_hasher(FxBuildHasher);
            for (&pc, entry) in guard.hle_fallback_blocks.iter() {
                if entry.start_pc < end && entry.end_pc > start {
                    removed_fb_pcs.insert(pc);
                }
            }
            guard.hle_fallback_failed.retain(|&pc| !(pc >= start && pc < end));
            if removed_pcs.is_empty() && removed_fb_pcs.is_empty() {
                guard.failed.retain(|&pc| !(pc >= start && pc < end));
                return;
            }
            for &pc in &removed_pcs {
                let idx = dispatch_index(pc);
                if !guard.pinned_dispatch.contains(&idx) {
                    self.dispatch[idx].store(std::ptr::null_mut(), Ordering::Release);
                }
                guard.blocks.remove(&pc);
            }
            for &fb_pc in &removed_fb_pcs {
                if let Some(&bp) = guard.hle_fallback_sites.get(&fb_pc) {
                    guard.codebuf.unpatch_branch(bp);
                }
                guard.hle_fallback_blocks.remove(&fb_pc);
            }
            // Unpatch any surviving block edge targeting an invalidated block.
            for (_, entry) in guard.blocks.iter() {
                for &(bp, tgt) in &entry.direct_sites {
                    if removed_pcs.contains(&tgt) {
                        guard.codebuf.unpatch_branch(bp);
                    }
                }
            }
            for (_, entry) in guard.hle_fallback_blocks.iter() {
                for &(bp, tgt) in &entry.direct_sites {
                    if removed_pcs.contains(&tgt) {
                        guard.codebuf.unpatch_branch(bp);
                    }
                }
            }
            guard.pending_links.retain(|tgt, _| !removed_pcs.contains(tgt));
            guard.failed.retain(|&pc| !(pc >= start && pc < end));
            guard.stats.blocks_invalidated +=
                (removed_pcs.len() + removed_fb_pcs.len()) as u64;
            self.epoch.fetch_add(1, Ordering::Release);
        }

        #[inline]
        pub fn enter_block(
            &self,
            entry_ptr: *const u8,
            frame: &mut JitCpuFrame,
        ) -> u32 {
            self.entries.fetch_add(1, Ordering::Relaxed);
            (self.enter_fn)(frame as *mut JitCpuFrame, entry_ptr)
        }

        /// Execute starting at `entry_ptr` directly on a caller-owned `JitCpuFrame`,
        /// updating only the metadata header fields without copying `gpr`, `vec`, or `tmp`.
        #[allow(clippy::too_many_arguments)]
        pub fn run_jit_frame_custom(
            &self,
            frame: &mut JitCpuFrame,
            tlb_slots_ptr: *mut JitTlbSlot,
            tlb_state_ptr: *mut c_void,
            helpers: &'static JitHelpers,
            mem_ctx: *mut c_void,
            entry_ptr: *const u8,
            sentinel_ret_pc: u64,
            stub_range: (u64, u64),
            budget_limit: u64,
            safepoint_ptr: Option<*const AtomicI32>,
        ) -> u32 {
            let stub_lo = stub_range.0;
            let stub_len = stub_range.1.saturating_sub(stub_range.0);

            frame.exit_code = JIT_EXIT_DISPATCH;
            frame.budget_limit = budget_limit;
            frame.fault_pc = 0;
            frame.fault_addr = 0;
            frame.fault_is_write = 0;
            frame.safepoint_ptr = safepoint_ptr.unwrap_or(&ZERO_SAFEPOINT);
            frame.tlb_slots_ptr = tlb_slots_ptr;
            frame.tlb_state_ptr = tlb_state_ptr;
            frame.dispatch_ptr = self.dispatch.as_ptr();
            frame.helpers_ptr = helpers;
            frame.mem_ctx = mem_ctx;
            frame.sentinel_ret_pc = sentinel_ret_pc;
            frame.stub_lo = stub_lo;
            frame.stub_len = stub_len;
            frame.chained = 0;

            let code = self.enter_block(entry_ptr, frame);
            if let Some(ref a) = self.exit_audit {
                let pc = frame.pc;
                let lr = frame.gpr[30];
                let seq = a.seen.fetch_add(1, Ordering::Relaxed);
                let sample = (seq & 63) == 0;
                match code {
                    JIT_EXIT_DISPATCH => {
                        if pc == sentinel_ret_pc {
                            a.dispatch_sentinel.fetch_add(1, Ordering::Relaxed);
                        } else if stub_len > 0 && pc.wrapping_sub(stub_lo) < stub_len {
                            a.dispatch_stub.fetch_add(1, Ordering::Relaxed);
                            if sample {
                                let mut m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
                                *m.stub_counts.entry(pc).or_insert(0) += 1;
                                *m.stub_lr_counts.entry(lr).or_insert(0) += 1;
                            }
                        } else {
                            let idx = dispatch_index(pc);
                            let ptr = self.dispatch[idx].load(Ordering::Relaxed);
                            let is_null = ptr.is_null();
                            let tag_mismatch = if is_null {
                                a.dispatch_slot_null.fetch_add(1, Ordering::Relaxed);
                                false
                            } else {
                                let tag = unsafe { (ptr as *const u64).offset(-1).read() };
                                if tag != pc {
                                    a.dispatch_tag_mismatch.fetch_add(1, Ordering::Relaxed);
                                    true
                                } else {
                                    a.dispatch_hit_weird.fetch_add(1, Ordering::Relaxed);
                                    false
                                }
                            };
                            if sample {
                                let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                                a.sample_total.fetch_add(1, Ordering::Relaxed);
                                if guard.failed.contains(&pc) {
                                    a.sample_failed_hit.fetch_add(1, Ordering::Relaxed);
                                    let mut m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
                                    *m.failed_hit_counts.entry(pc).or_insert(0) += 1;
                                } else if guard.blocks.contains_key(&pc) {
                                    if is_null {
                                        a.sample_compiled_null.fetch_add(1, Ordering::Relaxed);
                                    } else if tag_mismatch {
                                        a.sample_coll_compiled.fetch_add(1, Ordering::Relaxed);
                                        if guard.pinned_dispatch.contains(&idx) {
                                            a.sample_coll_pinned.fetch_add(1, Ordering::Relaxed);
                                        }
                                        let mut m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
                                        *m.collision_pc_counts.entry(pc).or_insert(0) += 1;
                                    }
                                } else {
                                    a.sample_uncompiled.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    JIT_EXIT_HOST_STUB => {
                        a.host_stub.fetch_add(1, Ordering::Relaxed);
                        if sample {
                            let mut m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
                            *m.host_stub_counts.entry(pc).or_insert(0) += 1;
                        }
                    }
                    JIT_EXIT_BUDGET => {
                        a.budget.fetch_add(1, Ordering::Relaxed);
                    }
                    JIT_EXIT_SAFEPOINT => {
                        a.safepoint.fetch_add(1, Ordering::Relaxed);
                    }
                    JIT_EXIT_FAULT => {
                        a.fault.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        a.other.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let next = a.next_dump.load(Ordering::Relaxed);
                if seq >= next
                    && a.next_dump
                        .compare_exchange(
                            next,
                            next.saturating_add(20_000_000),
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    self.dump_exit_audit(0, |_| None);
                }
            }
            code
        }

        pub fn dump_exit_audit<F>(&self, slide: u64, sym_name: F)
        where
            F: Fn(u64) -> Option<String>,
        {
            let Some(ref a) = self.exit_audit else {
                return;
            };
            let sentinel = a.dispatch_sentinel.load(Ordering::Relaxed);
            let stub = a.dispatch_stub.load(Ordering::Relaxed);
            let tag_mm = a.dispatch_tag_mismatch.load(Ordering::Relaxed);
            let slot_null = a.dispatch_slot_null.load(Ordering::Relaxed);
            let hit_weird = a.dispatch_hit_weird.load(Ordering::Relaxed);
            let host_stub = a.host_stub.load(Ordering::Relaxed);
            let budget = a.budget.load(Ordering::Relaxed);
            let safepoint = a.safepoint.load(Ordering::Relaxed);
            let fault = a.fault.load(Ordering::Relaxed);
            let other = a.other.load(Ordering::Relaxed);
            let patch_fail = a.patch_fail.load(Ordering::Relaxed);
            let stot = a.sample_total.load(Ordering::Relaxed);
            let total = sentinel + stub + tag_mm + slot_null + hit_weird + host_stub + budget + safepoint + fault + other;
            let (compiled, failed_n) = {
                let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                (g.stats.blocks_compiled, g.stats.blocks_failed)
            };
            eprintln!(
                "[WIRE-EXIT-AUDIT] total={total} sentinel={sentinel} stub={stub} disp_tag_mismatch={tag_mm} disp_slot_null={slot_null} disp_hit_weird={hit_weird} host_stub={host_stub} budget={budget} safepoint={safepoint} fault={fault} other={other} patch_fail={patch_fail} compiled={compiled} failed={failed_n}"
            );
            eprintln!(
                "[WIRE-EXIT-AUDIT] non-stub 1/64 sample (n={stot}): failed_hit={} coll_compiled={} (pinned={}) compiled_null={} uncompiled={}",
                a.sample_failed_hit.load(Ordering::Relaxed),
                a.sample_coll_compiled.load(Ordering::Relaxed),
                a.sample_coll_pinned.load(Ordering::Relaxed),
                a.sample_compiled_null.load(Ordering::Relaxed),
                a.sample_uncompiled.load(Ordering::Relaxed),
            );
            let m = a.maps.lock().unwrap_or_else(|e| e.into_inner());
            let mut stubs: Vec<(u64, u64)> = m.stub_counts.iter().map(|(&k, &v)| (k, v)).collect();
            stubs.sort_by(|x, y| y.1.cmp(&x.1));
            eprintln!("[WIRE-EXIT-AUDIT] top stubs (x64 est):");
            for (addr, cnt) in stubs.into_iter().take(15) {
                let name = sym_name(addr).unwrap_or_else(|| "<unknown>".into());
                eprintln!("  {:>10}  {addr:#x}  {name}", cnt * 64);
            }
            let mut lrs: Vec<(u64, u64)> = m.stub_lr_counts.iter().map(|(&k, &v)| (k, v)).collect();
            lrs.sort_by(|x, y| y.1.cmp(&x.1));
            eprintln!("[WIRE-EXIT-AUDIT] top stub caller LRs (x64 est):");
            for (lr, cnt) in lrs.into_iter().take(10) {
                eprintln!("  {:>10}  lr={lr:#x} (rel={:#x})", cnt * 64, lr.wrapping_sub(slide));
            }
            if !m.host_stub_counts.is_empty() {
                let mut hstubs: Vec<(u64, u64)> =
                    m.host_stub_counts.iter().map(|(&k, &v)| (k, v)).collect();
                hstubs.sort_by(|x, y| y.1.cmp(&x.1));
                eprintln!("[WIRE-EXIT-AUDIT] top host_stub exits (x64 est):");
                for (addr, cnt) in hstubs.into_iter().take(10) {
                    let name = sym_name(addr).unwrap_or_else(|| "<unknown>".into());
                    eprintln!("  {:>10}  {addr:#x}  {name}", cnt * 64);
                }
            }
            let mut fails: Vec<(u64, u64)> =
                m.failed_hit_counts.iter().map(|(&k, &v)| (k, v)).collect();
            fails.sort_by(|x, y| y.1.cmp(&x.1));
            eprintln!("[WIRE-EXIT-AUDIT] top failed-block hits (x64 est):");
            for (pc, cnt) in fails.into_iter().take(10) {
                let reason = m
                    .fail_reasons
                    .get(&pc)
                    .map(|s| s.as_str())
                    .unwrap_or("?");
                eprintln!(
                    "  {:>10}  pc={pc:#x} (rel={:#x})  {reason}",
                    cnt * 64,
                    pc.wrapping_sub(slide)
                );
            }
            let mut rhist: Vec<(&str, u64)> = m
                .fail_reason_hist
                .iter()
                .map(|(k, &v)| (k.as_str(), v))
                .collect();
            rhist.sort_by(|x, y| y.1.cmp(&x.1));
            eprintln!("[WIRE-EXIT-AUDIT] compile-fail reason histogram (exact):");
            for (reason, cnt) in rhist.into_iter().take(20) {
                eprintln!("  {cnt:>6}  {reason}");
            }
            let mut colls: Vec<(u64, u64)> =
                m.collision_pc_counts.iter().map(|(&k, &v)| (k, v)).collect();
            colls.sort_by(|x, y| y.1.cmp(&x.1));
            if !colls.is_empty() {
                eprintln!("[WIRE-EXIT-AUDIT] top dispatch-collision PCs (x64 est):");
                for (pc, cnt) in colls.into_iter().take(10) {
                    eprintln!(
                        "  {:>10}  pc={pc:#x} (rel={:#x})",
                        cnt * 64,
                        pc.wrapping_sub(slide)
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // High-level per-vCPU execution bridge used by `IrInterpreter::run`
    // -----------------------------------------------------------------------

    pub struct JitExecOutcome {
        pub exit_code: u32,
        pub fault_error: Option<String>,
        pub fault_pc: u64,
        pub fault_addr: u64,
        pub fault_is_write: bool,
    }

    pub fn describe_fault(mem: &GuestMemory, pc: u64, addr: u64, is_write: bool) -> String {
        let detail = if is_write {
            mem.write_u8(addr, 0).err()
        } else {
            mem.read_u8(addr).err()
        };
        match detail {
            Some(msg) => msg,
            None => format!(
                "{} fault at pc={pc:#x} addr={addr:#x}",
                if is_write { "write" } else { "read" }
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_jit_custom_with_arena(
        shared: &SharedJitCache,
        tlb_slots_ptr: *mut JitTlbSlot,
        tlb_state_ptr: *mut c_void,
        helpers: &'static JitHelpers,
        mem_ctx: *mut c_void,
        entry_ptr: *const u8,
        cpu: &mut IrCpuState,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget_limit: u64,
        safepoint_ptr: Option<*const AtomicI32>,
        flat_arena: (*mut u8, *const u8, u64),
    ) -> JitExecOutcome {
        let stub_lo = stub_range.0;
        let stub_len = stub_range.1.saturating_sub(stub_range.0);

        let mut frame = JitCpuFrame {
            gpr: cpu.gpr,
            vec: cpu.vec,
            tmp: cpu.tmp,
            pc: cpu.pc,
            nzcv: cpu.nzcv,
            fpcr: cpu.fpcr,
            fpsr: cpu.fpsr,
            exit_code: JIT_EXIT_DISPATCH,
            tpidr_el0: cpu.tpidr_el0,
            tpidrro_el0: cpu.tpidrro_el0,
            retired: cpu.retired,
            budget_limit,
            fault_pc: 0,
            fault_addr: 0,
            fault_is_write: 0,
            _pad0: 0,
            safepoint_ptr: safepoint_ptr.unwrap_or(&ZERO_SAFEPOINT),
            tlb_slots_ptr,
            tlb_state_ptr,
            dispatch_ptr: shared.dispatch.as_ptr(),
            helpers_ptr: helpers,
            mem_ctx,
            sentinel_ret_pc,
            stub_lo,
            stub_len,
            chained: 0,
            tls_row_ptr: std::ptr::null(),
            tls_inline_keys: 0,
            guest_tid: 0,
            flat_mem_base: flat_arena.0,
            flat_perm_base: flat_arena.1,
            flat_arena_size: flat_arena.2,
            flat_guest_base: 0,
            hle_sparse_read: None,
            hle_sparse_ctx: std::ptr::null(),
        };

        let code = shared.enter_block(entry_ptr, &mut frame);

        cpu.gpr = frame.gpr;
        cpu.vec = frame.vec;
        cpu.tmp = frame.tmp;
        cpu.pc = frame.pc;
        cpu.nzcv = frame.nzcv;
        cpu.fpcr = frame.fpcr;
        cpu.fpsr = frame.fpsr;
        cpu.tpidr_el0 = frame.tpidr_el0;
        cpu.tpidrro_el0 = frame.tpidrro_el0;
        cpu.retired = frame.retired;

        let fault_is_write = frame.fault_is_write != 0;
        let fault_error = if code == JIT_EXIT_FAULT {
            Some(format!(
                "{} fault at pc={:#x} addr={:#x}",
                if fault_is_write { "write" } else { "read" },
                frame.fault_pc,
                frame.fault_addr,
            ))
        } else {
            None
        };

        JitExecOutcome {
            exit_code: code,
            fault_error,
            fault_pc: frame.fault_pc,
            fault_addr: frame.fault_addr,
            fault_is_write,
        }
    }

    /// Execute starting at `entry_ptr` using a caller-provided TLB table, helper table,
    /// and opaque memory context pointer. Synchronizes `IrCpuState` cleanly on entry and exit.
    #[allow(clippy::too_many_arguments)]
    pub fn run_jit_custom(
        shared: &SharedJitCache,
        tlb_slots_ptr: *mut JitTlbSlot,
        tlb_state_ptr: *mut c_void,
        helpers: &'static JitHelpers,
        mem_ctx: *mut c_void,
        entry_ptr: *const u8,
        cpu: &mut IrCpuState,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget_limit: u64,
        safepoint_ptr: Option<*const AtomicI32>,
    ) -> JitExecOutcome {
        run_jit_custom_with_arena(
            shared,
            tlb_slots_ptr,
            tlb_state_ptr,
            helpers,
            mem_ctx,
            entry_ptr,
            cpu,
            sentinel_ret_pc,
            stub_range,
            budget_limit,
            safepoint_ptr,
            (std::ptr::null_mut(), std::ptr::null(), 0),
        )
    }

    /// Execute starting at `entry_ptr` until dispatch miss, budget, safepoint, or fault.
    /// Synchronizes `IrCpuState` cleanly on entry and exit.
    #[allow(clippy::too_many_arguments)]
    pub fn run_jit_from(
        shared: &SharedJitCache,
        tlb: &mut JitTlbState,
        entry_ptr: *const u8,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget_limit: u64,
        safepoint_ptr: Option<*const AtomicI32>,
    ) -> JitExecOutcome {
        tlb.sync_epoch(mem);
        let tlb_slots_ptr = tlb.slots.as_mut_ptr();
        let tlb_state_ptr = (tlb as *mut JitTlbState).cast::<c_void>();
        let mem_ctx = (mem as *const GuestMemory as *mut GuestMemory).cast::<c_void>();
        let mut outcome = run_jit_custom_with_arena(
            shared,
            tlb_slots_ptr,
            tlb_state_ptr,
            &JIT_HELPERS,
            mem_ctx,
            entry_ptr,
            cpu,
            sentinel_ret_pc,
            stub_range,
            budget_limit,
            safepoint_ptr,
            mem.flat_arena_ptrs(),
        );
        if outcome.exit_code == JIT_EXIT_FAULT {
            outcome.fault_error = Some(describe_fault(
                mem,
                outcome.fault_pc,
                outcome.fault_addr,
                outcome.fault_is_write,
            ));
        }
        outcome
    }

    pub fn outcome_from_exit(exit_code: u32, cpu: &IrCpuState, sig: i32) -> Option<IrOutcome> {
        match exit_code {
            JIT_EXIT_BUDGET => Some(IrOutcome::Budget),
            JIT_EXIT_SAFEPOINT => Some(IrOutcome::Safepoint(sig)),
            _ => {
                let _ = cpu;
                None
            }
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
pub use imp::{
    outcome_from_exit, run_jit_custom, run_jit_from, BclHleStubFn, FastHostStubFn, JitCpuFrame,
    JitExecOutcome, JitTlbState, SharedJitCache,
};

// ---------------------------------------------------------------------------
// Zero-cost No-JIT stub for iOS and non-AArch64 hosts
// ---------------------------------------------------------------------------

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
#[repr(C)]
pub struct JitCpuFrame {
    pub gpr: [u64; 32],
    pub vec: [u128; 32],
    pub tmp: [u64; 16],
    pub pc: u64,
    pub nzcv: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub exit_code: u32,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub retired: u64,
    pub budget_limit: u64,
    pub fault_pc: u64,
    pub fault_addr: u64,
    pub fault_is_write: u32,
    pub _pad0: u32,
    pub safepoint_ptr: *const std::sync::atomic::AtomicI32,
    pub tlb_slots_ptr: *mut JitTlbSlot,
    pub tlb_state_ptr: *mut std::ffi::c_void,
    pub dispatch_ptr: *const std::sync::atomic::AtomicPtr<u8>,
    pub helpers_ptr: *const JitHelpers,
    pub mem_ctx: *mut std::ffi::c_void,
    pub sentinel_ret_pc: u64,
    pub stub_lo: u64,
    pub stub_len: u64,
    pub chained: u64,
    pub tls_row_ptr: *const std::sync::atomic::AtomicU64,
    pub tls_inline_keys: u64,
    pub guest_tid: u64,
    pub flat_mem_base: *mut u8,
    pub flat_perm_base: *const u8,
    pub flat_arena_size: u64,
    pub flat_guest_base: u64,
    pub hle_sparse_read: Option<crate::ir::bcl_hle::SparseReadFn>,
    pub hle_sparse_ctx: *const std::ffi::c_void,
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
impl JitCpuFrame {
    #[inline]
    pub fn zeroed() -> Self {
        Self {
            gpr: [0; 32],
            vec: [0; 32],
            tmp: [0; 16],
            pc: 0,
            nzcv: 0,
            fpcr: 0,
            fpsr: 0,
            exit_code: JIT_EXIT_DISPATCH,
            tpidr_el0: 0,
            tpidrro_el0: 0,
            retired: 0,
            budget_limit: 0,
            fault_pc: 0,
            fault_addr: 0,
            fault_is_write: 0,
            _pad0: 0,
            safepoint_ptr: std::ptr::null(),
            tlb_slots_ptr: std::ptr::null_mut(),
            tlb_state_ptr: std::ptr::null_mut(),
            dispatch_ptr: std::ptr::null(),
            helpers_ptr: std::ptr::null(),
            mem_ctx: std::ptr::null_mut(),
            sentinel_ret_pc: 0,
            stub_lo: 0,
            stub_len: 0,
            chained: 0,
            tls_row_ptr: std::ptr::null(),
            tls_inline_keys: 0,
            guest_tid: 0,
            flat_mem_base: std::ptr::null_mut(),
            flat_perm_base: std::ptr::null(),
            flat_arena_size: 0,
            flat_guest_base: 0,
            hle_sparse_read: None,
            hle_sparse_ctx: std::ptr::null(),
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub type FastHostStubFn = unsafe extern "C" fn(kind: u32, frame: *mut JitCpuFrame) -> u32;

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub type BclHleStubFn = unsafe extern "C" fn(
    packed_entry: u64,
    frame: *mut JitCpuFrame,
    stats_ptr: *const crate::ir::bcl_hle::BclHleStats,
) -> u32;

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
#[derive(Default)]
pub struct SharedJitCache;

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
impl SharedJitCache {
    #[inline]
    pub fn is_supported() -> bool {
        false
    }

    #[inline]
    pub fn new() -> Self {
        Self
    }

    #[inline]
    pub fn with_flat_guest_base(_flat_guest_base: u64) -> Self {
        Self
    }

    #[inline]
    pub fn flat_guest_base(&self) -> u64 {
        0
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        0
    }

    #[inline]
    pub fn stats(&self) -> JitStats {
        JitStats::default()
    }

    #[inline]
    pub fn lookup_fast(&self, _pc: u64) -> Option<*const u8> {
        None
    }

    #[inline]
    pub fn get_or_compile(&self, _block: &IrBlock) -> Option<*const u8> {
        None
    }

    #[inline]
    pub fn install_pthread_getspecific_stub(&self, _stub_pc: u64) -> bool {
        false
    }

    #[inline]
    pub fn install_pthread_self_stub(&self, _stub_pc: u64) -> bool {
        false
    }

    pub fn install_host_fast_stub(
        &self,
        _stub_pc: u64,
        _kind: u32,
        _fn_ptr: FastHostStubFn,
    ) -> bool {
        false
    }

    pub fn install_bcl_hle_stub(
        &self,
        _guest_pc: u64,
        _packed_entry: u64,
        _stats: std::sync::Arc<crate::ir::bcl_hle::BclHleStats>,
        _fn_ptr: BclHleStubFn,
    ) -> bool {
        false
    }

    #[inline]
    pub fn compile_hle_fallback_target(&self, _block: &IrBlock) -> Option<*const u8> {
        None
    }

    #[inline]
    pub fn invalidate_all(&self) {}

    #[inline]
    pub fn invalidate_range(&self, _start: u64, _len: u64) {}

    pub fn dump_exit_audit<F>(&self, _slide: u64, _sym_name: F)
    where
        F: Fn(u64) -> Option<String>,
    {
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn run_jit_frame_custom(
        &self,
        _frame: &mut JitCpuFrame,
        _tlb_slots_ptr: *mut JitTlbSlot,
        _tlb_state_ptr: *mut std::ffi::c_void,
        _helpers: &'static JitHelpers,
        _mem_ctx: *mut std::ffi::c_void,
        _entry_ptr: *const u8,
        _sentinel_ret_pc: u64,
        _stub_range: (u64, u64),
        _budget_limit: u64,
        _safepoint_ptr: Option<*const std::sync::atomic::AtomicI32>,
    ) -> u32 {
        JIT_EXIT_DISPATCH
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
#[derive(Default)]
pub struct JitTlbState;

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
impl JitTlbState {
    #[inline]
    pub fn new() -> Self {
        Self
    }

    #[inline]
    pub fn clear(&mut self) {}

    #[inline]
    pub fn sync_epoch(&mut self, _mem: &GuestMemory) {}
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub struct JitExecOutcome {
    pub exit_code: u32,
    pub fault_error: Option<String>,
    pub fault_pc: u64,
    pub fault_addr: u64,
    pub fault_is_write: bool,
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
#[allow(clippy::too_many_arguments)]
pub fn run_jit_custom(
    _shared: &SharedJitCache,
    _tlb_slots_ptr: *mut JitTlbSlot,
    _tlb_state_ptr: *mut std::ffi::c_void,
    _helpers: &'static JitHelpers,
    _mem_ctx: *mut std::ffi::c_void,
    _entry_ptr: *const u8,
    _cpu: &mut IrCpuState,
    _sentinel_ret_pc: u64,
    _stub_range: (u64, u64),
    _budget_limit: u64,
    _safepoint_ptr: Option<*const std::sync::atomic::AtomicI32>,
) -> JitExecOutcome {
    JitExecOutcome {
        exit_code: JIT_EXIT_DISPATCH,
        fault_error: None,
        fault_pc: 0,
        fault_addr: 0,
        fault_is_write: false,
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
#[allow(clippy::too_many_arguments)]
pub fn run_jit_from(
    _shared: &SharedJitCache,
    _tlb: &mut JitTlbState,
    _entry_ptr: *const u8,
    _cpu: &mut IrCpuState,
    _mem: &GuestMemory,
    _sentinel_ret_pc: u64,
    _stub_range: (u64, u64),
    _budget_limit: u64,
    _safepoint_ptr: Option<*const std::sync::atomic::AtomicI32>,
) -> JitExecOutcome {
    JitExecOutcome {
        exit_code: JIT_EXIT_DISPATCH,
        fault_error: None,
        fault_pc: 0,
        fault_addr: 0,
        fault_is_write: false,
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub fn outcome_from_exit(_exit_code: u32, _cpu: &IrCpuState, _sig: i32) -> Option<IrOutcome> {
    None
}

// ---------------------------------------------------------------------------
// Architectural Equivalence Tests (JIT vs IrInterpreter)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod tests {
    use super::*;
    use crate::ir::interp::{BlockLifter, IrCpuState, IrInterpreter, IrOutcome};
    use crate::ir::memory::{GuestMemory, Perm};
    use crate::ir::ops::{
        fp_reg, AtomicRmwKind, BlockTerm, Cond, IrBlock, SysReg, VecOpKind, Width, WireOp, ZERO_REG,
    };
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicI32, Ordering};

    struct MapLifter {
        blocks: HashMap<u64, IrBlock>,
    }

    impl MapLifter {
        fn new(blocks: Vec<IrBlock>) -> Self {
            Self {
                blocks: blocks.into_iter().map(|b| (b.start_pc, b)).collect(),
            }
        }
    }

    impl BlockLifter for MapLifter {
        fn lift_block(&mut self, _mem: &GuestMemory, pc: u64) -> Result<IrBlock, String> {
            self.blocks
                .get(&pc)
                .cloned()
                .ok_or_else(|| format!("missing block at {pc:#x}"))
        }
    }

    const RET_PC: u64 = 0xDEAD_0000;
    const BASE: u64 = 0x10_0000;
    const DATA: u64 = 0x20_0000;

    fn run_both(
        blocks: Vec<IrBlock>,
        init_mem: &[(u64, &[u8])],
        init_cpu: &IrCpuState,
        budget: u64,
    ) -> (
        (Result<IrOutcome, String>, IrCpuState, Vec<u8>),
        (Result<IrOutcome, String>, IrCpuState, Vec<u8>),
    ) {
        let setup_mem = || {
            let m = GuestMemory::new();
            m.map_region(BASE, 0x1000, Perm::RX).unwrap();
            m.map_region(DATA, 0x4000, Perm::RW).unwrap();
            for &(addr, bytes) in init_mem {
                m.write_bytes(addr, bytes).unwrap();
            }
            m
        };

        let m_int = setup_mem();
        let mut c_int = init_cpu.clone();
        let mut interp = IrInterpreter::new();
        let mut l_int = MapLifter::new(blocks.clone());
        let o_int = interp.run(&mut l_int, &mut c_int, &m_int, RET_PC, (0, 0), budget);
        let mut d_int = vec![0u8; 0x4000];
        m_int.read_bytes(DATA, &mut d_int).unwrap();

        let m_jit = setup_mem();
        let mut c_jit = init_cpu.clone();
        let mut jit_interp = IrInterpreter::new();
        assert!(jit_interp.set_jit_enabled(true));
        let mut l_jit = MapLifter::new(blocks);
        let o_jit = jit_interp.run(&mut l_jit, &mut c_jit, &m_jit, RET_PC, (0, 0), budget);
        let mut d_jit = vec![0u8; 0x4000];
        m_jit.read_bytes(DATA, &mut d_jit).unwrap();

        ((o_int, c_int, d_int), (o_jit, c_jit, d_jit))
    }

    fn assert_cpu_eq(a: &IrCpuState, b: &IrCpuState) {
        assert_eq!(a.gpr, b.gpr, "gpr mismatch");
        assert_eq!(a.tmp, b.tmp, "tmp mismatch");
        assert_eq!(a.pc, b.pc, "pc mismatch");
        assert_eq!(a.nzcv, b.nzcv, "nzcv mismatch: int={:#x} jit={:#x}", a.nzcv, b.nzcv);
        assert_eq!(a.tpidr_el0, b.tpidr_el0, "tpidr_el0 mismatch");
        assert_eq!(a.tpidrro_el0, b.tpidrro_el0, "tpidrro_el0 mismatch");
        assert_eq!(a.retired, b.retired, "retired mismatch");
        for i in 0..32 {
            assert_eq!(a.vec[i], b.vec[i], "vec[{i}] mismatch");
        }
    }

    #[test]
    fn jit_alu_flags_bitfield_cond_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 0x1234_5678_9ABC_DEF0;
        cpu.gpr[1] = 0xFEDC_BA98_7654_3210;
        cpu.gpr[2] = 17;
        cpu.gpr[3] = 0xFFFF_FFFF_FFFF_FFF5; // -11
        cpu.gpr[30] = RET_PC;
        cpu.tpidr_el0 = 0xCAFE_0001;
        cpu.tpidrro_el0 = 0xBEEF_0002;

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 160,
            guest_insns: 40,
            ops: vec![
                WireOp::MovImm { dst: 4, imm: 0x0123_4567_89AB_CDEF },
                WireOp::MovReg { dst: 5, src: 0, is_64: false },
                WireOp::Add { dst: 6, lhs: 0, rhs: 1, is_64: true },
                WireOp::AddImm { dst: 7, lhs: 6, imm: 5000, is_64: true },
                WireOp::Sub { dst: 8, lhs: 0, rhs: 2, is_64: true },
                WireOp::SubImm { dst: 9, lhs: 8, imm: 99, is_64: false },
                WireOp::Mul { dst: 10, lhs: 2, rhs: 3, is_64: true },
                WireOp::Madd { dst: 11, mul_a: 2, mul_b: 5, acc: 4, is_64: true },
                WireOp::Msub { dst: 12, mul_a: 2, mul_b: 5, acc: 4, is_64: false },
                WireOp::Smaddl { dst: 13, mul_a: 3, mul_b: 2, acc: 4 },
                WireOp::Smsubl { dst: 14, mul_a: 3, mul_b: 2, acc: 4 },
                WireOp::Umaddl { dst: 15, mul_a: 3, mul_b: 2, acc: 4 },
                WireOp::Umsubl { dst: 16, mul_a: 3, mul_b: 2, acc: 4 },
                WireOp::Smulh { dst: 17, lhs: 0, rhs: 3 },
                WireOp::Umulh { dst: 18, lhs: 0, rhs: 1 },
                WireOp::Sdiv { dst: 19, lhs: 3, rhs: 2, is_64: true },
                WireOp::Udiv { dst: 20, lhs: 0, rhs: 2, is_64: false },
                WireOp::And { dst: 21, lhs: 0, rhs: 1, is_64: true },
                WireOp::Or { dst: 22, lhs: 0, rhs: 1, is_64: true },
                WireOp::Xor { dst: 23, lhs: 0, rhs: 1, is_64: true },
                WireOp::Bic { dst: 24, lhs: 0, rhs: 1, is_64: true },
                WireOp::Orn { dst: 25, lhs: 0, rhs: 1, is_64: true },
                WireOp::Eon { dst: 26, lhs: 0, rhs: 1, is_64: true },
                WireOp::Adds { dst: 27, lhs: 0, rhs: 1, is_64: true },
                WireOp::Adc { dst: 28, lhs: 4, rhs: 5, is_64: true },
                WireOp::Subs { dst: 29, lhs: 0, rhs: 1, is_64: true },
                WireOp::Sbc { dst: 4, lhs: 28, rhs: 27, is_64: true },
                WireOp::Adcs { dst: 5, lhs: 0, rhs: 1, is_64: false },
                WireOp::Sbcs { dst: 6, lhs: 2, rhs: 3, is_64: false },
                WireOp::Ands { dst: 7, lhs: 0, rhs: 4, is_64: true },
                WireOp::Lsl { dst: 8, lhs: 2, rhs: 2, is_64: true },
                WireOp::Lsr { dst: 9, lhs: 0, rhs: 2, is_64: true },
                WireOp::Asr { dst: 10, lhs: 3, rhs: 2, is_64: true },
                WireOp::Ror { dst: 11, lhs: 0, rhs: 2, is_64: false },
                WireOp::Clz { dst: 12, src: 2, is_64: true },
                WireOp::Rbit { dst: 13, src: 0, is_64: true },
                WireOp::Rev { dst: 14, src: 0, kind: Width::W16, is_64: true },
                WireOp::Rev { dst: 15, src: 0, kind: Width::W32, is_64: true },
                WireOp::Rev { dst: 16, src: 0, kind: Width::W64, is_64: true },
                WireOp::Sxt { dst: 17, src: 0, from: Width::W8, is_64: true },
                WireOp::Zxt { dst: 18, src: 3, from: Width::W16, is_64: true },
                WireOp::Extr { dst: 19, hi: 0, lo: 1, lsb: 13, is_64: true },
                WireOp::Bfm { dst: 20, src: 0, immr: 8, imms: 15, is_64: true },
                WireOp::Bfm { dst: 21, src: 1, immr: 50, imms: 10, is_64: true },
                WireOp::Cset { dst: 22, cond: Cond::Ne, is_64: true },
                WireOp::Csel { dst: 23, cond: Cond::Mi, when_true: 0, when_false: 1, is_64: true },
                WireOp::Ccmp { cond: Cond::Ne, lhs: 0, rhs: 1, nzcv_imm: 0b0101, is_64: true },
                WireOp::ReadSysReg { dst: 24, reg: SysReg::TpidrEl0 },
                WireOp::ReadSysReg { dst: 25, reg: SysReg::TpidrroEl0 },
                WireOp::ReadSysReg { dst: 26, reg: SysReg::CntvctEl0 },
                WireOp::ReadSysReg { dst: 27, reg: SysReg::CntfrqEl0 },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
    }

    #[test]
    fn jit_fp_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 3.5f64.to_bits();
        cpu.gpr[1] = (-2.25f64).to_bits();
        cpu.gpr[2] = 4.0f32.to_bits() as u64;
        cpu.gpr[3] = 9.0f64.to_bits();
        cpu.gpr[4] = (-42i64) as u64;
        cpu.gpr[30] = RET_PC;

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 80,
            guest_insns: 20,
            ops: vec![
                WireOp::FmovGprToFp { dst: fp_reg(0), src: 0, width: Width::W64 },
                WireOp::FmovGprToFp { dst: fp_reg(1), src: 1, width: Width::W64 },
                WireOp::FmovGprToFp { dst: fp_reg(2), src: 2, width: Width::W32 },
                WireOp::FmovGprToFp { dst: fp_reg(3), src: 3, width: Width::W64 },
                WireOp::Fadd { dst: fp_reg(4), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                WireOp::Fsub { dst: fp_reg(5), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                WireOp::Fmul { dst: fp_reg(6), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                WireOp::Fdiv { dst: fp_reg(7), lhs: fp_reg(0), rhs: fp_reg(3), is_64: true },
                WireOp::Fsqrt { dst: fp_reg(8), src: fp_reg(3), is_64: true },
                WireOp::Fmadd { dst: fp_reg(9), mul_a: fp_reg(0), mul_b: fp_reg(1), acc: fp_reg(3), is_64: true },
                WireOp::Fmsub { dst: fp_reg(10), mul_a: fp_reg(0), mul_b: fp_reg(1), acc: fp_reg(3), is_64: true },
                WireOp::Fneg { dst: fp_reg(11), src: fp_reg(1), is_64: true },
                WireOp::Fabs { dst: fp_reg(12), src: fp_reg(1), is_64: true },
                WireOp::Fcmp { lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                WireOp::Fcsel { dst: fp_reg(13), cond: Cond::Gt, when_true: fp_reg(0), when_false: fp_reg(1), is_64: true },
                WireOp::Fcvt { dst: fp_reg(14), src: fp_reg(0), dst_is_64: false, src_is_64: true },
                WireOp::IntToFloat { dst: fp_reg(15), src: 4, signed: true, float_is_64: true, int_is_64: true },
                WireOp::FloatToInt { dst: 5, src: fp_reg(4), signed: true, float_is_64: true, int_is_64: true },
                WireOp::FmovFpToGpr { dst: 6, src: fp_reg(14), width: Width::W32 },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        let ((oi, ci, _), (oj, cj, _)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);

        // FRINTN / FRINTP / FRINTM / FRINTZ / FRINTA equivalence (f32 & f64)
        for &(val32, val64) in &[
            (1.5f32, 1.5f64),
            (-1.5f32, -1.5f64),
            (2.5f32, 2.5f64),
            (-2.5f32, -2.5f64),
            (-0.25f32, -0.25f64),
        ] {
            let mut rcpu = IrCpuState::new();
            rcpu.pc = BASE;
            rcpu.gpr[0] = val32.to_bits() as u64;
            rcpu.gpr[1] = val64.to_bits();
            rcpu.gpr[30] = RET_PC;
            let mut ops = vec![
                WireOp::FmovGprToFp { dst: fp_reg(0), src: 0, width: Width::W32 },
                WireOp::FmovGprToFp { dst: fp_reg(1), src: 1, width: Width::W64 },
            ];
            for mode in 0u8..=4 {
                ops.push(WireOp::Frint {
                    dst: fp_reg(2 + mode),
                    src: fp_reg(0),
                    is_64: false,
                    mode,
                });
                ops.push(WireOp::Frint {
                    dst: fp_reg(10 + mode),
                    src: fp_reg(1),
                    is_64: true,
                    mode,
                });
            }
            let rblk = IrBlock {
                start_pc: BASE,
                end_pc: BASE + (ops.len() as u64) * 4,
                guest_insns: ops.len() as u32,
                ops,
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            let ((roi, rci, _), (roj, rcj, _)) = run_both(vec![rblk], &[], &rcpu, 1000);
            assert_eq!(roi, roj);
            assert_cpu_eq(&rci, &rcj);
        }
    }

    #[test]
    fn jit_memory_cross_page_pairs_and_fault_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = DATA + 0x10;
        cpu.gpr[1] = DATA + 0xFFC; // cross-page boundary for W64/W128!
        cpu.gpr[2] = 0x1122_3344_5566_7788;
        cpu.gpr[3] = 0xAABB_CCDD_EEFF_0011;
        cpu.gpr[30] = RET_PC;

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 40,
            guest_insns: 10,
            ops: vec![
                WireOp::StorePair { src1: 2, src2: 3, addr: 0, offset: 0, width: Width::W64 },
                WireOp::LoadPair { dst1: 4, dst2: 5, addr: 0, offset: 0, width: Width::W64 },
                WireOp::Store { src: 2, addr: 1, offset: 0, width: Width::W64 },
                WireOp::Load { dst: 6, addr: 1, offset: 0, width: Width::W64 },
                WireOp::LoadSigned { dst: 7, addr: 0, offset: 7, width: Width::W8, is_64: true },
                WireOp::LoadSigned { dst: 8, addr: 0, offset: 6, width: Width::W16, is_64: true },
                WireOp::LoadAbs { dst: 9, addr: DATA + 0x10, width: Width::W32, signed: true, is_64: true },
                WireOp::FmovGprToFp { dst: fp_reg(0), src: 2, width: Width::W64 },
                WireOp::Store { src: fp_reg(0), addr: 0, offset: 32, width: Width::W128 },
                WireOp::Load { dst: fp_reg(1), addr: 0, offset: 32, width: Width::W128 },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);

        // Fault equivalence: unmapped load MUST NOT clobber destination register `x5`.
        let mut fcpu = IrCpuState::new();
        fcpu.pc = BASE;
        fcpu.gpr[0] = 0x9999_0000; // unmapped
        fcpu.gpr[5] = 0xCAFE_BABE;
        fcpu.gpr[30] = RET_PC;
        let fblk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 8,
            guest_insns: 2,
            ops: vec![
                WireOp::AddImm { dst: 4, lhs: 5, imm: 1, is_64: true },
                WireOp::Load { dst: 5, addr: 0, offset: 0, width: Width::W64 },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let ((oi, ci, _), (oj, cj, _)) = run_both(vec![fblk], &[], &fcpu, 1000);
        assert!(oi.is_err() && oj.is_err(), "both must fault");
        assert_eq!(cj.gpr[5], 0xCAFE_BABE, "faulting load must not mutate dst");
        assert_cpu_eq(&ci, &cj);
    }

    #[test]
    fn jit_terminators_budget_and_safepoint() {
        // Test CmpBranch, TstBranch, BranchBit, LoadBranchZero, CallDirect, CallIndirect, Return.
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 5;
        cpu.gpr[1] = 0;
        cpu.gpr[2] = DATA;
        cpu.gpr[3] = BASE + 0x40;
        cpu.gpr[30] = RET_PC;

        let blocks = vec![
            IrBlock {
                start_pc: BASE,
                end_pc: BASE + 12,
                guest_insns: 3,
                ops: vec![
                    WireOp::Add { dst: 1, lhs: 1, rhs: 0, is_64: true },
                    WireOp::SubImm { dst: 0, lhs: 0, imm: 1, is_64: true },
                ],
                term: BlockTerm::CmpBranch {
                    lhs: 0,
                    rhs: 0,
                    imm: 0,
                    is_imm: true,
                    is_64: true,
                    cond: Cond::Ne,
                    target: BASE,
                    fallthrough: BASE + 0x10,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x10,
                end_pc: BASE + 0x18,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::TstBranch {
                    lhs: 1,
                    rhs: 0,
                    imm: 1,
                    is_imm: true,
                    is_64: true,
                    nonzero: true,
                    target: BASE + 0x20,
                    fallthrough: BASE + 0x30,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x20,
                end_pc: BASE + 0x28,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::CallDirect {
                    target: BASE + 0x50,
                    ret_pc: BASE + 0x30,
                    link_reg: 29,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x30,
                end_pc: BASE + 0x38,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::LoadBranchZero {
                    reg: 4,
                    addr: 2,
                    offset: 0,
                    width: Width::W64,
                    is_64: true,
                    nonzero: true,
                    target: BASE + 0x60,
                    fallthrough: BASE + 0x70,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x50,
                end_pc: BASE + 0x58,
                guest_insns: 1,
                ops: vec![WireOp::AddImm { dst: 1, lhs: 1, imm: 100, is_64: true }],
                term: BlockTerm::Return(29),
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x60,
                end_pc: BASE + 0x68,
                guest_insns: 1,
                ops: vec![WireOp::AddImm { dst: 1, lhs: 1, imm: 7, is_64: true }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x70,
                end_pc: BASE + 0x78,
                guest_insns: 1,
                ops: vec![WireOp::AddImm { dst: 1, lhs: 1, imm: 999, is_64: true }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];

        let ((oi, ci, _), (oj, cj, _)) =
            run_both(blocks.clone(), &[(DATA, &42u64.to_le_bytes())], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);

        // Budget pause & resume equivalence
        let ((oi, ci, _), (oj, cj, _)) =
            run_both(blocks, &[(DATA, &42u64.to_le_bytes())], &cpu, 6);
        assert_eq!(oi, Ok(IrOutcome::Budget));
        assert_eq!(oj, Ok(IrOutcome::Budget));
        assert_cpu_eq(&ci, &cj);

        // Direct safepoint AtomicI32 polling test
        let cache = SharedJitCache::new();
        let mut tlb = JitTlbState::new();
        let loop_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 8,
            guest_insns: 2,
            ops: vec![WireOp::AddImm { dst: 0, lhs: 0, imm: 1, is_64: true }],
            term: BlockTerm::Jump(BASE),
            fault_sites: None,
        };
        let entry = cache.get_or_compile(&loop_blk).expect("compile loop");
        let sig = AtomicI32::new(30);
        let mem = GuestMemory::new();
        let mut scpu = IrCpuState::new();
        scpu.pc = BASE;
        let out = run_jit_from(
            &cache,
            &mut tlb,
            entry,
            &mut scpu,
            &mem,
            RET_PC,
            (0, 0),
            10_000,
            Some(&sig as *const AtomicI32),
        );
        assert_eq!(out.exit_code, JIT_EXIT_SAFEPOINT);
        assert_eq!(scpu.gpr[0], 1);
        assert_eq!(scpu.retired, 2);
        sig.store(0, Ordering::Release);
    }

    #[test]
    fn jit_multicore_4_threads_concurrent() {
        let mem = Arc::new(GuestMemory::new());
        mem.map_region(BASE, 0x1000, Perm::RX).unwrap();
        let cache = Arc::new(SharedJitCache::new());

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: 4,
            ops: vec![
                WireOp::Add { dst: 1, lhs: 1, rhs: 2, is_64: true },
                WireOp::SubImm { dst: 0, lhs: 0, imm: 1, is_64: true },
            ],
            term: BlockTerm::CmpBranch {
                lhs: 0,
                rhs: 0,
                imm: 0,
                is_imm: true,
                is_64: true,
                cond: Cond::Ne,
                target: BASE,
                fallthrough: BASE + 0x10,
            },
            fault_sites: None,
        };
        let ret_blk = IrBlock {
            start_pc: BASE + 0x10,
            end_pc: BASE + 0x14,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let blocks = vec![blk, ret_blk];

        let mut handles = Vec::new();
        for t in 0..4u64 {
            let m = Arc::clone(&mem);
            let c = Arc::clone(&cache);
            let bs = blocks.clone();
            handles.push(std::thread::spawn(move || {
                let mut cpu = IrCpuState::new();
                cpu.pc = BASE;
                cpu.gpr[0] = 100_000;
                cpu.gpr[1] = 0;
                cpu.gpr[2] = t + 1;
                cpu.gpr[30] = RET_PC;
                let mut interp = IrInterpreter::new();
                interp.set_jit_cache(Some(c));
                let mut lifter = MapLifter::new(bs);
                let out = interp.run(&mut lifter, &mut cpu, &m, RET_PC, (0, 0), 1_000_000).unwrap();
                assert_eq!(out, IrOutcome::Returned(0));
                assert_eq!(cpu.gpr[1], 100_000 * (t + 1));
                assert_eq!(cpu.retired, 400_001);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn jit_zero_reg_imm_and_nzcv_store_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 8;
        cpu.gpr[1] = 2;
        cpu.gpr[2] = DATA;
        cpu.gpr[3] = 5;
        cpu.gpr[4] = 9;
        cpu.gpr[30] = RET_PC;

        // Exercises the exact AArch64 patterns where reg 31 means XZR in wire IR
        // but SP in host immediate instructions (`ADD/SUB/CMP #imm`), plus `cmp; str; b.ls`.
        let blocks = vec![
            IrBlock {
                start_pc: BASE,
                end_pc: BASE + 32,
                guest_insns: 8,
                ops: vec![
                    // Ignored writes to ZERO_REG must NOT touch host SP.
                    WireOp::AddImm { dst: ZERO_REG, lhs: 0, imm: 123, is_64: true },
                    WireOp::SubImm { dst: ZERO_REG, lhs: 0, imm: 7, is_64: true },
                    // CSET w8, ne (lifted as AddImm tmp0, ZERO_REG, #1 + Csel)
                    WireOp::Subs { dst: ZERO_REG, lhs: 1, rhs: ZERO_REG, is_64: false },
                    WireOp::AddImm { dst: crate::ir::ops::tmp_reg(0), lhs: ZERO_REG, imm: 1, is_64: false },
                    WireOp::Csel {
                        dst: 8,
                        cond: Cond::Eq,
                        when_true: ZERO_REG,
                        when_false: crate::ir::ops::tmp_reg(0),
                        is_64: false,
                    },
                    // SubImm with lhs = ZERO_REG (0 - 1)
                    WireOp::SubImm { dst: 9, lhs: ZERO_REG, imm: 1, is_64: false },
                    WireOp::SubImm { dst: 10, lhs: ZERO_REG, imm: 1, is_64: true },
                    // `cmp x3, x4; str x3, [x2]; b.ls` — store MUST preserve guest NZCV
                    WireOp::Subs { dst: ZERO_REG, lhs: 3, rhs: 4, is_64: true },
                    WireOp::Store { src: 3, addr: 2, offset: 0, width: Width::W64 },
                ],
                term: BlockTerm::BranchCond {
                    cond: Cond::Ls,
                    target: BASE + 0x20,
                    fallthrough: BASE + 0x30,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x20,
                end_pc: BASE + 0x28,
                guest_insns: 2,
                ops: vec![
                    WireOp::Sub { dst: 20, lhs: 0, rhs: 8, is_64: true },
                    WireOp::AddImm { dst: 11, lhs: ZERO_REG, imm: 42, is_64: true },
                ],
                term: BlockTerm::CmpBranch {
                    lhs: ZERO_REG,
                    rhs: 0,
                    imm: 1,
                    is_imm: true,
                    is_64: true,
                    cond: Cond::Lt,
                    target: BASE + 0x40,
                    fallthrough: BASE + 0x30,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x30,
                end_pc: BASE + 0x34,
                guest_insns: 1,
                ops: vec![WireOp::MovImm { dst: 12, imm: 0xDEAD }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
            IrBlock {
                start_pc: BASE + 0x40,
                end_pc: BASE + 0x44,
                guest_insns: 1,
                ops: vec![WireOp::MovImm { dst: 12, imm: 0xBEEF }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];

        let ((oi, ci, di), (oj, cj, dj)) = run_both(blocks, &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_eq!(cj.gpr[8], 1);
        assert_eq!(cj.gpr[9], 0xFFFF_FFFF);
        assert_eq!(cj.gpr[10], u64::MAX);
        assert_eq!(cj.gpr[20], 7);
        assert_eq!(cj.gpr[11], 42);
        assert_eq!(cj.gpr[12], 0xBEEF);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);

        // Load with addr = ZERO_REG must fault at `offset`, never read host SP + offset.
        let mut fcpu = IrCpuState::new();
        fcpu.pc = BASE;
        fcpu.gpr[30] = RET_PC;
        let fblk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 4,
            guest_insns: 1,
            ops: vec![WireOp::Load { dst: 5, addr: ZERO_REG, offset: 0x10, width: Width::W64 }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let ((oi, ci, _), (oj, cj, _)) = run_both(vec![fblk], &[], &fcpu, 100);
        assert!(oi.is_err() && oj.is_err());
        assert_eq!(oi.unwrap_err(), oj.unwrap_err());
        assert_cpu_eq(&ci, &cj);
    }

    #[test]
    fn jit_set_lazy_flags_equivalence_and_aliasing() {
        if !SharedJitCache::is_supported() {
            return;
        }
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 0x1234_5678_9ABC_DEF0;
        cpu.gpr[1] = 0x0000_0000_0000_0042;
        cpu.gpr[2] = 0xDEAD_BEEF_CAFE_BABE;
        cpu.gpr[16] = 0x1111;
        cpu.gpr[17] = 0x2222;
        cpu.gpr[18] = 0x3333;
        cpu.gpr[19] = 0x4444;
        cpu.gpr[30] = RET_PC;

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: 4,
            ops: vec![
                // Aliasing sources directly with gpr[16..=19] must snapshot safely before writes.
                WireOp::SetLazyFlags {
                    op_code: 7,
                    is_imm_b: false,
                    a: 18,
                    b: 16,
                    res: 17,
                    imm_b: 0,
                },
                // Verify non-zero imm_b and ZERO_REG.
                WireOp::SetLazyFlags {
                    op_code: 0,
                    is_imm_b: true,
                    a: 0,
                    b: ZERO_REG,
                    res: 2,
                    imm_b: 0x0102_0304_0506_0708,
                },
                // Verify register operands (uncached path and repeated writes).
                WireOp::SetLazyFlags {
                    op_code: 19,
                    is_imm_b: false,
                    a: 0,
                    b: 1,
                    res: 2,
                    imm_b: 999,
                },
                WireOp::Add {
                    dst: 3,
                    lhs: 17,
                    rhs: 18,
                    is_64: true,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 100);
        assert_eq!(oi, oj);
        assert_eq!(cj.gpr[16], 19);
        assert_eq!(cj.gpr[17], 0x1234_5678_9ABC_DEF0);
        assert_eq!(cj.gpr[18], 0x42);
        assert_eq!(cj.gpr[19], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(cj.gpr[3], 0x1234_5678_9ABC_DEF0u64.wrapping_add(0x42));
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);

        // Also test aliasing check directly in isolation (no overwrite afterward).
        let alias_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 4,
            guest_insns: 1,
            ops: vec![WireOp::SetLazyFlags {
                op_code: 9,
                is_imm_b: false,
                a: 19,
                b: 17,
                res: 16,
                imm_b: 0,
            }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let ((oi, ci, _), (oj, cj, _)) = run_both(vec![alias_blk], &[], &cpu, 100);
        assert_eq!(oi, oj);
        assert_eq!(cj.gpr[16], 9);
        assert_eq!(cj.gpr[17], 0x4444);
        assert_eq!(cj.gpr[18], 0x2222);
        assert_eq!(cj.gpr[19], 0x1111);
        assert_cpu_eq(&ci, &cj);
    }

    #[test]
    fn jit_vec_op_equivalence_and_aliasing() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[30] = RET_PC;
        cpu.vec[0] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
        cpu.vec[1] = 0x1F1E_1D1C_1B1A_1918_1716_1514_1312_1110;
        cpu.vec[2] = 0xA5A5_5A5A_DEAD_BEEF_CAFE_BABE_0123_4567;
        cpu.vec[3] = cpu.vec[0];
        cpu.vec[4] = cpu.vec[1];
        cpu.vec[5] = cpu.vec[2];

        let vop = |kind, dst, lhs, rhs, elem, imm, index| WireOp::VecOp {
            kind,
            dst: fp_reg(dst),
            lhs: fp_reg(lhs),
            rhs: fp_reg(rhs),
            elem,
            is_128: true,
            imm,
            index,
        };

        // 1. And / Or / Xor (including lhs == rhs and dst aliasing).
        let ops_logic = vec![
            vop(VecOpKind::And, 6, 0, 1, Width::W64, 0, 0),
            vop(VecOpKind::Or, 7, 0, 1, Width::W64, 0, 0),
            vop(VecOpKind::Xor, 8, 0, 1, Width::W64, 0, 0),
            vop(VecOpKind::And, 3, 3, 2, Width::W64, 0, 0),
            vop(VecOpKind::Or, 4, 2, 4, Width::W64, 0, 0),
            vop(VecOpKind::Xor, 5, 5, 5, Width::W64, 0, 0),
            vop(VecOpKind::And, 9, 0, 0, Width::W64, 0, 0),
            vop(VecOpKind::Or, 10, 1, 1, Width::W64, 0, 0),
            vop(VecOpKind::Or, 10, 10, 10, Width::W64, 0, 0),
            // 2. Ins (W32 and W64, FP-to-FP, aliased and non-aliased).
            vop(VecOpKind::Ins, 11, 0, 0, Width::W32, 3, 0),
            vop(VecOpKind::Ins, 11, 1, 0, Width::W32, 1, 2),
            vop(VecOpKind::Ins, 11, 11, 0, Width::W32, 0, 3),
            vop(VecOpKind::Ins, 11, 11, 0, Width::W32, 2, 2),
            vop(VecOpKind::Ins, 12, 0, 0, Width::W64, 1, 0),
            vop(VecOpKind::Ins, 12, 1, 0, Width::W64, 0, 1),
            vop(VecOpKind::Ins, 12, 12, 0, Width::W64, 1, 0),
            // 3. Zip1 (W32, W64) and Zip2 (W64), including aliasing.
            vop(VecOpKind::Zip1, 13, 0, 1, Width::W32, 0, 0),
            vop(VecOpKind::Zip1, 14, 0, 1, Width::W64, 0, 0),
            vop(VecOpKind::Zip2, 15, 0, 1, Width::W64, 0, 0),
            vop(VecOpKind::Zip1, 13, 13, 14, Width::W32, 0, 0),
            vop(VecOpKind::Zip1, 14, 15, 14, Width::W64, 0, 0),
            vop(VecOpKind::Zip2, 15, 15, 15, Width::W64, 0, 0),
        ];

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + (ops_logic.len() as u64) * 4,
            guest_insns: ops_logic.len() as u32,
            ops: ops_logic,
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk).is_some(), "vec block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);

        // 4. Ext (W8, every shift 1..=15) including dst aliasing lhs/rhs/both.
        for shift in 1u8..=15 {
            let ext_ops = vec![
                vop(VecOpKind::Ext, 16, 0, 1, Width::W8, 0, shift),
                vop(VecOpKind::Ext, 3, 3, 1, Width::W8, 0, shift),
                vop(VecOpKind::Ext, 4, 0, 4, Width::W8, 0, shift),
                vop(VecOpKind::Ext, 5, 5, 5, Width::W8, 0, shift),
            ];
            let ext_blk = IrBlock {
                start_pc: BASE,
                end_pc: BASE + (ext_ops.len() as u64) * 4,
                guest_insns: ext_ops.len() as u32,
                ops: ext_ops,
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            assert!(
                imp::compile_block(&ext_blk).is_some(),
                "Ext shift={shift} must JIT-compile"
            );
            let ((oi, ci, _), (oj, cj, _)) = run_both(vec![ext_blk], &[], &cpu, 1000);
            assert_eq!(oi, oj);
            assert_cpu_eq(&ci, &cj);
        }
    }

    #[test]
    fn jit_atomic_cas_rmw_equivalence_and_unaligned_fallback() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[30] = RET_PC;
        cpu.gpr[0] = DATA + 0x00; // W8
        cpu.gpr[1] = DATA + 0x10; // W16 (aligned)
        cpu.gpr[2] = DATA + 0x20; // W32 (aligned)
        cpu.gpr[3] = DATA + 0x30; // W64 (aligned)
        cpu.gpr[4] = 0xDEAD_0011; // expected (dirty upper bits for W8/W16/W32!)
        cpu.gpr[5] = 0xBEEF_0022; // desired
        cpu.gpr[6] = 0x9999_9999; // wrong expected
        cpu.gpr[7] = 0x1122_3344_5566_7788;
        cpu.gpr[8] = 0x0F0F_F0F0_AA55_1234;
        cpu.gpr[9] = DATA + 0x40; // for aliased dst == addr test
        cpu.gpr[10] = 0x0000_0000_0000_0005;
        cpu.gpr[11] = 0x0000_0000_0000_000A;

        let init_data = [
            (DATA + 0x00, &[0x11u8][..]),
            (DATA + 0x10, &0x0011u16.to_le_bytes()[..]),
            (DATA + 0x20, &0xDEAD_0011u32.to_le_bytes()[..]),
            (DATA + 0x30, &0x1122_3344_5566_7788u64.to_le_bytes()[..]),
            (DATA + 0x40, &0x0000_0000_0000_0005u64.to_le_bytes()[..]),
            (DATA + 0x50, &0x00FF_00FF_00FF_00FFu64.to_le_bytes()[..]),
        ];

        // CAS across W8, W16, W32, W64 (match, mismatch, masked upper bits, aliasing, NZCV preserved).
        let cas_ops = vec![
            // Set known NZCV flags and verify AtomicCas preserves them.
            WireOp::Subs { dst: ZERO_REG, lhs: 4, rhs: 4, is_64: true },
            // Matching CAS (with dirty upper bits on expected for W8/W16)
            WireOp::AtomicCas { dst: 12, expected: 4, desired: 5, addr: 0, width: Width::W8 },
            WireOp::AtomicCas { dst: 13, expected: 4, desired: 5, addr: 1, width: Width::W16 },
            WireOp::AtomicCas { dst: 14, expected: 4, desired: 5, addr: 2, width: Width::W32 },
            WireOp::AtomicCas { dst: 15, expected: 7, desired: 8, addr: 3, width: Width::W64 },
            // Mismatching CAS (must NOT overwrite memory, must return current value)
            WireOp::AtomicCas { dst: 16, expected: 6, desired: 7, addr: 0, width: Width::W8 },
            WireOp::AtomicCas { dst: 17, expected: 6, desired: 7, addr: 1, width: Width::W16 },
            WireOp::AtomicCas { dst: 18, expected: 6, desired: 7, addr: 2, width: Width::W32 },
            WireOp::AtomicCas { dst: 19, expected: 6, desired: 7, addr: 3, width: Width::W64 },
            // Aliasing dst == addr and dst == expected
            WireOp::AtomicCas { dst: 9, expected: 10, desired: 11, addr: 9, width: Width::W64 },
            WireOp::AtomicCas { dst: 11, expected: 11, desired: ZERO_REG, addr: 3, width: Width::W64 },
            // Verify NZCV still has Z=1, C=1 from Subs above.
            WireOp::Cset { dst: 20, cond: Cond::Eq, is_64: true },
        ];
        let cas_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + (cas_ops.len() as u64) * 4,
            guest_insns: cas_ops.len() as u32,
            ops: cas_ops,
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&cas_blk).is_some(), "AtomicCas block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![cas_blk], &init_data, &cpu, 1000);
        assert_eq!(oi, oj);
        assert_eq!(cj.gpr[20], 1, "AtomicCas must preserve live NZCV");
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);

        // AtomicRmw across all 5 kinds and all 4 widths (W8/W16/W32/W64).
        let kinds = [
            AtomicRmwKind::Add,
            AtomicRmwKind::And,
            AtomicRmwKind::Or,
            AtomicRmwKind::Xor,
            AtomicRmwKind::Swp,
        ];
        let widths = [Width::W8, Width::W16, Width::W32, Width::W64];
        for &w in &widths {
            for (ki, &kind) in kinds.iter().enumerate() {
                let mut rcpu = IrCpuState::new();
                rcpu.pc = BASE;
                rcpu.gpr[30] = RET_PC;
                rcpu.gpr[0] = DATA + 0x100;
                rcpu.gpr[1] = 0x1357_9BDF_2468_ACE5;
                rcpu.gpr[2] = DATA + 0x110;
                rcpu.gpr[3] = 0x00FF_00FF_00FF_000F;
                rcpu.gpr[4] = 10;
                rcpu.gpr[5] = 10;

                let rmw_ops = vec![
                    WireOp::Subs { dst: ZERO_REG, lhs: 4, rhs: 5, is_64: true },
                    WireOp::AtomicRmw { kind, dst: 6, value: 1, addr: 0, width: w },
                    // Aliasing dst == value
                    WireOp::AtomicRmw { kind, dst: 3, value: 3, addr: 0, width: w },
                    // Aliasing dst == addr
                    WireOp::AtomicRmw { kind, dst: 2, value: 1, addr: 2, width: w },
                    WireOp::Cset { dst: 7, cond: Cond::Eq, is_64: true },
                ];
                let rmw_blk = IrBlock {
                    start_pc: BASE,
                    end_pc: BASE + (rmw_ops.len() as u64) * 4,
                    guest_insns: rmw_ops.len() as u32,
                    ops: rmw_ops,
                    term: BlockTerm::Return(30),
                    fault_sites: None,
                };
                assert!(
                    imp::compile_block(&rmw_blk).is_some(),
                    "AtomicRmw {kind:?}/{w:?} must JIT-compile"
                );
                let mem_seed = [
                    (DATA + 0x100, &(0xF0E1_D2C3_B4A5_9687u64 ^ (ki as u64)).to_le_bytes()[..]),
                    (DATA + 0x110, &0x0123_4567_89AB_CDEFu64.to_le_bytes()[..]),
                ];
                let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![rmw_blk], &mem_seed, &rcpu, 1000);
                assert_eq!(oi, oj, "AtomicRmw {kind:?}/{w:?} outcome mismatch");
                assert_eq!(cj.gpr[7], 1, "AtomicRmw {kind:?}/{w:?} must preserve live NZCV");
                assert_cpu_eq(&ci, &cj);
                assert_eq!(di, dj, "AtomicRmw {kind:?}/{w:?} mem mismatch");
            }
        }

        // Unaligned & non-writable page fallback via run_jit_from -> JIT_EXIT_FAULT.
        let mem = GuestMemory::new();
        mem.map_region(DATA, 0x1000, Perm::RW).unwrap();
        mem.map_region(DATA + 0x2000, 0x1000, Perm::READ).unwrap();
        let cache = SharedJitCache::new();
        let mut tlb = JitTlbState::new();

        for &(addr, width) in &[
            (DATA + 1, Width::W16),
            (DATA + 2, Width::W32),
            (DATA + 4, Width::W64),
            (DATA + 0x2000, Width::W64), // RO page
        ] {
            let cas_fault_blk = IrBlock {
                start_pc: BASE + 0x100,
                end_pc: BASE + 0x104,
                guest_insns: 1,
                ops: vec![WireOp::AtomicCas {
                    dst: 5,
                    expected: 1,
                    desired: 2,
                    addr: 0,
                    width,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            cache.invalidate_all();
            let entry = cache.get_or_compile(&cas_fault_blk).expect("compile cas fault");
            let mut fcpu = IrCpuState::new();
            fcpu.pc = cas_fault_blk.start_pc;
            fcpu.gpr[0] = addr;
            fcpu.gpr[5] = 0xCAFE_BABE;
            fcpu.gpr[30] = RET_PC;
            let out = run_jit_from(&cache, &mut tlb, entry, &mut fcpu, &mem, RET_PC, (0, 0), 100, None);
            assert_eq!(out.exit_code, JIT_EXIT_FAULT, "CAS fault expected for {addr:#x}/{width:?}");
            assert!(out.fault_is_write);
            assert_eq!(out.fault_addr, addr);
            assert_eq!(out.fault_pc, cas_fault_blk.start_pc);
            assert_eq!(fcpu.gpr[5], 0xCAFE_BABE, "faulting CAS must not mutate dst");

            let rmw_fault_blk = IrBlock {
                start_pc: BASE + 0x200,
                end_pc: BASE + 0x204,
                guest_insns: 1,
                ops: vec![WireOp::AtomicRmw {
                    kind: AtomicRmwKind::Add,
                    dst: 5,
                    value: 1,
                    addr: 0,
                    width,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            cache.invalidate_all();
            let entry = cache.get_or_compile(&rmw_fault_blk).expect("compile rmw fault");
            let mut fcpu = IrCpuState::new();
            fcpu.pc = rmw_fault_blk.start_pc;
            fcpu.gpr[0] = addr;
            fcpu.gpr[5] = 0xDEAD_BEEF;
            fcpu.gpr[30] = RET_PC;
            let out = run_jit_from(&cache, &mut tlb, entry, &mut fcpu, &mem, RET_PC, (0, 0), 100, None);
            assert_eq!(out.exit_code, JIT_EXIT_FAULT, "RMW fault expected for {addr:#x}/{width:?}");
            assert!(out.fault_is_write);
            assert_eq!(out.fault_addr, addr);
            assert_eq!(out.fault_pc, rmw_fault_blk.start_pc);
            assert_eq!(fcpu.gpr[5], 0xDEAD_BEEF, "faulting RMW must not mutate dst");
        }
    }

    #[test]
    fn jit_hotpath_codegen_nzcv_selfloop_and_direct_branch() {
        // 1. Neither reads nor writes NZCV -> no MSR NZCV (0xD51B_4200 mask) or MRS NZCV (0xD53B_4200 mask).
        let pure_self_loop = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 4,
            guest_insns: 1,
            ops: vec![WireOp::AddImm { dst: 0, lhs: 0, imm: 1, is_64: true }],
            term: BlockTerm::Jump(BASE),
            fault_sites: None,
        };
        let compiled = imp::compile_block(&pure_self_loop).expect("compile self loop");
        assert!(compiled.direct_exits.is_empty(), "self-loop must emit direct B 0 with no patch slot");
        assert!(
            compiled.words.iter().all(|&w| (w & 0xFFFF_FFE0) != 0xD51B_4200),
            "pure block must not emit MSR NZCV"
        );
        assert!(
            compiled.words.iter().all(|&w| (w & 0xFFFF_FFE0) != 0xD53B_4200),
            "pure block must not emit MRS NZCV"
        );
        assert!(
            compiled.words.iter().any(|&w| (w & 0xFC00_0000) == 0x1400_0000),
            "self-loop must emit unconditional B"
        );

        // 2. Writes NZCV only (e.g. CmpBranch) -> no entry LDR+MSR NZCV, exit MRS+STR present.
        let cmp_blk = IrBlock {
            start_pc: BASE + 0x10,
            end_pc: BASE + 0x18,
            guest_insns: 2,
            ops: vec![WireOp::SubImm { dst: 0, lhs: 0, imm: 1, is_64: true }],
            term: BlockTerm::CmpBranch {
                lhs: 0,
                rhs: 0,
                imm: 0,
                is_imm: true,
                is_64: true,
                cond: Cond::Ne,
                target: BASE + 0x10,
                fallthrough: BASE + 0x20,
            },
            fault_sites: None,
        };
        let compiled_cmp = imp::compile_block(&cmp_blk).expect("compile cmp_blk");
        assert!(
            compiled_cmp.words.iter().all(|&w| (w & 0xFFFF_FFE0) != 0xD51B_4200),
            "write-only NZCV block must not emit entry MSR NZCV"
        );
        assert!(
            compiled_cmp.words.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xD53B_4200),
            "write-only NZCV block must emit exit MRS NZCV"
        );
        // Only fallthrough needs a patchable direct exit; self-loop back-edge is direct B 0.
        assert_eq!(compiled_cmp.direct_exits.len(), 1);
        assert_eq!(compiled_cmp.direct_exits[0].target_pc, BASE + 0x20);
        // Verify forward non-call direct exit skips safepoint polling: patchable NOP sits
        // immediately after budget `b.cs` (0x5400_0002), before mov_imm64 / dispatch lookup.
        let nop_idx = compiled_cmp.direct_exits[0].word_idx;
        assert_eq!(compiled_cmp.words[nop_idx], 0xD503_201F, "direct exit slot starts as NOP");
        assert_eq!(
            compiled_cmp.words[nop_idx - 1] & 0xFF00_001F,
            0x5400_0002,
            "forward non-call patchable NOP must sit immediately after budget b.cs (no safepoint)"
        );

        // Verify CallDirect and backward static jumps STILL emit safepoint `cbnz` right before NOP.
        let call_blk = IrBlock {
            start_pc: BASE + 0x10,
            end_pc: BASE + 0x14,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::CallDirect {
                target: BASE + 0x40,
                ret_pc: BASE + 0x14,
                link_reg: 30,
            },
            fault_sites: None,
        };
        let compiled_call = imp::compile_block(&call_blk).expect("compile call_blk");
        assert_eq!(compiled_call.direct_exits.len(), 1);
        let call_nop = compiled_call.direct_exits[0].word_idx;
        assert_eq!(compiled_call.words[call_nop], 0xD503_201F);
        assert_eq!(
            compiled_call.words[call_nop - 1] & 0x7F00_0000,
            0x3500_0000,
            "CallDirect patchable NOP must sit immediately after safepoint cbnz"
        );

        let back_blk = IrBlock {
            start_pc: BASE + 0x40,
            end_pc: BASE + 0x44,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::Jump(BASE + 0x10),
            fault_sites: None,
        };
        let compiled_back = imp::compile_block(&back_blk).expect("compile back_blk");
        assert_eq!(compiled_back.direct_exits.len(), 1);
        let back_nop = compiled_back.direct_exits[0].word_idx;
        assert_eq!(compiled_back.words[back_nop], 0xD503_201F);
        assert_eq!(
            compiled_back.words[back_nop - 1] & 0x7F00_0000,
            0x3500_0000,
            "backward jump patchable NOP must sit immediately after safepoint cbnz"
        );

        // 3. Reads NZCV only (BranchCond) -> entry MSR NZCV present, no exit MRS NZCV.
        let rd_only = IrBlock {
            start_pc: BASE + 0x30,
            end_pc: BASE + 0x34,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::BranchCond {
                cond: Cond::Eq,
                target: BASE + 0x40,
                fallthrough: BASE + 0x50,
            },
            fault_sites: None,
        };
        let compiled_rd = imp::compile_block(&rd_only).expect("compile rd_only");
        assert_eq!(compiled_rd.words[1] & 0xFFFF_FFE0, 0xD51B_4200, "read-only NZCV block must emit entry MSR NZCV");
        assert!(
            compiled_rd.words.iter().all(|&w| (w & 0xFFFF_FFE0) != 0xD53B_4200),
            "read-only NZCV block must not emit exit MRS NZCV"
        );
    }

    #[test]
    fn jit_run_frame_custom_zero_copy() {
        extern "C" fn stub_rd(_: *mut std::ffi::c_void, _: u64, _: u32, _: u32, _: *mut u64) -> i32 {
            0
        }
        extern "C" fn stub_wr(_: *mut std::ffi::c_void, _: u64, _: u32, _: u64) -> i32 {
            0
        }
        extern "C" fn stub_rd128(_: *mut std::ffi::c_void, _: u64, _: *mut u128) -> i32 {
            0
        }
        extern "C" fn stub_wr128(_: *mut std::ffi::c_void, _: u64, _: u64, _: u64) -> i32 {
            0
        }
        extern "C" fn stub_fill(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void, _: u64) -> i32 {
            0
        }
        static DUMMY_HELPERS: JitHelpers = JitHelpers {
            mem_read_slow: stub_rd,
            mem_write_slow: stub_wr,
            mem_read_u128_slow: stub_rd128,
            mem_write_u128_slow: stub_wr128,
            tlb_fill_rd: stub_fill,
            tlb_fill_wr: stub_fill,
        };

        let mut frame = JitCpuFrame::zeroed();
        assert_eq!(frame.gpr, [0; 32]);
        assert_eq!(frame.vec, [0; 32]);
        assert_eq!(frame.tmp, [0; 16]);
        assert_eq!(frame.pc, 0);
        assert_eq!(frame.nzcv, 0);
        assert_eq!(frame.fpcr, 0);
        assert_eq!(frame.fpsr, 0);
        assert_eq!(frame.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.retired, 0);
        assert_eq!(frame.budget_limit, 0);
        assert_eq!(frame.fault_pc, 0);
        assert_eq!(frame.fault_addr, 0);
        assert_eq!(frame.fault_is_write, 0);
        assert_eq!(frame.chained, 0);

        let cache = SharedJitCache::new();
        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: 4,
            ops: vec![
                WireOp::Add { dst: 0, lhs: 0, rhs: 1, is_64: true },
                WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: fp_reg(2),
                    lhs: fp_reg(16),
                    rhs: fp_reg(16),
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 0,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let entry = cache.get_or_compile(&blk).expect("block must compile");

        frame.gpr[0] = 100;
        frame.gpr[1] = 23;
        frame.gpr[7] = 0x1122_3344_5566_7788;
        frame.gpr[30] = RET_PC;
        frame.vec[2] = 0xAAAA_BBBB_CCCC_DDDD_0000_0000_0000_0000;
        frame.vec[16] = 0xFFFF_FFFF_FFFF_FFFF_1234_5678_9ABC_DEF0;
        frame.vec[31] = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
        frame.tmp[3] = 0xCAFE_BABE;
        frame.pc = BASE;
        frame.fpcr = 0x1234;
        frame.fpsr = 0x5678;
        frame.tpidr_el0 = 0x7000;
        frame.tpidrro_el0 = 0x8000;
        frame.retired = 10;
        // Seed stale metadata to verify run_jit_frame_custom resets it.
        frame.exit_code = JIT_EXIT_FAULT;
        frame.fault_pc = 0xDEAD;
        frame.fault_addr = 0xBEEF;
        frame.fault_is_write = 1;
        frame.chained = 1;

        let sp = std::sync::atomic::AtomicI32::new(0);
        let code = cache.run_jit_frame_custom(
            &mut frame,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &DUMMY_HELPERS,
            std::ptr::null_mut(),
            entry,
            RET_PC,
            (0x9000, 0x9040),
            1000,
            Some(&sp),
        );

        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.budget_limit, 1000);
        assert_eq!(frame.fault_pc, 0);
        assert_eq!(frame.fault_addr, 0);
        assert_eq!(frame.fault_is_write, 0);
        assert_eq!(frame.chained, 0);
        assert_eq!(frame.sentinel_ret_pc, RET_PC);
        assert_eq!(frame.stub_lo, 0x9000);
        assert_eq!(frame.stub_len, 0x40);
        assert_eq!(frame.safepoint_ptr, &sp as *const _);
        assert_eq!(frame.helpers_ptr, &DUMMY_HELPERS as *const _);
        assert!(!frame.dispatch_ptr.is_null());

        // In-place mutated fields + preserved untouched register fields.
        assert_eq!(frame.gpr[0], 123);
        assert_eq!(frame.gpr[1], 23);
        assert_eq!(frame.gpr[7], 0x1122_3344_5566_7788);
        assert_eq!(frame.vec[2], 0xAAAA_BBBB_CCCC_DDDD_1234_5678_9ABC_DEF0);
        assert_eq!(frame.vec[31], 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10);
        assert_eq!(frame.tmp[3], 0xCAFE_BABE);
        assert_eq!(frame.pc, RET_PC);
        assert_eq!(frame.fpcr, 0x1234);
        assert_eq!(frame.fpsr, 0x5678);
        assert_eq!(frame.tpidr_el0, 0x7000);
        assert_eq!(frame.tpidrro_el0, 0x8000);
        assert_eq!(frame.retired, 14);
        assert_eq!(cache.stats().entries, 1);

        // Second entry reuses the same frame directly without copying.
        frame.pc = BASE;
        let code2 = cache.run_jit_frame_custom(
            &mut frame,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &DUMMY_HELPERS,
            std::ptr::null_mut(),
            entry,
            RET_PC,
            (0x9000, 0x9040),
            1000,
            None,
        );
        assert_eq!(code2, JIT_EXIT_DISPATCH);
        assert_eq!(frame.gpr[0], 146);
        assert_eq!(frame.retired, 18);
        assert_eq!(cache.stats().entries, 2);
    }

    #[test]
    fn jit_fp_scalar_sse_ins_and_bitscan_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 0x0000_0000_0008_0010; // trailing/leading zeros test (32 & 64)
        cpu.gpr[1] = 0; // zero edge case for CLZ/RBIT
        cpu.gpr[2] = (-17i32) as u32 as u64;
        cpu.gpr[3] = 0xFFFF_FFFF_0000_002A;
        cpu.gpr[30] = RET_PC;
        cpu.vec[0] = 0x1111_2222_3333_4444_0000_0000_0000_0000 | (3.25f64.to_bits() as u128);
        cpu.vec[1] = 0x5555_6666_7777_8888_0000_0000_0000_0000 | (1.5f64.to_bits() as u128);
        cpu.vec[2] = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_0000_0000 | (6.5f32.to_bits() as u128);
        cpu.vec[3] = 0x1234_5678_9ABC_DEF0_0F1E_2D3C_0000_0000 | (2.0f32.to_bits() as u128);

        let ins = |dst: u8, lhs: u8, elem: Width, imm: u64, index: u8| WireOp::VecOp {
            kind: VecOpKind::Ins,
            dst: fp_reg(dst),
            lhs: fp_reg(lhs),
            rhs: fp_reg(lhs),
            elem,
            is_128: true,
            imm,
            index,
        };

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 160,
            guest_insns: 40,
            ops: vec![
                // Scalar f64 SSE via fp_reg(16) scratch + Ins W64 lane 0 preserve
                WireOp::Fadd { dst: fp_reg(16), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                ins(0, 16, Width::W64, 0, 0),
                WireOp::Fsub { dst: fp_reg(16), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                ins(1, 16, Width::W64, 0, 0),
                WireOp::Fmul { dst: fp_reg(16), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                ins(4, 16, Width::W64, 0, 0),
                WireOp::Fdiv { dst: fp_reg(16), lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                ins(5, 16, Width::W64, 0, 0),
                WireOp::Fsqrt { dst: fp_reg(16), src: fp_reg(4), is_64: true },
                ins(6, 16, Width::W64, 0, 0),
                // Scalar f32 SSE via fp_reg(16) scratch + Ins W32 lane 0 preserve
                WireOp::Fadd { dst: fp_reg(16), lhs: fp_reg(2), rhs: fp_reg(3), is_64: false },
                ins(2, 16, Width::W32, 0, 0),
                WireOp::Fsub { dst: fp_reg(16), lhs: fp_reg(2), rhs: fp_reg(3), is_64: false },
                ins(3, 16, Width::W32, 0, 0),
                WireOp::Fmul { dst: fp_reg(16), lhs: fp_reg(2), rhs: fp_reg(3), is_64: false },
                ins(7, 16, Width::W32, 0, 0),
                WireOp::Fdiv { dst: fp_reg(16), lhs: fp_reg(2), rhs: fp_reg(3), is_64: false },
                ins(8, 16, Width::W32, 0, 0),
                WireOp::Fsqrt { dst: fp_reg(16), src: fp_reg(2), is_64: false },
                ins(9, 16, Width::W32, 0, 0),
                // Fcvt (f32 -> f64 & f64 -> f32), IntToFloat, FloatToInt (signed & unsigned, 32 & 64)
                WireOp::Fcvt { dst: fp_reg(16), src: fp_reg(2), dst_is_64: true, src_is_64: false },
                ins(10, 16, Width::W64, 0, 0),
                WireOp::Fcvt { dst: fp_reg(16), src: fp_reg(0), dst_is_64: false, src_is_64: true },
                ins(11, 16, Width::W32, 0, 0),
                WireOp::IntToFloat { dst: fp_reg(16), src: 2, signed: true, float_is_64: false, int_is_64: false },
                ins(12, 16, Width::W32, 0, 0),
                WireOp::IntToFloat { dst: fp_reg(16), src: 3, signed: false, float_is_64: true, int_is_64: true },
                ins(13, 16, Width::W64, 0, 0),
                WireOp::FloatToInt { dst: 10, src: fp_reg(0), signed: true, float_is_64: true, int_is_64: false },
                WireOp::FloatToInt { dst: 11, src: fp_reg(2), signed: false, float_is_64: false, int_is_64: true },
                // movlhps / movhlps via Ins W64 from fp_reg(16) -> xd
                ins(14, 16, Width::W64, 0, 1),
                ins(15, 16, Width::W64, 1, 0),
                // Fcmp
                WireOp::Fcmp { lhs: fp_reg(0), rhs: fp_reg(1), is_64: true },
                WireOp::Cset { dst: 12, cond: Cond::Gt, is_64: false },
                // Clz / Rbit (32-bit and 64-bit, including 0) for bsf/bsr/tzcnt/lzcnt
                WireOp::Clz { dst: 13, src: 0, is_64: false },
                WireOp::Clz { dst: 14, src: 0, is_64: true },
                WireOp::Clz { dst: 15, src: 1, is_64: false },
                WireOp::Clz { dst: 16, src: 1, is_64: true },
                WireOp::Rbit { dst: 17, src: 0, is_64: false },
                WireOp::Rbit { dst: 18, src: 0, is_64: true },
                WireOp::Clz { dst: 19, src: 17, is_64: false }, // tzcnt32
                WireOp::Clz { dst: 20, src: 18, is_64: true },  // tzcnt64
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        assert!(imp::compile_block(&blk).is_some(), "FP + bitscan + Ins block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
    }

    #[test]
    fn jit_memory_barrier_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = DATA;
        cpu.gpr[1] = 0x1122_3344_5566_7788;
        cpu.gpr[30] = RET_PC;

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: 4,
            ops: vec![
                WireOp::MemoryBarrier,
                WireOp::Store { src: 1, addr: 0, offset: 0, width: Width::W64 },
                WireOp::MemoryBarrier,
                WireOp::Load { dst: 2, addr: 0, offset: 0, width: Width::W64 },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk).is_some(), "MemoryBarrier block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
        assert_eq!(cj.gpr[2], 0x1122_3344_5566_7788);
    }

    #[test]
    fn jit_vec_movi_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[30] = RET_PC;
        for i in 0..32 {
            cpu.vec[i] = 0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEF;
        }
        let movi = |dst: u8, elem: Width, is_128: bool, imm: u64| WireOp::VecOp {
            kind: VecOpKind::MovI,
            dst: fp_reg(dst),
            lhs: ZERO_REG,
            rhs: ZERO_REG,
            elem,
            is_128,
            imm,
            index: 0,
        };
        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 64,
            guest_insns: 16,
            ops: vec![
                // Zero MovI for low & high FP regs (tests stp_x offset boundary at v16+)
                movi(0, Width::W64, true, 0),
                movi(1, Width::W64, false, 0),
                movi(16, Width::W64, true, 0),
                movi(31, Width::W8, false, 0),
                // Non-zero MovI for W8/W16/W32/W64, both 64-bit and 128-bit
                movi(2, Width::W8, false, 0x12AB),
                movi(3, Width::W8, true, 0xAB),
                movi(4, Width::W16, false, 0xFF00_1234),
                movi(5, Width::W16, true, 0x5678),
                movi(6, Width::W32, false, 0x1111_DEAD_BEEF),
                movi(7, Width::W32, true, 0x8000_0001),
                movi(8, Width::W64, false, 0x0123_4567_89AB_CDEF),
                movi(9, Width::W64, true, 0xFEDC_BA98_7654_3210),
                movi(20, Width::W32, true, 0xCAFE_F00D),
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk).is_some(), "MovI block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
    }

    #[test]
    fn jit_vec_dup_umov_smov_equivalence() {
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = 0x0123_4567_89AB_CDEF;
        cpu.gpr[1] = 0xFEDC_BA98_7654_3281;
        cpu.gpr[30] = RET_PC;
        for i in 0..32 {
            cpu.vec[i] = 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111;
        }
        cpu.vec[0] = 0xF081_7F80_CAFE_BABE_90A0_B0C0_7F01_FE80;
        cpu.vec[1] = 0x8000_0001_7FFF_FFFF_0000_0000_8000_7FFF;

        let dup = |dst: u8, lhs: u8, elem: Width, is_128: bool, index: u8| WireOp::VecOp {
            kind: VecOpKind::Dup,
            dst: fp_reg(dst),
            lhs,
            rhs: ZERO_REG,
            elem,
            is_128,
            imm: 0,
            index,
        };
        let umov = |dst: u8, lhs: u8, elem: Width, is_128: bool, index: u8| WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst,
            lhs: fp_reg(lhs),
            rhs: ZERO_REG,
            elem,
            is_128,
            imm: 0,
            index,
        };
        let smov = |dst: u8, lhs: u8, elem: Width, is_128: bool, index: u8| WireOp::VecOp {
            kind: VecOpKind::Smov,
            dst,
            lhs: fp_reg(lhs),
            rhs: ZERO_REG,
            elem,
            is_128,
            imm: 0,
            index,
        };

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 128,
            guest_insns: 32,
            ops: vec![
                // Dup from GPR & ZERO_REG (W8/W16/W32/W64, 64/128-bit, low & high dst)
                dup(2, 0, Width::W8, false, 0),
                dup(3, 0, Width::W8, true, 0),
                dup(4, 1, Width::W16, false, 0),
                dup(5, 1, Width::W16, true, 0),
                dup(6, 0, Width::W32, false, 0),
                dup(7, 1, Width::W32, true, 0),
                dup(8, 0, Width::W64, false, 0),
                dup(9, 1, Width::W64, true, 0),
                dup(16, ZERO_REG, Width::W32, true, 0),
                dup(17, ZERO_REG, Width::W64, false, 0),
                // Dup from FP lanes (low & high halves)
                dup(10, fp_reg(0), Width::W8, false, 0),
                dup(11, fp_reg(0), Width::W8, true, 15),
                dup(12, fp_reg(0), Width::W16, false, 3),
                dup(13, fp_reg(0), Width::W16, true, 7),
                dup(14, fp_reg(1), Width::W32, false, 0),
                dup(15, fp_reg(1), Width::W32, true, 3),
                dup(18, fp_reg(0), Width::W64, false, 1),
                dup(19, fp_reg(1), Width::W64, true, 1),
                // Umov across W8/W16/W32/W64, low & high lanes
                umov(2, 0, Width::W8, false, 0),
                umov(3, 0, Width::W8, true, 15),
                umov(4, 0, Width::W16, false, 1),
                umov(5, 0, Width::W16, true, 7),
                umov(6, 1, Width::W32, false, 0),
                umov(7, 1, Width::W32, true, 3),
                umov(8, 0, Width::W64, false, 0),
                umov(9, 0, Width::W64, true, 1),
                // Smov across W8/W16/W32/W64, low & high lanes, 32-bit vs 64-bit sign extend
                smov(10, 0, Width::W8, false, 0),
                smov(11, 0, Width::W8, true, 0),
                smov(12, 0, Width::W8, true, 15),
                smov(13, 0, Width::W8, false, 2),
                smov(14, 1, Width::W16, false, 0),
                smov(15, 1, Width::W16, false, 1),
                smov(16, 1, Width::W16, true, 1),
                smov(17, 1, Width::W16, true, 7),
                smov(18, 1, Width::W32, false, 3),
                smov(19, 1, Width::W32, true, 3),
                smov(20, 0, Width::W64, false, 1),
                smov(21, 0, Width::W64, true, 1),
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk).is_some(), "Dup/Umov/Smov block must JIT-compile");
        let ((oi, ci, di), (oj, cj, dj)) = run_both(vec![blk], &[], &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
    }

    #[test]
    fn jit_paired_exclusive_rejection_rules() {
        let ldx = |dst: u8, addr: u8, width: Width| WireOp::LoadExclusive { dst, addr, width };
        let stx = |status: u8, src: u8, addr: u8, width: Width| WireOp::StoreExclusive {
            status,
            src,
            addr,
            width,
        };
        let mk = |ops: Vec<WireOp>| IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        // Unclosed LoadExclusive
        assert!(imp::compile_block(&mk(vec![ldx(1, 0, Width::W64)])).is_none());
        // Unpaired StoreExclusive
        assert!(imp::compile_block(&mk(vec![stx(2, 1, 0, Width::W64)])).is_none());
        // Intervening Store
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            WireOp::Store { src: 3, addr: 4, offset: 0, width: Width::W64 },
            stx(2, 1, 0, Width::W64),
        ]))
        .is_none());
        // Intervening StorePair
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            WireOp::StorePair { src1: 3, src2: 4, addr: 5, offset: 0, width: Width::W64 },
            stx(2, 1, 0, Width::W64),
        ]))
        .is_none());
        // Intervening AtomicCas
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            WireOp::AtomicCas { dst: 3, expected: 4, desired: 5, addr: 6, width: Width::W64 },
            stx(2, 1, 0, Width::W64),
        ]))
        .is_none());
        // Intervening AtomicRmw
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            WireOp::AtomicRmw {
                kind: AtomicRmwKind::Add,
                dst: 3,
                value: 4,
                addr: 5,
                width: Width::W64,
            },
            stx(2, 1, 0, Width::W64),
        ]))
        .is_none());
        // Nested LoadExclusive
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            ldx(3, 4, Width::W64),
            stx(2, 1, 0, Width::W64),
        ]))
        .is_none());
        // Unsupported width W128
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W128),
            stx(2, 1, 0, Width::W128),
        ]))
        .is_none());
        // Valid paired LoadExclusive + MemoryBarrier + StoreExclusive
        assert!(imp::compile_block(&mk(vec![
            ldx(1, 0, Width::W64),
            WireOp::MemoryBarrier,
            stx(2, 1, 0, Width::W64),
        ]))
        .is_some());
    }

    #[test]
    fn jit_paired_exclusive_equivalence_and_nzcv() {
        // 1) Success across W8/W16/W32/W64 + dst == addr aliasing + NZCV preservation.
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[0] = DATA;
        cpu.gpr[1] = DATA + 8;
        cpu.gpr[2] = DATA + 16;
        cpu.gpr[3] = DATA + 24;
        cpu.gpr[4] = DATA + 32; // for dst == addr aliasing test
        cpu.gpr[5] = 0x1122_3344_5566_7788;
        cpu.gpr[6] = 10;
        cpu.gpr[7] = 10; // cmp x6, x7 -> Z=1, C=1, N=0, V=0
        cpu.gpr[30] = RET_PC;

        let init_mem: [(u64, &[u8]); 5] = [
            (DATA, &[0x42]),
            (DATA + 8, &0x1234u16.to_le_bytes()),
            (DATA + 16, &0xDEAD_BEEFu32.to_le_bytes()),
            (DATA + 24, &0x0123_4567_89AB_CDEFu64.to_le_bytes()),
            (DATA + 32, &0xAAAA_BBBB_CCCC_DDDDu64.to_le_bytes()),
        ];

        let blk_ok = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 128,
            guest_insns: 24,
            ops: vec![
                // Set NZCV = 0110 (Z=1, C=1)
                WireOp::Subs { dst: ZERO_REG, lhs: 6, rhs: 7, is_64: true },
                // W8 pair
                WireOp::LoadExclusive { dst: 10, addr: 0, width: Width::W8 },
                WireOp::AddImm { dst: 11, lhs: 10, imm: 1, is_64: true },
                WireOp::StoreExclusive { status: 12, src: 11, addr: 0, width: Width::W8 },
                // W16 pair
                WireOp::LoadExclusive { dst: 13, addr: 1, width: Width::W16 },
                WireOp::AddImm { dst: 14, lhs: 13, imm: 5, is_64: true },
                WireOp::MemoryBarrier,
                WireOp::StoreExclusive { status: 15, src: 14, addr: 1, width: Width::W16 },
                // W32 pair
                WireOp::LoadExclusive { dst: 16, addr: 2, width: Width::W32 },
                WireOp::AddImm { dst: 17, lhs: 16, imm: 1, is_64: false },
                WireOp::StoreExclusive { status: 18, src: 17, addr: 2, width: Width::W32 },
                // W64 pair + dst == addr aliasing (x4 overwritten by loaded value, x19 holds saved addr)
                WireOp::MovReg { dst: 19, src: 4, is_64: true },
                WireOp::LoadExclusive { dst: 4, addr: 4, width: Width::W64 },
                WireOp::StoreExclusive { status: 20, src: 5, addr: 19, width: Width::W64 },
                // Verify NZCV was NOT clobbered by any LoadExclusive/StoreExclusive/MemoryBarrier!
                WireOp::Cset { dst: 21, cond: Cond::Eq, is_64: false },
            ],
            term: BlockTerm::BranchCond {
                cond: Cond::Eq,
                target: BASE + 0x100,
                fallthrough: BASE + 0x200,
            },
            fault_sites: None,
        };
        let blk_eq = IrBlock {
            start_pc: BASE + 0x100,
            end_pc: BASE + 0x108,
            guest_insns: 1,
            ops: vec![WireOp::MovImm { dst: 22, imm: 1 }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let blk_ne = IrBlock {
            start_pc: BASE + 0x200,
            end_pc: BASE + 0x208,
            guest_insns: 1,
            ops: vec![WireOp::MovImm { dst: 22, imm: 2 }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk_ok).is_some());
        let ((oi, ci, di), (oj, cj, dj)) =
            run_both(vec![blk_ok, blk_eq, blk_ne], &init_mem, &cpu, 1000);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
        assert_eq!(cj.gpr[12], 0);
        assert_eq!(cj.gpr[15], 0);
        assert_eq!(cj.gpr[18], 0);
        assert_eq!(cj.gpr[20], 0);
        assert_eq!(cj.gpr[21], 1);
        assert_eq!(cj.gpr[22], 1);

        // 2) Address mismatch (even with unmapped store address) must return status = 1,
        // preserve NZCV, and NOT touch memory or fault.
        let mut cpu_m = IrCpuState::new();
        cpu_m.pc = BASE;
        cpu_m.gpr[0] = DATA;
        cpu_m.gpr[1] = 0xDEAD_BEEF_0000; // unmapped, must NOT fault!
        cpu_m.gpr[2] = 0x9999;
        cpu_m.gpr[3] = 5;
        cpu_m.gpr[4] = 9; // cmp 5, 9 -> Lt/Lo (N=1, Z=0, C=0, V=0)
        cpu_m.gpr[5] = 0x1234_5678;
        cpu_m.gpr[30] = RET_PC;

        let blk_mismatch = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 32,
            guest_insns: 6,
            ops: vec![
                WireOp::Subs { dst: ZERO_REG, lhs: 3, rhs: 4, is_64: true },
                WireOp::LoadExclusive { dst: 10, addr: 0, width: Width::W64 },
                // src = x5 is not read until StoreExclusive (tests conditional cache load soundness)
                WireOp::StoreExclusive { status: 11, src: 5, addr: 1, width: Width::W64 },
                WireOp::AddImm { dst: 12, lhs: 5, imm: 1, is_64: true },
                WireOp::Cset { dst: 13, cond: Cond::Lt, is_64: false },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk_mismatch).is_some());
        let ((oi, ci, di), (oj, cj, dj)) = run_both(
            vec![blk_mismatch],
            &[(DATA, &0x4242_4242u64.to_le_bytes())],
            &cpu_m,
            1000,
        );
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(di, dj);
        assert_eq!(cj.gpr[11], 1);
        assert_eq!(cj.gpr[12], 0x1234_5679);
        assert_eq!(cj.gpr[13], 1);

        // 3) Value mismatch / contention test (compile & run directly against GuestMemory,
        // modifying memory from another thread between ldx/stx).
        let mem = Arc::new(GuestMemory::new());
        mem.map_region(DATA, 0x1000, Perm::RW).unwrap();
        mem.write_u64(DATA, 100).unwrap();
        // Force contention deterministically via cross-width? No, use W64 -> W64 while
        // a racing thread flips the value, verifying that status == 1 leaves the racer's
        // value intact and status == 0 writes our value (linearizable atomicity!).
        let blk_cas = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 16,
            guest_insns: 3,
            ops: vec![
                WireOp::Subs { dst: ZERO_REG, lhs: 6, rhs: 7, is_64: true },
                WireOp::LoadExclusive { dst: 10, addr: 0, width: Width::W64 },
                WireOp::AddImm { dst: 11, lhs: 10, imm: 1, is_64: true },
                WireOp::StoreExclusive { status: 12, src: 11, addr: 0, width: Width::W64 },
                WireOp::Cset { dst: 13, cond: Cond::Eq, is_64: false },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let cache = Arc::new(SharedJitCache::new());
        let entry = cache.get_or_compile(&blk_cas).expect("paired ldx/stx must compile");
        let mut saw_fail = false;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = Arc::clone(&stop);
        let mem2 = Arc::clone(&mem);
        let racer = std::thread::spawn(move || {
            let mut v = 1u64;
            while !stop2.load(Ordering::Relaxed) {
                let _ = mem2.write_u64(DATA, v);
                v = v.wrapping_add(1);
            }
        });
        let mut tlb = imp::JitTlbState::new();
        for _ in 0..50_000 {
            let mut frame = imp::JitCpuFrame::zeroed();
            frame.pc = BASE;
            frame.gpr[0] = DATA;
            frame.gpr[6] = 42;
            frame.gpr[7] = 42;
            frame.gpr[30] = RET_PC;
            let code = cache.run_jit_frame_custom(
                &mut frame,
                tlb.slots.as_mut_ptr(),
                (&mut tlb as *mut imp::JitTlbState).cast(),
                &imp::JIT_HELPERS,
                (Arc::as_ptr(&mem)).cast_mut().cast(),
                entry,
                RET_PC,
                (0, 0),
                1000,
                None,
            );
            assert_eq!(code, JIT_EXIT_DISPATCH);
            assert_eq!(frame.gpr[13], 1, "NZCV must survive both success and contention fail");
            if frame.gpr[12] == 1 {
                saw_fail = true;
                break;
            }
        }
        stop.store(true, Ordering::Relaxed);
        racer.join().unwrap();
        assert!(saw_fail, "expected at least one contention failure under concurrent writer");
    }

    #[test]
    fn fast_tls_stubs_hit_overflow_null_self_and_chaining() {
        use std::sync::atomic::AtomicU64;

        const CALLER_PC: u64 = 0x2000_0000;
        const RET_BLOCK_PC: u64 = 0x2000_0008;
        const STUB_LO: u64 = 0x7000_0000;
        const STUB_HI: u64 = 0x7000_1000;
        const GET_PC: u64 = 0x7000_0010;
        const SELF_PC: u64 = 0x7000_0020;
        const SENTINEL: u64 = 0xDEAD_0000;

        let mem = Arc::new(GuestMemory::new());
        let cache = Arc::new(SharedJitCache::new());
        assert!(!cache.install_pthread_getspecific_stub(0));
        assert!(cache.install_pthread_getspecific_stub(GET_PC));
        assert!(cache.install_pthread_getspecific_stub(GET_PC)); // idempotent
        assert!(cache.install_pthread_self_stub(SELF_PC));

        // Caller block: calls GET_PC with LR = RET_BLOCK_PC.
        let caller_get = IrBlock {
            start_pc: CALLER_PC,
            end_pc: CALLER_PC + 4,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::CallDirect {
                target: GET_PC,
                link_reg: 30,
                ret_pc: RET_BLOCK_PC,
            },
            fault_sites: None,
        };
        // Return block: adds 1 to x0 and returns to x29 (so we prove direct chaining ran!).
        let ret_block = IrBlock {
            start_pc: RET_BLOCK_PC,
            end_pc: RET_BLOCK_PC + 8,
            guest_insns: 2,
            ops: vec![WireOp::AddImm {
                dst: 0,
                lhs: 0,
                imm: 1,
                is_64: true,
            }],
            term: BlockTerm::Return(29),
            fault_sites: None,
        };
        let caller_self = IrBlock {
            start_pc: CALLER_PC + 0x100,
            end_pc: CALLER_PC + 0x104,
            guest_insns: 1,
            ops: vec![],
            term: BlockTerm::CallDirect {
                target: SELF_PC,
                link_reg: 30,
                ret_pc: RET_BLOCK_PC,
            },
            fault_sites: None,
        };
        let entry_get = cache.get_or_compile(&caller_get).unwrap();
        let _ = cache.get_or_compile(&ret_block).unwrap();
        let entry_self = cache.get_or_compile(&caller_self).unwrap();

        let row: Box<[AtomicU64]> = (0..128)
            .map(|i| AtomicU64::new(0xA000_0000 + i as u64))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut tlb = imp::JitTlbState::new();
        let mem_ctx = Arc::as_ptr(&mem).cast_mut().cast();

        // 1. Key < 128 hits TLS row, chains directly to RET_BLOCK_PC (+1), exits at SENTINEL.
        let mut frame = imp::JitCpuFrame::zeroed();
        frame.pc = CALLER_PC;
        frame.gpr[0] = 42;
        frame.gpr[29] = SENTINEL;
        frame.nzcv = 0xA000_0000;
        frame.tls_row_ptr = row.as_ptr();
        frame.tls_inline_keys = 128;
        frame.guest_tid = 7;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_get,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.pc, SENTINEL);
        assert_eq!(frame.gpr[0], 0xA000_0000 + 42 + 1);
        assert_eq!(frame.retired, 4); // caller(1) + stub(1) + ret_block(2)
        // Verify pthread_setspecific-equivalent atomic store visibility.
        row[42].store(0x5555_6666_7777_8888, Ordering::Release);
        frame.pc = CALLER_PC;
        frame.gpr[0] = 42;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_get,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.gpr[0], 0x5555_6666_7777_8888 + 1);

        // 2. Key >= 128 falls back with JIT_EXIT_HOST_STUB and pc == GET_PC.
        frame.pc = CALLER_PC;
        frame.gpr[0] = 128;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_get,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_HOST_STUB);
        assert_eq!(frame.pc, GET_PC);
        assert_eq!(frame.gpr[30], RET_BLOCK_PC);
        assert_eq!(frame.retired, 1);

        // 3. Null tls_row_ptr (tls_inline_keys == 0) always falls back.
        frame.pc = CALLER_PC;
        frame.gpr[0] = 0;
        frame.tls_row_ptr = std::ptr::null();
        frame.tls_inline_keys = 0;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_get,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_HOST_STUB);
        assert_eq!(frame.pc, GET_PC);

        // 4. pthread_self fast hit chains directly to RET_BLOCK_PC (+1).
        frame.pc = CALLER_PC + 0x100;
        frame.gpr[0] = 999;
        frame.gpr[29] = SENTINEL;
        frame.guest_tid = 7;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_self,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.pc, SENTINEL);
        assert_eq!(frame.gpr[0], 8); // 7 + 1
        assert_eq!(frame.retired, 4);

        // 5. pthread_self with guest_tid == 0 falls back to host stub.
        frame.pc = CALLER_PC + 0x100;
        frame.guest_tid = 0;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_self,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_HOST_STUB);
        assert_eq!(frame.pc, SELF_PC);

        // 6. Budget exhaustion inside fast stub exits with JIT_EXIT_BUDGET.
        frame.pc = CALLER_PC + 0x100;
        frame.guest_tid = 7;
        frame.retired = 0;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            entry_self,
            SENTINEL,
            (STUB_LO, STUB_HI),
            1, // caller retires 1 -> stub sees X_RET == X_BUD
            None,
        );
        assert_eq!(code, JIT_EXIT_BUDGET);
        assert_eq!(frame.pc, SELF_PC);

        // 7. Pending safepoint inside fast stub exits with JIT_EXIT_SAFEPOINT.
        let safe = AtomicI32::new(1);
        frame.pc = GET_PC;
        frame.gpr[0] = 0;
        frame.gpr[30] = RET_BLOCK_PC;
        frame.tls_row_ptr = row.as_ptr();
        frame.tls_inline_keys = 128;
        frame.retired = 0;
        let stub_ptr = cache.lookup_fast(GET_PC).unwrap();
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            stub_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            Some(&safe),
        );
        assert_eq!(code, JIT_EXIT_SAFEPOINT);
        assert_eq!(frame.pc, GET_PC);
        assert_eq!(frame.retired, 0);
    }

    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    ))]
    #[test]
    fn pinned_fast_tls_survives_dispatch_collision_and_invalidate() {
        use std::sync::atomic::AtomicU64;

        const GET_PC: u64 = 0x7FFE_1000_0040;
        const SELF_PC: u64 = 0x7FFE_1000_0080;
        const STUB_LO: u64 = 0x7FFE_1000_0000;
        const STUB_HI: u64 = 0x7FFE_1000_1000;
        const SENTINEL: u64 = 0x7FFE_0000_0000;
        // XOR of bits 20 and 2 cancels out, forcing a guaranteed dispatch_index collision.
        let collide_pc = GET_PC ^ ((1 << 20) | (1 << 2));
        assert_eq!(imp::dispatch_index(collide_pc), imp::dispatch_index(GET_PC));

        let cache = SharedJitCache::new();
        assert!(cache.install_pthread_getspecific_stub(GET_PC));
        assert!(cache.install_pthread_self_stub(SELF_PC));

        let colliding_block = IrBlock {
            start_pc: collide_pc,
            end_pc: collide_pc + 4,
            guest_insns: 1,
            ops: vec![WireOp::MovImm { dst: 0, imm: 0xDEAD }],
            fault_sites: None,
            term: BlockTerm::Jump(SENTINEL),
        };
        let collide_ptr = cache.get_or_compile(&colliding_block).expect("compile colliding block");

        // Pinned fast stub must remain in dispatch despite the colliding block.
        assert!(
            cache.lookup_fast(GET_PC).is_some(),
            "colliding block must not evict pinned pthread_getspecific stub"
        );
        assert!(cache.lookup_fast(SELF_PC).is_some());

        // Colliding block itself still executes cleanly when entered directly.
        let mem = GuestMemory::new();
        let mut tlb = imp::JitTlbState::new();
        let mem_ctx = (&mem as *const GuestMemory).cast_mut().cast();
        let row: Vec<AtomicU64> = (0..128).map(|_| AtomicU64::new(0)).collect();
        row[3].store(0xCAFE_BABE_1234_5678, Ordering::Relaxed);
        let mut frame = JitCpuFrame::zeroed();
        frame.pc = collide_pc;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            collide_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.gpr[0], 0xDEAD);

        // invalidate_range overlapping GET_PC (and collide_pc) must preserve pinned stubs.
        cache.invalidate_range(STUB_LO, 0x200);
        assert!(cache.lookup_fast(GET_PC).is_some());
        assert!(cache.lookup_fast(SELF_PC).is_some());
        cache.invalidate_range(collide_pc, 4);
        assert!(cache.lookup_fast(GET_PC).is_some());

        // invalidate_all must re-install pinned stubs on the fresh slab epoch.
        let epoch_before = cache.epoch();
        cache.invalidate_all();
        assert_eq!(cache.epoch(), epoch_before + 1);
        let get_ptr = cache.lookup_fast(GET_PC).expect("GET_PC re-installed after invalidate_all");
        assert!(cache.lookup_fast(SELF_PC).is_some());

        frame = JitCpuFrame::zeroed();
        frame.pc = GET_PC;
        frame.gpr[0] = 3;
        frame.gpr[30] = SENTINEL;
        frame.tls_row_ptr = row.as_ptr();
        frame.tls_inline_keys = 128;
        let entries_before = cache.stats().entries;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            get_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.gpr[0], 0xCAFE_BABE_1234_5678);
        assert_eq!(frame.pc, SENTINEL);
        assert_eq!(cache.stats().entries, entries_before + 1);
    }

    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    ))]
    #[test]
    fn vec_ins_from_gpr_and_host_fast_stub() {
        use crate::ir::ops::FP_BASE;
        use std::sync::atomic::AtomicI32;

        const SENTINEL: u64 = 0x7FFE_0000_0000;

        // 1. VecOpKind::Ins with GPR lhs (.4s and .2d + ZERO_REG), preserving other lanes.
        let mut cpu = IrCpuState::new();
        cpu.pc = BASE;
        cpu.gpr[9] = 0x1122_3344_5566_7788;
        cpu.gpr[10] = 0xAABB_CCDD_EEFF_0011;
        cpu.gpr[30] = RET_PC;
        cpu.vec[0] = 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0;
        cpu.vec[1] = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 12,
            guest_insns: 3,
            ops: vec![
                WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: FP_BASE,
                    lhs: 9,
                    rhs: ZERO_REG,
                    elem: Width::W32,
                    is_128: true,
                    imm: 0,
                    index: 1,
                },
                WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: FP_BASE,
                    lhs: ZERO_REG,
                    rhs: ZERO_REG,
                    elem: Width::W32,
                    is_128: true,
                    imm: 0,
                    index: 3,
                },
                WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: FP_BASE + 1,
                    lhs: 10,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let ((oi, ci, _), (oj, cj, _)) = run_both(vec![blk], &[], &cpu, 100);
        assert_eq!(oi, oj);
        assert_cpu_eq(&ci, &cj);
        assert_eq!(cj.vec[0], 0x0000_0000_CAFE_BABE_5566_7788_9ABC_DEF0);
        assert_eq!(cj.vec[1], 0xAABB_CCDD_EEFF_0011_090A_0B0C_0D0E_0F10);

        // 2. Pinned native host fast stub trampoline: direct chain to LR, NZCV preserved,
        // fallback on return 0, budget & safepoint exit, and re-install after invalidate_all.
        unsafe extern "C" fn test_stub_cb(kind: u32, frame: *mut JitCpuFrame) -> u32 {
            let fr = &mut *frame;
            if kind == 7 {
                fr.gpr[0] = fr.gpr[0].wrapping_add(42);
                1
            } else {
                0
            }
        }
        const STUB_LO: u64 = 0x7FFE_1000_0000;
        const STUB_HI: u64 = 0x7FFE_1000_1000;
        const STUB_OK: u64 = STUB_LO + 0x100;
        const STUB_FB: u64 = STUB_LO + 0x110;
        const CALLER_RET: u64 = 0x4000_2000;

        let cache = SharedJitCache::new();
        assert!(cache.install_host_fast_stub(STUB_OK, 7, test_stub_cb));
        assert!(cache.install_host_fast_stub(STUB_FB, 99, test_stub_cb));
        let ok_ptr = cache.lookup_fast(STUB_OK).expect("STUB_OK installed");
        let fb_ptr = cache.lookup_fast(STUB_FB).expect("STUB_FB installed");

        // Compile caller return block that writes X1 = 0x9999 and exits to SENTINEL.
        let ret_block = IrBlock {
            start_pc: CALLER_RET,
            end_pc: CALLER_RET + 4,
            guest_insns: 1,
            ops: vec![WireOp::MovImm {
                dst: 1,
                imm: 0x9999,
            }],
            term: BlockTerm::Jump(SENTINEL),
            fault_sites: None,
        };
        assert!(cache.get_or_compile(&ret_block).is_some());

        let mem = GuestMemory::new();
        let mut tlb = imp::JitTlbState::new();
        let mem_ctx = (&mem as *const GuestMemory).cast_mut().cast();

        // Fast hit chains directly into CALLER_RET without returning to Rust.
        let mut frame = JitCpuFrame::zeroed();
        frame.pc = STUB_OK;
        frame.gpr[0] = 100;
        frame.gpr[30] = CALLER_RET;
        frame.nzcv = 0xA000_0000;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            ok_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_DISPATCH);
        assert_eq!(frame.gpr[0], 142);
        assert_eq!(frame.gpr[1], 0x9999);
        assert_eq!(frame.pc, SENTINEL);

        // Callback returning 0 exits cleanly with JIT_EXIT_HOST_STUB and pc = STUB_FB.
        frame = JitCpuFrame::zeroed();
        frame.pc = STUB_FB;
        frame.gpr[30] = CALLER_RET;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            fb_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            None,
        );
        assert_eq!(code, JIT_EXIT_HOST_STUB);
        assert_eq!(frame.pc, STUB_FB);

        // Budget and safepoint checks fire cleanly.
        frame = JitCpuFrame::zeroed();
        frame.pc = STUB_OK;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            ok_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            0,
            None,
        );
        assert_eq!(code, JIT_EXIT_BUDGET);

        let sp = AtomicI32::new(1);
        frame = JitCpuFrame::zeroed();
        frame.pc = STUB_OK;
        let code = cache.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            ok_ptr,
            SENTINEL,
            (STUB_LO, STUB_HI),
            100,
            Some(&sp),
        );
        assert_eq!(code, JIT_EXIT_SAFEPOINT);

        // invalidate_all re-installs host fast stubs on fresh slab epoch.
        cache.invalidate_all();
        assert!(cache.lookup_fast(STUB_OK).is_some());
        assert!(cache.lookup_fast(STUB_FB).is_some());
    }

    #[test]
    fn neon_arith_and_l0_tlb_ro_rw_equivalence() {
        let vop = |kind: VecOpKind, dst: u8, lhs: u8, rhs: u8, elem: Width, is_128: bool, index: u8| {
            WireOp::VecOp {
                kind,
                dst: fp_reg(dst),
                lhs: fp_reg(lhs),
                rhs: fp_reg(rhs),
                elem,
                is_128,
                imm: 0,
                index,
            }
        };

        let ops = vec![
            vop(VecOpKind::Add, 2, 0, 1, Width::W8, false, 0),
            vop(VecOpKind::Add, 3, 0, 1, Width::W16, true, 0),
            vop(VecOpKind::Add, 4, 0, 1, Width::W32, false, 0),
            vop(VecOpKind::Add, 5, 0, 1, Width::W64, true, 0),
            vop(VecOpKind::Add, 6, 0, 0, Width::W32, true, 0),
            vop(VecOpKind::Sub, 7, 0, 1, Width::W32, false, 0),
            vop(VecOpKind::Sub, 8, 1, 0, Width::W64, true, 0),
            vop(VecOpKind::Fadd, 9, 16, 17, Width::W32, false, 0),
            vop(VecOpKind::Fadd, 10, 16, 17, Width::W32, true, 0),
            vop(VecOpKind::Fsub, 11, 16, 17, Width::W32, false, 0),
            vop(VecOpKind::Fmul, 12, 16, 17, Width::W32, true, 0),
            vop(VecOpKind::Fdiv, 13, 16, 17, Width::W32, false, 0),
            vop(VecOpKind::Fadd, 14, 18, 19, Width::W64, true, 0),
            vop(VecOpKind::FmulElem, 20, 16, 17, Width::W32, false, 0),
            vop(VecOpKind::FmulElem, 21, 16, 17, Width::W32, false, 1),
            vop(VecOpKind::FmulElem, 22, 16, 17, Width::W32, false, 2),
            vop(VecOpKind::FmulElem, 23, 16, 17, Width::W32, false, 3),
            vop(VecOpKind::FmulElem, 24, 16, 17, Width::W32, true, 3),
            vop(VecOpKind::FmulElem, 25, 16, 16, Width::W32, false, 2),
            vop(VecOpKind::FmulElem, 26, 18, 19, Width::W64, true, 1),
        ];
        let mut init = IrCpuState::new();
        init.pc = BASE;
        init.gpr[30] = RET_PC;
        init.vec[0] = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
        init.vec[1] = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
        let f32_pack = |a: f32, b: f32, c: f32, d: f32| -> u128 {
            (a.to_bits() as u128)
                | ((b.to_bits() as u128) << 32)
                | ((c.to_bits() as u128) << 64)
                | ((d.to_bits() as u128) << 96)
        };
        let f64_pack = |a: f64, b: f64| -> u128 {
            (a.to_bits() as u128) | ((b.to_bits() as u128) << 64)
        };
        init.vec[16] = f32_pack(1.5, -2.25, 3.0, 4.5);
        init.vec[17] = f32_pack(2.0, 4.0, -0.5, 8.0);
        init.vec[18] = f64_pack(3.5, -7.25);
        init.vec[19] = f64_pack(2.0, -4.0);
        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + (ops.len() as u64) * 4,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let ((ri, ci, _), (rj, cj, _)) = run_both(vec![blk], &[], &init, 1000);
        assert_eq!(ri, rj);
        for v in 0..32 {
            assert_eq!(ci.vec[v], cj.vec[v], "vec[{v}] mismatch");
        }
        assert_eq!(ci.retired, cj.retired);

        // Mixed RO -> RW -> RO -> cross-page -> fused LoadPair/StorePair inside a self-loop.
        let ro_page = 0x0040_0000u64;
        let rw_page = 0x0040_1000u64;
        let rw_page2 = 0x0040_2000u64;
        let mem_loop = GuestMemory::new();
        mem_loop.map_region(ro_page, 0x1000, Perm::RW).unwrap();
        mem_loop.map_region(rw_page, 0x2000, Perm::RW).unwrap();
        mem_loop.write_u64(ro_page, 10).unwrap();
        mem_loop.write_u64(ro_page + 8, 20).unwrap();
        mem_loop.set_perm(ro_page, 0x1000, Perm::READ).unwrap();
        mem_loop.write_u64(rw_page, 1).unwrap();
        mem_loop.write_u64(rw_page + 8, 2).unwrap();
        mem_loop.write_u64(rw_page2 - 4, 0x1122_3344_5566_7788).unwrap();

        let loop_block = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 28,
            ops: vec![
                WireOp::LoadPair {
                    dst1: 4,
                    dst2: 5,
                    addr: 1,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::LoadPair {
                    dst1: 6,
                    dst2: 7,
                    addr: 2,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Add {
                    dst: 6,
                    lhs: 6,
                    rhs: 4,
                    is_64: true,
                },
                WireOp::Add {
                    dst: 7,
                    lhs: 7,
                    rhs: 5,
                    is_64: true,
                },
                WireOp::StorePair {
                    src1: 6,
                    src2: 7,
                    addr: 2,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Load {
                    dst: 8,
                    addr: 3,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Subs {
                    dst: 0,
                    lhs: 0,
                    rhs: 9,
                    is_64: true,
                },
            ],
            term: BlockTerm::BranchCond {
                cond: Cond::Ne,
                target: BASE,
                fallthrough: BASE + 28,
            },
            guest_insns: 7,
            fault_sites: None,
        };
        let exit_block = IrBlock {
            start_pc: BASE + 28,
            end_pc: BASE + 32,
            ops: vec![],
            term: BlockTerm::Return(30),
            guest_insns: 1,
            fault_sites: None,
        };
        let mut init_loop = IrCpuState::new();
        init_loop.pc = BASE;
        init_loop.gpr[0] = 8;
        init_loop.gpr[1] = ro_page;
        init_loop.gpr[2] = rw_page;
        init_loop.gpr[3] = rw_page2 - 4;
        init_loop.gpr[9] = 1;
        init_loop.gpr[30] = RET_PC;

        let mut lifter = MapLifter::new(vec![loop_block, exit_block]);
        let mut jit_cpu = init_loop.clone();
        let mut interp = IrInterpreter::new();
        assert!(interp.set_jit_enabled(true));
        let out = interp
            .run(&mut lifter, &mut jit_cpu, &mem_loop, RET_PC, (0, 0), 10_000)
            .unwrap();
        assert_eq!(out, IrOutcome::Returned(0));
        assert_eq!(mem_loop.read_u64(rw_page).unwrap(), 1 + 8 * 10);
        assert_eq!(mem_loop.read_u64(rw_page + 8).unwrap(), 2 + 8 * 20);
        assert_eq!(jit_cpu.gpr[8], 0x1122_3344_5566_7788);
        assert_eq!(jit_cpu.retired, 8 * 7 + 1);
    }

    #[test]
    fn neon_fcvtl_f32_to_f64_equivalence() {
        let pack_f32_bits = |a: u32, b: u32, c: u32, d: u32| -> u128 {
            (a as u128) | ((b as u128) << 32) | ((c as u128) << 64) | ((d as u128) << 96)
        };
        let fcvtl = |dst: u8, lhs: u8, is_128: bool| WireOp::VecOp {
            kind: VecOpKind::Fcvtl,
            dst: fp_reg(dst),
            lhs: fp_reg(lhs),
            rhs: ZERO_REG,
            elem: Width::W32,
            is_128,
            imm: 0,
            index: 0,
        };

        let ops = vec![
            // Normal + negative zero + infinities
            fcvtl(10, 0, false),
            fcvtl(11, 0, true),
            // Subnormals (pos/neg) + NaNs (qNaN with payload, sNaN with payload)
            fcvtl(12, 1, false),
            fcvtl(13, 1, true),
            // Negative subnormal + max finite + min positive normal + -0.0
            fcvtl(14, 2, false),
            fcvtl(15, 2, true),
            // Aliasing: dst == lhs for both FCVTL (is_128=false) and FCVTL2 (is_128=true)
            fcvtl(3, 3, false),
            fcvtl(4, 4, true),
            // High register (v31) -> v30
            fcvtl(30, 31, true),
        ];

        let mut init = IrCpuState::new();
        init.pc = BASE;
        init.gpr[30] = RET_PC;
        // Normal, -0.0, +inf, -inf
        init.vec[0] = pack_f32_bits(
            1.5f32.to_bits(),
            (-0.0f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        );
        // Min subnormal, max subnormal, qNaN w/ payload, sNaN w/ payload
        init.vec[1] = pack_f32_bits(0x0000_0001, 0x007F_FFFF, 0x7FC0_1234, 0x7F80_0001);
        // -min subnormal, -qNaN w/ payload, +max finite, -min positive normal
        init.vec[2] = pack_f32_bits(0x8000_0001, 0xFFC0_ABCD, f32::MAX.to_bits(), (-f32::MIN_POSITIVE).to_bits());
        // Aliasing inputs
        init.vec[3] = pack_f32_bits(
            (-3.25f32).to_bits(),
            0x0000_0007,
            42.5f32.to_bits(),
            f32::INFINITY.to_bits(),
        );
        init.vec[4] = pack_f32_bits(
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            0x8000_0000, // -0.0
            0x7FC0_0005, // qNaN
        );
        init.vec[31] = pack_f32_bits(
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0x7F80_0002, // sNaN
            (-f32::MAX).to_bits(),
        );
        // Sentinel values in destinations to confirm all 128 bits are overwritten
        for r in [10, 11, 12, 13, 14, 15, 30] {
            init.vec[r] = u128::MAX;
        }

        let blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + (ops.len() as u64) * 4,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&blk).is_some());
        let ((ri, ci, _), (rj, cj, _)) = run_both(vec![blk], &[], &init, 1000);
        assert_eq!(ri, rj);
        for v in 0..32 {
            assert_eq!(
                ci.vec[v], cj.vec[v],
                "vec[{v}] mismatch: interp={:#034x}, jit={:#034x}",
                ci.vec[v], cj.vec[v]
            );
        }
        assert_eq!(ci.retired, cj.retired);

        // Verify that Fcvtl with Width::W16 stays rejected (not miscompiled as f32->f64).
        let w16_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 4,
            guest_insns: 1,
            ops: vec![WireOp::VecOp {
                kind: VecOpKind::Fcvtl,
                dst: fp_reg(0),
                lhs: fp_reg(1),
                rhs: ZERO_REG,
                elem: Width::W16,
                is_128: false,
                imm: 0,
                index: 0,
            }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        assert!(imp::compile_block(&w16_blk).is_none());
    }

    #[test]
    fn persistent_l0_tlb_cross_block_perm_epoch_stub_and_cross_page() {
        use std::sync::atomic::AtomicU64;

        let shared = imp::SharedJitCache::new();
        let ro_page = 0x0050_0000u64;
        let rw_page1 = 0x0050_1000u64;
        let rw_page2 = 0x0050_2000u64;
        let stub_pc = 0x0060_0000u64;
        let tls_stub_pc = 0x0060_0010u64;
        let b0 = BASE;
        let b1 = BASE + 0x100;
        let b2 = BASE + 0x200;
        let b3 = BASE + 0x300;
        let b4 = BASE + 0x400;
        let b5 = BASE + 0x500;
        let b6 = BASE + 0x600;
        let b7 = BASE + 0x700;

        let mem = GuestMemory::new();
        mem.map_region(ro_page, 0x1000, Perm::RW).unwrap();
        mem.map_region(rw_page1, 0x2000, Perm::RW).unwrap();
        mem.write_u64(ro_page, 0xCAFE_BABE_1234_5678).unwrap();
        mem.write_u64(ro_page + 8, 0x0102_0304_0506_0708).unwrap();
        mem.set_perm(ro_page, 0x1000, Perm::READ).unwrap();
        mem.write_u64(rw_page1, 41).unwrap();
        mem.write_u64(rw_page2 - 4, 0xAABB_CCDD_EEFF_0011).unwrap();

        // 1. Chained-block persistence + RO hit -> RW miss on write to RO page.
        let blocks_ro_then_wr = vec![
            IrBlock {
                start_pc: b0,
                end_pc: b0 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::Load {
                        dst: 4,
                        addr: 1, // rw_page1
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::AddImm {
                        dst: 4,
                        lhs: 4,
                        imm: 1,
                        is_64: true,
                    },
                ],
                term: BlockTerm::Jump(b1),
                fault_sites: None,
            },
            IrBlock {
                start_pc: b1,
                end_pc: b1 + 4,
                guest_insns: 1,
                ops: vec![WireOp::Store {
                    src: 4,
                    addr: 1, // same rw_page1 (persistent L0 hit)
                    offset: 0,
                    width: Width::W64,
                }],
                term: BlockTerm::Jump(b2),
                fault_sites: None,
            },
            IrBlock {
                start_pc: b2,
                end_pc: b2 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::Load {
                        dst: 5,
                        addr: 2, // ro_page (populates L0 with RO perm)
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 6,
                        dst2: 7,
                        addr: 2, // same ro_page (persistent L0 RO hit)
                        offset: 0,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Jump(b3),
                fault_sites: None,
            },
            IrBlock {
                start_pc: b3,
                end_pc: b3 + 4,
                guest_insns: 1,
                ops: vec![WireOp::Store {
                    src: 4,
                    addr: 2, // ro_page -> MUST miss L0 write check & fault!
                    offset: 0,
                    width: Width::W64,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];
        for blk in &blocks_ro_then_wr {
            assert!(shared.get_or_compile(blk).is_some());
        }
        let mut tlb = imp::JitTlbState::new();
        let mut cpu = IrCpuState::new();
        cpu.pc = b0;
        cpu.gpr[1] = rw_page1;
        cpu.gpr[2] = ro_page;
        cpu.gpr[30] = RET_PC;
        let entry = shared.get_or_compile(&blocks_ro_then_wr[0]).unwrap();
        let out = imp::run_jit_from(&shared, &mut tlb, entry, &mut cpu, &mem, RET_PC, (0, 0), 10_000, None);
        assert_eq!(out.exit_code, JIT_EXIT_FAULT);
        assert!(out.fault_is_write);
        assert_eq!(out.fault_addr, ro_page);
        assert_eq!(cpu.gpr[4], 42);
        assert_eq!(cpu.gpr[5], 0xCAFE_BABE_1234_5678);
        assert_eq!(cpu.gpr[6], 0xCAFE_BABE_1234_5678);
        assert_eq!(cpu.gpr[7], 0x0102_0304_0506_0708);
        assert_eq!(mem.read_u64(rw_page1).unwrap(), 42);

        // 2. Cross-page fallback followed by same-page load/store in chained blocks.
        let blocks_cross = vec![
            IrBlock {
                start_pc: b4,
                end_pc: b4 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::Load {
                        dst: 8,
                        addr: 1, // rw_page1 (warms L0)
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Load {
                        dst: 9,
                        addr: 3, // rw_page2 - 4 (cross-page fallback -> invalidates L0)
                        offset: 0,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Jump(b5),
                fault_sites: None,
            },
            IrBlock {
                start_pc: b5,
                end_pc: b5 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::Store {
                        src: 9,
                        addr: 3, // cross-page write fallback
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Load {
                        dst: 10,
                        addr: 1, // re-populates L0 after invalidation
                        offset: 0,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];
        for blk in &blocks_cross {
            assert!(shared.get_or_compile(blk).is_some());
        }
        let mut cpu2 = IrCpuState::new();
        cpu2.pc = b4;
        cpu2.gpr[1] = rw_page1;
        cpu2.gpr[3] = rw_page2 - 4;
        cpu2.gpr[30] = RET_PC;
        let e4 = shared.get_or_compile(&blocks_cross[0]).unwrap();
        let out2 = imp::run_jit_from(&shared, &mut tlb, e4, &mut cpu2, &mem, RET_PC, (0, 0), 10_000, None);
        assert_eq!(out2.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(cpu2.pc, RET_PC);
        assert_eq!(cpu2.gpr[8], 42);
        assert_eq!(cpu2.gpr[9], 0xAABB_CCDD_EEFF_0011);
        assert_eq!(cpu2.gpr[10], 42);

        // 3. mprotect / epoch invalidation between trampoline runs: RW -> READ must fault on write.
        mem.set_perm(rw_page1, 0x1000, Perm::READ).unwrap();
        let mut cpu3 = IrCpuState::new();
        cpu3.pc = b1;
        cpu3.gpr[1] = rw_page1;
        cpu3.gpr[4] = 999;
        cpu3.gpr[30] = RET_PC;
        let e1 = shared.get_or_compile(&blocks_ro_then_wr[1]).unwrap();
        let out3 = imp::run_jit_from(&shared, &mut tlb, e1, &mut cpu3, &mem, RET_PC, (0, 0), 10_000, None);
        assert_eq!(out3.exit_code, JIT_EXIT_FAULT);
        assert!(out3.fault_is_write);
        assert_eq!(mem.read_u64(rw_page1).unwrap(), 42);
        mem.set_perm(rw_page1, 0x1000, Perm::RW).unwrap();

        // 4. Pure leaf TLS stub keeps L0 live; non-leaf FastHostStub invalidates L0 mid-trampoline
        //    so a subsequent store to a downgraded RO page MUST miss L0/L1 and fault!
        unsafe extern "C" fn stub_downgrade_perm(
            _kind: u32,
            frame: *mut imp::JitCpuFrame,
        ) -> u32 {
            let f = &mut *frame;
            let mem = &*(f.mem_ctx as *const GuestMemory);
            let tlb = &mut *(f.tlb_state_ptr as *mut imp::JitTlbState);
            let page = f.gpr[1] & !0xFFF;
            mem.set_perm(page, 0x1000, Perm::READ).unwrap();
            tlb.sync_epoch(mem);
            1
        }
        assert!(shared.install_host_fast_stub(stub_pc, 77, stub_downgrade_perm));
        assert!(shared.install_pthread_getspecific_stub(tls_stub_pc));

        let b6_leaf = b6;
        let b7_leaf = b7;
        let blk_leaf_0 = IrBlock {
            start_pc: b6_leaf,
            end_pc: b6_leaf + 4,
            guest_insns: 1,
            ops: vec![WireOp::Load {
                dst: 11,
                addr: 1, // warms L0 with RW for rw_page1
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::CallDirect {
                target: tls_stub_pc, // pure leaf TLS stub (keeps L0 live)
                ret_pc: b7_leaf,
                link_reg: 30,
            },
            fault_sites: None,
        };
        let blk_leaf_1 = IrBlock {
            start_pc: b7_leaf,
            end_pc: b7_leaf + 4,
            guest_insns: 1,
            ops: vec![WireOp::Store {
                src: 11,
                addr: 1, // writes rw_page1 (persistent L0 hit across leaf stub)
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::Jump(RET_PC),
            fault_sites: None,
        };
        let e_leaf = shared.get_or_compile(&blk_leaf_0).unwrap();
        assert!(shared.get_or_compile(&blk_leaf_1).is_some());

        let tls_row: [AtomicU64; 2] = [AtomicU64::new(0x1234_ABCD), AtomicU64::new(0)];
        let mem_ctx = (&mem as *const GuestMemory as *mut GuestMemory).cast();
        let mut frame = imp::JitCpuFrame::zeroed();
        frame.pc = b6_leaf;
        frame.gpr[0] = 0; // TLS key 0
        frame.gpr[1] = rw_page1;
        frame.gpr[30] = RET_PC;
        frame.tls_row_ptr = tls_row.as_ptr();
        frame.tls_inline_keys = 2;
        tlb.sync_epoch(&mem);
        let rc_leaf = shared.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e_leaf,
            RET_PC,
            (0, 0),
            10_000,
            None,
        );
        assert_eq!(rc_leaf, JIT_EXIT_DISPATCH);
        assert_eq!(frame.pc, RET_PC);
        assert_eq!(frame.gpr[0], 0x1234_ABCD);
        assert_eq!(frame.gpr[11], 42);

        // Now call the non-leaf FastHostStub that downgrades rw_page1 RW -> READ and syncs epoch.
        let b6_host = BASE + 0x800;
        let b7_host = BASE + 0x900;
        let blk_host_0 = IrBlock {
            start_pc: b6_host,
            end_pc: b6_host + 4,
            guest_insns: 1,
            ops: vec![WireOp::Load {
                dst: 11,
                addr: 1, // warms L0 with RW for rw_page1
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::CallDirect {
                target: stub_pc,
                ret_pc: b7_host,
                link_reg: 30,
            },
            fault_sites: None,
        };
        let blk_host_1 = IrBlock {
            start_pc: b7_host,
            end_pc: b7_host + 4,
            guest_insns: 1,
            ops: vec![WireOp::Store {
                src: 12,
                addr: 1, // MUST miss invalidated L0, miss cleared L1, and fault!
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::Jump(RET_PC),
            fault_sites: None,
        };
        let e_host = shared.get_or_compile(&blk_host_0).unwrap();
        assert!(shared.get_or_compile(&blk_host_1).is_some());
        frame.pc = b6_host;
        frame.gpr[1] = rw_page1;
        frame.gpr[12] = 0xDEAD_BEEF;
        frame.exit_code = JIT_EXIT_DISPATCH;
        frame.fault_addr = 0;
        frame.fault_is_write = 0;
        let rc_host = shared.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e_host,
            RET_PC,
            (0, 0),
            10_000,
            None,
        );
        assert_eq!(rc_host, JIT_EXIT_FAULT);
        assert_eq!(frame.fault_is_write, 1);
        assert_eq!(frame.fault_addr, rw_page1);
        assert_eq!(mem.read_u64(rw_page1).unwrap(), 42);

        // 5. Atomic CAS miss path after mid-run epoch change invalidates L0 for prior page.
        mem.set_perm(rw_page1, 0x1000, Perm::RW).unwrap();
        let b_cas_0 = BASE + 0xA00;
        let b_cas_1 = BASE + 0xB00;
        let blk_cas_0 = IrBlock {
            start_pc: b_cas_0,
            end_pc: b_cas_0 + 8,
            guest_insns: 2,
            ops: vec![
                WireOp::Load {
                    dst: 13,
                    addr: 1, // warms L0 with RW for rw_page1
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::AtomicCas {
                    dst: 14,
                    expected: 15,
                    desired: 16,
                    addr: 2, // rw_page2 (misses L1 -> tlb_fill_wr invalidates L0)
                    width: Width::W64,
                },
            ],
            term: BlockTerm::Jump(b_cas_1),
            fault_sites: None,
        };
        let blk_cas_1 = IrBlock {
            start_pc: b_cas_1,
            end_pc: b_cas_1 + 4,
            guest_insns: 1,
            ops: vec![WireOp::Store {
                src: 16,
                addr: 1, // re-populates L0 cleanly for rw_page1
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let e_cas = shared.get_or_compile(&blk_cas_0).unwrap();
        assert!(shared.get_or_compile(&blk_cas_1).is_some());
        mem.write_u64(rw_page2, 7).unwrap();
        let mut cpu_cas = IrCpuState::new();
        cpu_cas.pc = b_cas_0;
        cpu_cas.gpr[1] = rw_page1;
        cpu_cas.gpr[2] = rw_page2;
        cpu_cas.gpr[15] = 7;
        cpu_cas.gpr[16] = 99;
        cpu_cas.gpr[30] = RET_PC;
        let out_cas = imp::run_jit_from(&shared, &mut tlb, e_cas, &mut cpu_cas, &mem, RET_PC, (0, 0), 10_000, None);
        assert_eq!(out_cas.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(cpu_cas.gpr[13], 42);
        assert_eq!(cpu_cas.gpr[14], 7);
        assert_eq!(mem.read_u64(rw_page2).unwrap(), 99);
        assert_eq!(mem.read_u64(rw_page1).unwrap(), 99);
    }

    #[test]
    fn dynamic_exit_blr_x30_and_zero_reg_equivalence() {
        let callee = BASE + 0x100;
        let after = BASE + 0x200;
        let blocks = vec![
            IrBlock {
                start_pc: BASE,
                end_pc: BASE + 4,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::CallIndirect {
                    reg: 30, // BLR X30: target == link_reg
                    ret_pc: after,
                    link_reg: 30,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: callee,
                end_pc: callee + 4,
                guest_insns: 1,
                ops: vec![WireOp::AddImm {
                    dst: 0,
                    lhs: 0,
                    imm: 7,
                    is_64: true,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
            IrBlock {
                start_pc: after,
                end_pc: after + 4,
                guest_insns: 1,
                ops: vec![WireOp::AddImm {
                    dst: 0,
                    lhs: 0,
                    imm: 100,
                    is_64: true,
                }],
                term: BlockTerm::Return(ZERO_REG), // normalizes XZR -> 0 without treating as SP
                fault_sites: None,
            },
        ];
        let mut init = IrCpuState::new();
        init.pc = BASE;
        init.gpr[0] = 5;
        init.gpr[30] = callee;
        let ((ri, ci, _), (rj, cj, _)) = run_both(blocks, &[], &init, 1000);
        assert_eq!(ri, rj);
        assert_eq!(ci.gpr[0], 112);
        assert_eq!(cj.gpr[0], 112);
        assert_eq!(ci.pc, 0);
        assert_eq!(cj.pc, 0);
        assert_eq!(ci.retired, cj.retired);
    }

    #[test]
    fn global_pinned_regs_cross_block_and_fault_equivalence() {
        // Exercises globally pinned guest registers (gpr[0..=4] in X4..X8, LR=30 in X26,
        // SP=31 in X21) across multi-block transitions, cross-page LoadPair/StorePair,
        // helper slow-path save/reload, and RO permission fault enforcement.
        const STK_PAGE: u64 = 0x0040_0000;
        const DATA_PAGE: u64 = 0x0050_0000;
        const RO_PAGE: u64 = 0x0060_0000;

        let b0 = BASE;
        let b1 = BASE + 0x100;
        let blocks = vec![
            IrBlock {
                start_pc: b0,
                end_pc: b0 + 32,
                guest_insns: 8,
                ops: vec![
                    WireOp::StorePair {
                        src1: 2,
                        src2: 3,
                        addr: 31, // stack L0 slot
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Load {
                        dst: 4,
                        addr: 1, // data L0 slot (RO page)
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 5,
                        dst2: 6,
                        addr: 31, // stack L0 slot hit!
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Add {
                        dst: 2,
                        lhs: 5,
                        rhs: 4,
                        is_64: true,
                    },
                    WireOp::Store {
                        src: 2,
                        addr: 0, // data L0 slot (RW page)
                        offset: 8,
                        width: Width::W64,
                    },
                    // Cross-page stack store/load spanning STK_PAGE + 0xFF8 .. STK_PAGE + 0x1008
                    WireOp::StorePair {
                        src1: 2,
                        src2: 6,
                        addr: 31,
                        offset: 0xFF8,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 7,
                        dst2: 8,
                        addr: 31,
                        offset: 0xFF8,
                        width: Width::W64,
                    },
                    WireOp::SubImm {
                        dst: 9,
                        lhs: 9,
                        imm: 1,
                        is_64: true,
                    },
                ],
                term: BlockTerm::BranchZero {
                    reg: 9,
                    is_64: true,
                    nonzero: true,
                    target: b0,
                    fallthrough: b1,
                },
                fault_sites: None,
            },
            IrBlock {
                start_pc: b1,
                end_pc: b1 + 8,
                guest_insns: 2,
                ops: vec![WireOp::Load {
                    dst: 10,
                    addr: 0,
                    offset: 8,
                    width: Width::W64,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];

        let mut init = IrCpuState::new();
        init.pc = b0;
        init.gpr[0] = DATA_PAGE;
        init.gpr[1] = RO_PAGE;
        init.gpr[2] = 10;
        init.gpr[3] = 25;
        init.gpr[9] = 8; // 8 iterations interleaved stack/data
        init.gpr[30] = RET_PC;
        init.gpr[31] = STK_PAGE;

        let setup_mem = [
            (STK_PAGE, 0x2000u64, Perm::RW, 0u64, 0u64),
            (DATA_PAGE, 0x1000u64, Perm::RW, 8u64, 0u64),
            (RO_PAGE, 0x1000u64, Perm::READ, 0u64, 7u64),
        ];

        let mem_i = GuestMemory::new();
        let mem_j = GuestMemory::new();
        for &(base, len, perm, off, val) in &setup_mem {
            mem_i.map_region(base, len, Perm::RW).unwrap();
            mem_j.map_region(base, len, Perm::RW).unwrap();
            if val != 0 {
                mem_i.write_u64(base + off, val).unwrap();
                mem_j.write_u64(base + off, val).unwrap();
            }
            if perm != Perm::RW {
                mem_i.set_perm(base, len, perm).unwrap();
                mem_j.set_perm(base, len, perm).unwrap();
            }
        }

        let mut ci = init.clone();
        let mut lifter_i = MapLifter {
            blocks: blocks.iter().map(|b| (b.start_pc, b.clone())).collect(),
        };
        let mut interp = IrInterpreter::new();
        let ri = interp
            .run(&mut lifter_i, &mut ci, &mem_i, RET_PC, (0, 0), 10_000)
            .unwrap();

        let mut cj = init;
        let mut lifter_j = MapLifter {
            blocks: blocks.iter().map(|b| (b.start_pc, b.clone())).collect(),
        };
        let mut jit = IrInterpreter::new();
        assert!(jit.set_jit_enabled(true));
        let rj = jit
            .run(&mut lifter_j, &mut cj, &mem_j, RET_PC, (0, 0), 10_000)
            .unwrap();

        assert_eq!(ri, rj);
        assert_eq!(ci.gpr, cj.gpr);
        assert_eq!(ci.retired, cj.retired);
        assert_eq!(cj.gpr[2], 10 + 8 * 7);
        assert_eq!(cj.gpr[7], 10 + 8 * 7);
        assert_eq!(cj.gpr[8], 25);
        assert_eq!(cj.gpr[10], 10 + 8 * 7);
        assert_eq!(
            mem_i.read_u64(STK_PAGE + 0xFF8).unwrap(),
            mem_j.read_u64(STK_PAGE + 0xFF8).unwrap()
        );
        assert_eq!(
            mem_i.read_u64(STK_PAGE + 0x1000).unwrap(),
            mem_j.read_u64(STK_PAGE + 0x1000).unwrap()
        );

        // Also verify writing through SP to an RO page faults cleanly (Stack L0 enforces WR perm!).
        let shared = SharedJitCache::new();
        let mut tlb = JitTlbState::new();
        let ro_stk_blk = IrBlock {
            start_pc: BASE + 0x300,
            end_pc: BASE + 0x308,
            guest_insns: 2,
            ops: vec![
                WireOp::Load {
                    dst: 4,
                    addr: 31, // loads RO_PAGE into X_STK_TAG with RO perm bit!
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Store {
                    src: 4,
                    addr: 31, // must fault on RO_PAGE!
                    offset: 0,
                    width: Width::W64,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let entry = shared.get_or_compile(&ro_stk_blk).unwrap();
        let mut cpu_f = IrCpuState::new();
        cpu_f.pc = ro_stk_blk.start_pc;
        cpu_f.gpr[30] = RET_PC;
        cpu_f.gpr[31] = RO_PAGE;
        let out_f = imp::run_jit_from(
            &shared,
            &mut tlb,
            entry,
            &mut cpu_f,
            &mem_j,
            RET_PC,
            (0, 0),
            1000,
            None,
        );
        assert_eq!(out_f.exit_code, JIT_EXIT_FAULT);
        assert_eq!(out_f.fault_addr, RO_PAGE);
        assert!(out_f.fault_is_write);
    }

    #[test]
    fn flat_arena_zero_nzcv_clobber_and_memory_paths() {
        use crate::ir::memory::FLAT_ARENA_SIZE;

        // 1. Codegen check: flat-arena loads/stores/pairs/atomics with live NZCV must NOT
        //    emit `MRS NZCV` or `MSR NZCV` on the inline fast path (only prologue/epilogue
        //    or out-of-line slow paths touch NZCV).
        let nzcv_mem_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 32,
            guest_insns: 8,
            ops: vec![
                WireOp::Adds {
                    dst: 0,
                    lhs: 1,
                    rhs: 2,
                    is_64: true,
                },
                WireOp::Load {
                    dst: 3,
                    addr: 19,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Store {
                    src: 3,
                    addr: 19,
                    offset: 8,
                    width: Width::W64,
                },
                WireOp::StorePair {
                    src1: 1,
                    src2: 2,
                    addr: 19,
                    offset: 16,
                    width: Width::W64,
                },
                WireOp::LoadPair {
                    dst1: 5,
                    dst2: 6,
                    addr: 19,
                    offset: 16,
                    width: Width::W64,
                },
                WireOp::AtomicCas {
                    dst: 7,
                    expected: 3,
                    desired: 1,
                    addr: 19,
                    width: Width::W64,
                },
                WireOp::Cset {
                    dst: 8,
                    cond: Cond::Eq,
                    is_64: true,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let compiled = imp::compile_block(&nzcv_mem_blk).expect("compile nzcv_mem_blk");
        // Find the first `RET` (end of fast path / start of out-of-line slow paths).
        let first_ret = compiled
            .words
            .iter()
            .position(|&w| w == 0xD65F_03C0)
            .expect("fast path ret");
        // Fast path should have at most 1 MRS (for exit flush) and 0 MSR for non-atomic loads/stores.
        // Note: `emit_atomic_prepare` has an inline slow path between `b ready` and `ready`,
        // so check a non-atomic block explicitly for zero MRS/MSR before exit!
        let pure_ld_st_blk = IrBlock {
            start_pc: BASE,
            end_pc: BASE + 20,
            guest_insns: 5,
            ops: vec![
                WireOp::Subs {
                    dst: 0,
                    lhs: 1,
                    rhs: 2,
                    is_64: true,
                },
                WireOp::Load {
                    dst: 3,
                    addr: 19,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Store {
                    src: 3,
                    addr: 19,
                    offset: 8,
                    width: Width::W64,
                },
                WireOp::Cset {
                    dst: 4,
                    cond: Cond::Eq,
                    is_64: true,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let compiled_ldst = imp::compile_block(&pure_ld_st_blk).expect("compile pure_ld_st_blk");
        let ldst_ret = compiled_ldst
            .words
            .iter()
            .position(|&w| w == 0xD65F_03C0)
            .expect("ret");
        assert_eq!(
            compiled_ldst.words[..ldst_ret]
                .iter()
                .filter(|&&w| (w & 0xFFFF_FFE0) == 0xD51B_4200)
                .count(),
            0,
            "flat-arena fast-path load/store must not emit MSR NZCV"
        );
        assert_eq!(
            compiled_ldst.words[..ldst_ret]
                .iter()
                .filter(|&&w| (w & 0xFFFF_FFE0) == 0xD53B_4200)
                .count(),
            1,
            "only the exit flush should emit MRS NZCV on the fast path"
        );
        assert!(first_ret > 0);

        // 2. End-to-end equivalence: aligned hit, unaligned/cross-page slow fallback,
        //    8B-aligned & cross-page LoadPair/StorePair, AtomicCas/Rmw, LoadExclusive/StoreExclusive,
        //    sparse fallback >= FLAT_ARENA_SIZE, ALL with live NZCV preserved!
        const ARENA_RW: u64 = 0x0040_0000;
        const ARENA_RO: u64 = 0x0041_0000;
        const SPARSE_HI: u64 = FLAT_ARENA_SIZE + 0x0010_0000;

        let setup_mem = || {
            let m = GuestMemory::new();
            m.map_region(BASE, 0x1000, Perm::RX).unwrap();
            m.map_region(ARENA_RW, 0x2000, Perm::RW).unwrap();
            m.map_region(ARENA_RO, 0x1000, Perm::RW).unwrap();
            m.map_region(SPARSE_HI, 0x2000, Perm::RW).unwrap();
            m.write_u64(ARENA_RW, 0x1122_3344_5566_7788).unwrap();
            m.write_u64(ARENA_RW + 0xFFC, 0xAABB_CCDD_EEFF_0011).unwrap();
            m.write_u64(ARENA_RO, 0xFEED_FACE_CAFE_BABE).unwrap();
            m.set_perm(ARENA_RO, 0x1000, Perm::READ).unwrap();
            m.write_u64(SPARSE_HI, 0x0102_0304_0506_0708).unwrap();
            m.write_u64(SPARSE_HI + 8, 0x1112_1314_1516_1718).unwrap();
            m.write_u64(SPARSE_HI + 0x100, 100).unwrap();
            m.write_u64(ARENA_RW + 0x100, 50).unwrap();
            m.write_u64(ARENA_RW + 0x108, 70).unwrap();
            m
        };

        let b0 = BASE;
        let b1 = BASE + 0x100;
        let blocks = vec![
            IrBlock {
                start_pc: b0,
                end_pc: b0 + 64,
                guest_insns: 16,
                ops: vec![
                    // Set NZCV (Z=1, C=1 via 42 - 42 = 0) and verify preserved across ALL mem ops!
                    WireOp::Subs {
                        dst: ZERO_REG,
                        lhs: 1,
                        rhs: 1,
                        is_64: true,
                    },
                    // Aligned flat-arena read & write
                    WireOp::Load {
                        dst: 2,
                        addr: 19,
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Store {
                        src: 2,
                        addr: 19,
                        offset: 0x20,
                        width: Width::W64,
                    },
                    // Unaligned cross-page read & write (ARENA_RW + 0xFFC)
                    WireOp::Load {
                        dst: 3,
                        addr: 19,
                        offset: 0xFFC,
                        width: Width::W64,
                    },
                    WireOp::Store {
                        src: 3,
                        addr: 19,
                        offset: 0xFF4,
                        width: Width::W64,
                    },
                    // 8B-aligned (non-16B-aligned!) StorePair & LoadPair on flat-arena fast path
                    WireOp::StorePair {
                        src1: 2,
                        src2: 3,
                        addr: 19,
                        offset: 8,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 5,
                        dst2: 6,
                        addr: 19,
                        offset: 8,
                        width: Width::W64,
                    },
                    // Cross-page StorePair & LoadPair (ARENA_RW + 0xFF8)
                    WireOp::StorePair {
                        src1: 2,
                        src2: 3,
                        addr: 19,
                        offset: 0xFF8,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 7,
                        dst2: 8,
                        addr: 19,
                        offset: 0xFF8,
                        width: Width::W64,
                    },
                    // Sparse >= FLAT_ARENA_SIZE read, write, pair, atomic CAS/RMW
                    WireOp::LoadPair {
                        dst1: 9,
                        dst2: 10,
                        addr: 20,
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::StorePair {
                        src1: 10,
                        src2: 9,
                        addr: 20,
                        offset: 16,
                        width: Width::W64,
                    },
                    // AtomicCas on flat-arena (ARENA_RW + 0x100: 50 -> 55)
                    WireOp::AddImm {
                        dst: 11,
                        lhs: 19,
                        imm: 0x100,
                        is_64: true,
                    },
                    WireOp::MovImm { dst: 12, imm: 50 },
                    WireOp::MovImm { dst: 13, imm: 55 },
                    WireOp::AtomicCas {
                        dst: 14,
                        expected: 12,
                        desired: 13,
                        addr: 11,
                        width: Width::W64,
                    },
                    // AtomicRmw on sparse >= FLAT_ARENA_SIZE (SPARSE_HI + 0x100: 100 + 23 = 123)
                    WireOp::AddImm {
                        dst: 15,
                        lhs: 20,
                        imm: 0x100,
                        is_64: true,
                    },
                    WireOp::MovImm { dst: 16, imm: 23 },
                    WireOp::AtomicRmw {
                        kind: AtomicRmwKind::Add,
                        dst: 17,
                        value: 16,
                        addr: 15,
                        width: Width::W64,
                    },
                    // Verify NZCV was NEVER clobbered by any of the above memory/atomic ops!
                    WireOp::Cset {
                        dst: 4,
                        cond: Cond::Eq,
                        is_64: true,
                    },
                ],
                term: BlockTerm::Jump(b1),
                fault_sites: None,
            },
            IrBlock {
                start_pc: b1,
                end_pc: b1 + 24,
                guest_insns: 6,
                ops: vec![
                    // LoadExclusive + StoreExclusive on flat-arena (ARENA_RW + 0x108: 70 -> 77)
                    WireOp::AddImm {
                        dst: 11,
                        lhs: 19,
                        imm: 0x108,
                        is_64: true,
                    },
                    WireOp::LoadExclusive {
                        dst: 12,
                        addr: 11,
                        width: Width::W64,
                    },
                    WireOp::AddImm {
                        dst: 13,
                        lhs: 12,
                        imm: 7,
                        is_64: true,
                    },
                    WireOp::StoreExclusive {
                        status: 18,
                        src: 13,
                        addr: 11,
                        width: Width::W64,
                    },
                    // Verify NZCV still preserved across LoadExclusive/StoreExclusive!
                    WireOp::Cset {
                        dst: 0,
                        cond: Cond::Eq,
                        is_64: true,
                    },
                ],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];

        let mut init = IrCpuState::new();
        init.pc = b0;
        init.gpr[1] = 42;
        init.gpr[19] = ARENA_RW;
        init.gpr[20] = SPARSE_HI;
        init.gpr[30] = RET_PC;

        let mi = setup_mem();
        let mut ci = init.clone();
        let mut li = MapLifter::new(blocks.clone());
        let mut interp = IrInterpreter::new();
        let ri = interp.run(&mut li, &mut ci, &mi, RET_PC, (0, 0), 10_000).unwrap();

        let mj = setup_mem();
        let mut cj = init;
        let mut lj = MapLifter::new(blocks);
        let mut jit = IrInterpreter::new();
        assert!(jit.set_jit_enabled(true));
        let rj = jit.run(&mut lj, &mut cj, &mj, RET_PC, (0, 0), 10_000).unwrap();

        assert_eq!(ri, rj);
        assert_eq!(ci.gpr, cj.gpr);
        assert_eq!(ci.nzcv, cj.nzcv);
        assert_eq!(ci.retired, cj.retired);
        assert_eq!(cj.gpr[4], 1, "NZCV must survive flat-arena/slow/sparse/atomic ops");
        assert_eq!(cj.gpr[0], 1, "NZCV must survive LoadExclusive/StoreExclusive");
        assert_eq!(cj.gpr[5], 0x1122_3344_5566_7788);
        assert_eq!(cj.gpr[6], 0xAABB_CCDD_EEFF_0011);
        assert_eq!(cj.gpr[7], 0x1122_3344_5566_7788);
        assert_eq!(cj.gpr[8], 0xAABB_CCDD_EEFF_0011);
        assert_eq!(cj.gpr[14], 50);
        assert_eq!(cj.gpr[17], 100);
        assert_eq!(cj.gpr[18], 0);
        assert_eq!(mj.read_u64(ARENA_RW + 0x100).unwrap(), 55);
        assert_eq!(mj.read_u64(ARENA_RW + 0x108).unwrap(), 77);
        assert_eq!(mj.read_u64(SPARSE_HI + 16).unwrap(), 0x1112_1314_1516_1718);
        assert_eq!(mj.read_u64(SPARSE_HI + 24).unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(mj.read_u64(SPARSE_HI + 0x100).unwrap(), 123);

        // 3. RO write fault, unmapped fault, and mprotect RW -> RO -> RW transition!
        let shared = SharedJitCache::new();
        let mut tlb = JitTlbState::new();
        let wr_blk = IrBlock {
            start_pc: BASE + 0x200,
            end_pc: BASE + 0x208,
            guest_insns: 2,
            ops: vec![
                WireOp::Subs {
                    dst: ZERO_REG,
                    lhs: 1,
                    rhs: 1,
                    is_64: true,
                },
                WireOp::Store {
                    src: 2,
                    addr: 19,
                    offset: 0,
                    width: Width::W64,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let rd_blk = IrBlock {
            start_pc: BASE + 0x210,
            end_pc: BASE + 0x214,
            guest_insns: 1,
            ops: vec![WireOp::Load {
                dst: 3,
                addr: 19,
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let e_wr = shared.get_or_compile(&wr_blk).unwrap();
        let e_rd = shared.get_or_compile(&rd_blk).unwrap();

        // RW -> write succeeds
        let mut c = IrCpuState::new();
        c.pc = wr_blk.start_pc;
        c.gpr[1] = 7;
        c.gpr[2] = 0xDEAD_C0DE;
        c.gpr[19] = ARENA_RW;
        c.gpr[30] = RET_PC;
        let out_rw = imp::run_jit_from(&shared, &mut tlb, e_wr, &mut c, &mj, RET_PC, (0, 0), 100, None);
        assert_eq!(out_rw.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(mj.read_u64(ARENA_RW).unwrap(), 0xDEAD_C0DE);

        // mprotect RW -> RO: write MUST fault and preserve live NZCV (Z=1, C=1 -> 0x6000_0000)!
        mj.set_perm(ARENA_RW, 0x1000, Perm::READ).unwrap();
        c.pc = wr_blk.start_pc;
        c.gpr[2] = 0xBAD0_BAD0;
        c.nzcv = 0;
        let out_ro = imp::run_jit_from(&shared, &mut tlb, e_wr, &mut c, &mj, RET_PC, (0, 0), 100, None);
        assert_eq!(out_ro.exit_code, JIT_EXIT_FAULT);
        assert!(out_ro.fault_is_write);
        assert_eq!(out_ro.fault_addr, ARENA_RW);
        assert_eq!(c.nzcv & 0xF000_0000, 0x6000_0000, "live NZCV must be preserved on RO fault");
        assert_eq!(mj.read_u64(ARENA_RW).unwrap(), 0xDEAD_C0DE);

        // mprotect RO -> RW: write succeeds again!
        mj.set_perm(ARENA_RW, 0x1000, Perm::RW).unwrap();
        c.pc = wr_blk.start_pc;
        c.gpr[2] = 0x1337_CAFE;
        let out_rw2 = imp::run_jit_from(&shared, &mut tlb, e_wr, &mut c, &mj, RET_PC, (0, 0), 100, None);
        assert_eq!(out_rw2.exit_code, JIT_EXIT_DISPATCH);
        assert_eq!(mj.read_u64(ARENA_RW).unwrap(), 0x1337_CAFE);

        // Unmapped address fault on read!
        c.pc = rd_blk.start_pc;
        c.gpr[19] = 0x0055_0000;
        let out_unmap = imp::run_jit_from(&shared, &mut tlb, e_rd, &mut c, &mj, RET_PC, (0, 0), 100, None);
        assert_eq!(out_unmap.exit_code, JIT_EXIT_FAULT);
        assert!(!out_unmap.fault_is_write);
        assert_eq!(out_unmap.fault_addr, 0x0055_0000);
    }

    #[test]
    fn global_pinned_x19_x20_preservation_across_calls_stubs_and_faults() {
        use std::sync::atomic::AtomicU64;

        const RW_PAGE: u64 = 0x0044_0000;
        const RO_PAGE: u64 = 0x0045_0000;
        const STUB_RW_X19_X20: u64 = 0x0062_0000;
        const TLS_GET_STUB: u64 = 0x0062_0010;

        unsafe extern "C" fn stub_check_and_bump_x19_x20(
            _kind: u32,
            frame: *mut imp::JitCpuFrame,
        ) -> u32 {
            let f = &mut *frame;
            // Verify host stub sees live pinned gpr[19] and gpr[20] flushed to frame.
            assert_eq!(f.gpr[19], RW_PAGE);
            assert_eq!(f.gpr[20], 0x2000_0000_0000_0020);
            // Mutate gpr[20] inside host stub to prove JIT reloads it after callback!
            f.gpr[20] = f.gpr[20].wrapping_add(0x100);
            f.gpr[0] = 0x55AA;
            1
        }

        let mem = GuestMemory::new();
        mem.map_region(BASE, 0x1000, Perm::RX).unwrap();
        mem.map_region(RW_PAGE, 0x2000, Perm::RW).unwrap();
        mem.map_region(RO_PAGE, 0x1000, Perm::RW).unwrap();
        mem.write_u64(RW_PAGE + 0xFFC, 0x1234_5678_9ABC_DEF0).unwrap();
        mem.set_perm(RO_PAGE, 0x1000, Perm::READ).unwrap();

        let shared = imp::SharedJitCache::new();
        assert!(shared.install_host_fast_stub(STUB_RW_X19_X20, 1, stub_check_and_bump_x19_x20));
        assert!(shared.install_pthread_getspecific_stub(TLS_GET_STUB));

        let b0 = BASE;
        let b1 = BASE + 0x100;
        let b2 = BASE + 0x200;
        let b3 = BASE + 0x300;
        let b_fault = BASE + 0x400;

        let blocks = vec![
            // b0: cross-page slow helper read (must preserve x19/x20 across C-ABI helper!),
            // then CallDirect into FastHostStub (checks & mutates x20).
            IrBlock {
                start_pc: b0,
                end_pc: b0 + 8,
                guest_insns: 2,
                ops: vec![WireOp::Load {
                    dst: 5,
                    addr: 19,
                    offset: 0xFFC, // cross-page slow helper!
                    width: Width::W64,
                }],
                term: BlockTerm::CallDirect {
                    target: STUB_RW_X19_X20,
                    ret_pc: b1,
                    link_reg: 30,
                },
                fault_sites: None,
            },
            // b1: record x0 from host stub, call leaf TLS stub (must preserve x19/x20).
            IrBlock {
                start_pc: b1,
                end_pc: b1 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::MovReg {
                        dst: 6,
                        src: 0,
                        is_64: true,
                    },
                    WireOp::MovImm { dst: 0, imm: 1 }, // TLS key 1
                ],
                term: BlockTerm::CallDirect {
                    target: TLS_GET_STUB,
                    ret_pc: b2,
                    link_reg: 30,
                },
                fault_sites: None,
            },
            // b2: CallIndirect into b3 using x19 & x20, return via x29.
            IrBlock {
                start_pc: b2,
                end_pc: b2 + 8,
                guest_insns: 2,
                ops: vec![
                    WireOp::MovReg {
                        dst: 7,
                        src: 0,
                        is_64: true,
                    },
                    WireOp::MovImm { dst: 8, imm: b3 },
                ],
                term: BlockTerm::CallIndirect {
                    reg: 8,
                    ret_pc: RET_PC,
                    link_reg: 30,
                },
                fault_sites: None,
            },
            // b3: add x19 + x20 -> x1, mutate x19 & x20, return via LR (RET_PC).
            IrBlock {
                start_pc: b3,
                end_pc: b3 + 12,
                guest_insns: 3,
                ops: vec![
                    WireOp::Add {
                        dst: 1,
                        lhs: 19,
                        rhs: 20,
                        is_64: true,
                    },
                    WireOp::AddImm {
                        dst: 19,
                        lhs: 19,
                        imm: 0x10,
                        is_64: true,
                    },
                    WireOp::AddImm {
                        dst: 20,
                        lhs: 20,
                        imm: 0x20,
                        is_64: true,
                    },
                ],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
            // b_fault: mutate x19 & x20, then fault on RO write -> trampoline must store
            // updated pinned x19/x20 back into frame!
            IrBlock {
                start_pc: b_fault,
                end_pc: b_fault + 12,
                guest_insns: 3,
                ops: vec![
                    WireOp::AddImm {
                        dst: 19,
                        lhs: 19,
                        imm: 1,
                        is_64: true,
                    },
                    WireOp::AddImm {
                        dst: 20,
                        lhs: 20,
                        imm: 2,
                        is_64: true,
                    },
                    WireOp::Store {
                        src: 20,
                        addr: 2, // RO_PAGE
                        offset: 0,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        ];
        for blk in &blocks {
            assert!(shared.get_or_compile(blk).is_some());
        }
        let e0 = shared.get_or_compile(&blocks[0]).unwrap();
        let ef = shared.get_or_compile(&blocks[4]).unwrap();

        let tls_row: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0x7777_8888_9999_AAAA)];
        let mut tlb = imp::JitTlbState::new();
        let (fmem, fperm, fsz) = mem.flat_arena_ptrs();
        let mem_ctx = (&mem as *const GuestMemory as *mut GuestMemory).cast();

        let mut frame = imp::JitCpuFrame::zeroed();
        frame.pc = b0;
        frame.gpr[19] = RW_PAGE;
        frame.gpr[20] = 0x2000_0000_0000_0020;
        frame.gpr[30] = RET_PC;
        frame.tls_row_ptr = tls_row.as_ptr();
        frame.tls_inline_keys = 2;
        frame.flat_mem_base = fmem;
        frame.flat_perm_base = fperm;
        frame.flat_arena_size = fsz;

        let rc = shared.run_jit_frame_custom(
            &mut frame,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e0,
            RET_PC,
            (0, 0),
            10_000,
            None,
        );
        assert_eq!(rc, JIT_EXIT_DISPATCH);
        assert_eq!(frame.pc, RET_PC);
        assert_eq!(frame.gpr[5], 0x1234_5678_9ABC_DEF0);
        assert_eq!(frame.gpr[6], 0x55AA);
        assert_eq!(frame.gpr[7], 0x7777_8888_9999_AAAA);
        assert_eq!(frame.gpr[1], RW_PAGE + 0x2000_0000_0000_0120);
        assert_eq!(frame.gpr[19], RW_PAGE + 0x10);
        assert_eq!(frame.gpr[20], 0x2000_0000_0000_0140);

        // Fault path must flush updated pinned x19 and x20 back to JitCpuFrame!
        let mut cpu_f = IrCpuState::new();
        cpu_f.pc = b_fault;
        cpu_f.gpr[2] = RO_PAGE;
        cpu_f.gpr[19] = 0x1111_2222_3333_4444;
        cpu_f.gpr[20] = 0x5555_6666_7777_8888;
        cpu_f.gpr[30] = RET_PC;
        let out_f = imp::run_jit_from(&shared, &mut tlb, ef, &mut cpu_f, &mem, RET_PC, (0, 0), 100, None);
        assert_eq!(out_f.exit_code, JIT_EXIT_FAULT);
        assert!(out_f.fault_is_write);
        assert_eq!(out_f.fault_addr, RO_PAGE);
        assert_eq!(cpu_f.gpr[19], 0x1111_2222_3333_4445);
        assert_eq!(cpu_f.gpr[20], 0x5555_6666_7777_888A);
    }

    #[test]
    fn jit_flat_arena_nonzero_guest_base_fast_path_and_mismatch_safety() {
        use crate::ir::memory::{FlatArena, FLAT_ARENA_SIZE, PROT_R, PROT_W};

        extern "C" fn fail_read_slow(
            _: *mut std::ffi::c_void,
            _: u64,
            _: u32,
            _: u32,
            _: *mut u64,
        ) -> i32 {
            0
        }
        extern "C" fn fail_write_slow(_: *mut std::ffi::c_void, _: u64, _: u32, _: u64) -> i32 {
            0
        }
        extern "C" fn fail_read128_slow(
            _: *mut std::ffi::c_void,
            _: u64,
            _: *mut u128,
        ) -> i32 {
            0
        }
        extern "C" fn fail_write128_slow(
            _: *mut std::ffi::c_void,
            _: u64,
            _: u64,
            _: u64,
        ) -> i32 {
            0
        }
        extern "C" fn fail_tlb_fill(
            _: *mut std::ffi::c_void,
            _: *mut std::ffi::c_void,
            _: u64,
        ) -> i32 {
            0
        }
        static FAIL_HELPERS: JitHelpers = JitHelpers {
            mem_read_slow: fail_read_slow,
            mem_write_slow: fail_write_slow,
            mem_read_u128_slow: fail_read128_slow,
            mem_write_u128_slow: fail_write128_slow,
            tlb_fill_rd: fail_tlb_fill,
            tlb_fill_wr: fail_tlb_fill,
        };

        // Verify zero extra instructions when flat_guest_base == 0 vs 1 EOR at 0x1_0000_0000.
        let probe_blk = IrBlock {
            start_pc: 0x1_8000_0000,
            end_pc: 0x1_8000_0008,
            guest_insns: 2,
            ops: vec![
                WireOp::Load {
                    dst: 1,
                    addr: 0,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::Store {
                    src: 1,
                    addr: 0,
                    offset: 8,
                    width: Width::W64,
                },
            ],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };
        let c0 = imp::compile_block_with_base(&probe_blk, 0).expect("compile base=0");
        let c1 = imp::compile_block_with_base(&probe_blk, 0x1_0000_0000).expect("compile base=4G");
        // Both Load and Store emit 1 extra EOR on fast path + 1 EOR on slow path = +4 words total.
        assert_eq!(c1.words.len(), c0.words.len() + 4);
        assert!(
            !c0.words.iter().any(|&w| (w & 0xFFFF_FC00) == 0xD260_0000),
            "ARM64 guest_base=0 must emit ZERO EOR #0x1_0000_0000 instructions"
        );

        for gbase in [0x1_0000_0000u64, 0x1_4000_0000u64] {
            let arena = FlatArena::with_guest_base(gbase).unwrap();
            let rw = gbase + 0x1000;
            let ro = gbase + 0x2000;
            arena.commit_pages(rw, 0x1000, PROT_R | PROT_W).unwrap();
            arena.commit_pages(ro, 0x1000, PROT_R).unwrap();
            arena
                .write_bytes_force(ro, &0xFEED_FACE_CAFE_BABEu64.to_le_bytes())
                .unwrap();

            let shared = SharedJitCache::with_flat_guest_base(gbase);
            assert_eq!(shared.flat_guest_base(), gbase);
            let pc_ok = gbase + 0x4000;
            let pc_fault = gbase + 0x5000;
            let blk_ok = IrBlock {
                start_pc: pc_ok,
                end_pc: pc_ok + 32,
                guest_insns: 8,
                ops: vec![
                    WireOp::Store {
                        src: 1,
                        addr: 0,
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::Load {
                        dst: 2,
                        addr: 0,
                        offset: 0,
                        width: Width::W64,
                    },
                    WireOp::StorePair {
                        src1: 1,
                        src2: 2,
                        addr: 0,
                        offset: 16,
                        width: Width::W64,
                    },
                    WireOp::LoadPair {
                        dst1: 3,
                        dst2: 4,
                        addr: 0,
                        offset: 16,
                        width: Width::W64,
                    },
                    WireOp::AtomicRmw {
                        kind: AtomicRmwKind::Add,
                        dst: 5,
                        value: 6,
                        addr: 0,
                        width: Width::W64,
                    },
                    WireOp::Load {
                        dst: 7,
                        addr: 8, // RO page
                        offset: 0,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            let blk_fault = IrBlock {
                start_pc: pc_fault,
                end_pc: pc_fault + 4,
                guest_insns: 1,
                ops: vec![WireOp::Store {
                    src: 1,
                    addr: 0,
                    offset: 0,
                    width: Width::W64,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            };
            let e_ok = shared.get_or_compile(&blk_ok).unwrap();
            let e_fault = shared.get_or_compile(&blk_fault).unwrap();

            let mut tlb = imp::JitTlbState::new();
            let (fmem, fperm, fsz) = arena.flat_arena_ptrs();
            let mut frame = imp::JitCpuFrame::zeroed();
            frame.pc = pc_ok;
            frame.gpr[0] = rw;
            frame.gpr[1] = 0x1234_5678_9ABC_DEF0;
            frame.gpr[6] = 0x10;
            frame.gpr[8] = ro;
            frame.gpr[30] = RET_PC;
            frame.flat_mem_base = fmem;
            frame.flat_perm_base = fperm;
            frame.flat_arena_size = fsz;
            frame.flat_guest_base = gbase;

            // FAIL_HELPERS returns 0 on every slow call -> proves 100% inline FlatArena hit!
            let rc = shared.run_jit_frame_custom(
                &mut frame,
                tlb.slots.as_mut_ptr(),
                (&mut tlb as *mut imp::JitTlbState).cast(),
                &FAIL_HELPERS,
                std::ptr::null_mut(),
                e_ok,
                RET_PC,
                (0, 0),
                1000,
                None,
            );
            assert_eq!(rc, JIT_EXIT_DISPATCH);
            assert_eq!(frame.pc, RET_PC);
            assert_eq!(frame.gpr[2], 0x1234_5678_9ABC_DEF0);
            assert_eq!(frame.gpr[3], 0x1234_5678_9ABC_DEF0);
            assert_eq!(frame.gpr[4], 0x1234_5678_9ABC_DEF0);
            assert_eq!(frame.gpr[5], 0x1234_5678_9ABC_DEF0);
            assert_eq!(frame.gpr[7], 0xFEED_FACE_CAFE_BABE);
            let mut chk = [0u8; 8];
            arena.read_bytes(rw, &mut chk).unwrap();
            assert_eq!(u64::from_le_bytes(chk), 0x1234_5678_9ABC_DF00);

            // RO write, below-base write, above-end write, and mismatched guest_base MUST fault!
            for (bad_addr, frame_base) in [
                (ro, gbase),
                (gbase - 8, gbase),
                (gbase + FLAT_ARENA_SIZE, gbase),
                (rw, 0), // mismatched flat_guest_base disables flat fast path!
            ] {
                let mut ff = imp::JitCpuFrame::zeroed();
                ff.pc = pc_fault;
                ff.gpr[0] = bad_addr;
                ff.gpr[1] = 0xAA;
                ff.gpr[30] = RET_PC;
                ff.flat_mem_base = fmem;
                ff.flat_perm_base = fperm;
                ff.flat_arena_size = fsz;
                ff.flat_guest_base = frame_base;
                let frc = shared.run_jit_frame_custom(
                    &mut ff,
                    tlb.slots.as_mut_ptr(),
                    (&mut tlb as *mut imp::JitTlbState).cast(),
                    &FAIL_HELPERS,
                    std::ptr::null_mut(),
                    e_fault,
                    RET_PC,
                    (0, 0),
                    100,
                    None,
                );
                assert_eq!(
                    frc, JIT_EXIT_FAULT,
                    "expected fault for addr={bad_addr:#x} frame_base={frame_base:#x}"
                );
                assert_eq!(ff.fault_addr, bad_addr);
            }
        }
    }

    #[test]
    fn jit_slim_bcl_hle_stub_and_direct_fallback_chaining() {
        use crate::ir::bcl_hle::{
            bcl_hle_jit_trampoline, BclHleEntry, BclHleKind, BclHleStats, BclLayout,
        };

        let mem = GuestMemory::new();
        mem.map_region(BASE, 0x2000, Perm::RX).unwrap();
        mem.map_region(DATA, 0x2000, Perm::RW).unwrap();

        let layout = BclLayout::il2cpp_64();
        let write_str = |addr: u64, s: &str| {
            let units: Vec<u16> = s.encode_utf16().collect();
            mem.write_u32(addr + layout.string_len_off as u64, units.len() as u32)
                .unwrap();
            for (i, &u) in units.iter().enumerate() {
                mem.write_u16(addr + layout.string_chars_off as u64 + (i as u64) * 2, u)
                    .unwrap();
            }
        };
        let s1 = DATA + 0x40;
        let s2 = DATA + 0x100;
        write_str(s1, "Hello");
        write_str(s2, "Hello");

        let b_caller = BASE;
        let b_after = BASE + 0x40;
        let b_callee = BASE + 0x80;

        let caller_blk = IrBlock {
            start_pc: b_caller,
            end_pc: b_caller + 16,
            guest_insns: 4,
            ops: vec![
                // Set Z=1, C=1 in NZCV so we verify NZCV survives HLE hit & fallback.
                WireOp::Subs {
                    dst: ZERO_REG,
                    lhs: 19,
                    rhs: 19,
                    is_64: true,
                },
            ],
            term: BlockTerm::CallDirect {
                target: b_callee,
                ret_pc: b_after,
                link_reg: 30,
            },
            fault_sites: None,
        };
        let after_blk = IrBlock {
            start_pc: b_after,
            end_pc: b_after + 8,
            guest_insns: 2,
            ops: vec![WireOp::Cset {
                dst: 5,
                cond: Cond::Eq,
                is_64: true,
            }],
            term: BlockTerm::Return(29),
            fault_sites: None,
        };
        // Real guest callee block: sets x0 = 0x7777 and returns via LR (x30).
        let callee_blk = IrBlock {
            start_pc: b_callee,
            end_pc: b_callee + 8,
            guest_insns: 2,
            ops: vec![WireOp::MovImm {
                dst: 0,
                imm: 0x7777,
            }],
            term: BlockTerm::Return(30),
            fault_sites: None,
        };

        let shared = SharedJitCache::new();
        let hle_stats = Arc::new(BclHleStats::new());
        let entry = BclHleEntry::new(BclHleKind::StrEqualsOrdinal, layout);
        assert!(shared.install_bcl_hle_stub(
            b_callee,
            entry.pack(),
            Arc::clone(&hle_stats),
            bcl_hle_jit_trampoline,
        ));
        let e_caller = shared.get_or_compile(&caller_blk).unwrap();
        let _e_after = shared.get_or_compile(&after_blk).unwrap();

        let (fmem, fperm, fsz) = mem.flat_arena_ptrs();
        let mem_ctx = (&mem as *const GuestMemory as *mut GuestMemory).cast();
        let mut tlb = imp::JitTlbState::new();

        let make_frame = |a: u64, b: u64| {
            let mut f = imp::JitCpuFrame::zeroed();
            f.pc = b_caller;
            f.gpr[0] = a;
            f.gpr[1] = b;
            f.gpr[19] = 0x1111_2222_3333_4444;
            f.gpr[20] = 0x5555_6666_7777_8888;
            f.gpr[29] = RET_PC;
            f.gpr[31] = DATA + 0x1000;
            f.flat_mem_base = fmem;
            f.flat_perm_base = fperm;
            f.flat_arena_size = fsz;
            f
        };

        // 1. Handled HLE hit: chains directly to `b_after` -> `RET_PC`, preserving x19/x20/sp/NZCV!
        let mut f_hit = make_frame(s1, s2);
        let rc = shared.run_jit_frame_custom(
            &mut f_hit,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e_caller,
            RET_PC,
            (0, 0),
            1000,
            None,
        );
        assert_eq!(rc, JIT_EXIT_DISPATCH);
        assert_eq!(f_hit.pc, RET_PC);
        assert_eq!(f_hit.gpr[0], 1);
        assert_eq!(f_hit.gpr[5], 1, "NZCV must survive slim HLE hit");
        assert_eq!(f_hit.gpr[19], 0x1111_2222_3333_4444);
        assert_eq!(f_hit.gpr[20], 0x5555_6666_7777_8888);
        assert_eq!(f_hit.gpr[31], DATA + 0x1000);
        assert_eq!(hle_stats.hits(), 1);
        assert_eq!(hle_stats.fallbacks(), 0);

        // 2. First fallback (null arg0) BEFORE compiling fallback target -> JIT_EXIT_HLE_FALLBACK.
        let mut f_fb1 = make_frame(0, s2);
        let rc_fb1 = shared.run_jit_frame_custom(
            &mut f_fb1,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e_caller,
            RET_PC,
            (0, 0),
            1000,
            None,
        );
        assert_eq!(rc_fb1, JIT_EXIT_HLE_FALLBACK);
        assert_eq!(f_fb1.pc, b_callee);
        assert_eq!(f_fb1.gpr[0], 0);
        assert_eq!(f_fb1.gpr[1], s2);
        assert_eq!(f_fb1.gpr[19], 0x1111_2222_3333_4444);
        assert_eq!(f_fb1.gpr[20], 0x5555_6666_7777_8888);
        assert_eq!(hle_stats.fallbacks(), 1);

        // 3. Compile fallback target -> patches HLE stub directly to `callee_blk` (zero JIT exit on macOS!).
        assert!(shared.compile_hle_fallback_target(&callee_blk).is_some());
        let entries_before = shared.stats().entries;
        let mut f_fb2 = make_frame(0, s2);
        let rc_fb2 = shared.run_jit_frame_custom(
            &mut f_fb2,
            tlb.slots.as_mut_ptr(),
            (&mut tlb as *mut imp::JitTlbState).cast(),
            &imp::JIT_HELPERS,
            mem_ctx,
            e_caller,
            RET_PC,
            (0, 0),
            1000,
            None,
        );
        #[cfg(target_os = "macos")]
        {
            assert_eq!(rc_fb2, JIT_EXIT_DISPATCH, "fallback must chain directly to compiled callee");
            assert_eq!(f_fb2.pc, RET_PC);
            assert_eq!(f_fb2.gpr[0], 0x7777);
            assert_eq!(f_fb2.gpr[5], 1, "NZCV must survive direct HLE fallback chain");
            assert_eq!(f_fb2.gpr[19], 0x1111_2222_3333_4444);
            assert_eq!(f_fb2.gpr[20], 0x5555_6666_7777_8888);
            assert_eq!(shared.stats().entries, entries_before + 1);
            assert_eq!(hle_stats.fallbacks(), 2);

            // 4. `invalidate_range` on `b_callee` must unpatch fallback branch back to NOP!
            shared.invalidate_range(b_callee, 16);
            let mut f_fb3 = make_frame(0, s2);
            let rc_fb3 = shared.run_jit_frame_custom(
                &mut f_fb3,
                tlb.slots.as_mut_ptr(),
                (&mut tlb as *mut imp::JitTlbState).cast(),
                &imp::JIT_HELPERS,
                mem_ctx,
                e_caller,
                RET_PC,
                (0, 0),
                1000,
                None,
            );
            assert_eq!(rc_fb3, JIT_EXIT_HLE_FALLBACK);
            assert_eq!(f_fb3.pc, b_callee);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (entries_before, rc_fb2);
        }
    }
}
