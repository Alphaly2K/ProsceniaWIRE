//! Pure C11 ABI multi-architecture guest binary host built on ProsceniaWIRE.
//!
//! Architecture:
//! - [`backend`]: `GuestHost` trait unifying `Win64X64(Process64)` and
//!   `Arm64Ir(Arm64Process)` plus the unified re-entrant execution/callback loop.
//! - [`ffi`]: Pure C11 `extern "C"` ABI types and exported entrypoints matching
//!   `include/wire_dllhost.h`.

mod backend;
mod ffi;

pub use backend::WireDllHost;
pub use ffi::{
    wire_dllhost_abi_version, wire_dllhost_alloc, wire_dllhost_call_ex, wire_dllhost_call_v2,
    wire_dllhost_destroy, wire_dllhost_find_export, wire_dllhost_free, wire_dllhost_guest_arch,
    wire_dllhost_hle_fallbacks, wire_dllhost_hle_hits, wire_dllhost_load, wire_dllhost_read,
    wire_dllhost_register_callback, wire_dllhost_register_callback_v2, wire_dllhost_register_hle,
    wire_dllhost_retired_instructions, wire_dllhost_set_jit_enabled,
    wire_dllhost_unregister_callback, wire_dllhost_write, WireDllHostCallFrame,
    WireDllHostCallbackFn, WireDllHostCallbackV2Fn, WireDllHostSig, WireHleBclLayout,
};

#[cfg(test)]
mod tests;
