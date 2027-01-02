//! ProsceniaWIRE: headless, zero-JIT-first multi-architecture guest binary
//! execution engine organized around an **Hourglass Architecture**:
//!
//! - **Shared Core (Hourglass Waist)**: [`ir`] (ISA-neutral IR ops, No-JIT
//!   interpreter, flat guest memory, safepoints, optional ARM64 JIT, and
//!   fail-closed `.NET BCL` native HLE shims) and [`abi`] (architecture-neutral
//!   v2 typed call/callback values & signatures).
//! - **Guest Architecture Frontends**: [`arm64`] (AArch64 lifter + multi-vCPU
//!   process) and [`x64`] (x86-64 lifter + `WireIR` bridge + Win64 process).
//! - **OS / Runtime Layers**: [`posix`] (pure-Rust Android Bionic / Darwin ARM64
//!   runtime) and [`win32`] (Win32/Win64 API catalog & kernel state).
//! - **Loaders & Host Utilities**: [`loader`] (ELF64 / Mach-O 64 image loaders &
//!   binary detection), [`host`] (minimal host clock/calendar services), and
//!   [`fs`] (confined guest filesystem).

// ---------------------------------------------------------------------------
// Shared Core (Hourglass Waist)
// ---------------------------------------------------------------------------
pub mod abi;
pub mod ir;

// ---------------------------------------------------------------------------
// Guest Architecture Frontends
// ---------------------------------------------------------------------------
pub mod arm64;
pub mod x64;

// ---------------------------------------------------------------------------
// Guest OS / Runtime Layers
// ---------------------------------------------------------------------------
pub mod posix;
pub mod win32;

// ---------------------------------------------------------------------------
// Loaders & Host Utilities
// ---------------------------------------------------------------------------
pub mod fs;
pub mod host;
pub mod loader;

// ---------------------------------------------------------------------------
// Win32 / x86-64 Support Modules (preserved at crate root for compatibility)
// ---------------------------------------------------------------------------
pub mod codepage;
pub mod cpu;
mod keyboard;
pub mod mem;
pub mod modules;
pub mod pe;
pub mod runtime;
mod simd;
