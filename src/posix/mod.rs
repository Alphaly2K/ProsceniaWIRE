//! Pure-Rust POSIX runtime shim shared by Android Bionic and Darwin ARM64 guests.
//!
//! All state is stored in Rust collections and [`crate::ir::memory::GuestMemory`]
//! (zero host `dlopen`, zero host libc struct-layout assumptions).

pub mod profile;
pub mod runtime;

pub use profile::{AbiProfile, AbiProfileKind};
pub use runtime::{PosixCoreRuntime, StubResult};
