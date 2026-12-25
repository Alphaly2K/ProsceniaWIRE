# ProsceniaWIRE

Headless, zero-JIT AMD64 (x86-64) PE32+ interpreter and Win64 DLL host extracted from [wire](https://github.com/Alphaly2K/wire) for [Proscenia](https://github.com/Alphaly2K/proscenia)'s `il2cpp-wire` scripting backend and Win64 P/Invoke DLL hosting.

- **License:** `LGPL-2.1-only` (see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)).
- **No-JIT by design:** Never uses `RWX`, `MAP_JIT`, or `mprotect(PROT_EXEC)`; all guest instructions execute through the precompiled Rust x64 IR/interpreter.
- **Headless & portable:** Pure Rust with no AppKit, Metal, Vulkan/MoltenVK, AudioToolbox, CoreText, or Unicorn dependencies (links only system `libSystem`/`libc` and `libiconv`).

## Workspace Structure

- `src/` — `wire` core library:
  - `src/x64/` — AMD64 CPU/IR/AVX/SSE4/x87 interpreter, checked virtual memory, PE32+ loader, Win64 SEH/unwind, cooperative threads, Win64 runtime services, `Process64`, and `dll_host` re-entrant call & callback engine.
  - `src/win32/` — Win64 API catalog and adapters (`kernel32`, `ntdll`, `combase`, `ole32`, `oleaut32`, `ws2_32`, `bcrypt`, `advapi32`, `shell32`, `winhttp`, headless `user32`/`gdi32`, etc.).
  - `src/fs.rs`, `src/codepage.rs`, `src/cpu.rs`, `src/simd.rs`, `src/host/{calendar,cpu_time}.rs` — minimal guest filesystem, CP932/UTF-8 conversion, software x87/SIMD bridge, and host calendar/CPU-time helpers.
- `crates/wire-simd/` — exact scalar SSE arithmetic, MXCSR transactions, and compatible ARM64 host-FP acceleration with APFloat fallback.
- `crates/wire-dllhost/` — `cdylib` (`libwire_dllhost.{dylib,so}`) exposing the pure C11 ABI declared in [`crates/wire-dllhost/include/wire_dllhost.h`](crates/wire-dllhost/include/wire_dllhost.h).

## Building `libwire_dllhost`

```sh
cargo build --release -p wire-dllhost
```

Output library:

- macOS: `target/release/libwire_dllhost.dylib`
- Linux: `target/release/libwire_dllhost.so`

Point Proscenia to the built library via `PROSCENIA_WIRE_DLLHOST_LIB=/path/to/libwire_dllhost.dylib` (or `--wire-lib`).

## Pure C11 ABI

Header: [`crates/wire-dllhost/include/wire_dllhost.h`](crates/wire-dllhost/include/wire_dllhost.h) (ABI version `1`).

Exported symbols:

- `wire_dllhost_abi_version`
- `wire_dllhost_load`
- `wire_dllhost_destroy`
- `wire_dllhost_find_export`
- `wire_dllhost_alloc`
- `wire_dllhost_free`
- `wire_dllhost_write`
- `wire_dllhost_read`
- `wire_dllhost_call_ex`
- `wire_dllhost_retired_instructions`
- `wire_dllhost_register_callback`
- `wire_dllhost_unregister_callback`

## Verification

```sh
# Full x64 interpreter, Win64 runtime, wire-simd, and wire-dllhost test suite
cargo test --release --workspace

# Verify C11 header compiles cleanly under strict C11
cc -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -x c crates/wire-dllhost/include/wire_dllhost.h
```

Optional live IL2CPP smoke test (skipped automatically unless environment variables are set):

```sh
PROSCENIA_WIRE_SMOKE_DLL=/path/to/GameAssembly.dll \
PROSCENIA_WIRE_SMOKE_DATA_DIR=/path/to/Game_Data/il2cpp_data \
cargo test --release -p wire-dllhost -- --nocapture
```

## Upstream Attribution

Derived from [Alphaly2K/wire](https://github.com/Alphaly2K/wire) (base commit `0ab97ef92dc7766582f5e497d3dd6cfede367ec5`, plus x64/AVX/SSE4/host-FP/SEH/WinRT/wire-dllhost improvements), stripped to the headless AMD64 PE32+ DLL hosting core. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) and `third_party/` for full third-party provenance and license notices.
