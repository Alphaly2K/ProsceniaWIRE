# ProsceniaWIRE

Headless AMD64 (x86-64) PE32+ execution engine and Win64 DLL host extracted from [wire](https://github.com/Alphaly2K/wire) for [Proscenia](https://github.com/Alphaly2K/ProjectProscenia)'s `il2cpp-wire` scripting backend and Win64 P/Invoke DLL hosting.

- **License:** `LGPL-2.1-only` (see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)).
- **Dual execution modes:**
  - **Zero-JIT Interpreter:** Always available and strictly enforced on No-JIT targets (e.g., iOS — never allocates `RWX`, `MAP_JIT`, or `mprotect(PROT_EXEC)`).
  - **Optional AArch64 Dynarec JIT** (`src/x64/jit.rs`, `src/x64/jit/aarch64.rs`): Available on W+X-capable ARM64 hosts (macOS via `MAP_JIT` + `pthread_jit_write_protect_np`, Linux/Android via W^X mappings). Disabled on iOS at compile time.
- **Headless & portable:** Pure Rust with no AppKit, Metal, Vulkan/MoltenVK, AudioToolbox, CoreText, or Unicorn dependencies (links only system `libSystem`/`libc` and `libiconv`).

## Workspace Structure

- `src/` — `wire` core library:
  - `src/x64/` — AMD64 CPU/IR/AVX/SSE4/x87 interpreter, checked virtual memory, PE32+ loader, Win64 SEH/unwind, cooperative threads, Win64 runtime services, `Process64`, and `dll_host` re-entrant call & callback engine.
  - `src/x64/jit.rs`, `src/x64/jit/aarch64.rs` — optional AArch64 dynamic recompiler featuring:
    - Direct `B rel26` block linking, inline dispatcher, and hoisted instruction budget
    - Separate JIT code/TLB invalidation epochs (`inv=0` on steady-state workloads)
    - Hardware `ADDS`/`SUBS` flag emission and 8/16-bit shift support
    - NEON 128-bit SSE/AVX/FMA3 lowering
    - `Bt`/`Bts`/`Btr`/`Btc` and cooperative `LOCK` atomic ops
    - Configurable hot-block threshold (default `16`)
  - `src/win32/` — Win64 API catalog and adapters (`kernel32`, `ntdll`, `combase`, `ole32`, `oleaut32`, `ws2_32`, `bcrypt`, `advapi32`, `shell32`, `winhttp`, headless `user32`/`gdi32`, etc.).
  - `src/fs.rs`, `src/codepage.rs`, `src/cpu.rs`, `src/simd.rs`, `src/host/{calendar,cpu_time}.rs` — minimal guest filesystem, CP932/UTF-8 conversion, software x87/SIMD bridge, and host calendar/CPU-time helpers.
- `crates/wire-simd/` — exact scalar SSE arithmetic, MXCSR transactions, and compatible ARM64 host-FP acceleration with APFloat fallback.
- `crates/wire-dllhost/` — `cdylib` (`libwire_dllhost.{dylib,so}`) exposing the pure C11 ABI declared in [`crates/wire-dllhost/include/wire_dllhost.h`](crates/wire-dllhost/include/wire_dllhost.h).

## Runtime Controls (JIT)

- **C ABI:** `wire_dllhost_set_jit_enabled(host, 0 | 1)` toggles AArch64 JIT dynamically per host instance.
- **Environment variables:**
  - `WIRE_JIT=0|1` — override default JIT enablement.
  - `WIRE_JIT_THRESHOLD=<n>` — override block compilation hot threshold (default `16`).
  - `WIRE_JIT_STATS=1` — emit block/link/chain/fault diagnostics on shutdown.

## Building `libwire_dllhost`

```sh
cargo build --release -p wire-dllhost
```

Output library:

- macOS: `target/release/libwire_dllhost.dylib`
- Linux / Android: `target/release/libwire_dllhost.so`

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
- `wire_dllhost_set_jit_enabled`
- `wire_dllhost_retired_instructions`
- `wire_dllhost_register_callback`
- `wire_dllhost_unregister_callback`

## Verification

```sh
# Focused AArch64 Dynarec JIT tests
cargo test --lib x64::jit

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

Derived from [Alphaly2K/wire](https://github.com/Alphaly2K/wire) (base commit `0ab97ef92dc7766582f5e497d3dd6cfede367ec5`, plus x64/AVX/SSE4/host-FP/SEH/WinRT/wire-dllhost/AArch64 JIT improvements), stripped to the headless AMD64 PE32+ DLL hosting core. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) and `third_party/` for full third-party provenance and license notices.
