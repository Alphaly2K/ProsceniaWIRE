//! Scoped AArch64 host floating-point fast path for compatible SSE execution.
//!
//! When entered via [`HostFpScope`] (and while guest MXCSR keeps all six SIMD
//! exceptions masked), scalar and packed SSE operations execute on host ARM64
//! hardware using inline assembly so LLVM cannot contract ops or hoist them
//! across FPCR/FPSR barriers.
//!
//! With `FEAT_AFP` (`FPCR.AH = 1`), default NaN sign, NaN operand selection,
//! MIN/MAX NaN and signed-zero handling, after-rounding underflow tininess, and
//! independent FTZ (`FZ`) / DAZ (`FIZ`) match x86 SSE directly. Without
//! `FEAT_AFP`, `MIN`/`MAX` uses `fcmpe` + `fcsel`, `FTZ != DAZ` falls back to
//! APFloat, and only NaN payload/sign and tininess may differ.
//!
//! MXCSR sticky exception flags are synchronized lazily from FPSR at `STMXCSR`,
//! `LDMXCSR`, context capture, and scope exit. Unmasked exceptions (`MXCSR`
//! mask bits `12:7` not all 1) always bypass this path and use exact APFloat.

use iced_x86::Mnemonic as M;
use std::cell::Cell;

pub const MODE_OFF: u8 = 0;
pub const MODE_BASIC: u8 = 1;
pub const MODE_AFP: u8 = 2;

const MXCSR_ALL_MASKED: u32 = 0x1f80;
const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_FTZ: u32 = 1 << 15;
const MXCSR_RC_SHIFT: u32 = 13;
const MXCSR_STICKY_MASK: u32 = 0x3f;

const ARITH_RFLAGS: u64 = 1 | 4 | 16 | 64 | 128 | 2048;
const CF_RFLAG: u64 = 1;
const PF_RFLAG: u64 = 4;
const ZF_RFLAG: u64 = 64;

#[cfg(target_arch = "aarch64")]
const FPCR_FIZ: u64 = 1 << 0;
#[cfg(target_arch = "aarch64")]
const FPCR_AH: u64 = 1 << 1;
#[cfg(target_arch = "aarch64")]
const FPCR_RMODE_SHIFT: u64 = 22;
#[cfg(target_arch = "aarch64")]
const FPCR_FZ: u64 = 1 << 24;

thread_local! {
    static ACTIVE_MODE: Cell<u8> = const { Cell::new(MODE_OFF) };
    static TRACK_DE: Cell<bool> = const { Cell::new(false) };
    static SAVED_FPCR: Cell<u64> = const { Cell::new(0) };
    static SAVED_FPSR: Cell<u64> = const { Cell::new(0) };
    static SCOPE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Returns whether this host supports ARM `FEAT_AFP` (x86-compatible NaN,
/// MIN/MAX, tininess, and split FTZ/DAZ controls via `FPCR.AH = 1`).
pub fn has_afp() -> bool {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        use std::sync::OnceLock;
        static AFP: OnceLock<bool> = OnceLock::new();
        *AFP.get_or_init(|| {
            let mut value: i32 = 0;
            let mut size = std::mem::size_of::<i32>();
            let ok = unsafe {
                extern "C" {
                    fn sysctlbyname(
                        name: *const std::ffi::c_char,
                        oldp: *mut std::ffi::c_void,
                        oldlenp: *mut usize,
                        newp: *mut std::ffi::c_void,
                        newlen: usize,
                    ) -> std::ffi::c_int;
                }
                sysctlbyname(
                    c"hw.optional.arm.FEAT_AFP".as_ptr(),
                    (&mut value as *mut i32).cast(),
                    &mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            ok == 0 && value != 0
        })
    }
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        false
    }
}

/// Returns the active host-FP mode on the current thread (`MODE_OFF`,
/// `MODE_BASIC`, or `MODE_AFP`).
#[inline(always)]
pub fn active() -> u8 {
    ACTIVE_MODE.with(Cell::get)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn read_fpcr() -> u64 {
    let v: u64;
    unsafe {
        std::arch::asm!("mrs {0}, fpcr", out(reg) v, options(nomem, nostack, preserves_flags));
    }
    v
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn write_fpcr(v: u64) {
    unsafe {
        std::arch::asm!("msr fpcr, {0}", in(reg) v, options(nomem, nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn read_fpsr() -> u64 {
    let v: u64;
    unsafe {
        std::arch::asm!("mrs {0}, fpsr", out(reg) v, options(nomem, nostack, preserves_flags));
    }
    v
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn clear_fpsr() {
    unsafe {
        std::arch::asm!("msr fpsr, xzr", options(nomem, nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn write_fpsr(v: u64) {
    unsafe {
        std::arch::asm!("msr fpsr, {0}", in(reg) v, options(nomem, nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn fpcr_for_mxcsr(mxcsr: u32, afp: bool) -> Option<(u8, u64, bool)> {
    if mxcsr & MXCSR_ALL_MASKED != MXCSR_ALL_MASKED {
        return None;
    }
    let daz = mxcsr & MXCSR_DAZ != 0;
    let ftz = mxcsr & MXCSR_FTZ != 0;
    // x86 MXCSR RC: 0=RN, 1=RM(-inf), 2=RP(+inf), 3=RZ.
    // ARM64 FPCR RMode: 0=RN, 1=RP(+inf), 2=RM(-inf), 3=RZ.
    let rmode = match (mxcsr >> MXCSR_RC_SHIFT) & 3 {
        0 => 0u64,
        1 => 2u64,
        2 => 1u64,
        _ => 3u64,
    };
    if afp {
        let mut fpcr = FPCR_AH | (rmode << FPCR_RMODE_SHIFT);
        if daz {
            fpcr |= FPCR_FIZ;
        }
        if ftz {
            fpcr |= FPCR_FZ;
        }
        Some((MODE_AFP, fpcr, daz))
    } else if daz == ftz {
        let mut fpcr = rmode << FPCR_RMODE_SHIFT;
        if ftz {
            fpcr |= FPCR_FZ;
        }
        Some((MODE_BASIC, fpcr, daz))
    } else {
        None
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn fold_fpsr(fpsr: u64, track_de: bool) -> u32 {
    let mut flags = 0u32;
    if fpsr & (1 << 0) != 0 {
        flags |= 1 << 0; // IOC -> IE
    }
    if track_de && fpsr & (1 << 7) != 0 {
        flags |= 1 << 1; // IDC -> DE (approximate when DAZ/FIZ active)
    }
    if fpsr & (1 << 1) != 0 {
        flags |= 1 << 2; // DZC -> ZE
    }
    if fpsr & (1 << 2) != 0 {
        flags |= 1 << 3; // OFC -> OE
    }
    if fpsr & (1 << 3) != 0 {
        flags |= 1 << 4; // UFC -> UE
    }
    if fpsr & (1 << 4) != 0 {
        flags |= 1 << 5; // IXC -> PE
    }
    flags & MXCSR_STICKY_MASK
}

/// Folds pending hardware `FPSR` exception flags into `mxcsr` and clears `FPSR`.
/// No-op when host FP mode is inactive.
#[inline]
pub fn sync_mxcsr(mxcsr: &mut u32) {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF {
            let fpsr = read_fpsr();
            if fpsr != 0 {
                *mxcsr |= fold_fpsr(fpsr, TRACK_DE.with(Cell::get));
                clear_fpsr();
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = mxcsr;
    }
}

/// Updates host `FPCR` after guest `LDMXCSR` (or exception CONTEXT restore).
/// Clears `FPSR` because `LDMXCSR` replaces the sticky status register.
#[inline]
pub fn reconfigure(mxcsr: u32) {
    #[cfg(target_arch = "aarch64")]
    {
        if SCOPE_DEPTH.with(Cell::get) == 0 {
            return;
        }
        clear_fpsr();
        if let Some((mode, fpcr, track_de)) = fpcr_for_mxcsr(mxcsr, has_afp()) {
            write_fpcr(fpcr);
            ACTIVE_MODE.with(|m| m.set(mode));
            TRACK_DE.with(|d| d.set(track_de));
        } else {
            write_fpcr(SAVED_FPCR.with(Cell::get));
            ACTIVE_MODE.with(|m| m.set(MODE_OFF));
            TRACK_DE.with(|d| d.set(false));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = mxcsr;
    }
}

/// RAII scope guarding a contiguous guest execution region.
///
/// Saves caller `FPCR`/`FPSR` on entry and restores them on exit so Rust, C,
/// Metal, and audio host code never observe guest FP control bits. Call
/// [`HostFpScope::exit`] to fold pending `FPSR` bits into `mxcsr` before drop;
/// if dropped early (e.g. panic/unwinding), caller `FPCR`/`FPSR` are still
/// restored unconditionally.
pub struct HostFpScope {
    #[cfg(target_arch = "aarch64")]
    active_guard: bool,
    #[cfg(target_arch = "aarch64")]
    prev_fpcr: u64,
    #[cfg(target_arch = "aarch64")]
    written_fpcr: u64,
    #[cfg(target_arch = "aarch64")]
    prev_fpsr: u64,
    #[cfg(target_arch = "aarch64")]
    prev_mode: u8,
    #[cfg(target_arch = "aarch64")]
    prev_de: bool,
}

impl HostFpScope {
    /// Enter host FP mode for `mxcsr`. Call [`HostFpScope::exit`] when leaving
    /// the guest loop so accumulated `FPSR` bits are folded back into `mxcsr`.
    #[inline]
    pub fn enter(mxcsr: u32) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            let depth = SCOPE_DEPTH.with(Cell::get);
            let prev_fpcr = read_fpcr();
            let prev_fpsr = read_fpsr();
            let prev_mode = ACTIVE_MODE.with(Cell::get);
            let prev_de = TRACK_DE.with(Cell::get);
            if depth == 0 {
                SAVED_FPCR.with(|c| c.set(prev_fpcr));
                SAVED_FPSR.with(|c| c.set(prev_fpsr));
            }
            SCOPE_DEPTH.with(|d| d.set(depth + 1));
            if prev_fpsr != 0 {
                clear_fpsr();
            }
            let written_fpcr = if let Some((mode, fpcr, track_de)) = fpcr_for_mxcsr(mxcsr, has_afp()) {
                if fpcr != prev_fpcr {
                    write_fpcr(fpcr);
                }
                ACTIVE_MODE.with(|m| m.set(mode));
                TRACK_DE.with(|d| d.set(track_de));
                fpcr
            } else {
                ACTIVE_MODE.with(|m| m.set(MODE_OFF));
                TRACK_DE.with(|d| d.set(false));
                prev_fpcr
            };
            Self {
                active_guard: true,
                prev_fpcr,
                written_fpcr,
                prev_fpsr,
                prev_mode,
                prev_de,
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = mxcsr;
            Self {}
        }
    }

    /// Fold pending `FPSR` flags into `mxcsr` and restore caller FP state.
    #[inline]
    pub fn exit(mut self, mxcsr: &mut u32) {
        #[cfg(target_arch = "aarch64")]
        if self.active_guard {
            sync_mxcsr(mxcsr);
            if self.written_fpcr != self.prev_fpcr || read_fpcr() != self.prev_fpcr {
                write_fpcr(self.prev_fpcr);
            }
            if self.prev_fpsr != 0 {
                write_fpsr(self.prev_fpsr);
            }
            ACTIVE_MODE.with(|m| m.set(self.prev_mode));
            TRACK_DE.with(|d| d.set(self.prev_de));
            SCOPE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            self.active_guard = false;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = mxcsr;
        }
    }
}

impl Drop for HostFpScope {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        if self.active_guard {
            if self.written_fpcr != self.prev_fpcr || read_fpcr() != self.prev_fpcr {
                write_fpcr(self.prev_fpcr);
            }
            if self.prev_fpsr != 0 {
                write_fpsr(self.prev_fpsr);
            }
            ACTIVE_MODE.with(|m| m.set(self.prev_mode));
            TRACK_DE.with(|d| d.set(self.prev_de));
            SCOPE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            self.active_guard = false;
        }
    }
}

/// Temporarily suspend host FP mode around nested host calls if ever needed.
#[inline]
pub fn with_suspended<T>(mxcsr: &mut u32, f: impl FnOnce() -> T) -> T {
    #[cfg(target_arch = "aarch64")]
    {
        let prev_mode = active();
        if prev_mode == MODE_OFF && SCOPE_DEPTH.with(Cell::get) == 0 {
            return f();
        }
        sync_mxcsr(mxcsr);
        let prev_fpcr = read_fpcr();
        let prev_fpsr = read_fpsr();
        let prev_de = TRACK_DE.with(Cell::get);
        write_fpcr(SAVED_FPCR.with(Cell::get));
        write_fpsr(SAVED_FPSR.with(Cell::get));
        ACTIVE_MODE.with(|m| m.set(MODE_OFF));
        TRACK_DE.with(|d| d.set(false));
        let out = f();
        // Restore guest state matching potentially updated mxcsr.
        clear_fpsr();
        if let Some((mode, fpcr, track_de)) = fpcr_for_mxcsr(*mxcsr, has_afp()) {
            write_fpcr(fpcr);
            ACTIVE_MODE.with(|m| m.set(mode));
            TRACK_DE.with(|d| d.set(track_de));
        } else {
            let _ = (prev_fpcr, prev_fpsr, prev_de);
            write_fpcr(SAVED_FPCR.with(Cell::get));
            ACTIVE_MODE.with(|m| m.set(MODE_OFF));
            TRACK_DE.with(|d| d.set(false));
        }
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = mxcsr;
        f()
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn arith_f32(op: M, a: u32, b: u32, mode: u8) -> u32 {
    let fa = f32::from_bits(a);
    let fb = f32::from_bits(b);
    let out: f32;
    unsafe {
        match op {
            M::Addss | M::Addps => std::arch::asm!(
                "fadd {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Subss | M::Subps => std::arch::asm!(
                "fsub {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Mulss | M::Mulps => std::arch::asm!(
                "fmul {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Divss | M::Divps => std::arch::asm!(
                "fdiv {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Minss | M::Minps if mode == MODE_AFP => std::arch::asm!(
                "fmin {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Maxss | M::Maxps if mode == MODE_AFP => std::arch::asm!(
                "fmax {0:s}, {1:s}, {2:s}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Minss | M::Minps => std::arch::asm!(
                "fcmpe {1:s}, {2:s}",
                "fcsel {0:s}, {1:s}, {2:s}, mi",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack),
            ),
            _ => std::arch::asm!(
                "fcmpe {1:s}, {2:s}",
                "fcsel {0:s}, {1:s}, {2:s}, gt",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack),
            ),
        }
    }
    out.to_bits()
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn arith_f64(op: M, a: u64, b: u64, mode: u8) -> u64 {
    let fa = f64::from_bits(a);
    let fb = f64::from_bits(b);
    let out: f64;
    unsafe {
        match op {
            M::Addsd | M::Addpd | M::Addss | M::Addps => std::arch::asm!(
                "fadd {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Subsd | M::Subpd | M::Subss | M::Subps => std::arch::asm!(
                "fsub {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Mulsd | M::Mulpd | M::Mulss | M::Mulps => std::arch::asm!(
                "fmul {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Divsd | M::Divpd | M::Divss | M::Divps => std::arch::asm!(
                "fdiv {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Minsd | M::Minpd | M::Minss | M::Minps if mode == MODE_AFP => std::arch::asm!(
                "fmin {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Maxsd | M::Maxpd | M::Maxss | M::Maxps if mode == MODE_AFP => std::arch::asm!(
                "fmax {0:d}, {1:d}, {2:d}",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack, preserves_flags),
            ),
            M::Minsd | M::Minpd | M::Minss | M::Minps => std::arch::asm!(
                "fcmpe {1:d}, {2:d}",
                "fcsel {0:d}, {1:d}, {2:d}, mi",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack),
            ),
            _ => std::arch::asm!(
                "fcmpe {1:d}, {2:d}",
                "fcsel {0:d}, {1:d}, {2:d}, gt",
                lateout(vreg) out, in(vreg) fa, in(vreg) fb,
                options(nomem, nostack),
            ),
        }
    }
    out.to_bits()
}

#[inline(always)]
pub fn try_arithmetic_f32(mxcsr: u32, op: M, a: u64, b: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        let mode = active();
        if mode != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            return Some(u64::from(arith_f32(op, a as u32, b as u32, mode)));
        }
    }
    let _ = (mxcsr, op, a, b);
    None
}

#[inline(always)]
pub fn try_arithmetic_f64(mxcsr: u32, op: M, a: u64, b: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        let mode = active();
        if mode != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            return Some(arith_f64(op, a, b, mode));
        }
    }
    let _ = (mxcsr, op, a, b);
    None
}

#[inline(always)]
pub fn try_sqrt_f32(mxcsr: u32, bits: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let x = f32::from_bits(bits as u32);
            let out: f32;
            unsafe {
                std::arch::asm!(
                    "fsqrt {0:s}, {1:s}",
                    lateout(vreg) out, in(vreg) x,
                    options(nomem, nostack, preserves_flags),
                );
            }
            return Some(u64::from(out.to_bits()));
        }
    }
    let _ = (mxcsr, bits);
    None
}

#[inline(always)]
pub fn try_sqrt_f64(mxcsr: u32, bits: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let x = f64::from_bits(bits);
            let out: f64;
            unsafe {
                std::arch::asm!(
                    "fsqrt {0:d}, {1:d}",
                    lateout(vreg) out, in(vreg) x,
                    options(nomem, nostack, preserves_flags),
                );
            }
            return Some(out.to_bits());
        }
    }
    let _ = (mxcsr, bits);
    None
}

#[inline(always)]
pub fn try_cvt_f32_to_f64(mxcsr: u32, bits: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let x = f32::from_bits(bits as u32);
            let out: f64;
            unsafe {
                std::arch::asm!(
                    "fcvt {0:d}, {1:s}",
                    lateout(vreg) out, in(vreg) x,
                    options(nomem, nostack, preserves_flags),
                );
            }
            return Some(out.to_bits());
        }
    }
    let _ = (mxcsr, bits);
    None
}

#[inline(always)]
pub fn try_cvt_f64_to_f32(mxcsr: u32, bits: u64) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let x = f64::from_bits(bits);
            let out: f32;
            unsafe {
                std::arch::asm!(
                    "fcvt {0:s}, {1:d}",
                    lateout(vreg) out, in(vreg) x,
                    options(nomem, nostack, preserves_flags),
                );
            }
            return Some(u64::from(out.to_bits()));
        }
    }
    let _ = (mxcsr, bits);
    None
}

#[inline(always)]
pub fn try_from_int_f32(mxcsr: u32, value: i64, width64: bool) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let out: f32;
            unsafe {
                if width64 {
                    std::arch::asm!(
                        "scvtf {0:s}, {1:x}",
                        lateout(vreg) out, in(reg) value,
                        options(nomem, nostack, preserves_flags),
                    );
                } else {
                    std::arch::asm!(
                        "scvtf {0:s}, {1:w}",
                        lateout(vreg) out, in(reg) value as i32,
                        options(nomem, nostack, preserves_flags),
                    );
                }
            }
            return Some(u64::from(out.to_bits()));
        }
    }
    let _ = (mxcsr, value, width64);
    None
}

#[inline(always)]
pub fn try_from_int_f64(mxcsr: u32, value: i64, width64: bool) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let out: f64;
            unsafe {
                if width64 {
                    std::arch::asm!(
                        "scvtf {0:d}, {1:x}",
                        lateout(vreg) out, in(reg) value,
                        options(nomem, nostack, preserves_flags),
                    );
                } else {
                    std::arch::asm!(
                        "scvtf {0:d}, {1:w}",
                        lateout(vreg) out, in(reg) value as i32,
                        options(nomem, nostack, preserves_flags),
                    );
                }
            }
            return Some(out.to_bits());
        }
    }
    let _ = (mxcsr, value, width64);
    None
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn cmp_nzcv_f32(a: f32, b: f32, signaling: bool) -> u64 {
    let nzcv: u64;
    unsafe {
        if signaling {
            std::arch::asm!(
                "fcmpe {1:s}, {2:s}",
                "mrs {0}, nzcv",
                lateout(reg) nzcv, in(vreg) a, in(vreg) b,
                options(nomem, nostack),
            );
        } else {
            std::arch::asm!(
                "fcmp {1:s}, {2:s}",
                "mrs {0}, nzcv",
                lateout(reg) nzcv, in(vreg) a, in(vreg) b,
                options(nomem, nostack),
            );
        }
    }
    nzcv
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn cmp_nzcv_f64(a: f64, b: f64, signaling: bool) -> u64 {
    let nzcv: u64;
    unsafe {
        if signaling {
            std::arch::asm!(
                "fcmpe {1:d}, {2:d}",
                "mrs {0}, nzcv",
                lateout(reg) nzcv, in(vreg) a, in(vreg) b,
                options(nomem, nostack),
            );
        } else {
            std::arch::asm!(
                "fcmp {1:d}, {2:d}",
                "mrs {0}, nzcv",
                lateout(reg) nzcv, in(vreg) a, in(vreg) b,
                options(nomem, nostack),
            );
        }
    }
    nzcv
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn nzcv_to_rflags(rflags: u64, nzcv: u64) -> u64 {
    let bits = if nzcv & (1 << 28) != 0 {
        ZF_RFLAG | PF_RFLAG | CF_RFLAG
    } else if nzcv & (1 << 30) != 0 {
        ZF_RFLAG
    } else if nzcv & (1 << 31) != 0 {
        CF_RFLAG
    } else {
        0
    };
    (rflags & !ARITH_RFLAGS) | bits
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn nzcv_predicate(nzcv: u64, predicate: u8) -> bool {
    let n = nzcv & (1 << 31) != 0;
    let z = nzcv & (1 << 30) != 0;
    let c = nzcv & (1 << 29) != 0;
    let v = nzcv & (1 << 28) != 0;
    match predicate & 7 {
        0 => z,       // EQ
        1 => n,       // LT (false on unordered)
        2 => !c || z, // LE (false on unordered)
        3 => v,       // UNORD
        4 => !z,      // NEQ (true on unordered)
        5 => !n,      // NLT (true on unordered)
        6 => c && !z, // NLE (true on unordered)
        _ => !v,      // ORD
    }
}

#[inline(always)]
pub fn try_compare_f32(mxcsr: u32, rflags: &mut u64, op: M, a: u64, b: u64) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let signaling = matches!(op, M::Comiss | M::Comisd);
            let nzcv = cmp_nzcv_f32(
                f32::from_bits(a as u32),
                f32::from_bits(b as u32),
                signaling,
            );
            *rflags = nzcv_to_rflags(*rflags, nzcv);
            return true;
        }
    }
    let _ = (mxcsr, rflags, op, a, b);
    false
}

#[inline(always)]
pub fn try_compare_f64(mxcsr: u32, rflags: &mut u64, op: M, a: u64, b: u64) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let signaling = matches!(op, M::Comiss | M::Comisd);
            let nzcv = cmp_nzcv_f64(f64::from_bits(a), f64::from_bits(b), signaling);
            *rflags = nzcv_to_rflags(*rflags, nzcv);
            return true;
        }
    }
    let _ = (mxcsr, rflags, op, a, b);
    false
}

#[inline(always)]
pub fn try_predicate_f32(mxcsr: u32, a: u64, b: u64, predicate: u8) -> Option<bool> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let p = predicate & 7;
            let signaling = matches!(p, 1 | 2 | 5 | 6);
            let nzcv = cmp_nzcv_f32(
                f32::from_bits(a as u32),
                f32::from_bits(b as u32),
                signaling,
            );
            return Some(nzcv_predicate(nzcv, p));
        }
    }
    let _ = (mxcsr, a, b, predicate);
    None
}

#[inline(always)]
pub fn try_predicate_f64(mxcsr: u32, a: u64, b: u64, predicate: u8) -> Option<bool> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let p = predicate & 7;
            let signaling = matches!(p, 1 | 2 | 5 | 6);
            let nzcv = cmp_nzcv_f64(f64::from_bits(a), f64::from_bits(b), signaling);
            return Some(nzcv_predicate(nzcv, p));
        }
    }
    let _ = (mxcsr, a, b, predicate);
    None
}

#[inline(always)]
pub fn try_to_int_f32(mxcsr: u32, bits: u64, width: u32, truncate: bool) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let mut x = f32::from_bits(bits as u32);
            if !truncate {
                let prev_fpsr = read_fpsr();
                unsafe {
                    std::arch::asm!(
                        "frintx {0:s}, {1:s}",
                        lateout(vreg) x, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                let in_range = if width == 64 {
                    x >= -9223372036854775808.0f32 && x < 9223372036854775808.0f32
                } else {
                    x >= -2147483648.0f32 && x < 2147483648.0f32
                };
                if !in_range {
                    // x86 signals only IE (not PE) when conversion overflows.
                    write_fpsr(prev_fpsr | 1);
                    return Some(1u64 << (width - 1));
                }
                let out: i64;
                unsafe {
                    if width == 64 {
                        std::arch::asm!(
                            "fcvtzs {0:x}, {1:s}",
                            lateout(reg) out, in(vreg) x,
                            options(nomem, nostack, preserves_flags),
                        );
                        return Some(out as u64);
                    } else {
                        std::arch::asm!(
                            "fcvtzs {0:w}, {1:s}",
                            lateout(reg) out, in(vreg) x,
                            options(nomem, nostack, preserves_flags),
                        );
                        return Some(out as u32 as u64);
                    }
                }
            }
            // Truncation (CVTTSS2SI).
            let in_range = if width == 64 {
                x >= -9223372036854775808.0f32 && x < 9223372036854775808.0f32
            } else {
                x >= -2147483648.0f32 && x < 2147483648.0f32
            };
            let out: i64;
            unsafe {
                if width == 64 {
                    std::arch::asm!(
                        "fcvtzs {0:x}, {1:s}",
                        lateout(reg) out, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                } else {
                    std::arch::asm!(
                        "fcvtzs {0:w}, {1:s}",
                        lateout(reg) out, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                }
            }
            if !in_range {
                return Some(1u64 << (width - 1));
            }
            return Some(if width == 64 {
                out as u64
            } else {
                out as u32 as u64
            });
        }
    }
    let _ = (mxcsr, bits, width, truncate);
    None
}

#[inline(always)]
pub fn try_to_int_f64(mxcsr: u32, bits: u64, width: u32, truncate: bool) -> Option<u64> {
    #[cfg(target_arch = "aarch64")]
    {
        if active() != MODE_OFF && mxcsr & MXCSR_ALL_MASKED == MXCSR_ALL_MASKED {
            let mut x = f64::from_bits(bits);
            if !truncate {
                let prev_fpsr = read_fpsr();
                unsafe {
                    std::arch::asm!(
                        "frintx {0:d}, {1:d}",
                        lateout(vreg) x, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                let in_range = if width == 64 {
                    x >= -9223372036854775808.0f64 && x < 9223372036854775808.0f64
                } else {
                    x >= -2147483648.0f64 && x < 2147483648.0f64
                };
                if !in_range {
                    write_fpsr(prev_fpsr | 1);
                    return Some(1u64 << (width - 1));
                }
                let out: i64;
                unsafe {
                    if width == 64 {
                        std::arch::asm!(
                            "fcvtzs {0:x}, {1:d}",
                            lateout(reg) out, in(vreg) x,
                            options(nomem, nostack, preserves_flags),
                        );
                        return Some(out as u64);
                    } else {
                        std::arch::asm!(
                            "fcvtzs {0:w}, {1:d}",
                            lateout(reg) out, in(vreg) x,
                            options(nomem, nostack, preserves_flags),
                        );
                        return Some(out as u32 as u64);
                    }
                }
            }
            // Truncation (CVTTSD2SI): -2147483648.999... truncates to INT32_MIN (valid).
            let in_range = if width == 64 {
                x >= -9223372036854775808.0f64 && x < 9223372036854775808.0f64
            } else {
                x > -2147483649.0f64 && x < 2147483648.0f64
            };
            let out: i64;
            unsafe {
                if width == 64 {
                    std::arch::asm!(
                        "fcvtzs {0:x}, {1:d}",
                        lateout(reg) out, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                } else {
                    std::arch::asm!(
                        "fcvtzs {0:w}, {1:d}",
                        lateout(reg) out, in(vreg) x,
                        options(nomem, nostack, preserves_flags),
                    );
                }
            }
            if !in_range {
                return Some(1u64 << (width - 1));
            }
            return Some(if width == 64 {
                out as u64
            } else {
                out as u32 as u64
            });
        }
    }
    let _ = (mxcsr, bits, width, truncate);
    None
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::SimdState;
    use rustc_apfloat::ieee::{Double, Single};
    use rustc_apfloat::{Float, Round};

    const F32_EDGE: [u32; 16] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x0000_0001, // tiny denorm
        0x007f_ffff, // max denorm
        0x0080_0000, // min normal
        0x3f00_0000, // 0.5
        0x3fc0_0000, // 1.5
        0xbf80_0000, // -1.0
        0x4f00_0000, // +2^31
        0xcf00_0000, // -2^31
        0xcf00_0001, // -2^31 - 256
        0x5f00_0000, // +2^63
        0xdf00_0000, // -2^63
        0x7f7f_ffff, // max finite
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
    ];
    const F64_EDGE: [u64; 16] = [
        0x0000_0000_0000_0000, // +0
        0x8000_0000_0000_0000, // -0
        0x0000_0000_0000_0001, // tiny denorm
        0x000f_ffff_ffff_ffff, // max denorm
        0x0010_0000_0000_0000, // min normal
        0x3fe0_0000_0000_0000, // 0.5
        0x3ff8_0000_0000_0000, // 1.5
        0xbff0_0000_0000_0000, // -1.0
        0x41e0_0000_0000_0000, // +2^31
        0xc1e0_0000_0000_0000, // -2^31
        0xc1e0_0000_0010_0000, // -2^31 - 1
        0x43e0_0000_0000_0000, // +2^63
        0xc3e0_0000_0000_0000, // -2^63
        0x7fef_ffff_ffff_ffff, // max finite
        0x7ff0_0000_0000_0000, // +inf
        0xfff0_0000_0000_0000, // -inf
    ];

    fn round_from_mxcsr(mxcsr: u32) -> Round {
        match (mxcsr >> 13) & 3 {
            0 => Round::NearestTiesToEven,
            1 => Round::TowardNegative,
            2 => Round::TowardPositive,
            _ => Round::TowardZero,
        }
    }

    #[test]
    fn scope_restores_caller_fpcr_and_fpsr_and_respects_unmasked() {
        let orig_fpcr = read_fpcr();
        let orig_fpsr = read_fpsr();
        let mut mxcsr = 0x1f80u32;
        {
            let scope = HostFpScope::enter(mxcsr);
            assert_ne!(active(), MODE_OFF);
            let _ = try_arithmetic_f32(
                mxcsr,
                M::Divss,
                1.0f32.to_bits() as u64,
                3.0f32.to_bits() as u64,
            );
            // Switching to unmasked MXCSR must deactivate host FP mode.
            reconfigure(0x1f00);
            assert_eq!(active(), MODE_OFF);
            assert!(try_arithmetic_f32(0x1f00, M::Addss, 0, 0).is_none());
            // Re-enabling masks reactivates.
            reconfigure(0x9fc0);
            assert_ne!(active(), MODE_OFF);
            let _ = try_arithmetic_f32(0x9fc0, M::Divss, 1.0f32.to_bits() as u64, 0);
            scope.exit(&mut mxcsr);
        }
        assert_eq!(active(), MODE_OFF);
        assert_eq!(read_fpcr(), orig_fpcr);
        assert_eq!(read_fpsr(), orig_fpsr);
        assert_ne!(mxcsr & 0x04, 0, "ZE sticky flag folded into MXCSR");
    }

    #[test]
    fn host_fp_matches_exact_for_audit_c_d_e_g_and_all_rounding_modes() {
        let orig_fpcr = read_fpcr();
        let orig_fpsr = read_fpsr();
        let afp = has_afp();
        let modes = if afp {
            [0x1f80u32, 0x9f80, 0x1fc0, 0x9fc0]
        } else {
            [0x1f80, 0x9fc0, 0x1f80, 0x9fc0]
        };
        for &base_mxcsr in &modes {
            for rc in 0u32..4 {
                let mxcsr = base_mxcsr | (rc << 13);
                let round = round_from_mxcsr(mxcsr);
                let mut cur_mxcsr = mxcsr;
                let scope = HostFpScope::enter(cur_mxcsr);
                assert_ne!(active(), MODE_OFF);
                for &op in &[M::Addss, M::Subss, M::Mulss, M::Divss, M::Minss, M::Maxss] {
                    for &a in &F32_EDGE {
                        for &b in &F32_EDGE {
                            clear_fpsr();
                            let hr = try_arithmetic_f32(cur_mxcsr, op, a as u64, b as u64).unwrap();
                            let mut h_mx = cur_mxcsr;
                            sync_mxcsr(&mut h_mx);
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0,
                            };
                            let mut exc = false;
                            let er = st
                                .arithmetic::<Single>(op, a as u64, b as u64, &mut exc)
                                .unwrap();
                            assert_eq!(hr, er, "f32 {op:?} a={a:08x} b={b:08x} mxcsr={mxcsr:04x}");
                            if afp {
                                // Known rustc_apfloat 0.2.3 bug: omits OE (bit 3) when a directed
                                // rounding mode clamps an overflowing finite sum/prod to ±MAX.
                                let apfloat_oe_bug = (mxcsr >> 13) & 3 != 0
                                    && ((h_mx ^ st.mxcsr) & !2) == 0x08
                                    && (h_mx & 0x28) == 0x28
                                    && (hr & 0x7fff_ffff) == 0x7f7f_ffff;
                                if !apfloat_oe_bug {
                                    assert_eq!(
                                        h_mx & !2,
                                        st.mxcsr & !2,
                                        "f32 flags {op:?} a={a:08x} b={b:08x} mxcsr={mxcsr:04x}"
                                    );
                                }
                            }
                        }
                    }
                }
                for &op in &[M::Addsd, M::Subsd, M::Mulsd, M::Divsd, M::Minsd, M::Maxsd] {
                    for &a in &F64_EDGE {
                        for &b in &F64_EDGE {
                            clear_fpsr();
                            let hr = try_arithmetic_f64(cur_mxcsr, op, a, b).unwrap();
                            let mut h_mx = cur_mxcsr;
                            sync_mxcsr(&mut h_mx);
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0,
                            };
                            let mut exc = false;
                            let er = st.arithmetic::<Double>(op, a, b, &mut exc).unwrap();
                            assert_eq!(
                                hr, er,
                                "f64 {op:?} a={a:016x} b={b:016x} mxcsr={mxcsr:04x}"
                            );
                            if afp {
                                let apfloat_oe_bug = (mxcsr >> 13) & 3 != 0
                                    && ((h_mx ^ st.mxcsr) & !2) == 0x08
                                    && (h_mx & 0x28) == 0x28
                                    && (hr & 0x7fff_ffff_ffff_ffff) == 0x7fef_ffff_ffff_ffff;
                                if !apfloat_oe_bug {
                                    assert_eq!(
                                        h_mx & !2,
                                        st.mxcsr & !2,
                                        "f64 flags {op:?} a={a:016x} b={b:016x} mxcsr={mxcsr:04x}"
                                    );
                                }
                            }
                        }
                    }
                }
                for &a in &F32_EDGE {
                    // sqrt
                    clear_fpsr();
                    let hr = try_sqrt_f32(cur_mxcsr, a as u64).unwrap();
                    let mut h_mx = cur_mxcsr;
                    sync_mxcsr(&mut h_mx);
                    let mut st = SimdState {
                        mxcsr: cur_mxcsr,
                        rflags: 0,
                    };
                    let mut exc = false;
                    let er = st.sqrt::<Single>(a as u64, 23, 127, &mut exc).unwrap();
                    assert_eq!(hr, er, "sqrtss a={a:08x} mxcsr={mxcsr:04x}");
                    if afp {
                        assert_eq!(
                            h_mx & !2,
                            st.mxcsr & !2,
                            "sqrtss flags a={a:08x} mxcsr={mxcsr:04x}"
                        );
                    }
                    // cvtss2sd
                    clear_fpsr();
                    let hr = try_cvt_f32_to_f64(cur_mxcsr, a as u64).unwrap();
                    let mut st = SimdState {
                        mxcsr: cur_mxcsr,
                        rflags: 0,
                    };
                    let er = st.convert::<Single, Double>(a as u64, &mut exc).unwrap();
                    assert_eq!(hr, er, "cvtss2sd a={a:08x} mxcsr={mxcsr:04x}");
                    // cvt/cvtt to i32 and i64
                    for &width in &[32u32, 64] {
                        for &trunc in &[false, true] {
                            clear_fpsr();
                            let hr = try_to_int_f32(cur_mxcsr, a as u64, width, trunc).unwrap();
                            let mut h_mx = cur_mxcsr;
                            sync_mxcsr(&mut h_mx);
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0,
                            };
                            let er = st
                                .to_integer::<Single>(
                                    a as u64,
                                    width,
                                    if trunc { Round::TowardZero } else { round },
                                    &mut exc,
                                )
                                .unwrap();
                            let mask = if width == 64 {
                                u64::MAX
                            } else {
                                u32::MAX as u64
                            };
                            assert_eq!(
                                hr,
                                er & mask,
                                "f32->i{width} trunc={trunc} a={a:08x} mxcsr={mxcsr:04x}"
                            );
                            if afp {
                                assert_eq!(
                                    h_mx & !2,
                                    st.mxcsr & !2,
                                    "f32->i{width} flags trunc={trunc} a={a:08x} mxcsr={mxcsr:04x}"
                                );
                            }
                        }
                    }
                }
                for &a in &F64_EDGE {
                    // sqrt
                    clear_fpsr();
                    let hr = try_sqrt_f64(cur_mxcsr, a).unwrap();
                    let mut st = SimdState {
                        mxcsr: cur_mxcsr,
                        rflags: 0,
                    };
                    let mut exc = false;
                    let er = st.sqrt::<Double>(a, 52, 1023, &mut exc).unwrap();
                    assert_eq!(hr, er, "sqrtsd a={a:016x} mxcsr={mxcsr:04x}");
                    // cvtsd2ss
                    clear_fpsr();
                    let hr = try_cvt_f64_to_f32(cur_mxcsr, a).unwrap();
                    let mut st = SimdState {
                        mxcsr: cur_mxcsr,
                        rflags: 0,
                    };
                    let er = st.convert::<Double, Single>(a, &mut exc).unwrap();
                    assert_eq!(hr, er, "cvtsd2ss a={a:016x} mxcsr={mxcsr:04x}");
                    // cvt/cvtt to i32 and i64
                    for &width in &[32u32, 64] {
                        for &trunc in &[false, true] {
                            clear_fpsr();
                            let hr = try_to_int_f64(cur_mxcsr, a, width, trunc).unwrap();
                            let mut h_mx = cur_mxcsr;
                            sync_mxcsr(&mut h_mx);
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0,
                            };
                            let er = st
                                .to_integer::<Double>(
                                    a,
                                    width,
                                    if trunc { Round::TowardZero } else { round },
                                    &mut exc,
                                )
                                .unwrap();
                            let mask = if width == 64 {
                                u64::MAX
                            } else {
                                u32::MAX as u64
                            };
                            assert_eq!(
                                hr,
                                er & mask,
                                "f64->i{width} trunc={trunc} a={a:016x} mxcsr={mxcsr:04x}"
                            );
                            if afp {
                                assert_eq!(h_mx & !2, st.mxcsr & !2, "f64->i{width} flags trunc={trunc} a={a:016x} mxcsr={mxcsr:04x}");
                            }
                        }
                    }
                }
                // Predicates & compares including NaN.
                let f32_cmp = [
                    0u32,
                    0x8000_0000,
                    0x3f80_0000,
                    0xbf80_0000,
                    0x7fc0_0001,
                    0x7f80_0011,
                ];
                for &a in &f32_cmp {
                    for &b in &f32_cmp {
                        for &op in &[M::Comiss, M::Ucomiss] {
                            clear_fpsr();
                            let mut hf = 0xad7u64;
                            assert!(try_compare_f32(cur_mxcsr, &mut hf, op, a as u64, b as u64));
                            let mut h_mx = cur_mxcsr;
                            sync_mxcsr(&mut h_mx);
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0xad7,
                            };
                            let mut exc = false;
                            st.compare::<Single>(op, a as u64, b as u64, &mut exc)
                                .unwrap();
                            assert_eq!(hf, st.rflags, "{op:?} a={a:08x} b={b:08x}");
                            assert_eq!(
                                h_mx & !2,
                                st.mxcsr & !2,
                                "{op:?} flags a={a:08x} b={b:08x}"
                            );
                        }
                        for p in 0u8..8 {
                            clear_fpsr();
                            let hp = try_predicate_f32(cur_mxcsr, a as u64, b as u64, p).unwrap();
                            let mut st = SimdState {
                                mxcsr: cur_mxcsr,
                                rflags: 0,
                            };
                            let mut exc = false;
                            let ep = st
                                .predicate::<Single>(a as u64, b as u64, p, &mut exc)
                                .unwrap();
                            assert_eq!(hp, ep, "cmpss p={p} a={a:08x} b={b:08x}");
                        }
                    }
                }
                // Audit C & D explicit checks for NaN and overflow on MIN/MAX/CVTT.
                assert_eq!(
                    try_arithmetic_f32(cur_mxcsr, M::Minss, 0x7fc0_0001, 0x3f80_0000),
                    Some(0x3f80_0000)
                );
                assert_eq!(
                    try_arithmetic_f32(cur_mxcsr, M::Minss, 0, 0x8000_0000),
                    Some(0x8000_0000)
                );
                assert_eq!(
                    try_arithmetic_f32(cur_mxcsr, M::Minss, 0x8000_0000, 0),
                    Some(0)
                );
                assert_eq!(
                    try_to_int_f32(cur_mxcsr, 0x7fc0_0001, 32, true),
                    Some(0x8000_0000)
                );
                assert_eq!(
                    try_to_int_f32(cur_mxcsr, 0x7fc0_0001, 64, true),
                    Some(0x8000_0000_0000_0000)
                );
                assert_eq!(
                    try_to_int_f64(cur_mxcsr, 0xc1e0_0000_000f_fffe, 32, true),
                    Some(0x8000_0000)
                );
                assert_eq!(
                    try_to_int_f64(cur_mxcsr, 0xc1e0_0000_0010_0000, 32, true),
                    Some(0x8000_0000)
                );
                scope.exit(&mut cur_mxcsr);
            }
        }
        // Check MODE_BASIC min/max and FTZ!=DAZ fallback directly.
        if has_afp() {
            assert_eq!(
                arith_f32(M::Minss, 0x7fc0_0001, 0x3f80_0000, MODE_BASIC),
                0x3f80_0000
            );
            assert_eq!(arith_f32(M::Minss, 0x8000_0000, 0, MODE_BASIC), 0);
            assert_eq!(arith_f32(M::Minss, 0, 0x8000_0000, MODE_BASIC), 0x8000_0000);
            assert_eq!(
                arith_f32(M::Maxss, 0x7fc0_0001, 0x3f80_0000, MODE_BASIC),
                0x3f80_0000
            );
            write_fpsr(orig_fpsr);
        }
        assert!(
            fpcr_for_mxcsr(0x9f80, false).is_none(),
            "non-AFP rejects split FTZ/DAZ"
        );
        assert!(
            fpcr_for_mxcsr(0x1fc0, false).is_none(),
            "non-AFP rejects split FTZ/DAZ"
        );
        assert!(
            fpcr_for_mxcsr(0x9fc0, false).is_some(),
            "non-AFP accepts matched FTZ+DAZ"
        );
        assert!(
            fpcr_for_mxcsr(0x1f00, true).is_none(),
            "unmasked #XM bypasses host FP"
        );
        assert_eq!(read_fpcr(), orig_fpcr);
        assert_eq!(read_fpsr(), orig_fpsr);
        let _ = Single::ZERO;
    }

    #[test]
    fn from_int_matches_exact_across_rounding_modes() {
        let orig_fpcr = read_fpcr();
        let orig_fpsr = read_fpsr();
        let vals = [
            0i64,
            1,
            -1,
            16_777_217,
            -16_777_217,
            i32::MAX as i64,
            i32::MIN as i64,
            i64::MAX,
            i64::MIN,
        ];
        for rc in 0u32..4 {
            let mut mxcsr = 0x1f80 | (rc << 13);
            let round = round_from_mxcsr(mxcsr);
            let scope = HostFpScope::enter(mxcsr);
            for &v in &vals {
                for &w64 in &[false, true] {
                    let iv = if w64 { v as i128 } else { v as i32 as i128 };
                    let hf = try_from_int_f32(mxcsr, v, w64).unwrap();
                    let ef = Single::from_i128_r(iv, round).value.to_bits() as u64;
                    assert_eq!(hf, ef, "cvtsi2ss v={v} w64={w64} rc={rc}");
                    let hd = try_from_int_f64(mxcsr, v, w64).unwrap();
                    let ed = Double::from_i128_r(iv, round).value.to_bits() as u64;
                    assert_eq!(hd, ed, "cvtsi2sd v={v} w64={w64} rc={rc}");
                }
            }
            scope.exit(&mut mxcsr);
        }
        assert_eq!(read_fpcr(), orig_fpcr);
        assert_eq!(read_fpsr(), orig_fpsr);
    }
}
