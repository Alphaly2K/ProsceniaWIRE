//! Generic Standard `.NET BCL` Native High-Level Emulation (HLE) Shim Layer.
//!
//! 100% pure Rust, iOS No-JIT safe (zero runtime code generation), zero game- or
//! engine-specific logic. Accelerates hot pure-leaf `System.String` /
//! `System.Globalization.CompareInfo` / `Mono.Globalization.Unicode.SimpleCollator` /
//! `System.SpanHelpers` methods on AArch64 and Win64 x86-64 IL2CPP/CLR guests under
//! strict **fail-closed** semantics:
//!
//! - Never mutates any guest register or guest memory until ALL validation passes.
//! - Any null pointer, negative/out-of-bounds index or count, unsupported
//!   `StringComparison`/`CompareOptions`, non-ASCII / collation-sensitive culture
//!   character, missing return address, or unmapped/unreadable guest memory page returns
//!   [`HleResult::FallbackToGuest`] so the real guest function executes verbatim
//!   (preserving exact .NET exceptions and collation semantics).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use super::jit_arm64::JitCpuFrame;
use super::memory::GuestMemory;

/// Optional C-ABI sparse guest memory read callback used when an access misses the
/// lock-free `FlatArena` fast path (e.g. Win64 heap/stack addresses `>= FLAT_ARENA_SIZE`).
/// Must return `true` iff all `len` bytes were read cleanly without mutating guest state
/// (must fail closed on `PAGE_GUARD` / `PAGE_NOACCESS` / unmapped pages).
pub type SparseReadFn = unsafe extern "C" fn(*const c_void, u64, *mut u8, usize) -> bool;

/// Upper bound on a single sparse-fallback string copy (4 MiB = 2M UTF-16 code units).
/// Larger sparse strings fall back cleanly to guest code without risking host OOM.
const MAX_SPARSE_HLE_BYTES: usize = 4 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Public ABI constants (1:1 with `crates/wire-dllhost/include/wire_dllhost.h`)
// ---------------------------------------------------------------------------

pub const WIRE_HLE_NONE: u32 = 0;
/// `int System.String::IndexOf(string value, int startIndex, int count, StringComparison comparisonType)`
/// Instance method: `x0=this, x1=value, w2=startIndex, w3=count, w4=comparisonType[, x5=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_STR_INDEX_OF_VALUE_SC: u32 = 1;
/// `int System.String::IndexOf(string value, int startIndex, StringComparison comparisonType)`
/// Instance method: `x0=this, x1=value, w2=startIndex, w3=comparisonType[, x4=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_STR_INDEX_OF_VALUE_START_SC: u32 = 2;
/// `int System.String::IndexOf(char value, int startIndex, int count)`
/// Instance method: `x0=this, w1=value(u16), w2=startIndex, w3=count[, x4=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_STR_INDEX_OF_CHAR_COUNT: u32 = 3;
/// `char System.String::get_Chars(int index)`
/// Instance method: `x0=this, w1=index[, x2=MethodInfo*] -> w0 (zero-extended u16)`.
pub const WIRE_HLE_STR_GET_CHARS: u32 = 4;
/// `bool System.String::EqualsHelper(string strA, string strB)` (and 2-arg ordinal
/// `String.Equals(string, string)` / `this.Equals(string)` when both args are non-null).
/// `x0=strA, x1=strB[, x2=MethodInfo*] -> w0 (0 or 1)`. Null either arg falls back to guest.
pub const WIRE_HLE_STR_EQUALS_ORDINAL: u32 = 5;
/// `int System.String::CompareOrdinal(string strA, int indexA, string strB, int indexB, int length)`
/// Static method: `x0=strA, w1=indexA, x2=strB, w3=indexB, w4=length[, x5=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_STR_COMPARE_ORDINAL: u32 = 6;
/// `int System.Globalization.CompareInfo::IndexOf(string source, string value, int startIndex, int count, CompareOptions options)`
/// Instance method: `x0=this, x1=source, x2=value, w3=startIndex, w4=count, w5=options[, x6=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_COMPARE_INFO_INDEX_OF_5: u32 = 7;
/// `int Mono.Globalization.Unicode.SimpleCollator::IndexOf(string s, string target, int start, int length, CompareOptions opt)`
/// Instance method: `x0=this, x1=s, x2=target, w3=start, w4=length, w5=opt[, x6=MethodInfo*] -> w0 (i32)`.
pub const WIRE_HLE_SIMPLE_COLLATOR_INDEX_OF_5: u32 = 8;
/// `bool System.SpanHelpers::SequenceEqual(ref byte first, ref byte second, nuint length)`
/// Static method: `x0/rcx=first, x1/rdx=second, x2/r8=length(u64)[, x3/r9=MethodInfo*] -> w0/eax (0 or 1)`.
pub const WIRE_HLE_SPAN_SEQUENCE_EQUAL: u32 = 9;
/// `int System.SpanHelpers::IndexOf(ref byte searchSpace, byte value, int length)`
/// Static method: `x0/rcx=searchSpace, w1/dl=value(u8), w2/r8d=length(i32)[, x3/r9=MethodInfo*] -> w0/eax (i32)`.
pub const WIRE_HLE_SPAN_INDEX_OF_BYTE: u32 = 10;
/// `int System.SpanHelpers::IndexOf(ref byte searchSpace, byte value, nuint length)`
/// Static method: `x0/rcx=searchSpace, w1/dl=value(u8), x2/r8=length(u64)[, x3/r9=MethodInfo*] -> w0/eax (i32)`.
pub const WIRE_HLE_SPAN_INDEX_OF_BYTE_NUINT: u32 = 11;

// .NET `System.StringComparison` enum values.
const SC_CURRENT_CULTURE: i32 = 0;
const SC_CURRENT_CULTURE_IGNORE_CASE: i32 = 1;
const SC_INVARIANT_CULTURE: i32 = 2;
const SC_INVARIANT_CULTURE_IGNORE_CASE: i32 = 3;
const SC_ORDINAL: i32 = 4;
const SC_ORDINAL_IGNORE_CASE: i32 = 5;

// .NET `System.Globalization.CompareOptions` enum values.
const CO_NONE: i32 = 0;
const CO_IGNORE_CASE: i32 = 1;
const CO_ORDINAL_IGNORE_CASE: i32 = 0x1000_0000;
const CO_ORDINAL: i32 = 0x4000_0000;

/// Maximum layout field offset accepted by [`BclLayout::from_raw`] (fits packed 12-bit/16-bit representation).
pub const MAX_BCL_LAYOUT_OFFSET: u32 = 4095;

/// Returns `true` if `WIRE_DISABLE_BCL_HLE=1` is set in the environment.
#[inline]
pub fn bcl_hle_disabled() -> bool {
    std::env::var("WIRE_DISABLE_BCL_HLE").ok().as_deref() == Some("1")
}

/// Supported standard `.NET BCL` HLE method kinds.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BclHleKind {
    StrIndexOfValueSc = 1,
    StrIndexOfValueStartSc = 2,
    StrIndexOfCharCount = 3,
    StrGetChars = 4,
    StrEqualsOrdinal = 5,
    StrCompareOrdinal = 6,
    CompareInfoIndexOf5 = 7,
    SimpleCollatorIndexOf5 = 8,
    SpanSequenceEqual = 9,
    SpanIndexOfByte = 10,
    SpanIndexOfByteNuint = 11,
}

impl BclHleKind {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            WIRE_HLE_STR_INDEX_OF_VALUE_SC => Some(Self::StrIndexOfValueSc),
            WIRE_HLE_STR_INDEX_OF_VALUE_START_SC => Some(Self::StrIndexOfValueStartSc),
            WIRE_HLE_STR_INDEX_OF_CHAR_COUNT => Some(Self::StrIndexOfCharCount),
            WIRE_HLE_STR_GET_CHARS => Some(Self::StrGetChars),
            WIRE_HLE_STR_EQUALS_ORDINAL => Some(Self::StrEqualsOrdinal),
            WIRE_HLE_STR_COMPARE_ORDINAL => Some(Self::StrCompareOrdinal),
            WIRE_HLE_COMPARE_INFO_INDEX_OF_5 => Some(Self::CompareInfoIndexOf5),
            WIRE_HLE_SIMPLE_COLLATOR_INDEX_OF_5 => Some(Self::SimpleCollatorIndexOf5),
            WIRE_HLE_SPAN_SEQUENCE_EQUAL => Some(Self::SpanSequenceEqual),
            WIRE_HLE_SPAN_INDEX_OF_BYTE => Some(Self::SpanIndexOfByte),
            WIRE_HLE_SPAN_INDEX_OF_BYTE_NUINT => Some(Self::SpanIndexOfByteNuint),
            _ => None,
        }
    }
}

/// Managed object field offsets supplied by the host (`wire_hle_bcl_layout_t`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BclLayout {
    pub string_len_off: u16,
    pub string_chars_off: u16,
    pub array_len_off: u16,
    pub array_data_off: u16,
}

impl BclLayout {
    /// Validate and construct a [`BclLayout`] from raw ABI fields.
    #[inline]
    pub const fn from_raw(
        string_len_off: u32,
        string_chars_off: u32,
        array_len_off: u32,
        array_data_off: u32,
        flags: u32,
    ) -> Option<Self> {
        if flags != 0
            || string_len_off > MAX_BCL_LAYOUT_OFFSET
            || string_chars_off > MAX_BCL_LAYOUT_OFFSET
            || array_len_off > MAX_BCL_LAYOUT_OFFSET
            || array_data_off > MAX_BCL_LAYOUT_OFFSET
        {
            return None;
        }
        Some(Self {
            string_len_off: string_len_off as u16,
            string_chars_off: string_chars_off as u16,
            array_len_off: array_len_off as u16,
            array_data_off: array_data_off as u16,
        })
    }

    /// Standard 64-bit IL2CPP `Il2CppString` / `Il2CppArray` layout (`len=16, chars=20`).
    #[inline]
    pub const fn il2cpp_64() -> Self {
        Self {
            string_len_off: 16,
            string_chars_off: 20,
            array_len_off: 24,
            array_data_off: 32,
        }
    }
}

/// Guest calling convention ABI for a registered `.NET BCL` HLE method.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BclAbi {
    Arm64 = 0,
    Win64X64 = 1,
}

impl BclAbi {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Arm64),
            1 => Some(Self::Win64X64),
            _ => None,
        }
    }
}

/// Registered HLE binding (method kind + managed object layout + guest ABI).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BclHleEntry {
    pub kind: BclHleKind,
    pub layout: BclLayout,
    pub abi: BclAbi,
}

impl BclHleEntry {
    #[inline]
    pub const fn new(kind: BclHleKind, layout: BclLayout) -> Self {
        Self {
            kind,
            layout,
            abi: BclAbi::Arm64,
        }
    }

    #[inline]
    pub const fn new_with_abi(kind: BclHleKind, layout: BclLayout, abi: BclAbi) -> Self {
        Self { kind, layout, abi }
    }

    /// Pack into a single `u64` for lock-free embedding in `PackedOp::imm` and JIT trampolines.
    /// Bit layout:
    /// - `[0..6)`   : `kind` (`u6`, `1..=11`)
    /// - `[6..8)`   : `abi` (`u2`, `0 = Arm64`, `1 = Win64X64`)
    /// - `[8..24)`  : `string_len_off` (`u16`)
    /// - `[24..40)` : `string_chars_off` (`u16`)
    /// - `[40..52)` : `array_len_off` (`u12`, `<= 4095`)
    /// - `[52..64)` : `array_data_off` (`u12`, `<= 4095`)
    #[inline(always)]
    pub const fn pack(self) -> u64 {
        ((self.kind as u64) & 0x3F)
            | (((self.abi as u64) & 0x03) << 6)
            | ((self.layout.string_len_off as u64) << 8)
            | ((self.layout.string_chars_off as u64) << 24)
            | (((self.layout.array_len_off as u64) & 0x0FFF) << 40)
            | (((self.layout.array_data_off as u64) & 0x0FFF) << 52)
    }

    #[inline(always)]
    pub const fn unpack(bits: u64) -> Option<Self> {
        let Some(kind) = BclHleKind::from_u32((bits & 0x3F) as u32) else {
            return None;
        };
        let Some(abi) = BclAbi::from_u8(((bits >> 6) & 0x03) as u8) else {
            return None;
        };
        let layout = BclLayout {
            string_len_off: ((bits >> 8) & 0xFFFF) as u16,
            string_chars_off: ((bits >> 24) & 0xFFFF) as u16,
            array_len_off: ((bits >> 40) & 0x0FFF) as u16,
            array_data_off: ((bits >> 52) & 0x0FFF) as u16,
        };
        Some(Self { kind, layout, abi })
    }
}

/// Lock-free atomic hit/fallback counters shared across No-JIT, JIT, and all worker vCPUs.
#[derive(Default, Debug)]
pub struct BclHleStats {
    hits: AtomicU64,
    fallbacks: AtomicU64,
}

impl BclHleStats {
    #[inline]
    pub const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn record_hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn record_fallback(&self) {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn fallbacks(&self) -> u64 {
        self.fallbacks.load(Ordering::Relaxed)
    }
}

/// Strict fail-closed dispatch result.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HleResult {
    /// Call was completely satisfied; `gpr[0]` holds the return value (and for
    /// `BclAbi::Win64X64`, `gpr[4]`/`RSP` has been popped by 8), and control returns
    /// immediately to `ret_pc` (`gpr[30]` on ARM64, popped `[RSP]` on Win64X64).
    Handled { ret_pc: u64 },
    /// Precondition failed (null, OOB, non-ASCII culture, unmapped/sparse page, missing
    /// return address, etc.); NO guest register or memory was mutated and execution MUST
    /// continue at `guest_pc`.
    FallbackToGuest,
}

/// Safe, lock-free view over a guest `FlatArena` with optional non-zero `guest_base`
/// (e.g. Win64X64 `[0x1_0000_0000, 0x2_0000_0000)`) and optional sparse memory fallback
/// for fail-closed guest reads (e.g. Win64 high heap/stack outside the flat window).
#[derive(Copy, Clone)]
pub struct FlatMemView {
    mem_base: *const u8,
    perm_base: *const u8,
    arena_size: u64,
    guest_base: u64,
    sparse_read: Option<(SparseReadFn, *const c_void)>,
}

/// Guest byte buffer returned by [`FlatMemView::read_bytes`]: zero-copy on `FlatArena`,
/// zero-heap-alloc stack inline buffer for small sparse strings (`<= 256` bytes), and
/// bounded heap buffer for larger sparse strings.
enum GuestBytes<'a> {
    Borrowed(&'a [u8]),
    Inline { buf: [u8; 256], len: usize },
    Owned(Vec<u8>),
}

impl GuestBytes<'_> {
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Inline { buf, len } => &buf[..*len],
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    fn as_utf16(&self, char_len: usize) -> Utf16Slice<'_> {
        if char_len == 0 {
            return Utf16Slice::empty();
        }
        let bytes = self.as_slice();
        #[cfg(target_endian = "little")]
        {
            if (bytes.as_ptr() as usize & 1) == 0 {
                // SAFETY: `bytes.as_ptr()` is 2-byte aligned, `bytes.len() == char_len * 2`,
                // and target endianness is little-endian (matching UTF-16LE guest memory).
                let slice =
                    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, char_len) };
                return Utf16Slice::Aligned(slice);
            }
        }
        Utf16Slice::Bytes(bytes)
    }
}

impl FlatMemView {
    #[inline(always)]
    pub fn from_mem(mem: &GuestMemory) -> Self {
        let (mem_base, perm_base, arena_size) = mem.flat_arena_ptrs();
        Self {
            mem_base: mem_base as *const u8,
            perm_base,
            arena_size,
            guest_base: 0,
            sparse_read: None,
        }
    }

    #[inline(always)]
    pub const fn from_raw(mem_base: *const u8, perm_base: *const u8, arena_size: u64) -> Self {
        Self {
            mem_base,
            perm_base,
            arena_size,
            guest_base: 0,
            sparse_read: None,
        }
    }

    #[inline(always)]
    pub const fn from_raw_with_sparse(
        mem_base: *const u8,
        perm_base: *const u8,
        arena_size: u64,
        sparse_read: Option<(SparseReadFn, *const c_void)>,
    ) -> Self {
        Self {
            mem_base,
            perm_base,
            arena_size,
            guest_base: 0,
            sparse_read,
        }
    }

    #[inline(always)]
    pub const fn from_raw_with_base_and_sparse(
        mem_base: *const u8,
        perm_base: *const u8,
        arena_size: u64,
        guest_base: u64,
        sparse_read: Option<(SparseReadFn, *const c_void)>,
    ) -> Self {
        Self {
            mem_base,
            perm_base,
            arena_size,
            guest_base,
            sparse_read,
        }
    }

    #[inline(always)]
    pub const fn with_guest_base(mut self, guest_base: u64) -> Self {
        self.guest_base = guest_base;
        self
    }

    #[inline(always)]
    pub const fn with_sparse_read(
        mut self,
        cb: SparseReadFn,
        ctx: *const c_void,
    ) -> Self {
        self.sparse_read = Some((cb, ctx));
        self
    }

    /// Translate guest `ea` into a validated flat-arena byte offset (`ea - guest_base`)
    /// after verifying every spanned 4 KiB page has READ permission. Returns `None` on
    /// misaligned `guest_base`, out-of-window address, overflow, or non-readable page.
    #[inline(always)]
    fn checked_readable_offset(&self, ea: u64, byte_len: usize) -> Option<usize> {
        if self.mem_base.is_null()
            || self.perm_base.is_null()
            || self.arena_size == 0
            || (self.guest_base & 0xFFF) != 0
        {
            return None;
        }
        let off = ea.checked_sub(self.guest_base)?;
        if byte_len == 0 {
            return if off <= self.arena_size {
                Some(off as usize)
            } else {
                None
            };
        }
        let end = off.checked_add(byte_len as u64)?;
        if end > self.arena_size {
            return None;
        }
        let first_page = (off >> 12) as usize;
        let last_page = ((end - 1) >> 12) as usize;
        for page in first_page..=last_page {
            // SAFETY: `end <= self.arena_size`, so `page < (arena_size >> 12)`.
            // `perm_base` points to `arena_size / 4096` `AtomicU8` bytes valid for the arena lifetime.
            let perm = unsafe {
                (*(self.perm_base.add(page) as *const AtomicU8)).load(Ordering::Relaxed)
            };
            if (perm & 1) == 0 {
                return None;
            }
        }
        Some(off as usize)
    }

    #[inline(always)]
    fn read_u64(&self, ea: u64) -> Option<u64> {
        if let Some(off) = self.checked_readable_offset(ea, 8) {
            // SAFETY: `[off, off + 8)` is within `arena_size` and every spanned page has READ permission.
            return Some(u64::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off) as *const u64)
            }));
        }
        if let Some((cb, ctx)) = self.sparse_read {
            let mut buf = [0u8; 8];
            if unsafe { cb(ctx, ea, buf.as_mut_ptr(), 8) } {
                return Some(u64::from_le_bytes(buf));
            }
        }
        None
    }

    #[inline(always)]
    fn read_i32(&self, ea: u64) -> Option<i32> {
        if let Some(off) = self.checked_readable_offset(ea, 4) {
            // SAFETY: `[off, off + 4)` is within `arena_size` and every spanned page has READ permission.
            return Some(i32::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off) as *const i32)
            }));
        }
        if let Some((cb, ctx)) = self.sparse_read {
            let mut buf = [0u8; 4];
            if unsafe { cb(ctx, ea, buf.as_mut_ptr(), 4) } {
                return Some(i32::from_le_bytes(buf));
            }
        }
        None
    }

    #[inline(always)]
    fn read_u16(&self, ea: u64) -> Option<u16> {
        if let Some(off) = self.checked_readable_offset(ea, 2) {
            // SAFETY: `[off, off + 2)` is within `arena_size` and every spanned page has READ permission.
            return Some(u16::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off) as *const u16)
            }));
        }
        if let Some((cb, ctx)) = self.sparse_read {
            let mut buf = [0u8; 2];
            if unsafe { cb(ctx, ea, buf.as_mut_ptr(), 2) } {
                return Some(u16::from_le_bytes(buf));
            }
        }
        None
    }

    #[inline(always)]
    fn read_bytes(&self, ea: u64, byte_len: usize) -> Option<GuestBytes<'_>> {
        if byte_len == 0 {
            return Some(GuestBytes::Borrowed(&[]));
        }
        if let Some(off) = self.checked_readable_offset(ea, byte_len) {
            // SAFETY: `[off, off + byte_len)` is within `arena_size` and every spanned page has READ permission.
            return Some(GuestBytes::Borrowed(unsafe {
                std::slice::from_raw_parts(self.mem_base.add(off), byte_len)
            }));
        }
        self.read_bytes_sparse(ea, byte_len)
    }

    #[cold]
    #[inline(never)]
    fn read_bytes_sparse(&self, ea: u64, byte_len: usize) -> Option<GuestBytes<'_>> {
        let (cb, ctx) = self.sparse_read?;
        if byte_len > MAX_SPARSE_HLE_BYTES {
            return None;
        }
        let end = ea.checked_add(byte_len as u64)?;
        if byte_len <= 256 {
            let mut buf = [0u8; 256];
            if unsafe { cb(ctx, ea, buf.as_mut_ptr(), byte_len) } {
                return Some(GuestBytes::Inline { buf, len: byte_len });
            }
            return None;
        }
        // Probe both ends before allocating a larger host buffer so corrupted lengths fail fast.
        let mut probe = 0u8;
        if !unsafe { cb(ctx, ea, &mut probe, 1) } || !unsafe { cb(ctx, end - 1, &mut probe, 1) } {
            return None;
        }
        let mut vec = vec![0u8; byte_len];
        if unsafe { cb(ctx, ea, vec.as_mut_ptr(), byte_len) } {
            Some(GuestBytes::Owned(vec))
        } else {
            None
        }
    }

    #[inline(always)]
    fn read_utf16_bytes(&self, ea: u64, char_len: usize) -> Option<GuestBytes<'_>> {
        if char_len == 0 {
            return Some(GuestBytes::Borrowed(&[]));
        }
        let byte_len = char_len.checked_mul(2)?;
        self.read_bytes(ea, byte_len)
    }
}

/// Zero-copy view over a guest UTF-16LE code-unit slice (aligned fast path + unaligned fallback).
#[derive(Copy, Clone)]
enum Utf16Slice<'a> {
    #[cfg(target_endian = "little")]
    Aligned(&'a [u16]),
    Bytes(&'a [u8]),
}

impl<'a> Utf16Slice<'a> {
    #[inline(always)]
    const fn empty() -> Self {
        #[cfg(target_endian = "little")]
        {
            Self::Aligned(&[])
        }
        #[cfg(not(target_endian = "little"))]
        {
            Self::Bytes(&[])
        }
    }

    #[inline(always)]
    fn len(self) -> usize {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s.len(),
            Self::Bytes(b) => b.len() >> 1,
        }
    }

    #[inline(always)]
    fn get(self, idx: usize) -> u16 {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s[idx],
            Self::Bytes(b) => u16::from_le_bytes([b[idx * 2], b[idx * 2 + 1]]),
        }
    }

    #[inline]
    fn all_ascii(self) -> bool {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s.iter().all(|&c| c < 0x80),
            Self::Bytes(b) => (0..(b.len() >> 1)).all(|i| self.get(i) < 0x80),
        }
    }

    #[inline]
    fn all_culture_safe_ascii(self) -> bool {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s.iter().all(|&c| is_culture_safe_ascii(c)),
            Self::Bytes(b) => (0..(b.len() >> 1)).all(|i| is_culture_safe_ascii(self.get(i))),
        }
    }

    #[inline]
    fn all_printable_ascii(self) -> bool {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s.iter().all(|&c| is_printable_ascii(c)),
            Self::Bytes(b) => (0..(b.len() >> 1)).all(|i| is_printable_ascii(self.get(i))),
        }
    }

    #[inline]
    fn find_char(self, ch: u16) -> Option<usize> {
        match self {
            #[cfg(target_endian = "little")]
            Self::Aligned(s) => s.iter().position(|&c| c == ch),
            Self::Bytes(b) => (0..(b.len() >> 1)).find(|&i| self.get(i) == ch),
        }
    }
}

/// Pure printable ASCII `[0x20, 0x7E]` (including `'-'` `0x2D` and `'\''` `0x27`).
/// Under `CompareOptions.None` / `CompareOptions.IgnoreCase` (without `IgnoreSymbols`),
/// every code unit in `[0x20, 0x7E]` carries non-ignorable collation weight, and `'-'` /
/// `'\''` never equate to any other printable ASCII character.
#[inline(always)]
const fn is_printable_ascii(c: u16) -> bool {
    c >= 0x20 && c <= 0x7E
}

/// Pure printable ASCII `[0x20, 0x7E]` excluding `'-'` (0x2D) and `'\''` (0x27),
/// which are variable-weighted UCA collation characters in `.NET` culture-aware matching.
#[inline(always)]
const fn is_culture_safe_ascii(c: u16) -> bool {
    is_printable_ascii(c) && c != b'-' as u16 && c != b'\'' as u16
}

/// Fold ASCII uppercase `'A'..='Z'` to lowercase `'a'..='z'`.
#[inline(always)]
const fn fold_ascii_lower(c: u16) -> u16 {
    if c >= b'A' as u16 && c <= b'Z' as u16 {
        c | 0x20
    } else {
        c
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CmpMode {
    Ordinal,
    OrdinalIgnoreCase,
    CultureSensitive,
    CultureIgnoreCase,
}

#[inline(always)]
fn cmp_mode_from_string_comparison(sc: i32) -> Option<CmpMode> {
    match sc {
        SC_ORDINAL => Some(CmpMode::Ordinal),
        SC_ORDINAL_IGNORE_CASE => Some(CmpMode::OrdinalIgnoreCase),
        SC_CURRENT_CULTURE | SC_INVARIANT_CULTURE => Some(CmpMode::CultureSensitive),
        SC_CURRENT_CULTURE_IGNORE_CASE | SC_INVARIANT_CULTURE_IGNORE_CASE => {
            Some(CmpMode::CultureIgnoreCase)
        }
        _ => None,
    }
}

#[inline(always)]
fn cmp_mode_from_compare_options(opt: i32) -> Option<CmpMode> {
    match opt {
        CO_ORDINAL => Some(CmpMode::Ordinal),
        CO_ORDINAL_IGNORE_CASE => Some(CmpMode::OrdinalIgnoreCase),
        CO_NONE => Some(CmpMode::CultureSensitive),
        CO_IGNORE_CASE => Some(CmpMode::CultureIgnoreCase),
        _ => None,
    }
}

#[inline]
fn find_subslice_exact(hay: Utf16Slice<'_>, needle: Utf16Slice<'_>) -> Option<usize> {
    let nlen = needle.len();
    let hlen = hay.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > hlen {
        return None;
    }
    #[cfg(target_endian = "little")]
    if let (Utf16Slice::Aligned(h), Utf16Slice::Aligned(n)) = (hay, needle) {
        let first = n[0];
        if nlen == 1 {
            return h.iter().position(|&c| c == first);
        }
        let max_start = hlen - nlen;
        let mut pos = 0usize;
        while pos <= max_start {
            let rel = h[pos..=max_start].iter().position(|&c| c == first)?;
            let cand = pos + rel;
            if &h[cand + 1..cand + nlen] == &n[1..] {
                return Some(cand);
            }
            pos = cand + 1;
        }
        return None;
    }

    let first = needle.get(0);
    let max_start = hlen - nlen;
    'outer: for i in 0..=max_start {
        if hay.get(i) != first {
            continue;
        }
        for j in 1..nlen {
            if hay.get(i + j) != needle.get(j) {
                continue 'outer;
            }
        }
        return Some(i);
    }
    None
}

#[inline]
fn find_subslice_ascii_icase(hay: Utf16Slice<'_>, needle: Utf16Slice<'_>) -> Option<usize> {
    let nlen = needle.len();
    let hlen = hay.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > hlen {
        return None;
    }
    let first = fold_ascii_lower(needle.get(0));
    #[cfg(target_endian = "little")]
    if let (Utf16Slice::Aligned(h), Utf16Slice::Aligned(n)) = (hay, needle) {
        if nlen == 1 {
            return h.iter().position(|&c| fold_ascii_lower(c) == first);
        }
        let max_start = hlen - nlen;
        'outer_a: for i in 0..=max_start {
            if fold_ascii_lower(h[i]) != first {
                continue;
            }
            for j in 1..nlen {
                if fold_ascii_lower(h[i + j]) != fold_ascii_lower(n[j]) {
                    continue 'outer_a;
                }
            }
            return Some(i);
        }
        return None;
    }

    let max_start = hlen - nlen;
    'outer: for i in 0..=max_start {
        if fold_ascii_lower(hay.get(i)) != first {
            continue;
        }
        for j in 1..nlen {
            if fold_ascii_lower(hay.get(i + j)) != fold_ascii_lower(needle.get(j)) {
                continue 'outer;
            }
        }
        return Some(i);
    }
    None
}

#[inline]
fn starts_with_exact(hay: Utf16Slice<'_>, needle: Utf16Slice<'_>) -> bool {
    let nlen = needle.len();
    if nlen > hay.len() {
        return false;
    }
    #[cfg(target_endian = "little")]
    if let (Utf16Slice::Aligned(h), Utf16Slice::Aligned(n)) = (hay, needle) {
        return &h[..nlen] == n;
    }
    for i in 0..nlen {
        if hay.get(i) != needle.get(i) {
            return false;
        }
    }
    true
}

#[inline]
fn starts_with_ascii_icase(hay: Utf16Slice<'_>, needle: Utf16Slice<'_>) -> bool {
    let nlen = needle.len();
    if nlen > hay.len() {
        return false;
    }
    #[cfg(target_endian = "little")]
    if let (Utf16Slice::Aligned(h), Utf16Slice::Aligned(n)) = (hay, needle) {
        for i in 0..nlen {
            if fold_ascii_lower(h[i]) != fold_ascii_lower(n[i]) {
                return false;
            }
        }
        return true;
    }
    for i in 0..nlen {
        if fold_ascii_lower(hay.get(i)) != fold_ascii_lower(needle.get(i)) {
            return false;
        }
    }
    true
}

#[inline(always)]
fn read_string_len(mem: &FlatMemView, layout: BclLayout, str_ptr: u64) -> Option<i32> {
    if str_ptr == 0 {
        return None;
    }
    let len_addr = str_ptr.checked_add(layout.string_len_off as u64)?;
    let len = mem.read_i32(len_addr)?;
    if len < 0 {
        return None;
    }
    Some(len)
}

#[inline(always)]
fn string_chars_addr(layout: BclLayout, str_ptr: u64, start_idx: usize) -> Option<u64> {
    let base = str_ptr.checked_add(layout.string_chars_off as u64)?;
    let byte_off = (start_idx as u64).checked_mul(2)?;
    base.checked_add(byte_off)
}

/// Core substring search shared by `String.IndexOf`, `CompareInfo.IndexOf`, and
/// `SimpleCollator.IndexOf`. Returns `Some(result_i32)` when handled, or `None` to fall back.
#[inline]
fn eval_string_index_of(
    mem: &FlatMemView,
    layout: BclLayout,
    source_ptr: u64,
    value_ptr: u64,
    start: i32,
    count: i32,
    mode: CmpMode,
    strict_compare_info_bounds: bool,
) -> Option<i32> {
    let src_len = read_string_len(mem, layout, source_ptr)?;
    let val_len = read_string_len(mem, layout, value_ptr)?;
    if start < 0 || count < 0 || start > src_len || count > src_len - start {
        return None;
    }
    // Older Mono BCL `CompareInfo.IndexOf` / `SimpleCollator.IndexOf` throws
    // `ArgumentOutOfRangeException` when `source.Length > 0 && startIndex == source.Length`,
    // whereas .NET Core allows it when `count == 0`. Fall back so exact guest runtime rules apply.
    if strict_compare_info_bounds && src_len > 0 && start == src_len {
        return None;
    }

    // Empty needle always matches at `start` for valid bounds in .NET regardless of comparison mode.
    if val_len == 0 {
        return Some(start);
    }

    let start_u = start as usize;
    let count_u = count as usize;
    let val_u = val_len as usize;

    match mode {
        CmpMode::Ordinal => {
            if val_u > count_u {
                return Some(-1);
            }
            let hay_addr = string_chars_addr(layout, source_ptr, start_u)?;
            let needle_addr = string_chars_addr(layout, value_ptr, 0)?;
            let hay_buf = mem.read_utf16_bytes(hay_addr, count_u)?;
            let needle_buf = mem.read_utf16_bytes(needle_addr, val_u)?;
            let hay = hay_buf.as_utf16(count_u);
            let needle = needle_buf.as_utf16(val_u);
            Some(match find_subslice_exact(hay, needle) {
                Some(rel) => start + (rel as i32),
                None => -1,
            })
        }
        CmpMode::OrdinalIgnoreCase => {
            // Validate ASCII on both slices BEFORE returning -1 so invalid/non-ASCII or
            // unreadable memory falls back cleanly.
            let hay_addr = string_chars_addr(layout, source_ptr, start_u)?;
            let needle_addr = string_chars_addr(layout, value_ptr, 0)?;
            let hay_buf = mem.read_utf16_bytes(hay_addr, count_u)?;
            let needle_buf = mem.read_utf16_bytes(needle_addr, val_u)?;
            let hay = hay_buf.as_utf16(count_u);
            let needle = needle_buf.as_utf16(val_u);
            if !needle.all_ascii() || !hay.all_ascii() {
                return None;
            }
            if val_u > count_u {
                return Some(-1);
            }
            Some(match find_subslice_ascii_icase(hay, needle) {
                Some(rel) => start + (rel as i32),
                None => -1,
            })
        }
        CmpMode::CultureSensitive | CmpMode::CultureIgnoreCase => {
            // MUST validate ASCII character classes BEFORE checking `val_u > count_u`, because
            // UCA expansions (e.g. `"ß".IndexOf("ss")`) can match a longer needle in a shorter haystack!
            let hay_addr = string_chars_addr(layout, source_ptr, start_u)?;
            let needle_addr = string_chars_addr(layout, value_ptr, 0)?;
            let hay_buf = mem.read_utf16_bytes(hay_addr, count_u)?;
            let needle_buf = mem.read_utf16_bytes(needle_addr, val_u)?;
            let hay = hay_buf.as_utf16(count_u);
            let needle = needle_buf.as_utf16(val_u);

            let needle_safe = needle.all_culture_safe_ascii();
            if !needle_safe && !needle.all_printable_ascii() {
                return None;
            }
            let hay_safe = hay.all_culture_safe_ascii();
            if hay_safe && needle_safe {
                if val_u > count_u {
                    return Some(-1);
                }
                let found = if mode == CmpMode::CultureIgnoreCase {
                    find_subslice_ascii_icase(hay, needle)
                } else {
                    find_subslice_exact(hay, needle)
                };
                return Some(match found {
                    Some(rel) => start + (rel as i32),
                    None => -1,
                });
            }

            // Printable-ASCII culture-invariant fast paths for `'-'` (0x2D) / `'\''` (0x27)
            // under `CompareOptions.None` / `CompareOptions.IgnoreCase` (NO `IgnoreSymbols`).
            // At this point `needle` is guaranteed `all_printable_ascii()`.
            //
            // Rule A (Disjoint negative proof): `hay` is pure culture-safe ASCII (contains
            // neither `'-'` nor `'\''`, nor control/non-ASCII chars), while `!needle_safe`
            // guarantees `needle` contains `'-'` or `'\''` -> no match is possible.
            if hay_safe {
                return Some(-1);
            }
            if !hay.all_printable_ascii() {
                return None;
            }

            // Both `hay` and `needle` are printable ASCII (with `hay` containing `'-'`/`'\''`).
            // Rule B (Exact prefix match at `rel == 0`): no earlier match is possible.
            if val_u <= count_u {
                let prefix_match = if mode == CmpMode::CultureIgnoreCase {
                    starts_with_ascii_icase(hay, needle)
                } else {
                    starts_with_exact(hay, needle)
                };
                if prefix_match {
                    return Some(start);
                }
            }

            // Rule C (Single-char needle in printable ASCII): exact / ASCII-icase single-char
            // scan is 100% culture-exact even when `hay` contains `'-'` or `'\''`.
            if val_u == 1 {
                let found = if mode == CmpMode::CultureIgnoreCase {
                    find_subslice_ascii_icase(hay, needle)
                } else {
                    hay.find_char(needle.get(0))
                };
                return Some(match found {
                    Some(rel) => start + (rel as i32),
                    None => -1,
                });
            }

            // Multi-char non-prefix search when `hay` contains `'-'` or `'\''`: fall back to
            // real guest collation so word-sort / variable-weight semantics stay 100% exact.
            None
        }
    }
}

#[inline]
fn eval_str_index_of_char_count(
    mem: &FlatMemView,
    layout: BclLayout,
    this_ptr: u64,
    ch: u16,
    start: i32,
    count: i32,
) -> Option<i32> {
    let this_len = read_string_len(mem, layout, this_ptr)?;
    if start < 0 || count < 0 || start > this_len || count > this_len - start {
        return None;
    }
    if count == 0 {
        return Some(-1);
    }
    let hay_addr = string_chars_addr(layout, this_ptr, start as usize)?;
    let hay_buf = mem.read_utf16_bytes(hay_addr, count as usize)?;
    let hay = hay_buf.as_utf16(count as usize);
    Some(match hay.find_char(ch) {
        Some(rel) => start + (rel as i32),
        None => -1,
    })
}

#[inline]
fn eval_str_get_chars(
    mem: &FlatMemView,
    layout: BclLayout,
    this_ptr: u64,
    index: i32,
) -> Option<u16> {
    let this_len = read_string_len(mem, layout, this_ptr)?;
    if index < 0 || index >= this_len {
        return None;
    }
    let ch_addr = string_chars_addr(layout, this_ptr, index as usize)?;
    mem.read_u16(ch_addr)
}

#[inline]
fn eval_str_equals_ordinal(
    mem: &FlatMemView,
    layout: BclLayout,
    a_ptr: u64,
    b_ptr: u64,
) -> Option<bool> {
    let len_a = read_string_len(mem, layout, a_ptr)?;
    let len_b = read_string_len(mem, layout, b_ptr)?;
    if a_ptr == b_ptr {
        return Some(true);
    }
    if len_a != len_b {
        return Some(false);
    }
    if len_a == 0 {
        return Some(true);
    }
    let byte_len = (len_a as usize).checked_mul(2)?;
    let addr_a = string_chars_addr(layout, a_ptr, 0)?;
    let addr_b = string_chars_addr(layout, b_ptr, 0)?;
    let bytes_a = mem.read_bytes(addr_a, byte_len)?;
    let bytes_b = mem.read_bytes(addr_b, byte_len)?;
    Some(bytes_a.as_slice() == bytes_b.as_slice())
}

#[inline]
fn eval_str_compare_ordinal(
    mem: &FlatMemView,
    layout: BclLayout,
    str_a: u64,
    index_a: i32,
    str_b: u64,
    index_b: i32,
    length: i32,
) -> Option<i32> {
    let len_a = read_string_len(mem, layout, str_a)?;
    let len_b = read_string_len(mem, layout, str_b)?;
    if index_a < 0 || index_b < 0 || length < 0 || index_a > len_a || index_b > len_b {
        return None;
    }
    let count_a = length.min(len_a - index_a) as usize;
    let count_b = length.min(len_b - index_b) as usize;
    let cmp_len = count_a.min(count_b);
    if cmp_len > 0 {
        let addr_a = string_chars_addr(layout, str_a, index_a as usize)?;
        let addr_b = string_chars_addr(layout, str_b, index_b as usize)?;
        let sa_buf = mem.read_utf16_bytes(addr_a, cmp_len)?;
        let sb_buf = mem.read_utf16_bytes(addr_b, cmp_len)?;
        let sa = sa_buf.as_utf16(cmp_len);
        let sb = sb_buf.as_utf16(cmp_len);
        #[cfg(target_endian = "little")]
        if let (Utf16Slice::Aligned(a), Utf16Slice::Aligned(b)) = (sa, sb) {
            for i in 0..cmp_len {
                if a[i] != b[i] {
                    return Some((a[i] as i32) - (b[i] as i32));
                }
            }
            return Some((count_a as i32) - (count_b as i32));
        }
        for i in 0..cmp_len {
            let ca = sa.get(i);
            let cb = sb.get(i);
            if ca != cb {
                return Some((ca as i32) - (cb as i32));
            }
        }
    }
    Some((count_a as i32) - (count_b as i32))
}

#[inline]
fn eval_span_sequence_equal(
    mem: &FlatMemView,
    first_ptr: u64,
    second_ptr: u64,
    length: u64,
) -> Option<bool> {
    if length == 0 {
        return Some(true);
    }
    if first_ptr == 0 || second_ptr == 0 {
        return None;
    }
    // Matches .NET `SpanHelpers.SequenceEqual`: `Unsafe.AreSame(ref first, ref second)`
    // short-circuits to `true` without dereferencing memory.
    if first_ptr == second_ptr {
        return Some(true);
    }
    let byte_len = usize::try_from(length).ok()?;
    let bytes_a = mem.read_bytes(first_ptr, byte_len)?;
    let bytes_b = mem.read_bytes(second_ptr, byte_len)?;
    Some(bytes_a.as_slice() == bytes_b.as_slice())
}

#[inline]
fn eval_span_index_of_byte(
    mem: &FlatMemView,
    search_space: u64,
    value: u8,
    length: u64,
) -> Option<i32> {
    if length == 0 {
        return Some(-1);
    }
    if search_space == 0 || length > (i32::MAX as u64) {
        return None;
    }
    let byte_len = usize::try_from(length).ok()?;
    let bytes = mem.read_bytes(search_space, byte_len)?;
    Some(match bytes.as_slice().iter().position(|&b| b == value) {
        Some(pos) => pos as i32,
        None => -1,
    })
}

#[inline(always)]
fn read_win64_stack_u64(mem: &FlatMemView, rsp: u64, disp: u64) -> Option<u64> {
    let addr = rsp.checked_add(disp)?;
    mem.read_u64(addr)
}

/// Dispatch a registered `.NET BCL` HLE call against AArch64 (`BclAbi::Arm64`) or
/// Win64 Microsoft x86-64 (`BclAbi::Win64X64`) guest registers and memory.
///
/// Register mapping:
/// - `Arm64`: `x0..x5 = gpr[0..6]`, return value in `gpr[0]`, returns `ret_pc = gpr[30]`.
/// - `Win64X64`: `RCX=gpr[1]`, `RDX=gpr[2]`, `R8=gpr[8]`, `R9=gpr[9]`, stack args
///   `[RSP+0x28]` / `[RSP+0x30]`, return address popped from `[RSP]` (`gpr[4] += 8`),
///   return value in `RAX=gpr[0]`.
///
/// Strict fail-closed invariant: on [`HleResult::FallbackToGuest`], `gpr` (including
/// `RAX`/`x0` and `RSP`) is NEVER modified.
#[inline]
pub fn dispatch(
    entry: BclHleEntry,
    gpr: &mut [u64; 32],
    mem: FlatMemView,
    stats: Option<&BclHleStats>,
) -> HleResult {
    let layout = entry.layout;

    let win64_ret: Option<(u64, u64)> = match entry.abi {
        BclAbi::Arm64 => None,
        BclAbi::Win64X64 => {
            let rsp = gpr[4];
            let Some(new_rsp) = rsp.checked_add(8) else {
                if let Some(st) = stats {
                    st.record_fallback();
                }
                return HleResult::FallbackToGuest;
            };
            let Some(ret_pc) = mem.read_u64(rsp).filter(|&pc| pc != 0) else {
                if let Some(st) = stats {
                    st.record_fallback();
                }
                return HleResult::FallbackToGuest;
            };
            Some((ret_pc, new_rsp))
        }
    };

    let arg = |idx: usize| -> Option<u64> {
        match entry.abi {
            BclAbi::Arm64 => Some(gpr[idx]),
            BclAbi::Win64X64 => match idx {
                0 => Some(gpr[1]), // RCX
                1 => Some(gpr[2]), // RDX
                2 => Some(gpr[8]), // R8
                3 => Some(gpr[9]), // R9
                4 => read_win64_stack_u64(&mem, gpr[4], 0x28),
                5 => read_win64_stack_u64(&mem, gpr[4], 0x30),
                _ => None,
            },
        }
    };

    let ret: Option<u64> = match entry.kind {
        BclHleKind::StrIndexOfValueSc => (|| {
            let this_ptr = arg(0)?;
            let value_ptr = arg(1)?;
            let start = arg(2)? as u32 as i32;
            let count = arg(3)? as u32 as i32;
            let sc = arg(4)? as u32 as i32;
            let mode = cmp_mode_from_string_comparison(sc)?;
            eval_string_index_of(&mem, layout, this_ptr, value_ptr, start, count, mode, false)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::StrIndexOfValueStartSc => (|| {
            let this_ptr = arg(0)?;
            let value_ptr = arg(1)?;
            let start = arg(2)? as u32 as i32;
            let sc = arg(3)? as u32 as i32;
            let mode = cmp_mode_from_string_comparison(sc)?;
            let src_len = read_string_len(&mem, layout, this_ptr)?;
            if start < 0 || start > src_len {
                return None;
            }
            let count = src_len - start;
            eval_string_index_of(&mem, layout, this_ptr, value_ptr, start, count, mode, false)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::StrIndexOfCharCount => (|| {
            let this_ptr = arg(0)?;
            let ch = arg(1)? as u16;
            let start = arg(2)? as u32 as i32;
            let count = arg(3)? as u32 as i32;
            eval_str_index_of_char_count(&mem, layout, this_ptr, ch, start, count)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::StrGetChars => (|| {
            let this_ptr = arg(0)?;
            let index = arg(1)? as u32 as i32;
            eval_str_get_chars(&mem, layout, this_ptr, index).map(|ch| ch as u64)
        })(),
        BclHleKind::StrEqualsOrdinal => (|| {
            let a_ptr = arg(0)?;
            let b_ptr = arg(1)?;
            eval_str_equals_ordinal(&mem, layout, a_ptr, b_ptr).map(|eq| if eq { 1 } else { 0 })
        })(),
        BclHleKind::StrCompareOrdinal => (|| {
            let str_a = arg(0)?;
            let index_a = arg(1)? as u32 as i32;
            let str_b = arg(2)?;
            let index_b = arg(3)? as u32 as i32;
            let length = arg(4)? as u32 as i32;
            eval_str_compare_ordinal(&mem, layout, str_a, index_a, str_b, index_b, length)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::CompareInfoIndexOf5 | BclHleKind::SimpleCollatorIndexOf5 => (|| {
            let this_ptr = arg(0)?;
            if this_ptr == 0 {
                return None;
            }
            let source_ptr = arg(1)?;
            let value_ptr = arg(2)?;
            let start = arg(3)? as u32 as i32;
            let count = arg(4)? as u32 as i32;
            let options = arg(5)? as u32 as i32;
            let mode = cmp_mode_from_compare_options(options)?;
            eval_string_index_of(&mem, layout, source_ptr, value_ptr, start, count, mode, true)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::SpanSequenceEqual => (|| {
            let first_ptr = arg(0)?;
            let second_ptr = arg(1)?;
            let length = arg(2)?;
            eval_span_sequence_equal(&mem, first_ptr, second_ptr, length)
                .map(|eq| if eq { 1 } else { 0 })
        })(),
        BclHleKind::SpanIndexOfByte => (|| {
            let search_space = arg(0)?;
            let value = arg(1)? as u8;
            let length = arg(2)? as u32 as i32;
            if length < 0 {
                return None;
            }
            eval_span_index_of_byte(&mem, search_space, value, length as u64)
                .map(|r| r as u32 as u64)
        })(),
        BclHleKind::SpanIndexOfByteNuint => (|| {
            let search_space = arg(0)?;
            let value = arg(1)? as u8;
            let length = arg(2)?;
            eval_span_index_of_byte(&mem, search_space, value, length)
                .map(|r| r as u32 as u64)
        })(),
    };

    if let Some(val) = ret {
        gpr[0] = val;
        let ret_pc = match win64_ret {
            Some((pc, new_rsp)) => {
                gpr[4] = new_rsp;
                pc
            }
            None => gpr[30],
        };
        if let Some(st) = stats {
            st.record_hit();
        }
        HleResult::Handled { ret_pc }
    } else {
        if let Some(st) = stats {
            st.record_fallback();
        }
        HleResult::FallbackToGuest
    }
}

/// C-ABI trampoline invoked directly from `SharedJitCache` pinned BCL HLE stubs.
///
/// Returns `1` on [`HleResult::Handled`] (with `(*frame).gpr[0]` updated, `(*frame).gpr[4]`
/// popped by 8 for `Win64X64`, and `(*frame).pc = ret_pc`), or `0` on
/// [`HleResult::FallbackToGuest`] (leaving all guest registers and memory untouched).
pub unsafe extern "C" fn bcl_hle_jit_trampoline(
    packed_entry: u64,
    frame: *mut JitCpuFrame,
    stats_ptr: *const BclHleStats,
) -> u32 {
    if frame.is_null() {
        return 0;
    }
    let Some(entry) = BclHleEntry::unpack(packed_entry) else {
        return 0;
    };
    let fr = &mut *frame;
    let sparse_read = fr.hle_sparse_read.map(|cb| (cb, fr.hle_sparse_ctx));
    let view = FlatMemView::from_raw_with_base_and_sparse(
        fr.flat_mem_base as *const u8,
        fr.flat_perm_base,
        fr.flat_arena_size,
        fr.flat_guest_base,
        sparse_read,
    );
    let stats = if stats_ptr.is_null() {
        None
    } else {
        Some(&*stats_ptr)
    };
    match dispatch(entry, &mut fr.gpr, view, stats) {
        HleResult::Handled { ret_pc } => {
            fr.pc = ret_pc;
            1
        }
        HleResult::FallbackToGuest => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::memory::{GuestMemory, Perm};

    const LAYOUT: BclLayout = BclLayout::il2cpp_64();

    fn alloc_il2cpp_string(mem: &GuestMemory, units: &[u16]) -> u64 {
        let total = (LAYOUT.string_chars_off as usize) + (units.len() + 1) * 2;
        let addr = mem.alloc(total as u64, 8).unwrap();
        let mut buf = vec![0u8; total];
        let lo = LAYOUT.string_len_off as usize;
        buf[lo..lo + 4].copy_from_slice(&(units.len() as i32).to_le_bytes());
        let co = LAYOUT.string_chars_off as usize;
        for (i, &u) in units.iter().enumerate() {
            buf[co + i * 2..co + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        mem.write_bytes(addr, &buf).unwrap();
        addr
    }

    fn alloc_utf16_str(mem: &GuestMemory, s: &str) -> u64 {
        let units: Vec<u16> = s.encode_utf16().collect();
        alloc_il2cpp_string(mem, &units)
    }

    const ARM64_LR: u64 = 0x1234_5678;
    const ARM64_HANDLED: HleResult = HleResult::Handled { ret_pc: ARM64_LR };

    fn call_hle(
        mem: &GuestMemory,
        kind: BclHleKind,
        args: &[u64],
        stats: &BclHleStats,
    ) -> (HleResult, [u64; 32]) {
        let mut gpr = [0xDEAD_BEEF_CAFE_0000u64; 32];
        for (i, &a) in args.iter().enumerate() {
            gpr[i] = a;
        }
        gpr[30] = ARM64_LR;
        let before = gpr;
        let res = dispatch(
            BclHleEntry::new(kind, LAYOUT),
            &mut gpr,
            FlatMemView::from_mem(mem),
            Some(stats),
        );
        if res == HleResult::FallbackToGuest {
            // Strict fail-closed: ZERO register mutation on fallback!
            assert_eq!(gpr, before, "fallback mutated guest registers for {kind:?}");
        } else {
            assert_eq!(res, ARM64_HANDLED);
            // Non-return registers must remain untouched.
            assert_eq!(&gpr[1..], &before[1..]);
        }
        (res, gpr)
    }

    #[test]
    fn pack_unpack_roundtrip_all_kinds() {
        let layout = BclLayout::from_raw(16, 20, 24, 32, 0).unwrap();
        for raw in 1..=11 {
            let kind = BclHleKind::from_u32(raw).unwrap();
            let entry = BclHleEntry::new(kind, layout);
            assert_eq!(entry.abi, BclAbi::Arm64);
            assert_eq!(BclHleEntry::unpack(entry.pack()), Some(entry));

            let entry_x64 = BclHleEntry::new_with_abi(kind, layout, BclAbi::Win64X64);
            assert_eq!(entry_x64.abi, BclAbi::Win64X64);
            assert_eq!(BclHleEntry::unpack(entry_x64.pack()), Some(entry_x64));
            assert_ne!(entry.pack(), entry_x64.pack());
        }
        // Invalid ABI encoding (2 or 3) in bits [6..8) must unpack to None.
        let bad_abi_bits = BclHleEntry::new(BclHleKind::StrGetChars, layout).pack() | (2 << 6);
        assert!(BclHleEntry::unpack(bad_abi_bits).is_none());
        assert!(BclHleKind::from_u32(WIRE_HLE_NONE).is_none());
        assert!(BclHleKind::from_u32(12).is_none());
        assert!(BclLayout::from_raw(16, 20, 24, 32, 1).is_none());
        assert!(BclLayout::from_raw(5000, 20, 0, 0, 0).is_none());
    }

    #[test]
    fn str_index_of_value_sc_comprehensive() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let hay = alloc_utf16_str(&mem, "Hello World, Hello Unity!");
        let empty = alloc_utf16_str(&mem, "");
        let needle_world = alloc_utf16_str(&mem, "World");
        let needle_world_lc = alloc_utf16_str(&mem, "world");
        let needle_hello = alloc_utf16_str(&mem, "Hello");
        let needle_miss = alloc_utf16_str(&mem, "Missing");
        let hay_cjk = alloc_utf16_str(&mem, "abc你好世界🚀xyz");
        let needle_cjk = alloc_utf16_str(&mem, "世界🚀");
        let hay_hyphen = alloc_utf16_str(&mem, "co-op");
        let hay_apos = alloc_utf16_str(&mem, "don't");
        let needle_coop = alloc_utf16_str(&mem, "coop");
        let needle_op = alloc_utf16_str(&mem, "op");
        let hay_ctrl = alloc_utf16_str(&mem, "ab\tcd");
        let needle_cd = alloc_utf16_str(&mem, "cd");

        // 1. Ordinal: hit, miss, non-zero start, bounded count, upper-32 garbage in w2/w3/w4
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[
                hay,
                needle_hello,
                0xFFFF_0000_0000_0001, // w2 = 1
                0xAAAA_0000_0000_0012, // w3 = 18
                0xBBBB_0000_0000_0004, // w4 = Ordinal (4)
            ],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 13);

        // Bounded count excludes second "Hello"
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay, needle_hello, 1, 15, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, -1);
        assert_eq!(g[0], 0xFFFF_FFFF);

        // Miss
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay, needle_miss, 0, 25, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, -1);

        // Empty needle -> startIndex (including start == len, count == 0)
        for sc in 0..=5 {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay, empty, 7, 10, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 7);

            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay, empty, 25, 0, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 25);

            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[empty, empty, 0, 0, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 0);
        }

        // Empty haystack + non-empty needle -> -1
        for sc in [SC_ORDINAL, SC_ORDINAL_IGNORE_CASE, SC_CURRENT_CULTURE, SC_INVARIANT_CULTURE] {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[empty, needle_world, 0, 0, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, -1);
        }

        // 2. OrdinalIgnoreCase: ASCII hit/miss + non-ASCII fallback
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay, needle_world_lc, 0, 25, SC_ORDINAL_IGNORE_CASE as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 6);

        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay_cjk, needle_cjk, 0, 12, SC_ORDINAL_IGNORE_CASE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // 3. CJK + emoji UTF-16 surrogate pairs: Ordinal HANDLED, culture FALLBACK
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay_cjk, needle_cjk, 0, 12, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        // "abc"(3) + "你好"(2) = 5; "世界"(2) + "🚀"(2 UTF-16 surrogates)
        assert_eq!(g[0] as u32 as i32, 5);

        for sc in [
            SC_CURRENT_CULTURE,
            SC_CURRENT_CULTURE_IGNORE_CASE,
            SC_INVARIANT_CULTURE,
            SC_INVARIANT_CULTURE_IGNORE_CASE,
        ] {
            let (r, _) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay_cjk, needle_cjk, 0, 12, sc as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }

        // 4. Culture-sensitive & CultureIgnoreCase on pure safe ASCII -> HANDLED
        for sc in [SC_CURRENT_CULTURE, SC_INVARIANT_CULTURE] {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay, needle_world, 0, 25, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 6);

            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay, needle_world_lc, 0, 25, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, -1);
        }
        for sc in [SC_CURRENT_CULTURE_IGNORE_CASE, SC_INVARIANT_CULTURE_IGNORE_CASE] {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay, needle_world_lc, 0, 25, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 6);
        }

        // 5. Culture '-' / '\'' / control char -> FALLBACK (even if needle is longer!)
        for &(h, n, len) in &[
            (hay_hyphen, needle_coop, 5u64),
            (hay_hyphen, needle_op, 5u64),
            (hay_apos, needle_op, 5u64),
            (hay_ctrl, needle_cd, 5u64),
        ] {
            let (r, _) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[h, n, 0, len, SC_CURRENT_CULTURE as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }
        // Culture expansion guard: `"ß".IndexOf("ss")` MUST fall back, not return -1!
        let hay_eszett = alloc_utf16_str(&mem, "ß");
        let needle_ss = alloc_utf16_str(&mem, "ss");
        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay_eszett, needle_ss, 0, 1, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // 6. Null / negative / OOB / invalid StringComparison -> FALLBACK
        let neg1 = (-1i32) as u32 as u64;
        for args in [
            [0, needle_world, 0, 5, SC_ORDINAL as u64],
            [hay, 0, 0, 5, SC_ORDINAL as u64],
            [hay, needle_world, neg1, 5, SC_ORDINAL as u64],
            [hay, needle_world, 0, neg1, SC_ORDINAL as u64],
            [hay, needle_world, 26, 0, SC_ORDINAL as u64],
            [hay, needle_world, 20, 6, SC_ORDINAL as u64],
            [hay, needle_world, 0, 25, 6],
            [hay, needle_world, 0, 25, neg1],
        ] {
            let (r, _) = call_hle(&mem, BclHleKind::StrIndexOfValueSc, &args, &stats);
            assert_eq!(r, HleResult::FallbackToGuest);
        }

        assert!(stats.hits() > 0);
        assert!(stats.fallbacks() > 0);
    }

    #[test]
    fn str_index_of_value_start_sc_and_char_and_get_chars() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let hay = alloc_utf16_str(&mem, "alpha/beta/gamma");
        let needle = alloc_utf16_str(&mem, "BETA");

        // IndexOf(value, start, StringComparison)
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueStartSc,
            &[hay, needle, 5, SC_ORDINAL_IGNORE_CASE as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 6);

        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueStartSc,
            &[hay, needle, 17, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // IndexOf(char, start, count) including CJK/surrogate code units
        let mixed = alloc_utf16_str(&mem, "a中b🚀c");
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, '中' as u64, 0, 6],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 1);

        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, 'c' as u64, 2, 4],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 5);

        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, 'a' as u64, 1, 5],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, -1);

        // count == 0 -> -1
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, 'a' as u64, 6, 0],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, -1);

        // OOB char index -> fallback
        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, 'a' as u64, 5, 2],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // String.get_Chars(index)
        let (r, g) = call_hle(&mem, BclHleKind::StrGetChars, &[mixed, 1], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], '中' as u64);

        for bad_idx in [6u64, (-1i32) as u32 as u64] {
            let (r, _) = call_hle(&mem, BclHleKind::StrGetChars, &[mixed, bad_idx], &stats);
            assert_eq!(r, HleResult::FallbackToGuest);
        }
        let (r, _) = call_hle(&mem, BclHleKind::StrGetChars, &[0, 0], &stats);
        assert_eq!(r, HleResult::FallbackToGuest);
    }

    #[test]
    fn str_equals_and_compare_ordinal() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let s1 = alloc_utf16_str(&mem, "Proscenia✨");
        let s2 = alloc_utf16_str(&mem, "Proscenia✨");
        let s3 = alloc_utf16_str(&mem, "Proscenia!");
        let s4 = alloc_utf16_str(&mem, "Proscenia");
        let empty = alloc_utf16_str(&mem, "");

        // EqualsOrdinal: equal distinct pointers, identical pointer, different chars, different lens, empty, nulls
        let (r, g) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &[s1, s2], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], 1);

        let (r, g) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &[s1, s1], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], 1);

        let (r, g) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &[s1, s3], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], 0);

        let (r, g) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &[s1, s4], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], 0);

        let (r, g) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &[empty, empty], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0], 1);

        for pair in [[0, s1], [s1, 0], [0, 0]] {
            let (r, _) = call_hle(&mem, BclHleKind::StrEqualsOrdinal, &pair, &stats);
            assert_eq!(r, HleResult::FallbackToGuest);
        }

        // CompareOrdinal(strA, indexA, strB, indexB, length)
        let a = alloc_utf16_str(&mem, "xxabc");
        let b = alloc_utf16_str(&mem, "yabcz");
        let (r, g) = call_hle(&mem, BclHleKind::StrCompareOrdinal, &[a, 2, b, 1, 3], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 0);

        // Length extends past strA end -> countA(3) - countB(4) = -1
        let (r, g) = call_hle(&mem, BclHleKind::StrCompareOrdinal, &[a, 2, b, 1, 10], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, -1);

        // Char diff 'a' - 'c' = -2
        let c = alloc_utf16_str(&mem, "cbc");
        let (r, g) = call_hle(&mem, BclHleKind::StrCompareOrdinal, &[a, 2, c, 0, 3], &stats);
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, ('a' as i32) - ('c' as i32));

        // Null / negative / OOB -> fallback
        let neg1 = (-1i32) as u32 as u64;
        for args in [
            [0, 0, b, 0, 1],
            [a, 0, 0, 0, 1],
            [a, neg1, b, 0, 1],
            [a, 0, b, neg1, 1],
            [a, 0, b, 0, neg1],
            [a, 6, b, 0, 1],
            [a, 0, b, 6, 1],
        ] {
            let (r, _) = call_hle(&mem, BclHleKind::StrCompareOrdinal, &args, &stats);
            assert_eq!(r, HleResult::FallbackToGuest);
        }
    }

    #[test]
    fn compare_info_and_simple_collator_index_of_5() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let fake_this = mem.alloc(64, 8).unwrap();
        let hay = alloc_utf16_str(&mem, "Assets/Scripts/BootInit.cs");
        let needle = alloc_utf16_str(&mem, "bootinit");
        let hay_cjk = alloc_utf16_str(&mem, "路径/启动");
        let needle_cjk = alloc_utf16_str(&mem, "启动");

        for kind in [
            BclHleKind::CompareInfoIndexOf5,
            BclHleKind::SimpleCollatorIndexOf5,
        ] {
            // CompareOptions.IgnoreCase (1) on pure ASCII -> handled
            let (r, g) = call_hle(
                &mem,
                kind,
                &[fake_this, hay, needle, 0, 26, CO_IGNORE_CASE as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 15);

            // CompareOptions.None (0) case mismatch -> -1
            let (r, g) = call_hle(
                &mem,
                kind,
                &[fake_this, hay, needle, 0, 26, CO_NONE as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, -1);

            // CompareOptions.Ordinal (0x40000000) on CJK -> handled
            let (r, g) = call_hle(
                &mem,
                kind,
                &[fake_this, hay_cjk, needle_cjk, 0, 5, CO_ORDINAL as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 3);

            // CompareOptions.OrdinalIgnoreCase (0x10000000) on ASCII -> handled
            let (r, g) = call_hle(
                &mem,
                kind,
                &[fake_this, hay, needle, 7, 19, CO_ORDINAL_IGNORE_CASE as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, 15);

            // Unsupported CompareOptions (IgnoreNonSpace=2, IgnoreSymbols=4, StringSort=0x20000000) -> fallback
            for bad_opt in [2u64, 4, 3, 0x2000_0000, 0x4000_0001] {
                let (r, _) = call_hle(
                    &mem,
                    kind,
                    &[fake_this, hay, needle, 0, 26, bad_opt],
                    &stats,
                );
                assert_eq!(r, HleResult::FallbackToGuest);
            }

            // Null `this` -> fallback
            let (r, _) = call_hle(
                &mem,
                kind,
                &[0, hay, needle, 0, 26, CO_ORDINAL as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);

            // `start == src_len && src_len > 0` -> defensive fallback (Mono vs CoreCLR difference)
            let empty = alloc_utf16_str(&mem, "");
            let (r, _) = call_hle(
                &mem,
                kind,
                &[fake_this, hay, empty, 26, 0, CO_NONE as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }
    }

    #[test]
    fn multipage_and_unreadable_page_fail_closed() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        // Map 2 adjacent pages: page 0 readable, page 1 readable, then make page 1 NOACCESS!
        let base = 0x2100_0000u64;
        mem.map_region(base, 0x2000, Perm::RW).unwrap();

        // Place an Il2CppString near the end of page 0 so its characters cross into page 1!
        let str_addr = base + 0x0FF0;
        let units: Vec<u16> = "ABCDEFGHIJ".encode_utf16().collect();
        let mut buf = vec![0u8; (LAYOUT.string_chars_off as usize) + units.len() * 2];
        buf[LAYOUT.string_len_off as usize..LAYOUT.string_len_off as usize + 4]
            .copy_from_slice(&(units.len() as i32).to_le_bytes());
        for (i, &u) in units.iter().enumerate() {
            let o = LAYOUT.string_chars_off as usize + i * 2;
            buf[o..o + 2].copy_from_slice(&u.to_le_bytes());
        }
        mem.write_bytes(str_addr, &buf).unwrap();

        let needle = alloc_utf16_str(&mem, "GHI");
        let (r, g) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[str_addr, needle, 0, 10, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, ARM64_HANDLED);
        assert_eq!(g[0] as u32 as i32, 6);

        // Now strip READ permission from page 1 -> MUST fail-closed cleanly (zero panic/SIGSEGV)!
        mem.set_perm(base + 0x1000, 0x1000, Perm::NONE).unwrap();
        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[str_addr, needle, 0, 10, SC_ORDINAL as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // Unmapped address outside flat arena -> fail-closed
        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrGetChars,
            &[0xFFFF_FFFF_0000_0000, 0],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);
    }

    // -----------------------------------------------------------------------
    // Win64 x86-64 Microsoft ABI unit tests (all 8 primitives, stack args,
    // `[RSP]` pop, sparse fallback >= FLAT_ARENA_SIZE, fail-closed untouched)
    // -----------------------------------------------------------------------

    const WIN64_RET_PC: u64 = 0x0000_0001_4000_1234;

    /// Set up a Win64 x86-64 call frame on `mem` at `rsp`:
    /// - `[rsp + 0x00]` = `ret_pc`
    /// - `[rsp + 0x28]` = `args[4]` (if present)
    /// - `[rsp + 0x30]` = `args[5]` (if present)
    /// - `RCX=gpr[1]`, `RDX=gpr[2]`, `R8=gpr[8]`, `R9=gpr[9]`, `RSP=gpr[4]`.
    fn call_hle_win64_view(
        view: FlatMemView,
        write_u64: &mut impl FnMut(u64, u64),
        kind: BclHleKind,
        rsp: u64,
        ret_pc: u64,
        args: &[u64],
        stats: &BclHleStats,
    ) -> (HleResult, [u64; 32]) {
        write_u64(rsp, ret_pc);
        if args.len() > 4 {
            write_u64(rsp + 0x28, args[4]);
        }
        if args.len() > 5 {
            write_u64(rsp + 0x30, args[5]);
        }
        let mut gpr = [0xBEEF_CAFE_DEAD_0000u64; 32];
        gpr[4] = rsp;
        if !args.is_empty() {
            gpr[1] = args[0]; // RCX
        }
        if args.len() > 1 {
            gpr[2] = args[1]; // RDX
        }
        if args.len() > 2 {
            gpr[8] = args[2]; // R8
        }
        if args.len() > 3 {
            gpr[9] = args[3]; // R9
        }
        let before = gpr;
        let res = dispatch(
            BclHleEntry::new_with_abi(kind, LAYOUT, BclAbi::Win64X64),
            &mut gpr,
            view,
            Some(stats),
        );
        match res {
            HleResult::FallbackToGuest => {
                // Strict fail-closed: ZERO register mutation (including RAX and RSP)!
                assert_eq!(gpr, before, "Win64 fallback mutated registers for {kind:?}");
            }
            HleResult::Handled { ret_pc: got_ret } => {
                assert_eq!(got_ret, ret_pc);
                assert_eq!(gpr[4], rsp + 8, "Win64 must pop return address (RSP += 8)");
                for i in 1..32 {
                    if i == 4 {
                        continue;
                    }
                    assert_eq!(
                        gpr[i], before[i],
                        "Win64 HLE clobbered non-RAX/non-RSP register gpr[{i}] for {kind:?}"
                    );
                }
            }
        }
        (res, gpr)
    }

    fn call_hle_win64(
        mem: &GuestMemory,
        rsp: u64,
        kind: BclHleKind,
        args: &[u64],
        stats: &BclHleStats,
    ) -> (HleResult, [u64; 32]) {
        call_hle_win64_view(
            FlatMemView::from_mem(mem),
            &mut |addr, val| {
                mem.write_bytes(addr, &val.to_le_bytes()).unwrap();
            },
            kind,
            rsp,
            WIN64_RET_PC,
            args,
            stats,
        )
    }

    #[test]
    fn win64_all_8_primitives_and_stack_args() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let stack_base = mem.alloc(0x1000, 16).unwrap();
        let rsp = stack_base + 0x800;

        let hay = alloc_utf16_str(&mem, "Hello World, Hello Unity!");
        let needle_hello = alloc_utf16_str(&mem, "Hello");
        let needle_world_lc = alloc_utf16_str(&mem, "world");
        let s1 = alloc_utf16_str(&mem, "Proscenia✨");
        let s2 = alloc_utf16_str(&mem, "Proscenia✨");
        let s3 = alloc_utf16_str(&mem, "Proscenia!");
        let a = alloc_utf16_str(&mem, "xxabc");
        let b = alloc_utf16_str(&mem, "yabcz");
        let c = alloc_utf16_str(&mem, "cbc");
        let fake_this = mem.alloc(64, 8).unwrap();
        let path = alloc_utf16_str(&mem, "Assets/Scripts/BootInit.cs");
        let needle_boot = alloc_utf16_str(&mem, "bootinit");

        // 1. StrIndexOfValueSc (5th arg `sc` on stack at `[RSP+0x28]`, with upper-32 garbage)
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[
                hay,
                needle_hello,
                0xAAAA_0000_0000_0001, // R8D = 1
                0xBBBB_0000_0000_0012, // R9D = 18
                0xCCCC_0000_0000_0004, // [RSP+0x28] = SC_ORDINAL (4)
            ],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 13);

        // Culture-safe ASCII IgnoreCase via [RSP+0x28]
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay, needle_world_lc, 0, 25, SC_INVARIANT_CULTURE_IGNORE_CASE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 6);

        // 2. StrIndexOfValueStartSc (4 reg args: RCX, RDX, R8, R9)
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueStartSc,
            &[hay, needle_world_lc, 2, SC_ORDINAL_IGNORE_CASE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 6);

        // 3. StrIndexOfCharCount (4 reg args: RCX, RDX, R8, R9)
        let mixed = alloc_utf16_str(&mem, "a中b🚀c");
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfCharCount,
            &[mixed, '中' as u64, 0, 6],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 1);

        // 4. StrGetChars (2 reg args: RCX, RDX)
        let (r, g) = call_hle_win64(&mem, rsp, BclHleKind::StrGetChars, &[mixed, 1], &stats);
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0], '中' as u64);

        // 5. StrEqualsOrdinal (2 reg args: RCX, RDX)
        let (r, g) = call_hle_win64(&mem, rsp, BclHleKind::StrEqualsOrdinal, &[s1, s2], &stats);
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0], 1);
        let (r, g) = call_hle_win64(&mem, rsp, BclHleKind::StrEqualsOrdinal, &[s1, s3], &stats);
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0], 0);

        // 6. StrCompareOrdinal (5th arg `length` at `[RSP+0x28]`)
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrCompareOrdinal,
            &[a, 2, b, 1, 3],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 0);
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrCompareOrdinal,
            &[a, 2, c, 0, 3],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, ('a' as i32) - ('c' as i32));

        // 7 & 8. CompareInfoIndexOf5 and SimpleCollatorIndexOf5 (5th arg `[RSP+0x28]`, 6th `[RSP+0x30]`)
        for kind in [
            BclHleKind::CompareInfoIndexOf5,
            BclHleKind::SimpleCollatorIndexOf5,
        ] {
            let (r, g) = call_hle_win64(
                &mem,
                rsp,
                kind,
                &[
                    fake_this,
                    path,
                    needle_boot,
                    0x5555_0000_0000_0007, // R9D = start 7
                    0x6666_0000_0000_0013, // [RSP+0x28] = count 19
                    0x7777_0000_0000_0000 | (CO_ORDINAL_IGNORE_CASE as u64), // [RSP+0x30] = options
                ],
                &stats,
            );
            assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
            assert_eq!(g[0] as u32 as i32, 15);
        }

        assert_eq!(stats.hits(), 11);
        assert_eq!(stats.fallbacks(), 0);
    }

    #[test]
    fn win64_fail_closed_untouched_state_and_bad_stack() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let stack_base = 0x2200_0000u64;
        mem.map_region(stack_base, 0x2000, Perm::RW).unwrap();
        let rsp = stack_base + 0x0800;

        let hay = alloc_utf16_str(&mem, "co-op");
        let needle = alloc_utf16_str(&mem, "op");
        let fake_this = mem.alloc(64, 8).unwrap();

        // 1. Culture-unsafe hyphen -> fallback, ALL registers & RSP untouched
        let (r, _) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay, needle, 0, 5, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // 2. Return address `[RSP] == 0` -> fallback, untouched
        let (r, _) = call_hle_win64_view(
            FlatMemView::from_mem(&mem),
            &mut |addr, val| mem.write_bytes(addr, &val.to_le_bytes()).unwrap(),
            BclHleKind::StrGetChars,
            rsp,
            0, // invalid null return address
            &[hay, 0],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // 3. Unmapped `[RSP]` and overflowing `RSP = u64::MAX - 4` -> fallback, untouched
        for bad_rsp in [0x0000_7FFF_0000_0000u64, u64::MAX - 4] {
            let mut gpr = [0x1111_2222_3333_4444u64; 32];
            gpr[1] = hay;
            gpr[2] = 0;
            gpr[4] = bad_rsp;
            let before = gpr;
            let r = dispatch(
                BclHleEntry::new_with_abi(BclHleKind::StrGetChars, LAYOUT, BclAbi::Win64X64),
                &mut gpr,
                FlatMemView::from_mem(&mem),
                Some(&stats),
            );
            assert_eq!(r, HleResult::FallbackToGuest);
            assert_eq!(gpr, before);
        }

        // 4. Readable `[RSP]` at end of page 0, UNREADABLE `[RSP+0x28]` on page 1 -> fallback, untouched!
        let edge_rsp = stack_base + 0x0FF0; // [RSP] in page 0, [RSP+0x28] = stack_base+0x1018 in page 1
        mem.write_bytes(edge_rsp, &WIN64_RET_PC.to_le_bytes()).unwrap();
        mem.set_perm(stack_base + 0x1000, 0x1000, Perm::NONE).unwrap();
        let mut gpr = [0x9999_8888_7777_6666u64; 32];
        gpr[1] = fake_this;
        gpr[2] = hay;
        gpr[8] = needle;
        gpr[9] = 0;
        gpr[4] = edge_rsp;
        let before = gpr;
        let r = dispatch(
            BclHleEntry::new_with_abi(BclHleKind::CompareInfoIndexOf5, LAYOUT, BclAbi::Win64X64),
            &mut gpr,
            FlatMemView::from_mem(&mem),
            Some(&stats),
        );
        assert_eq!(r, HleResult::FallbackToGuest);
        assert_eq!(gpr, before);

        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.fallbacks(), 5);
    }

    #[test]
    fn win64_sparse_memory_fallback_above_flat_arena() {
        use std::collections::BTreeMap;

        struct SparseStore {
            regions: BTreeMap<u64, Vec<u8>>,
        }

        impl SparseStore {
            fn new() -> Self {
                Self {
                    regions: BTreeMap::new(),
                }
            }
            fn map_zero(&mut self, base: u64, size: usize) {
                self.regions.insert(base, vec![0u8; size]);
            }
            fn write(&mut self, addr: u64, bytes: &[u8]) {
                for (&base, buf) in self.regions.iter_mut() {
                    if addr >= base && addr + (bytes.len() as u64) <= base + (buf.len() as u64) {
                        let off = (addr - base) as usize;
                        buf[off..off + bytes.len()].copy_from_slice(bytes);
                        return;
                    }
                }
                panic!("sparse write out of bounds at {addr:#x}");
            }
            fn write_string(&mut self, addr: u64, s: &str) {
                let units: Vec<u16> = s.encode_utf16().collect();
                let lo = LAYOUT.string_len_off as u64;
                let co = LAYOUT.string_chars_off as u64;
                self.write(addr + lo, &(units.len() as i32).to_le_bytes());
                for (i, &u) in units.iter().enumerate() {
                    self.write(addr + co + (i as u64) * 2, &u.to_le_bytes());
                }
            }
            fn read(&self, addr: u64, out: &mut [u8]) -> bool {
                for (&base, buf) in self.regions.iter() {
                    if addr >= base && addr + (out.len() as u64) <= base + (buf.len() as u64) {
                        let off = (addr - base) as usize;
                        out.copy_from_slice(&buf[off..off + out.len()]);
                        return true;
                    }
                }
                false
            }
        }

        unsafe extern "C" fn sparse_cb(
            ctx: *const c_void,
            addr: u64,
            out: *mut u8,
            len: usize,
        ) -> bool {
            let store = &*(ctx as *const SparseStore);
            let dst = std::slice::from_raw_parts_mut(out, len);
            store.read(addr, dst)
        }

        let flat_mem = GuestMemory::new();
        let stats = BclHleStats::new();

        // High Win64 canonical addresses far above FLAT_ARENA_SIZE (4 GiB).
        const HIGH_STACK: u64 = 0x0000_7FF0_0000_8000;
        const HIGH_HEAP: u64 = 0x0000_7FF0_0001_0000;

        let mut store = SparseStore::new();
        store.map_zero(HIGH_STACK, 0x2000);
        store.map_zero(HIGH_HEAP, 0x4000);

        // Small sparse string (inline 256B fast path) + large sparse string (> 256B Owned path)
        let small_needle = HIGH_HEAP + 0x0000;
        store.write_string(small_needle, "FINDME");
        let large_hay = HIGH_HEAP + 0x0200;
        let big_str = format!("{}FindMe{}", "a".repeat(300), "z".repeat(200));
        store.write_string(large_hay, &big_str);

        // Flat-arena string mixed with high-heap sparse string & high sparse stack!
        let flat_hay = alloc_utf16_str(&flat_mem, "prefix_FINDME_suffix");

        let rsp = HIGH_STACK + 0x800;
        // Write stack frame into sparse high stack BEFORE deriving the immutable callback pointer.
        store.write(rsp, &WIN64_RET_PC.to_le_bytes());
        store.write(rsp + 0x28, &(SC_ORDINAL_IGNORE_CASE as u64).to_le_bytes());

        let store_ptr = &store as *const SparseStore as *const c_void;
        let view = FlatMemView::from_mem(&flat_mem).with_sparse_read(sparse_cb, store_ptr);

        // 1. Large sparse haystack (> 256 bytes) + small sparse needle + sparse stack
        let mut gpr = [0xCAFE_0000u64; 32];
        gpr[1] = large_hay;
        gpr[2] = small_needle;
        gpr[8] = 0;
        gpr[9] = big_str.len() as u64;
        gpr[4] = rsp;
        let res = dispatch(
            BclHleEntry::new_with_abi(BclHleKind::StrIndexOfValueSc, LAYOUT, BclAbi::Win64X64),
            &mut gpr,
            view,
            Some(&stats),
        );
        assert_eq!(res, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(gpr[0] as u32 as i32, 300);
        assert_eq!(gpr[4], rsp + 8);

        // 2. Mixed: flat-arena haystack + sparse high-heap needle + sparse high stack!
        let mut gpr2 = [0xCAFE_0000u64; 32];
        gpr2[1] = flat_hay;
        gpr2[2] = small_needle;
        gpr2[8] = 0;
        gpr2[9] = SC_ORDINAL as u64;
        gpr2[4] = rsp;
        let res2 = dispatch(
            BclHleEntry::new_with_abi(
                BclHleKind::StrIndexOfValueStartSc,
                LAYOUT,
                BclAbi::Win64X64,
            ),
            &mut gpr2,
            view,
            Some(&stats),
        );
        assert_eq!(res2, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(gpr2[0] as u32 as i32, 7);
        assert_eq!(gpr2[4], rsp + 8);

        // 3. Unmapped high address -> fail-closed untouched even with sparse_read attached
        let mut gpr3 = [0xABCD_EF01u64; 32];
        gpr3[1] = HIGH_HEAP + 0x9000; // unmapped!
        gpr3[2] = 0;
        gpr3[4] = rsp;
        let before3 = gpr3;
        let res3 = dispatch(
            BclHleEntry::new_with_abi(BclHleKind::StrGetChars, LAYOUT, BclAbi::Win64X64),
            &mut gpr3,
            view,
            Some(&stats),
        );
        assert_eq!(res3, HleResult::FallbackToGuest);
        assert_eq!(gpr3, before3);

        assert_eq!(stats.hits(), 2);
        assert_eq!(stats.fallbacks(), 1);
    }

    #[test]
    fn culture_hyphen_apostrophe_rules_a_b_c() {
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        let hay_d = alloc_utf16_str(&mem, "d");
        let hay_da = alloc_utf16_str(&mem, "da");
        let hay_hello = alloc_utf16_str(&mem, "Hello");
        let empty = alloc_utf16_str(&mem, "");
        let needle_dash = alloc_utf16_str(&mem, "-");
        let needle_dash_eq = alloc_utf16_str(&mem, "-=");
        let needle_apos = alloc_utf16_str(&mem, "'");
        let needle_apos_s = alloc_utf16_str(&mem, "'s");
        let needle_ctrl_dash = alloc_utf16_str(&mem, "\t-");
        let needle_nul_dash = alloc_il2cpp_string(&mem, &[b'-' as u16, 0]);

        let hay_dash = alloc_utf16_str(&mem, "-");
        let hay_dash_eq = alloc_utf16_str(&mem, "-=");
        let hay_dash_eq_foo = alloc_utf16_str(&mem, "-=foo");
        let hay_xx_dash_eq = alloc_utf16_str(&mem, "xx-=");
        let hay_co_op_upper = alloc_utf16_str(&mem, "CO-OP");
        let needle_co_dash = alloc_utf16_str(&mem, "co-");
        let hay_abc_dash_def = alloc_utf16_str(&mem, "abc-def");
        let hay_dont = alloc_utf16_str(&mem, "don't");
        let hay_co_op = alloc_utf16_str(&mem, "co-op");
        let needle_upper_o = alloc_utf16_str(&mem, "O");
        let hay_a_b_c = alloc_utf16_str(&mem, "a-b-c");
        let hay_a_dash_eq = alloc_utf16_str(&mem, "a-=");
        let needle_nt = alloc_utf16_str(&mem, "n't");
        let needle_coop = alloc_utf16_str(&mem, "coop");
        let needle_op = alloc_utf16_str(&mem, "op");
        let hay_ctrl = alloc_utf16_str(&mem, "ab\tcd");
        let hay_eszett = alloc_utf16_str(&mem, "ß");
        let hay_cjk_dash = alloc_utf16_str(&mem, "你好-世界");
        let fake_this = mem.alloc(64, 8).unwrap();

        // --- Rule A: disjoint negative proof (culture-safe ASCII hay + printable ASCII '-'/'\'' needle -> -1) ---
        for sc in [
            SC_CURRENT_CULTURE,
            SC_CURRENT_CULTURE_IGNORE_CASE,
            SC_INVARIANT_CULTURE,
            SC_INVARIANT_CULTURE_IGNORE_CASE,
        ] {
            for &(h, hlen, n) in &[
                (hay_d, 1u64, needle_dash),
                (hay_d, 1, needle_dash_eq),
                (hay_da, 2, needle_dash),
                (hay_da, 2, needle_dash_eq),
                (hay_hello, 5, needle_dash),
                (hay_hello, 5, needle_dash_eq),
                (hay_hello, 5, needle_apos),
                (hay_hello, 5, needle_apos_s),
                (empty, 0, needle_dash),
                (empty, 0, needle_dash_eq),
            ] {
                let (r, g) = call_hle(
                    &mem,
                    BclHleKind::StrIndexOfValueSc,
                    &[h, n, 0, hlen, sc as u64],
                    &stats,
                );
                assert_eq!(r, ARM64_HANDLED);
                assert_eq!(g[0] as u32 as i32, -1);
            }
        }
        // Rule A also fires on CompareInfoIndexOf5 & SimpleCollatorIndexOf5 under CO_NONE & CO_IGNORE_CASE
        for kind in [
            BclHleKind::CompareInfoIndexOf5,
            BclHleKind::SimpleCollatorIndexOf5,
        ] {
            for opt in [CO_NONE, CO_IGNORE_CASE] {
                let (r, g) = call_hle(
                    &mem,
                    kind,
                    &[fake_this, hay_da, needle_dash_eq, 0, 2, opt as u64],
                    &stats,
                );
                assert_eq!(r, ARM64_HANDLED);
                assert_eq!(g[0] as u32 as i32, -1);
            }
            // CompareOptions.IgnoreSymbols (4) MUST STILL fall back!
            let (r, _) = call_hle(
                &mem,
                kind,
                &[fake_this, hay_da, needle_dash, 0, 2, 4],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }
        // Non-printable needle containing control/NUL char + '-' MUST STILL fall back!
        for n in [needle_ctrl_dash, needle_nul_dash] {
            let (r, _) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[hay_da, n, 0, 2, SC_CURRENT_CULTURE as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }

        // --- Rule B: exact / ASCII-icase prefix match at rel == 0 -> Some(start) ---
        for &(h, start, count, n, sc, expect) in &[
            (hay_dash, 0u64, 1u64, needle_dash, SC_CURRENT_CULTURE, 0i32),
            (hay_dash_eq, 0, 2, needle_dash_eq, SC_CURRENT_CULTURE, 0),
            (hay_dash_eq, 0, 2, needle_dash, SC_CURRENT_CULTURE, 0),
            (hay_dash_eq_foo, 0, 5, needle_dash_eq, SC_INVARIANT_CULTURE, 0),
            (hay_xx_dash_eq, 2, 2, needle_dash_eq, SC_CURRENT_CULTURE, 2),
            (hay_co_op_upper, 0, 5, needle_co_dash, SC_CURRENT_CULTURE_IGNORE_CASE, 0),
        ] {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[h, n, start, count, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, expect);
        }
        // Case-sensitive mismatch at prefix with '-' in hay -> multi-char non-prefix MUST fall back
        let (r, _) = call_hle(
            &mem,
            BclHleKind::StrIndexOfValueSc,
            &[hay_co_op_upper, needle_co_dash, 0, 5, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // --- Rule C: single-char needle in printable ASCII ---
        for &(h, start, count, n, sc, expect) in &[
            (hay_abc_dash_def, 0u64, 7u64, needle_dash, SC_CURRENT_CULTURE, 3i32),
            (hay_dont, 0, 5, needle_apos, SC_CURRENT_CULTURE, 3),
            (hay_dont, 0, 5, needle_dash, SC_CURRENT_CULTURE, -1),
            (hay_co_op, 0, 5, needle_upper_o, SC_CURRENT_CULTURE_IGNORE_CASE, 1),
            (hay_co_op, 0, 5, needle_upper_o, SC_CURRENT_CULTURE, -1),
            (hay_a_b_c, 2, 3, needle_dash, SC_INVARIANT_CULTURE, 3),
        ] {
            let (r, g) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[h, n, start, count, sc as u64],
                &stats,
            );
            assert_eq!(r, ARM64_HANDLED);
            assert_eq!(g[0] as u32 as i32, expect);
        }

        // --- Safety preservation: multi-char non-prefix with '-'/'\'' in hay, control, non-ASCII STILL fall back ---
        for &(h, hlen, n) in &[
            (hay_co_op, 5u64, needle_coop),
            (hay_co_op, 5, needle_op),
            (hay_a_dash_eq, 3, needle_dash_eq),
            (hay_dont, 5, needle_nt),
            (hay_ctrl, 5, needle_dash),
            (hay_eszett, 1, needle_dash),
            (hay_cjk_dash, 5, needle_dash),
        ] {
            let (r, _) = call_hle(
                &mem,
                BclHleKind::StrIndexOfValueSc,
                &[h, n, 0, hlen, SC_CURRENT_CULTURE as u64],
                &stats,
            );
            assert_eq!(r, HleResult::FallbackToGuest);
        }

        // --- Win64X64 ABI verification of Rules A, B, C + fallback ---
        let stack_base = mem.alloc(0x1000, 16).unwrap();
        let rsp = stack_base + 0x800;
        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay_da, needle_dash_eq, 0, 2, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, -1);

        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay_dash_eq_foo, needle_dash_eq, 0, 5, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 0);

        let (r, g) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay_abc_dash_def, needle_dash, 0, 7, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 3);

        let (r, _) = call_hle_win64(
            &mem,
            rsp,
            BclHleKind::StrIndexOfValueSc,
            &[hay_a_dash_eq, needle_dash_eq, 0, 3, SC_CURRENT_CULTURE as u64],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);
    }

    #[test]
    fn span_helpers_sequence_equal_and_index_of_arm64_and_win64() {
        use std::collections::BTreeMap;

        let mem = GuestMemory::new();
        let stats = BclHleStats::new();
        let stack_base = mem.alloc(0x1000, 16).unwrap();
        let rsp = stack_base + 0x800;

        // Allocate multi-page buffers (8192 bytes each)
        let big_len = 8192usize;
        let pat_a: Vec<u8> = (0..big_len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let mut pat_b = pat_a.clone();
        let buf_a = mem.alloc(big_len as u64, 16).unwrap();
        let buf_b = mem.alloc(big_len as u64, 16).unwrap();
        mem.write_bytes(buf_a, &pat_a).unwrap();
        mem.write_bytes(buf_b, &pat_b).unwrap();

        // Short search buffer with known byte positions
        let scan_bytes: [u8; 16] = [
            0x10, 0x20, 0x30, 0x42, 0x50, 0x60, 0x42, 0x80,
            0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0, 0xFE,
        ];
        let scan_buf = mem.alloc(32, 16).unwrap();
        mem.write_bytes(scan_buf, &scan_bytes).unwrap();

        // Helper closure to test BOTH Arm64 and Win64X64 identically
        let check_both_handled = |kind: BclHleKind, args: &[u64], expect_u64: u64| {
            let (ra, ga) = call_hle(&mem, kind, args, &stats);
            assert_eq!(ra, ARM64_HANDLED, "Arm64 expected Handled for {kind:?}");
            assert_eq!(ga[0], expect_u64, "Arm64 mismatch for {kind:?}");

            let (rw, gw) = call_hle_win64(&mem, rsp, kind, args, &stats);
            assert_eq!(
                rw,
                HleResult::Handled { ret_pc: WIN64_RET_PC },
                "Win64 expected Handled for {kind:?}"
            );
            assert_eq!(gw[0], expect_u64, "Win64 mismatch for {kind:?}");
        };
        let check_both_fallback = |kind: BclHleKind, args: &[u64]| {
            let (ra, _) = call_hle(&mem, kind, args, &stats);
            assert_eq!(ra, HleResult::FallbackToGuest, "Arm64 expected Fallback for {kind:?}");

            let (rw, _) = call_hle_win64(&mem, rsp, kind, args, &stats);
            assert_eq!(rw, HleResult::FallbackToGuest, "Win64 expected Fallback for {kind:?}");
        };

        // --- 1. SpanHelpers::SequenceEqual(ref byte, ref byte, nuint) -> bool ---
        // Empty (including null refs) -> true (1)
        check_both_handled(BclHleKind::SpanSequenceEqual, &[0, 0, 0], 1);
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, 0, 0], 1);
        check_both_handled(BclHleKind::SpanSequenceEqual, &[0, buf_b, 0], 1);
        // Same non-null pointer -> true (1)
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_a, big_len as u64], 1);
        // Equal distinct buffers (1B, 16B, 8192B multi-page)
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, 1], 1);
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, 16], 1);
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, big_len as u64], 1);

        // Mismatch at last byte
        pat_b[big_len - 1] ^= 0x01;
        mem.write_bytes(buf_b + (big_len - 1) as u64, &[pat_b[big_len - 1]]).unwrap();
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, big_len as u64], 0);
        // Still equal on prefix before last byte
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, (big_len - 1) as u64], 1);
        // Mismatch at first byte
        let orig0 = pat_b[0];
        mem.write_bytes(buf_b, &[orig0 ^ 0x80]).unwrap();
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_b, 16], 0);
        mem.write_bytes(buf_b, &[orig0]).unwrap();
        // Overlapping buffers: [buf_a..+15] vs [buf_a+1..+16] (not equal since stride is 37)
        check_both_handled(BclHleKind::SpanSequenceEqual, &[buf_a, buf_a + 1, 15], 0);

        // Null ptr with non-zero len, unmapped addr, addr overflow -> FallbackToGuest
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[0, buf_b, 1]);
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[buf_a, 0, 1]);
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[0, 0, 4]);
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[0xFFFF_FFFF_0000_0000, buf_b, 8]);
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[buf_a, u64::MAX - 4, 8]);

        // --- 2. SpanHelpers::IndexOf(ref byte, byte, int) & (ref byte, byte, nuint) ---
        for kind in [BclHleKind::SpanIndexOfByte, BclHleKind::SpanIndexOfByteNuint] {
            // Empty (including null ref) -> -1
            check_both_handled(kind, &[0, 0x42, 0], (-1i32) as u32 as u64);
            check_both_handled(kind, &[scan_buf, 0x10, 0], (-1i32) as u32 as u64);
            // First byte, duplicate byte (returns first index 3), last byte (15), miss (-1)
            check_both_handled(kind, &[scan_buf, 0x10, 16], 0);
            // Upper-56 garbage in `value` register MUST be ignored (low 8 bits = 0x42)
            check_both_handled(kind, &[scan_buf, 0xDEAD_BEEF_CAFE_0042, 16], 3);
            check_both_handled(kind, &[scan_buf, 0xFE, 16], 15);
            check_both_handled(kind, &[scan_buf, 0x77, 16], (-1i32) as u32 as u64);
            // Bounded length excludes 0xFE at index 15
            check_both_handled(kind, &[scan_buf, 0xFE, 15], (-1i32) as u32 as u64);
            // Null ptr with non-zero length -> FallbackToGuest
            check_both_fallback(kind, &[0, 0x42, 4]);
            // Unmapped address -> FallbackToGuest
            check_both_fallback(kind, &[0xFFFF_FFFF_0000_0000, 0x42, 4]);
        }

        // Int32 length specifics: upper-32 garbage ignored; negative i32 falls back
        check_both_handled(
            BclHleKind::SpanIndexOfByte,
            &[scan_buf, 0xFE, 0xAAAA_0000_0000_0010],
            15,
        );
        check_both_fallback(
            BclHleKind::SpanIndexOfByte,
            &[scan_buf, 0x10, (-1i32) as u32 as u64],
        );

        // Nuint length specifics: > i32::MAX (e.g. 0x1_0000_0010) MUST NOT truncate to 16 -> FallbackToGuest!
        check_both_fallback(
            BclHleKind::SpanIndexOfByteNuint,
            &[scan_buf, 0x10, 0x0000_0001_0000_0010],
        );

        // --- 3. Multi-page NOACCESS boundary fail-closed ---
        let mp_base = 0x2300_0000u64;
        mem.map_region(mp_base, 0x2000, Perm::RW).unwrap();
        mem.write_bytes(mp_base + 0x0FF8, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
        check_both_handled(BclHleKind::SpanIndexOfByte, &[mp_base + 0x0FF8, 12, 12], 11);
        mem.set_perm(mp_base + 0x1000, 0x1000, Perm::NONE).unwrap();
        check_both_fallback(BclHleKind::SpanIndexOfByte, &[mp_base + 0x0FF8, 1, 12]);
        check_both_fallback(BclHleKind::SpanSequenceEqual, &[mp_base + 0x0FF8, scan_buf, 12]);

        // --- 4. Win64 sparse memory fallback (>= FLAT_ARENA_SIZE) ---
        struct SparseBufs {
            regions: BTreeMap<u64, Vec<u8>>,
        }
        impl SparseBufs {
            fn read(&self, addr: u64, out: &mut [u8]) -> bool {
                for (&base, buf) in &self.regions {
                    if addr >= base && addr + (out.len() as u64) <= base + (buf.len() as u64) {
                        let off = (addr - base) as usize;
                        out.copy_from_slice(&buf[off..off + out.len()]);
                        return true;
                    }
                }
                false
            }
        }
        unsafe extern "C" fn sparse_read_cb(
            ctx: *const c_void,
            addr: u64,
            out: *mut u8,
            len: usize,
        ) -> bool {
            let s = &*(ctx as *const SparseBufs);
            s.read(addr, std::slice::from_raw_parts_mut(out, len))
        }

        const HI_STACK: u64 = 0x0000_7FF1_0000_0000;
        const HI_A: u64 = 0x0000_7FF1_0001_0000;
        const HI_B: u64 = 0x0000_7FF1_0002_0000;
        let mut sbufs = SparseBufs {
            regions: BTreeMap::new(),
        };
        let mut stk = vec![0u8; 0x1000];
        stk[0x800..0x808].copy_from_slice(&WIN64_RET_PC.to_le_bytes());
        sbufs.regions.insert(HI_STACK, stk);
        let mut ha = vec![0xAAu8; 512];
        ha[400] = 0x5C;
        let hb = ha.clone();
        sbufs.regions.insert(HI_A, ha);
        sbufs.regions.insert(HI_B, hb);

        let view = FlatMemView::from_mem(&mem)
            .with_sparse_read(sparse_read_cb, &sbufs as *const SparseBufs as *const c_void);

        // Sparse > 256B equal (Owned path)
        let mut gpr = [0x1111_0000u64; 32];
        gpr[1] = HI_A;
        gpr[2] = HI_B;
        gpr[8] = 512;
        gpr[4] = HI_STACK + 0x800;
        assert_eq!(
            dispatch(
                BclHleEntry::new_with_abi(BclHleKind::SpanSequenceEqual, LAYOUT, BclAbi::Win64X64),
                &mut gpr,
                view,
                Some(&stats),
            ),
            HleResult::Handled { ret_pc: WIN64_RET_PC }
        );
        assert_eq!(gpr[0], 1);

        // Sparse > 256B IndexOf finds 0x5C at offset 400
        let mut gpr2 = [0x1111_0000u64; 32];
        gpr2[1] = HI_A;
        gpr2[2] = 0x5C;
        gpr2[8] = 512;
        gpr2[4] = HI_STACK + 0x800;
        assert_eq!(
            dispatch(
                BclHleEntry::new_with_abi(BclHleKind::SpanIndexOfByte, LAYOUT, BclAbi::Win64X64),
                &mut gpr2,
                view,
                Some(&stats),
            ),
            HleResult::Handled { ret_pc: WIN64_RET_PC }
        );
        assert_eq!(gpr2[0] as u32 as i32, 400);

        // Sparse > MAX_SPARSE_HLE_BYTES -> fail-closed untouched
        let mut gpr3 = [0x2222_0000u64; 32];
        gpr3[1] = HI_A;
        gpr3[2] = HI_B;
        gpr3[8] = (MAX_SPARSE_HLE_BYTES + 1) as u64;
        gpr3[4] = HI_STACK + 0x800;
        let before3 = gpr3;
        assert_eq!(
            dispatch(
                BclHleEntry::new_with_abi(BclHleKind::SpanSequenceEqual, LAYOUT, BclAbi::Win64X64),
                &mut gpr3,
                view,
                Some(&stats),
            ),
            HleResult::FallbackToGuest
        );
        assert_eq!(gpr3, before3);
    }

    #[test]
    fn flat_mem_view_nonzero_guest_base_win64_hle() {
        const GUEST_BASE: u64 = 0x0000_0001_0000_0000;
        let mem = GuestMemory::new();
        let stats = BclHleStats::new();

        // Allocate backing objects inside the underlying 0-based FlatArena, then access them
        // exclusively at `GUEST_BASE + raw_addr` with NO sparse callback attached!
        let stack_off = mem.alloc(0x1000, 16).unwrap();
        let rsp_hi = GUEST_BASE + stack_off + 0x800;
        let hay_off = alloc_utf16_str(&mem, "Win64-FlatArena-Base");
        let needle_off = alloc_utf16_str(&mem, "FlatArena");
        let buf_a_off = mem.alloc(64, 16).unwrap();
        let buf_b_off = mem.alloc(64, 16).unwrap();
        mem.write_bytes(buf_a_off, b"0123456789ABCDEF").unwrap();
        mem.write_bytes(buf_b_off, b"0123456789ABCDEF").unwrap();

        let view = FlatMemView::from_mem(&mem).with_guest_base(GUEST_BASE);

        // 1. String::IndexOf(value, start, count, sc) hitting FlatArena directly at >= 4 GiB
        let (r, g) = call_hle_win64_view(
            view,
            &mut |ea, val| {
                mem.write_bytes(ea - GUEST_BASE, &val.to_le_bytes()).unwrap();
            },
            BclHleKind::StrIndexOfValueSc,
            rsp_hi,
            WIN64_RET_PC,
            &[
                GUEST_BASE + hay_off,
                GUEST_BASE + needle_off,
                0,
                20,
                SC_ORDINAL as u64,
            ],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 6);

        // 2. SpanHelpers::SequenceEqual + IndexOf hitting FlatArena directly at >= 4 GiB
        let (r, g) = call_hle_win64_view(
            view,
            &mut |ea, val| {
                mem.write_bytes(ea - GUEST_BASE, &val.to_le_bytes()).unwrap();
            },
            BclHleKind::SpanSequenceEqual,
            rsp_hi,
            WIN64_RET_PC,
            &[GUEST_BASE + buf_a_off, GUEST_BASE + buf_b_off, 16],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0], 1);

        let (r, g) = call_hle_win64_view(
            view,
            &mut |ea, val| {
                mem.write_bytes(ea - GUEST_BASE, &val.to_le_bytes()).unwrap();
            },
            BclHleKind::SpanIndexOfByte,
            rsp_hi,
            WIN64_RET_PC,
            &[GUEST_BASE + buf_a_off, b'A' as u64, 16],
            &stats,
        );
        assert_eq!(r, HleResult::Handled { ret_pc: WIN64_RET_PC });
        assert_eq!(g[0] as u32 as i32, 10);

        // 3. Address < guest_base (e.g. raw `hay_off`) MUST fail closed, NOT read flat offset 0!
        let (r, _) = call_hle_win64_view(
            view,
            &mut |ea, val| {
                mem.write_bytes(ea - GUEST_BASE, &val.to_le_bytes()).unwrap();
            },
            BclHleKind::StrGetChars,
            rsp_hi,
            WIN64_RET_PC,
            &[hay_off, 0],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        // 4. Misaligned guest_base MUST fail closed!
        let bad_view = FlatMemView::from_mem(&mem).with_guest_base(GUEST_BASE + 1);
        let (r, _) = call_hle_win64_view(
            bad_view,
            &mut |ea, val| {
                mem.write_bytes(ea - GUEST_BASE, &val.to_le_bytes()).unwrap();
            },
            BclHleKind::StrGetChars,
            rsp_hi,
            WIN64_RET_PC,
            &[GUEST_BASE + hay_off, 0],
            &stats,
        );
        assert_eq!(r, HleResult::FallbackToGuest);

        assert_eq!(stats.hits(), 3);
        assert_eq!(stats.fallbacks(), 2);
    }
}
