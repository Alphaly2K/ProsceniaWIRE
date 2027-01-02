//! Architecture-agnostic typed ABI value and signature definitions for
//! ProsceniaWIRE's v2 `wire_dllhost` contract.

/// Guest architecture / calling-convention ABI identifier.
/// Matches `WIRE_GUEST_ARCH_*` in `wire_dllhost.h`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum WireGuestArch {
    #[default]
    Unknown = 0,
    X64Win64 = 1,
    Arm64Aapcs64 = 2,
    Arm64Darwin = 3,
    Arm64Win64 = 4,
}

impl WireGuestArch {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::X64Win64),
            2 => Some(Self::Arm64Aapcs64),
            3 => Some(Self::Arm64Darwin),
            4 => Some(Self::Arm64Win64),
            _ => None,
        }
    }

    pub fn is_posix(self) -> bool {
        matches!(self, Self::Arm64Aapcs64 | Self::Arm64Darwin)
    }
}

/// Typed value classification for `WireVal`.
/// Matches `WIRE_VAL_*` in `wire_dllhost.h`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum WireValKind {
    #[default]
    Void = 0,
    I64 = 1,
    U64 = 2,
    F32 = 3,
    F64 = 4,
    Ptr = 5,
    Vec2 = 6,
    Vec3 = 7,
    Vec4 = 8,
    StructIndirect = 9,
}

impl WireValKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Void),
            1 => Some(Self::I64),
            2 => Some(Self::U64),
            3 => Some(Self::F32),
            4 => Some(Self::F64),
            5 => Some(Self::Ptr),
            6 => Some(Self::Vec2),
            7 => Some(Self::Vec3),
            8 => Some(Self::Vec4),
            9 => Some(Self::StructIndirect),
            _ => None,
        }
    }
}

/// Architecture-agnostic 24-byte C ABI value carrier (`wire_dllhost_val_t`).
///
/// Encoding in `(lo, hi)`:
/// - `Void`: `size = 0, lo = 0, hi = 0`
/// - `I64`: `size = 8`, two's complement value in `lo` (`hi = 0`)
/// - `U64`: `size = 8`, unsigned value in `lo` (`hi = 0`)
/// - `Ptr`: `size = 8`, guest virtual address in `lo` (`hi = 0`)
/// - `F32`: `size = 4`, IEEE-754 f32 bits in low 32 bits of `lo` (`hi = 0`)
/// - `F64`: `size = 8`, IEEE-754 f64 bits in `lo` (`hi = 0`)
/// - `Vec2`: `size = 8`, `x` in `lo[0..32]`, `y` in `lo[32..64]`, `hi = 0`
/// - `Vec3`: `size = 12`, `x` in `lo[0..32]`, `y` in `lo[32..64]`, `z` in `hi[0..32]`
/// - `Vec4`: `size = 16`, `x` in `lo[0..32]`, `y` in `lo[32..64]`, `z` in `hi[0..32]`, `w` in `hi[32..64]`
/// - `StructIndirect`: `size = byte_size`, guest address of buffer in `lo` (`hi = 0`)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WireVal {
    pub kind: u32,
    pub size: u32,
    pub lo: u64,
    pub hi: u64,
}

impl WireVal {
    #[inline]
    pub const fn void() -> Self {
        Self {
            kind: WireValKind::Void as u32,
            size: 0,
            lo: 0,
            hi: 0,
        }
    }

    #[inline]
    pub const fn i64(v: i64) -> Self {
        Self {
            kind: WireValKind::I64 as u32,
            size: 8,
            lo: v as u64,
            hi: 0,
        }
    }

    #[inline]
    pub const fn u64(v: u64) -> Self {
        Self {
            kind: WireValKind::U64 as u32,
            size: 8,
            lo: v,
            hi: 0,
        }
    }

    #[inline]
    pub const fn ptr(v: u64) -> Self {
        Self {
            kind: WireValKind::Ptr as u32,
            size: 8,
            lo: v,
            hi: 0,
        }
    }

    #[inline]
    pub fn f32(v: f32) -> Self {
        Self {
            kind: WireValKind::F32 as u32,
            size: 4,
            lo: v.to_bits() as u64,
            hi: 0,
        }
    }

    #[inline]
    pub fn f64(v: f64) -> Self {
        Self {
            kind: WireValKind::F64 as u32,
            size: 8,
            lo: v.to_bits(),
            hi: 0,
        }
    }

    #[inline]
    pub fn vec2(x: f32, y: f32) -> Self {
        Self {
            kind: WireValKind::Vec2 as u32,
            size: 8,
            lo: (x.to_bits() as u64) | ((y.to_bits() as u64) << 32),
            hi: 0,
        }
    }

    #[inline]
    pub fn vec3(x: f32, y: f32, z: f32) -> Self {
        Self {
            kind: WireValKind::Vec3 as u32,
            size: 12,
            lo: (x.to_bits() as u64) | ((y.to_bits() as u64) << 32),
            hi: z.to_bits() as u64,
        }
    }

    #[inline]
    pub fn vec4(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self {
            kind: WireValKind::Vec4 as u32,
            size: 16,
            lo: (x.to_bits() as u64) | ((y.to_bits() as u64) << 32),
            hi: (z.to_bits() as u64) | ((w.to_bits() as u64) << 32),
        }
    }

    #[inline]
    pub const fn struct_indirect(addr: u64, size: u32) -> Self {
        Self {
            kind: WireValKind::StructIndirect as u32,
            size,
            lo: addr,
            hi: 0,
        }
    }

    #[inline]
    pub fn val_kind(&self) -> WireValKind {
        WireValKind::from_u32(self.kind).unwrap_or(WireValKind::Void)
    }

    #[inline]
    pub fn as_i64(&self) -> i64 {
        self.lo as i64
    }

    #[inline]
    pub fn as_u64(&self) -> u64 {
        self.lo
    }

    #[inline]
    pub fn as_ptr(&self) -> u64 {
        self.lo
    }

    #[inline]
    pub fn as_f32(&self) -> f32 {
        f32::from_bits(self.lo as u32)
    }

    #[inline]
    pub fn as_f64(&self) -> f64 {
        f64::from_bits(self.lo)
    }

    #[inline]
    pub fn as_vec2(&self) -> [f32; 2] {
        [
            f32::from_bits(self.lo as u32),
            f32::from_bits((self.lo >> 32) as u32),
        ]
    }

    #[inline]
    pub fn as_vec3(&self) -> [f32; 3] {
        [
            f32::from_bits(self.lo as u32),
            f32::from_bits((self.lo >> 32) as u32),
            f32::from_bits(self.hi as u32),
        ]
    }

    #[inline]
    pub fn as_vec4(&self) -> [f32; 4] {
        [
            f32::from_bits(self.lo as u32),
            f32::from_bits((self.lo >> 32) as u32),
            f32::from_bits(self.hi as u32),
            f32::from_bits((self.hi >> 32) as u32),
        ]
    }
}

/// Owned typed signature describing a guest function or host callback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WireSig {
    pub ret_kind: WireValKind,
    pub ret_size: u32,
    pub params: Vec<(WireValKind, u32)>,
}

impl WireSig {
    pub fn new(ret_kind: WireValKind, ret_size: u32, params: Vec<(WireValKind, u32)>) -> Self {
        Self {
            ret_kind,
            ret_size,
            params,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_val_layout_and_roundtrips() {
        assert_eq!(core::mem::size_of::<WireVal>(), 24);
        assert_eq!(core::mem::align_of::<WireVal>(), 8);
        assert_eq!(WireVal::void().val_kind(), WireValKind::Void);
        assert_eq!(WireVal::i64(-42).as_i64(), -42);
        assert_eq!(WireVal::u64(0xDEAD_BEEF_CAFE_BABEu64).as_u64(), 0xDEAD_BEEF_CAFE_BABEu64);
        assert_eq!(WireVal::ptr(0x1234_5678).as_ptr(), 0x1234_5678);
        assert!((WireVal::f32(3.5).as_f32() - 3.5).abs() < 1e-6);
        assert!((WireVal::f64(-12.25).as_f64() - (-12.25)).abs() < 1e-12);
        assert_eq!(WireVal::vec2(1.0, 2.0).as_vec2(), [1.0, 2.0]);
        assert_eq!(WireVal::vec3(1.0, 2.0, 3.0).as_vec3(), [1.0, 2.0, 3.0]);
        assert_eq!(WireVal::vec4(1.0, 2.0, 3.0, 4.0).as_vec4(), [1.0, 2.0, 3.0, 4.0]);
        let s = WireVal::struct_indirect(0x5000, 48);
        assert_eq!(s.val_kind(), WireValKind::StructIndirect);
        assert_eq!(s.size, 48);
        assert_eq!(s.lo, 0x5000);
        assert!(WireGuestArch::Arm64Darwin.is_posix());
        assert!(WireGuestArch::Arm64Aapcs64.is_posix());
        assert!(!WireGuestArch::X64Win64.is_posix());
    }
}
