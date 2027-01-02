//! Container detection and AArch64 ELF64 / Mach-O 64 image loaders.
//!
//! All loaders map guest segments exclusively into software-paged
//! [`GuestMemory`] (zero host `dlopen`, zero host `PROT_EXEC`).

pub mod elf64;
pub mod macho64;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::ir::memory::GuestMemory;

/// Base virtual address for synthetic host import stubs.
pub const IMPORT_STUB_BASE: u64 = 0x7FFE_1000_0000;
/// Address spacing between consecutive import stubs.
pub const IMPORT_STUB_STRIDE: u64 = 16;
/// Exclusive upper bound of the synthetic import stub range.
pub const IMPORT_STUB_END: u64 = 0x7FFE_1FFF_0000;

/// Size in bytes of the AArch64 Variant I ELF Thread Control Block at `tpidr_el0`.
/// Static TLS data starts at `tpidr_el0 + align_up(ELF_TCB_SIZE, tls_align)`.
pub const ELF_TCB_SIZE: u64 = 16;

/// Synthetic stub symbol used by AArch64 `R_AARCH64_TLSDESC` resolvers.
pub const TLSDESC_STUB_SYMBOL: &str = "__proscenia_tlsdesc";

/// Synthetic stub symbol used by Mach-O `__thread_vars` TLV descriptors.
pub const TLV_BOOTSTRAP_SYMBOL: &str = "__tlv_bootstrap";

/// Detected executable / shared-library container format and target architecture.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryKind {
    Pe64X64,
    Elf64Arm64,
    MachO64Arm64,
    Pe64Arm64,
    Unknown,
}

/// Static TLS template extracted from `PT_TLS` (ELF) or `__thread_data`/`__thread_bss` (Mach-O).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TlsTemplate {
    pub data: Vec<u8>,
    pub mem_size: u64,
    pub align: u64,
}

/// Loaded program header entry (ELF64 layout) used by `dl_iterate_phdr` for GC root scanning.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadedPhdr {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

/// Loaded guest shared object or dylib mapped into [`GuestMemory`].
#[derive(Clone, Debug)]
pub struct LoadedImage {
    pub kind: BinaryKind,
    pub base: u64,
    pub end: u64,
    pub slide: u64,
    pub exports: HashMap<String, u64>,
    pub import_stubs: HashMap<u64, String>,
    pub stub_by_name: HashMap<String, u64>,
    pub data_symbols: HashMap<String, u64>,
    pub phdrs: Vec<LoadedPhdr>,
    pub init_addrs: Vec<u64>,
    pub tls_template: Option<TlsTemplate>,
    pub tlv_descriptors: Vec<u64>,
    pub next_stub_addr: u64,
}

impl LoadedImage {
    pub fn new(kind: BinaryKind) -> Self {
        Self {
            kind,
            base: 0,
            end: 0,
            slide: 0,
            exports: HashMap::new(),
            import_stubs: HashMap::new(),
            stub_by_name: HashMap::new(),
            data_symbols: HashMap::new(),
            phdrs: Vec::new(),
            init_addrs: Vec::new(),
            tls_template: None,
            tlv_descriptors: Vec::new(),
            next_stub_addr: IMPORT_STUB_BASE,
        }
    }
}

/// Align `val` up to the next multiple of `align` (`align` rounded to power of two if needed).
#[inline]
pub(crate) fn align_up(val: u64, align: u64) -> u64 {
    let a = align.max(1).next_power_of_two();
    val.wrapping_add(a - 1) & !(a - 1)
}

/// Align `val` down to a multiple of `align` (`align` rounded to power of two if needed).
#[inline]
pub(crate) fn align_down(val: u64, align: u64) -> u64 {
    let a = align.max(1).next_power_of_two();
    val & !(a - 1)
}

/// Strip a single leading `_` used as the Mach-O / Darwin C symbol prefix.
///
/// Examples: `_malloc` -> `malloc`, `___error` -> `__error`, `__Znwm` -> `_Znwm`.
#[inline]
pub fn normalize_macho_symbol(name: &str) -> &str {
    name.strip_prefix('_').unwrap_or(name)
}

/// Allocate (or return the existing) synthetic import stub address for `name`.
///
/// Exact symbol names are stored in `img.import_stubs` and `img.stub_by_name` so ELF64 names
/// such as `_Znwm` and `_exit` are never corrupted. The Mach-O loader calls
/// [`normalize_macho_symbol`] before allocating stubs so Darwin `_malloc` / `__Znwm` share
/// the same unified POSIX lookup names as ELF64.
pub fn alloc_import_stub(img: &mut LoadedImage, name: &str) -> u64 {
    if let Some(&existing) = img.stub_by_name.get(name) {
        return existing;
    }
    if img.next_stub_addr < IMPORT_STUB_BASE {
        img.next_stub_addr = IMPORT_STUB_BASE;
    }
    let addr = img.next_stub_addr;
    let next = addr.checked_add(IMPORT_STUB_STRIDE).unwrap_or(IMPORT_STUB_END);
    assert!(
        addr < IMPORT_STUB_END && next <= IMPORT_STUB_END,
        "import stub arena exhausted while allocating '{name}'"
    );
    img.next_stub_addr = next;
    img.stub_by_name.insert(name.to_string(), addr);
    img.import_stubs.insert(addr, name.to_string());
    addr
}

/// Read a little-endian `u16` from `bytes` at `off`.
#[inline]
pub(crate) fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

/// Read a little-endian `u32` from `bytes` at `off`.
#[inline]
pub(crate) fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Read a little-endian `u64` from `bytes` at `off`.
#[inline]
pub(crate) fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Read a big-endian `u32` from `bytes` at `off`.
#[inline]
pub(crate) fn read_u32_be(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// Read a big-endian `u64` from `bytes` at `off`.
#[inline]
pub(crate) fn read_u64_be(bytes: &[u8], off: usize) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Read a NUL-terminated UTF-8/lossy string starting at `off` inside `bytes`.
pub(crate) fn read_cstr_slice(bytes: &[u8], off: usize) -> Option<String> {
    let tail = bytes.get(off..)?;
    let len = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Some(String::from_utf8_lossy(&tail[..len]).into_owned())
}

const PE_MACHINE_AMD64: u16 = 0x8664;
const PE_MACHINE_ARM64: u16 = 0xAA64;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_AARCH64: u16 = 183;
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const FAT_MAGIC: u32 = 0xCAFE_BABE;
const FAT_MAGIC_64: u32 = 0xCAFE_BABF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// Detect binary container format and architecture from the leading bytes of an image.
pub fn detect_binary_kind(bytes: &[u8]) -> BinaryKind {
    // PE / MZ
    if bytes.len() >= 0x40 && bytes[0] == b'M' && bytes[1] == b'Z' {
        if let Some(lfanew) = read_u32_le(bytes, 0x3C).map(|v| v as usize) {
            if let Some(sig) = bytes.get(lfanew..lfanew.saturating_add(4)) {
                if sig == b"PE\0\0" {
                    return match read_u16_le(bytes, lfanew + 4) {
                        Some(PE_MACHINE_AMD64) => BinaryKind::Pe64X64,
                        Some(PE_MACHINE_ARM64) => BinaryKind::Pe64Arm64,
                        _ => BinaryKind::Unknown,
                    };
                }
            }
        }
        return BinaryKind::Unknown;
    }

    // ELF64 LE AArch64
    if bytes.len() >= 20 && &bytes[0..4] == b"\x7FELF" {
        if bytes[4] == ELFCLASS64 && bytes[5] == ELFDATA2LSB && read_u16_le(bytes, 18) == Some(EM_AARCH64) {
            return BinaryKind::Elf64Arm64;
        }
        return BinaryKind::Unknown;
    }

    // Thin Mach-O 64 LE ARM64
    if let Some(magic_le) = read_u32_le(bytes, 0) {
        if magic_le == MH_MAGIC_64 {
            return if read_u32_le(bytes, 4) == Some(CPU_TYPE_ARM64) {
                BinaryKind::MachO64Arm64
            } else {
                BinaryKind::Unknown
            };
        }
    }

    // FAT / Universal Mach-O (32-bit and 64-bit fat_arch tables)
    if let Some(magic_be) = read_u32_be(bytes, 0) {
        if magic_be == FAT_MAGIC || magic_be == FAT_MAGIC_64 {
            let nfat = read_u32_be(bytes, 4).unwrap_or(0) as usize;
            // Disambiguate from Java class files (minor/major version >= 45 in bytes 4..8).
            if nfat == 0 || nfat > 64 {
                return BinaryKind::Unknown;
            }
            let entry_size = if magic_be == FAT_MAGIC_64 { 32 } else { 20 };
            for i in 0..nfat {
                let off = match 8usize.checked_add(i.checked_mul(entry_size).unwrap_or(usize::MAX)) {
                    Some(o) => o,
                    None => break,
                };
                if off.checked_add(entry_size).map_or(true, |end| end > bytes.len()) {
                    break;
                }
                if read_u32_be(bytes, off) == Some(CPU_TYPE_ARM64) {
                    return BinaryKind::MachO64Arm64;
                }
            }
            return BinaryKind::Unknown;
        }
    }

    BinaryKind::Unknown
}

/// Detect binary container format and architecture directly from a file header.
pub fn detect_binary_kind_file(path: &Path) -> Result<BinaryKind, String> {
    let mut f = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
    let mut buf = [0u8; 4096];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read '{}': {e}", path.display()))?;
    let head = &buf[..n];

    // Handle PE files whose e_lfanew lies past the first 4 KiB.
    if head.len() >= 0x40 && head[0] == b'M' && head[1] == b'Z' {
        if let Some(lfanew) = read_u32_le(head, 0x3C) {
            let lfa = lfanew as usize;
            if lfa.saturating_add(6) > head.len() {
                let mut pe_hdr = [0u8; 6];
                if f.seek(SeekFrom::Start(lfanew as u64)).is_ok()
                    && f.read_exact(&mut pe_hdr).is_ok()
                    && &pe_hdr[0..4] == b"PE\0\0"
                {
                    let machine = u16::from_le_bytes([pe_hdr[4], pe_hdr[5]]);
                    return Ok(match machine {
                        PE_MACHINE_AMD64 => BinaryKind::Pe64X64,
                        PE_MACHINE_ARM64 => BinaryKind::Pe64Arm64,
                        _ => BinaryKind::Unknown,
                    });
                }
                return Ok(BinaryKind::Unknown);
            }
        }
    }

    Ok(detect_binary_kind(head))
}

/// Load a little-endian ELF64 AArch64 shared object into `mem`.
pub fn load_elf64_arm64(bytes: &[u8], mem: &mut GuestMemory) -> Result<LoadedImage, String> {
    elf64::load_elf64_arm64(bytes, mem)
}

/// Load a thin or FAT/universal Mach-O 64 ARM64 image into `mem`.
pub fn load_macho64_arm64(bytes: &[u8], mem: &mut GuestMemory) -> Result<LoadedImage, String> {
    macho64::load_macho64_arm64(bytes, mem)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_pe64_x64_and_arm64() {
        let mut buf = vec![0u8; 0x100];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        buf[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        assert_eq!(detect_binary_kind(&buf), BinaryKind::Pe64X64);

        buf[0x84..0x86].copy_from_slice(&0xAA64u16.to_le_bytes());
        assert_eq!(detect_binary_kind(&buf), BinaryKind::Pe64Arm64);
    }

    #[test]
    fn detect_elf64_arm64_and_reject_x64() {
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"\x7FELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[18..20].copy_from_slice(&183u16.to_le_bytes());
        assert_eq!(detect_binary_kind(&buf), BinaryKind::Elf64Arm64);

        buf[18..20].copy_from_slice(&62u16.to_le_bytes());
        assert_eq!(detect_binary_kind(&buf), BinaryKind::Unknown);
    }

    #[test]
    fn detect_macho64_thin_and_fat() {
        let mut thin = vec![0u8; 32];
        thin[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        thin[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        assert_eq!(detect_binary_kind(&thin), BinaryKind::MachO64Arm64);

        let mut fat = vec![0u8; 8 + 40];
        fat[0..4].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        fat[4..8].copy_from_slice(&2u32.to_be_bytes());
        // slice 0: x86_64
        fat[8..12].copy_from_slice(&0x0100_0007u32.to_be_bytes());
        // slice 1: arm64
        fat[28..32].copy_from_slice(&0x0100_000Cu32.to_be_bytes());
        assert_eq!(detect_binary_kind(&fat), BinaryKind::MachO64Arm64);

        // Java class file false-positive check (major version 65 > 64)
        let mut java = vec![0u8; 64];
        java[0..4].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        java[4..8].copy_from_slice(&65u32.to_be_bytes());
        assert_eq!(detect_binary_kind(&java), BinaryKind::Unknown);
    }

    #[test]
    fn stub_allocation_is_deduplicated() {
        let mut img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let a = alloc_import_stub(&mut img, "malloc");
        let b = alloc_import_stub(&mut img, "free");
        let a2 = alloc_import_stub(&mut img, "malloc");
        assert_eq!(a, IMPORT_STUB_BASE);
        assert_eq!(b, IMPORT_STUB_BASE + IMPORT_STUB_STRIDE);
        assert_eq!(a, a2);
        assert_eq!(img.import_stubs.get(&a).map(String::as_str), Some("malloc"));
        assert_eq!(normalize_macho_symbol("_malloc"), "malloc");
        assert_eq!(normalize_macho_symbol("__Znwm"), "_Znwm");
        assert_eq!(normalize_macho_symbol("___error"), "__error");
    }
}
