//! Mach-O 64 ARM64 loader (thin and FAT/universal) into [`GuestMemory`].

use std::collections::HashMap;

use crate::ir::memory::{GuestMemory, Perm, DEFAULT_MACHO_BASE, PAGE_SIZE};

use super::{
    align_down, align_up, alloc_import_stub, normalize_macho_symbol, read_cstr_slice,
    read_u16_le, read_u32_be, read_u32_le, read_u64_be, read_u64_le, BinaryKind, LoadedImage,
    TlsTemplate, TLV_BOOTSTRAP_SYMBOL,
};

const MH_MAGIC_64: u32 = 0xFEED_FACF;
const FAT_MAGIC: u32 = 0xCAFE_BABE;
const FAT_MAGIC_64: u32 = 0xCAFE_BABF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_DYLD_INFO: u32 = 0x22;
const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

const VM_PROT_READ: u32 = 1;
const VM_PROT_WRITE: u32 = 2;
const VM_PROT_EXECUTE: u32 = 4;

const SECTION_TYPE_MASK: u32 = 0xFF;
const S_MOD_INIT_FUNC_POINTERS: u32 = 0x09;
const S_THREAD_LOCAL_REGULAR: u32 = 0x11;
const S_THREAD_LOCAL_ZEROFILL: u32 = 0x12;
const S_THREAD_LOCAL_VARIABLES: u32 = 0x13;
const S_INIT_FUNC_OFFSETS: u32 = 0x16;

const N_STAB: u8 = 0xE0;
const N_TYPE: u8 = 0x0E;
const N_SECT: u8 = 0x0E;
const N_EXT: u8 = 0x01;

// Chained fixups constants
const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;
const DYLD_CHAINED_IMPORT: u32 = 1;
const DYLD_CHAINED_IMPORT_ADDEND: u32 = 2;
const DYLD_CHAINED_IMPORT_ADDEND64: u32 = 3;

const DYLD_CHAINED_PTR_ARM64E: u16 = 1;
const DYLD_CHAINED_PTR_64: u16 = 2;
const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
const DYLD_CHAINED_PTR_ARM64E_USERLAND: u16 = 7;
const DYLD_CHAINED_PTR_ARM64E_USERLAND24: u16 = 12;

// Dyld info rebase / bind opcodes
const REBASE_OPCODE_MASK: u8 = 0xF0;
const REBASE_IMMEDIATE_MASK: u8 = 0x0F;
const REBASE_OPCODE_DONE: u8 = 0x00;
const REBASE_OPCODE_SET_TYPE_IMM: u8 = 0x10;
const REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x20;
const REBASE_OPCODE_ADD_ADDR_ULEB: u8 = 0x30;
const REBASE_OPCODE_ADD_ADDR_IMM_SCALED: u8 = 0x40;
const REBASE_OPCODE_DO_REBASE_IMM_TIMES: u8 = 0x50;
const REBASE_OPCODE_DO_REBASE_ULEB_TIMES: u8 = 0x60;
const REBASE_OPCODE_DO_REBASE_ADD_ADDR_ULEB: u8 = 0x70;
const REBASE_OPCODE_DO_REBASE_ULEB_TIMES_SKIPPING_ULEB: u8 = 0x80;

const BIND_OPCODE_MASK: u8 = 0xF0;
const BIND_IMMEDIATE_MASK: u8 = 0x0F;
const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
const BIND_OPCODE_SET_DYLIB_SPECIAL_IMM: u8 = 0x30;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_OPCODE_SET_ADDEND_SLEB: u8 = 0x60;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_ADD_ADDR_ULEB: u8 = 0x80;
const BIND_OPCODE_DO_BIND: u8 = 0x90;
const BIND_OPCODE_DO_BIND_ADD_ADDR_ULEB: u8 = 0xA0;
const BIND_OPCODE_DO_BIND_ADD_ADDR_IMM_SCALED: u8 = 0xB0;
const BIND_OPCODE_DO_BIND_ULEB_TIMES_SKIPPING_ULEB: u8 = 0xC0;
const BIND_OPCODE_THREADED: u8 = 0xD0;

const EXPORT_SYMBOL_FLAGS_KIND_MASK: u64 = 0x03;
const EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE: u64 = 0x02;
const EXPORT_SYMBOL_FLAGS_REEXPORT: u64 = 0x08;
const EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER: u64 = 0x10;

#[derive(Clone, Debug)]
struct MachSegment {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
}

#[derive(Clone, Debug)]
struct MachSection {
    sectname: String,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct DyldInfoCmd {
    rebase_off: u32,
    rebase_size: u32,
    bind_off: u32,
    bind_size: u32,
    lazy_bind_off: u32,
    lazy_bind_size: u32,
    export_off: u32,
    export_size: u32,
}

fn fixed_cstr(bytes: &[u8]) -> String {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

fn vm_prot_to_perm(prot: u32) -> Perm {
    let mut bits = 0u8;
    if prot & VM_PROT_READ != 0 {
        bits |= Perm::READ.0;
    }
    if prot & VM_PROT_WRITE != 0 {
        bits |= Perm::WRITE.0;
    }
    if prot & VM_PROT_EXECUTE != 0 {
        bits |= Perm::EXEC.0;
    }
    Perm(bits)
}

fn read_uleb128(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *data.get(*pos).ok_or("truncated ULEB128")?;
        *pos += 1;
        if shift >= 64 {
            return Err("ULEB128 overflow".to_string());
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn read_sleb128(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    let mut result = 0i64;
    let mut shift = 0u32;
    let mut byte;
    loop {
        byte = *data.get(*pos).ok_or("truncated SLEB128")?;
        *pos += 1;
        if shift >= 64 {
            return Err("SLEB128 overflow".to_string());
        }
        result |= ((byte & 0x7F) as i64) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            break;
        }
    }
    if shift < 64 && (byte & 0x40 != 0) {
        result |= !0i64 << shift;
    }
    Ok(result)
}

/// Extract the ARM64 thin Mach-O 64 slice from either a thin or FAT/universal image.
fn extract_arm64_slice(bytes: &[u8]) -> Result<&[u8], String> {
    if let Some(magic_be) = read_u32_be(bytes, 0) {
        if magic_be == FAT_MAGIC || magic_be == FAT_MAGIC_64 {
            let nfat = read_u32_be(bytes, 4).ok_or("truncated fat header")? as usize;
            if nfat == 0 || nfat > 64 {
                return Err(format!("invalid FAT slice count {nfat}"));
            }
            let entry_size = if magic_be == FAT_MAGIC_64 { 32 } else { 20 };
            for i in 0..nfat {
                let off = 8 + i * entry_size;
                let cputype = read_u32_be(bytes, off).ok_or("truncated fat_arch cputype")?;
                let (slice_off, slice_size) = if magic_be == FAT_MAGIC_64 {
                    (
                        read_u64_be(bytes, off + 8).ok_or("truncated fat_arch_64 offset")? as usize,
                        read_u64_be(bytes, off + 16).ok_or("truncated fat_arch_64 size")? as usize,
                    )
                } else {
                    (
                        read_u32_be(bytes, off + 8).ok_or("truncated fat_arch offset")? as usize,
                        read_u32_be(bytes, off + 12).ok_or("truncated fat_arch size")? as usize,
                    )
                };
                if cputype == CPU_TYPE_ARM64 {
                    let end = slice_off
                        .checked_add(slice_size)
                        .ok_or("FAT ARM64 slice range overflow")?;
                    return bytes
                        .get(slice_off..end)
                        .ok_or_else(|| format!("FAT ARM64 slice {slice_off}..{end} out of bounds"));
                }
            }
            return Err("FAT Mach-O contains no CPU_TYPE_ARM64 slice".to_string());
        }
    }
    Ok(bytes)
}

fn parse_exports_trie(
    trie: &[u8],
    node_off: usize,
    prefix: &mut String,
    text_base: u64,
    img: &mut LoadedImage,
    depth: usize,
) -> Result<(), String> {
    if depth > 128 {
        return Err("exports trie depth exceeded".to_string());
    }
    let mut pos = node_off;
    let term_size = read_uleb128(trie, &mut pos)? as usize;
    if term_size > 0 {
        let term_end = pos
            .checked_add(term_size)
            .ok_or("exports trie terminal overflow")?;
        if term_end > trie.len() {
            return Err("exports trie terminal out of bounds".to_string());
        }
        let mut tpos = pos;
        let flags = read_uleb128(trie, &mut tpos)?;
        if flags & EXPORT_SYMBOL_FLAGS_REEXPORT == 0 {
            let sym_off = read_uleb128(trie, &mut tpos)?;
            if flags & EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER != 0 {
                let _resolver = read_uleb128(trie, &mut tpos)?;
            }
            let addr = if flags & EXPORT_SYMBOL_FLAGS_KIND_MASK == EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE {
                sym_off
            } else {
                text_base.wrapping_add(sym_off)
            };
            let clean = normalize_macho_symbol(prefix);
            if !clean.is_empty() {
                img.exports.insert(clean.to_string(), addr);
            }
        }
        pos = term_end;
    }

    let child_count = *trie.get(pos).ok_or("truncated exports trie child_count")?;
    pos += 1;
    let base_len = prefix.len();
    for _ in 0..child_count {
        let edge_end = trie[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or("unterminated exports trie edge label")?;
        let edge = std::str::from_utf8(&trie[pos..pos + edge_end]).unwrap_or("");
        pos += edge_end + 1;
        let next_off = read_uleb128(trie, &mut pos)? as usize;
        prefix.push_str(edge);
        parse_exports_trie(trie, next_off, prefix, text_base, img, depth + 1)?;
        prefix.truncate(base_len);
    }
    Ok(())
}

fn apply_dyld_rebase(
    opcodes: &[u8],
    segments: &[MachSegment],
    slide: u64,
    mem: &mut GuestMemory,
) -> Result<(), String> {
    let mut pos = 0usize;
    let mut seg_idx = 0usize;
    let mut seg_off = 0u64;

    let do_rebase = |mem: &mut GuestMemory, seg_idx: usize, off: u64| -> Result<(), String> {
        let seg = segments
            .get(seg_idx)
            .ok_or_else(|| format!("rebase segment index {seg_idx} out of bounds"))?;
        let addr = seg.vmaddr.wrapping_add(slide).wrapping_add(off);
        let cur = mem.read_u64(addr)?;
        mem.write_u64(addr, cur.wrapping_add(slide))
    };

    while pos < opcodes.len() {
        let b = opcodes[pos];
        pos += 1;
        let op = b & REBASE_OPCODE_MASK;
        let imm = b & REBASE_IMMEDIATE_MASK;
        match op {
            REBASE_OPCODE_DONE => break,
            REBASE_OPCODE_SET_TYPE_IMM => {}
            REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB => {
                seg_idx = imm as usize;
                seg_off = read_uleb128(opcodes, &mut pos)?;
            }
            REBASE_OPCODE_ADD_ADDR_ULEB => {
                seg_off = seg_off.wrapping_add(read_uleb128(opcodes, &mut pos)?);
            }
            REBASE_OPCODE_ADD_ADDR_IMM_SCALED => {
                seg_off = seg_off.wrapping_add((imm as u64) * 8);
            }
            REBASE_OPCODE_DO_REBASE_IMM_TIMES => {
                for _ in 0..imm {
                    do_rebase(mem, seg_idx, seg_off)?;
                    seg_off = seg_off.wrapping_add(8);
                }
            }
            REBASE_OPCODE_DO_REBASE_ULEB_TIMES => {
                let count = read_uleb128(opcodes, &mut pos)?;
                for _ in 0..count {
                    do_rebase(mem, seg_idx, seg_off)?;
                    seg_off = seg_off.wrapping_add(8);
                }
            }
            REBASE_OPCODE_DO_REBASE_ADD_ADDR_ULEB => {
                do_rebase(mem, seg_idx, seg_off)?;
                let skip = read_uleb128(opcodes, &mut pos)?;
                seg_off = seg_off.wrapping_add(8).wrapping_add(skip);
            }
            REBASE_OPCODE_DO_REBASE_ULEB_TIMES_SKIPPING_ULEB => {
                let count = read_uleb128(opcodes, &mut pos)?;
                let skip = read_uleb128(opcodes, &mut pos)?;
                for _ in 0..count {
                    do_rebase(mem, seg_idx, seg_off)?;
                    seg_off = seg_off.wrapping_add(8).wrapping_add(skip);
                }
            }
            other => return Err(format!("unknown dyld rebase opcode {other:#x}")),
        }
    }
    Ok(())
}

fn apply_dyld_bind(
    opcodes: &[u8],
    segments: &[MachSegment],
    slide: u64,
    img: &mut LoadedImage,
    mem: &mut GuestMemory,
) -> Result<(), String> {
    let mut pos = 0usize;
    let mut seg_idx = 0usize;
    let mut seg_off = 0u64;
    let mut sym_name = String::new();
    let mut addend = 0i64;

    let do_bind =
        |mem: &mut GuestMemory, img: &mut LoadedImage, seg_idx: usize, off: u64, name: &str, add: i64|
         -> Result<(), String> {
            let seg = segments
                .get(seg_idx)
                .ok_or_else(|| format!("bind segment index {seg_idx} out of bounds"))?;
            let addr = seg.vmaddr.wrapping_add(slide).wrapping_add(off);
            let clean = normalize_macho_symbol(name);
            let target = if let Some(&exp) = img.exports.get(clean) {
                exp
            } else {
                alloc_import_stub(img, clean)
            };
            let val = (target as i128).wrapping_add(add as i128) as u64;
            mem.write_u64(addr, val)
        };

    while pos < opcodes.len() {
        let b = opcodes[pos];
        pos += 1;
        let op = b & BIND_OPCODE_MASK;
        let imm = b & BIND_IMMEDIATE_MASK;
        match op {
            BIND_OPCODE_DONE => {
                // Lazy bind tables concatenate multiple DONE-terminated streams.
                continue;
            }
            BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | BIND_OPCODE_SET_DYLIB_SPECIAL_IMM | BIND_OPCODE_SET_TYPE_IMM => {}
            BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB => {
                let _ = read_uleb128(opcodes, &mut pos)?;
            }
            BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM => {
                let end = opcodes[pos..]
                    .iter()
                    .position(|&c| c == 0)
                    .ok_or("unterminated dyld bind symbol name")?;
                sym_name = String::from_utf8_lossy(&opcodes[pos..pos + end]).into_owned();
                pos += end + 1;
            }
            BIND_OPCODE_SET_ADDEND_SLEB => {
                addend = read_sleb128(opcodes, &mut pos)?;
            }
            BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB => {
                seg_idx = imm as usize;
                seg_off = read_uleb128(opcodes, &mut pos)?;
            }
            BIND_OPCODE_ADD_ADDR_ULEB => {
                seg_off = seg_off.wrapping_add(read_uleb128(opcodes, &mut pos)?);
            }
            BIND_OPCODE_DO_BIND => {
                do_bind(mem, img, seg_idx, seg_off, &sym_name, addend)?;
                seg_off = seg_off.wrapping_add(8);
            }
            BIND_OPCODE_DO_BIND_ADD_ADDR_ULEB => {
                do_bind(mem, img, seg_idx, seg_off, &sym_name, addend)?;
                let skip = read_uleb128(opcodes, &mut pos)?;
                seg_off = seg_off.wrapping_add(8).wrapping_add(skip);
            }
            BIND_OPCODE_DO_BIND_ADD_ADDR_IMM_SCALED => {
                do_bind(mem, img, seg_idx, seg_off, &sym_name, addend)?;
                seg_off = seg_off.wrapping_add(8).wrapping_add((imm as u64) * 8);
            }
            BIND_OPCODE_DO_BIND_ULEB_TIMES_SKIPPING_ULEB => {
                let count = read_uleb128(opcodes, &mut pos)?;
                let skip = read_uleb128(opcodes, &mut pos)?;
                for _ in 0..count {
                    do_bind(mem, img, seg_idx, seg_off, &sym_name, addend)?;
                    seg_off = seg_off.wrapping_add(8).wrapping_add(skip);
                }
            }
            BIND_OPCODE_THREADED => {
                // Skip sub-opcode stream gracefully if encountered.
                if imm == 0 {
                    let _ = read_uleb128(opcodes, &mut pos)?;
                }
            }
            other => return Err(format!("unknown dyld bind opcode {other:#x}")),
        }
    }
    Ok(())
}

fn apply_chained_fixups(
    slice: &[u8],
    dataoff: usize,
    datasize: usize,
    segments: &[MachSegment],
    text_base: u64,
    slide: u64,
    img: &mut LoadedImage,
    mem: &mut GuestMemory,
) -> Result<(), String> {
    let data = slice
        .get(dataoff..dataoff.checked_add(datasize).ok_or("chained fixups overflow")?)
        .ok_or("chained fixups out of bounds")?;
    let starts_offset = read_u32_le(data, 4).ok_or("truncated chained fixups starts_offset")? as usize;
    let imports_offset = read_u32_le(data, 8).ok_or("truncated chained fixups imports_offset")? as usize;
    let symbols_offset = read_u32_le(data, 12).ok_or("truncated chained fixups symbols_offset")? as usize;
    let imports_count = read_u32_le(data, 16).ok_or("truncated chained fixups imports_count")? as usize;
    let imports_format = read_u32_le(data, 20).ok_or("truncated chained fixups imports_format")?;

    // Parse import table (name, addend).
    let mut imports: Vec<(String, i64)> = Vec::with_capacity(imports_count);
    for i in 0..imports_count {
        match imports_format {
            DYLD_CHAINED_IMPORT => {
                let raw = read_u32_le(data, imports_offset + i * 4)
                    .ok_or("truncated DYLD_CHAINED_IMPORT")?;
                let name_off = (raw >> 9) as usize;
                let name = read_cstr_slice(data, symbols_offset + name_off)
                    .ok_or("chained import symbol out of bounds")?;
                imports.push((name, 0));
            }
            DYLD_CHAINED_IMPORT_ADDEND => {
                let base = imports_offset + i * 8;
                let raw = read_u32_le(data, base).ok_or("truncated DYLD_CHAINED_IMPORT_ADDEND")?;
                let add = read_u32_le(data, base + 4).ok_or("truncated import addend")? as i32 as i64;
                let name_off = (raw >> 9) as usize;
                let name = read_cstr_slice(data, symbols_offset + name_off)
                    .ok_or("chained import symbol out of bounds")?;
                imports.push((name, add));
            }
            DYLD_CHAINED_IMPORT_ADDEND64 => {
                let base = imports_offset + i * 16;
                let raw = read_u64_le(data, base).ok_or("truncated DYLD_CHAINED_IMPORT_ADDEND64")?;
                let add = read_u64_le(data, base + 8).ok_or("truncated import addend64")? as i64;
                let name_off = ((raw >> 32) & 0xFFFF_FFFF) as usize;
                let name = read_cstr_slice(data, symbols_offset + name_off)
                    .ok_or("chained import symbol out of bounds")?;
                imports.push((name, add));
            }
            other => return Err(format!("unsupported chained imports_format {other}")),
        }
    }

    let seg_count = read_u32_le(data, starts_offset).ok_or("truncated chained starts seg_count")? as usize;
    for seg_i in 0..seg_count {
        let seg_info_rel = read_u32_le(data, starts_offset + 4 + seg_i * 4)
            .ok_or("truncated chained seg_info_offset")? as usize;
        if seg_info_rel == 0 {
            continue;
        }
        let info = starts_offset + seg_info_rel;
        let page_size = read_u16_le(data, info + 4).ok_or("truncated chained page_size")? as u64;
        let ptr_format = read_u16_le(data, info + 6).ok_or("truncated chained pointer_format")?;
        let seg_offset = read_u64_le(data, info + 8).ok_or("truncated chained segment_offset")?;
        let page_count = read_u16_le(data, info + 20).ok_or("truncated chained page_count")? as usize;

        let seg_vmaddr = segments
            .iter()
            .find(|s| s.fileoff == seg_offset && s.name != "__PAGEZERO")
            .or_else(|| segments.get(seg_i))
            .map(|s| s.vmaddr)
            .unwrap_or(seg_offset);
        let seg_base = seg_vmaddr.wrapping_add(slide);

        let stride: u64 = match ptr_format {
            DYLD_CHAINED_PTR_ARM64E | DYLD_CHAINED_PTR_ARM64E_USERLAND | DYLD_CHAINED_PTR_ARM64E_USERLAND24 => 8,
            DYLD_CHAINED_PTR_64 | DYLD_CHAINED_PTR_64_OFFSET => 4,
            other => return Err(format!("unsupported chained pointer_format {other}")),
        };

        for p in 0..page_count {
            let start = read_u16_le(data, info + 22 + p * 2).ok_or("truncated page_start")?;
            if start == DYLD_CHAINED_PTR_START_NONE {
                continue;
            }
            let mut cursor = seg_base + (p as u64) * page_size + (start as u64);
            for _ in 0..100_000 {
                let raw = mem.read_u64(cursor)?;
                let (next, resolved) = match ptr_format {
                    DYLD_CHAINED_PTR_64 | DYLD_CHAINED_PTR_64_OFFSET => {
                        let is_bind = (raw >> 63) != 0;
                        let next = (raw >> 51) & 0xFFF;
                        let val = if is_bind {
                            let ordinal = (raw & 0xFF_FFFF) as usize;
                            let inline_add = ((raw >> 24) & 0xFF) as i64;
                            let (name, tbl_add) = imports
                                .get(ordinal)
                                .ok_or_else(|| format!("chained bind ordinal {ordinal} out of range"))?;
                            let clean = normalize_macho_symbol(name);
                            let sym = if let Some(&e) = img.exports.get(clean) {
                                e
                            } else {
                                alloc_import_stub(img, clean)
                            };
                            (sym as i128)
                                .wrapping_add(*tbl_add as i128)
                                .wrapping_add(inline_add as i128) as u64
                        } else {
                            let target = raw & 0x000F_FFFF_FFFF; // 36 bits
                            let high8 = (raw >> 36) & 0xFF;
                            let base_val = if ptr_format == DYLD_CHAINED_PTR_64_OFFSET {
                                text_base.wrapping_add(target)
                            } else {
                                target.wrapping_add(slide)
                            };
                            base_val | (high8 << 56)
                        };
                        (next, val)
                    }
                    DYLD_CHAINED_PTR_ARM64E
                    | DYLD_CHAINED_PTR_ARM64E_USERLAND
                    | DYLD_CHAINED_PTR_ARM64E_USERLAND24 => {
                        let is_auth = (raw >> 63) != 0;
                        let is_bind = ((raw >> 62) & 1) != 0;
                        let next = (raw >> 51) & 0x7FF;
                        let val = if is_bind {
                            let ord_mask = if ptr_format == DYLD_CHAINED_PTR_ARM64E_USERLAND24 {
                                0xFF_FFFF
                            } else {
                                0xFFFF
                            };
                            let ordinal = (raw & ord_mask) as usize;
                            let inline_add = if is_auth {
                                0i64
                            } else {
                                let a = ((raw >> 32) & 0x7_FFFF) as i64;
                                // 19-bit sign-extended addend
                                (a << 45) >> 45
                            };
                            let (name, tbl_add) = imports
                                .get(ordinal)
                                .ok_or_else(|| format!("chained arm64e bind ordinal {ordinal} out of range"))?;
                            let clean = normalize_macho_symbol(name);
                            let sym = if let Some(&e) = img.exports.get(clean) {
                                e
                            } else {
                                alloc_import_stub(img, clean)
                            };
                            (sym as i128)
                                .wrapping_add(*tbl_add as i128)
                                .wrapping_add(inline_add as i128) as u64
                        } else if is_auth {
                            let target = raw & 0xFFFF_FFFF; // 32-bit offset from text_base
                            text_base.wrapping_add(target)
                        } else {
                            let target = raw & 0x07FF_FFFF_FFFF; // 43 bits
                            if ptr_format == DYLD_CHAINED_PTR_ARM64E {
                                target.wrapping_add(slide)
                            } else {
                                text_base.wrapping_add(target)
                            }
                        };
                        (next, val)
                    }
                    _ => unreachable!(),
                };
                mem.write_u64(cursor, resolved)?;
                if next == 0 {
                    break;
                }
                cursor = cursor.wrapping_add(next * stride);
            }
        }
    }
    Ok(())
}

/// Load a thin or FAT/universal Mach-O 64 ARM64 image into `mem`.
pub fn load_macho64_arm64(bytes: &[u8], mem: &mut GuestMemory) -> Result<LoadedImage, String> {
    let slice = extract_arm64_slice(bytes)?;
    if slice.len() < 32 {
        return Err("Mach-O 64 slice too short".to_string());
    }
    let magic = read_u32_le(slice, 0).ok_or("truncated Mach-O magic")?;
    if magic != MH_MAGIC_64 {
        return Err(format!("expected MH_MAGIC_64 (0xFEEDFACF), got {magic:#x}"));
    }
    let cputype = read_u32_le(slice, 4).ok_or("truncated Mach-O cputype")?;
    if cputype != CPU_TYPE_ARM64 {
        return Err(format!("expected CPU_TYPE_ARM64, got {cputype:#x}"));
    }
    let ncmds = read_u32_le(slice, 16).ok_or("truncated ncmds")? as usize;
    let sizeofcmds = read_u32_le(slice, 20).ok_or("truncated sizeofcmds")? as usize;
    if 32usize.saturating_add(sizeofcmds) > slice.len() {
        return Err("Mach-O load commands exceed file size".to_string());
    }

    let mut all_segments = Vec::new();
    let mut sections = Vec::new();
    let mut symtab_cmd: Option<(u32, u32, u32, u32)> = None;
    let mut dyld_info: Option<DyldInfoCmd> = None;
    let mut exports_trie: Option<(u32, u32)> = None;
    let mut chained_fixups: Option<(u32, u32)> = None;

    let mut cmd_off = 32usize;
    for _ in 0..ncmds {
        let cmd = read_u32_le(slice, cmd_off).ok_or("truncated load command id")?;
        let cmdsize = read_u32_le(slice, cmd_off + 4).ok_or("truncated load command size")? as usize;
        if cmdsize < 8 || cmd_off.saturating_add(cmdsize) > slice.len() {
            return Err("invalid Mach-O load command size".to_string());
        }
        match cmd {
            LC_SEGMENT_64 if cmdsize >= 72 => {
                let seg = MachSegment {
                    name: fixed_cstr(&slice[cmd_off + 8..cmd_off + 24]),
                    vmaddr: read_u64_le(slice, cmd_off + 24).unwrap_or(0),
                    vmsize: read_u64_le(slice, cmd_off + 32).unwrap_or(0),
                    fileoff: read_u64_le(slice, cmd_off + 40).unwrap_or(0),
                    filesize: read_u64_le(slice, cmd_off + 48).unwrap_or(0),
                    maxprot: read_u32_le(slice, cmd_off + 56).unwrap_or(0),
                    initprot: read_u32_le(slice, cmd_off + 60).unwrap_or(0),
                };
                let nsects = read_u32_le(slice, cmd_off + 64).unwrap_or(0) as usize;
                for s in 0..nsects {
                    let soff = cmd_off + 72 + s * 80;
                    if soff + 80 > cmd_off + cmdsize {
                        break;
                    }
                    sections.push(MachSection {
                        sectname: fixed_cstr(&slice[soff..soff + 16]),
                        addr: read_u64_le(slice, soff + 32).unwrap_or(0),
                        size: read_u64_le(slice, soff + 40).unwrap_or(0),
                        offset: read_u32_le(slice, soff + 48).unwrap_or(0),
                        align: read_u32_le(slice, soff + 52).unwrap_or(0),
                        flags: read_u32_le(slice, soff + 64).unwrap_or(0),
                    });
                }
                all_segments.push(seg);
            }
            LC_SYMTAB if cmdsize >= 24 => {
                symtab_cmd = Some((
                    read_u32_le(slice, cmd_off + 8).unwrap_or(0),
                    read_u32_le(slice, cmd_off + 12).unwrap_or(0),
                    read_u32_le(slice, cmd_off + 16).unwrap_or(0),
                    read_u32_le(slice, cmd_off + 20).unwrap_or(0),
                ));
            }
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY if cmdsize >= 48 => {
                dyld_info = Some(DyldInfoCmd {
                    rebase_off: read_u32_le(slice, cmd_off + 8).unwrap_or(0),
                    rebase_size: read_u32_le(slice, cmd_off + 12).unwrap_or(0),
                    bind_off: read_u32_le(slice, cmd_off + 16).unwrap_or(0),
                    bind_size: read_u32_le(slice, cmd_off + 20).unwrap_or(0),
                    lazy_bind_off: read_u32_le(slice, cmd_off + 32).unwrap_or(0),
                    lazy_bind_size: read_u32_le(slice, cmd_off + 36).unwrap_or(0),
                    export_off: read_u32_le(slice, cmd_off + 40).unwrap_or(0),
                    export_size: read_u32_le(slice, cmd_off + 44).unwrap_or(0),
                });
            }
            LC_DYLD_EXPORTS_TRIE if cmdsize >= 16 => {
                exports_trie = Some((
                    read_u32_le(slice, cmd_off + 8).unwrap_or(0),
                    read_u32_le(slice, cmd_off + 12).unwrap_or(0),
                ));
            }
            LC_DYLD_CHAINED_FIXUPS if cmdsize >= 16 => {
                chained_fixups = Some((
                    read_u32_le(slice, cmd_off + 8).unwrap_or(0),
                    read_u32_le(slice, cmd_off + 12).unwrap_or(0),
                ));
            }
            _ => {}
        }
        cmd_off += cmdsize;
    }

    let mapped_segs: Vec<&MachSegment> = all_segments
        .iter()
        .filter(|s| s.name != "__PAGEZERO" && s.vmsize > 0 && !(s.vmaddr == 0 && s.filesize == 0 && s.maxprot == 0))
        .collect();
    if mapped_segs.is_empty() {
        return Err("Mach-O 64 image has no loadable segments".to_string());
    }

    let min_vmaddr = mapped_segs
        .iter()
        .map(|s| align_down(s.vmaddr, PAGE_SIZE))
        .min()
        .unwrap_or(0);
    let max_vmend = mapped_segs
        .iter()
        .map(|s| align_up(s.vmaddr.saturating_add(s.vmsize), PAGE_SIZE))
        .max()
        .unwrap_or(0);
    if max_vmend <= min_vmaddr {
        return Err("Mach-O 64 segments span empty range".to_string());
    }

    let slide = if min_vmaddr < PAGE_SIZE {
        DEFAULT_MACHO_BASE.wrapping_sub(min_vmaddr)
    } else {
        0
    };
    let base = min_vmaddr.wrapping_add(slide);
    let end = max_vmend.wrapping_add(slide);
    let text_base = mapped_segs
        .iter()
        .find(|s| s.name == "__TEXT")
        .map(|s| s.vmaddr.wrapping_add(slide))
        .unwrap_or(base);

    // Map writable during loading and fixup patching.
    mem.map_region(base, end - base, Perm::RW)?;

    let mut page_perms: HashMap<u64, u8> = HashMap::new();
    for seg in &mapped_segs {
        if seg.filesize > 0 {
            let fstart = seg.fileoff as usize;
            let fend = fstart
                .checked_add(seg.filesize as usize)
                .ok_or("segment file range overflow")?;
            let data = slice
                .get(fstart..fend)
                .ok_or_else(|| format!("segment '{}' file range out of bounds", seg.name))?;
            mem.write_bytes(seg.vmaddr.wrapping_add(slide), data)?;
        }
        let s_start = align_down(seg.vmaddr.wrapping_add(slide), PAGE_SIZE);
        let s_end = align_up(seg.vmaddr.wrapping_add(seg.vmsize).wrapping_add(slide), PAGE_SIZE);
        let pbits = vm_prot_to_perm(seg.initprot).0;
        let mut pg = s_start;
        while pg < s_end {
            *page_perms.entry(pg).or_insert(0) |= pbits;
            pg += PAGE_SIZE;
        }
    }

    let mut img = LoadedImage::new(BinaryKind::MachO64Arm64);
    img.base = base;
    img.end = end;

    // 1. Collect exports from LC_DYLD_EXPORTS_TRIE or LC_DYLD_INFO(_ONLY).
    let trie_spec = exports_trie.or_else(|| {
        dyld_info.and_then(|d| {
            if d.export_size > 0 {
                Some((d.export_off, d.export_size))
            } else {
                None
            }
        })
    });
    if let Some((off, size)) = trie_spec {
        if size > 0 {
            let start = off as usize;
            let tend = start.checked_add(size as usize).ok_or("exports trie overflow")?;
            let trie = slice.get(start..tend).ok_or("exports trie out of bounds")?;
            let mut prefix = String::new();
            parse_exports_trie(trie, 0, &mut prefix, text_base, &mut img, 0)?;
        }
    }

    // 2. Collect additional defined exports from LC_SYMTAB (stripping single leading '_').
    if let Some((symoff, nsyms, stroff, strsize)) = symtab_cmd {
        let strtab = slice
            .get(stroff as usize..(stroff as usize).saturating_add(strsize as usize))
            .ok_or("LC_SYMTAB strtab out of bounds")?;
        for i in 0..nsyms as usize {
            let off = symoff as usize + i * 16;
            let n_strx = read_u32_le(slice, off).unwrap_or(0) as usize;
            let n_type = *slice.get(off + 4).unwrap_or(&0);
            let n_value = read_u64_le(slice, off + 8).unwrap_or(0);
            if (n_type & N_STAB) == 0
                && (n_type & N_TYPE) == N_SECT
                && (n_type & N_EXT) != 0
                && n_value != 0
                && n_strx > 0
            {
                if let Some(raw_name) = read_cstr_slice(strtab, n_strx) {
                    let clean = normalize_macho_symbol(&raw_name);
                    if !clean.is_empty() {
                        img.exports
                            .entry(clean.to_string())
                            .or_insert_with(|| n_value.wrapping_add(slide));
                    }
                }
            }
        }
    }

    // 3. Apply LC_DYLD_CHAINED_FIXUPS or LC_DYLD_INFO(_ONLY).
    if let Some((dataoff, datasize)) = chained_fixups {
        if datasize > 0 {
            apply_chained_fixups(
                slice,
                dataoff as usize,
                datasize as usize,
                &all_segments,
                text_base,
                slide,
                &mut img,
                mem,
            )?;
        }
    } else if let Some(info) = dyld_info {
        if info.rebase_size > 0 {
            let ops = slice
                .get(info.rebase_off as usize..(info.rebase_off + info.rebase_size) as usize)
                .ok_or("dyld rebase info out of bounds")?;
            apply_dyld_rebase(ops, &all_segments, slide, mem)?;
        }
        if info.bind_size > 0 {
            let ops = slice
                .get(info.bind_off as usize..(info.bind_off + info.bind_size) as usize)
                .ok_or("dyld bind info out of bounds")?;
            apply_dyld_bind(ops, &all_segments, slide, &mut img, mem)?;
        }
        if info.lazy_bind_size > 0 {
            let ops = slice
                .get(info.lazy_bind_off as usize..(info.lazy_bind_off + info.lazy_bind_size) as usize)
                .ok_or("dyld lazy bind info out of bounds")?;
            apply_dyld_bind(ops, &all_segments, slide, &mut img, mem)?;
        }
    }

    // 4. Collect init functions (__mod_init_func / __init_offsets).
    for sect in &sections {
        let stype = sect.flags & SECTION_TYPE_MASK;
        if stype == S_MOD_INIT_FUNC_POINTERS || sect.sectname == "__mod_init_func" {
            let count = sect.size / 8;
            let sect_addr = sect.addr.wrapping_add(slide);
            for i in 0..count {
                let fn_ptr = mem.read_u64(sect_addr + i * 8)?;
                if fn_ptr != 0 && fn_ptr != u64::MAX {
                    img.init_addrs.push(fn_ptr);
                }
            }
        } else if stype == S_INIT_FUNC_OFFSETS || sect.sectname == "__init_offsets" {
            let count = sect.size / 4;
            let sect_addr = sect.addr.wrapping_add(slide);
            for i in 0..count {
                let rel = mem.read_u32(sect_addr + i * 4)? as u64;
                if rel != 0 {
                    img.init_addrs.push(text_base.wrapping_add(rel));
                }
            }
        }
    }

    // 5. Collect __thread_data / __thread_bss TLS template preserving ld's inter-section layout,
    //    and patch __thread_vars descriptors to point at __tlv_bootstrap.
    let mut tls_sects: Vec<&MachSection> = Vec::new();
    let mut tls_align = 1u64;
    let mut tlv_sections = Vec::new();
    for sect in &sections {
        let stype = sect.flags & SECTION_TYPE_MASK;
        let sect_align = 1u64.checked_shl(sect.align.min(16)).unwrap_or(16);
        if stype == S_THREAD_LOCAL_REGULAR
            || sect.sectname == "__thread_data"
            || stype == S_THREAD_LOCAL_ZEROFILL
            || sect.sectname == "__thread_bss"
        {
            if sect.size > 0 {
                tls_sects.push(sect);
                tls_align = tls_align.max(sect_align);
            }
        } else if stype == S_THREAD_LOCAL_VARIABLES || sect.sectname == "__thread_vars" {
            tlv_sections.push((sect.addr.wrapping_add(slide), sect.size));
        }
    }
    if !tls_sects.is_empty() {
        let tls_start = tls_sects.iter().map(|s| s.addr).min().unwrap_or(0);
        let tls_end = tls_sects
            .iter()
            .map(|s| s.addr.saturating_add(s.size))
            .max()
            .unwrap_or(tls_start);
        let mem_size = tls_end.saturating_sub(tls_start);
        let mut tls_data = vec![0u8; mem_size as usize];
        for sect in &tls_sects {
            let stype = sect.flags & SECTION_TYPE_MASK;
            let is_regular = stype == S_THREAD_LOCAL_REGULAR || sect.sectname == "__thread_data";
            if is_regular {
                let rel = sect.addr.saturating_sub(tls_start) as usize;
                let start = sect.offset as usize;
                let end_off = start
                    .checked_add(sect.size as usize)
                    .ok_or("__thread_data range overflow")?;
                if let Some(d) = slice.get(start..end_off) {
                    let dst_end = rel.saturating_add(d.len()).min(tls_data.len());
                    tls_data[rel..dst_end].copy_from_slice(&d[..dst_end - rel]);
                }
            }
        }
        img.tls_template = Some(TlsTemplate {
            data: tls_data,
            mem_size,
            align: tls_align,
        });
    }
    if !tlv_sections.is_empty() {
        let bootstrap_stub = alloc_import_stub(&mut img, TLV_BOOTSTRAP_SYMBOL);
        for (addr, size) in tlv_sections {
            let count = size / 24;
            for i in 0..count {
                let desc = addr + i * 24;
                img.tlv_descriptors.push(desc);
                mem.write_u64(desc, bootstrap_stub)?;
            }
        }
    }

    // Apply final per-page permissions.
    let mut pg = base;
    while pg < end {
        let p = page_perms.get(&pg).copied().unwrap_or(Perm::NONE.0);
        mem.set_perm(pg, PAGE_SIZE, Perm(p))?;
        pg += PAGE_SIZE;
    }

    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// Build a minimal synthetic Mach-O 64 ARM64 dylib with __TEXT, __DATA,
    /// __mod_init_func, __thread_data, __thread_vars, LC_SYMTAB, and LC_DYLD_INFO_ONLY.
    fn build_synthetic_macho64() -> Vec<u8> {
        let mut buf = vec![0u8; 0x3000];
        let lc_text_size = 72usize;
        let lc_data_size = 72 + 4 * 80; // __mod_init_func, __thread_data, __thread_bss, __thread_vars
        let lc_symtab_size = 24usize;
        let lc_dyld_info_size = 48usize;
        let sizeofcmds = lc_text_size + lc_data_size + lc_symtab_size + lc_dyld_info_size;

        // mach_header_64
        put_u32(&mut buf, 0, MH_MAGIC_64);
        put_u32(&mut buf, 4, CPU_TYPE_ARM64);
        put_u32(&mut buf, 12, 6); // MH_DYLIB
        put_u32(&mut buf, 16, 4); // ncmds
        put_u32(&mut buf, 20, sizeofcmds as u32);

        let mut p = 32usize;
        // LC_SEGMENT_64 __TEXT (0..0x1000)
        put_u32(&mut buf, p, LC_SEGMENT_64);
        put_u32(&mut buf, p + 4, lc_text_size as u32);
        buf[p + 8..p + 14].copy_from_slice(b"__TEXT");
        put_u64(&mut buf, p + 24, 0);
        put_u64(&mut buf, p + 32, 0x1000);
        put_u64(&mut buf, p + 40, 0);
        put_u64(&mut buf, p + 48, 0x1000);
        put_u32(&mut buf, p + 56, VM_PROT_READ | VM_PROT_EXECUTE);
        put_u32(&mut buf, p + 60, VM_PROT_READ | VM_PROT_EXECUTE);
        p += lc_text_size;

        // LC_SEGMENT_64 __DATA (0x1000..0x3000)
        put_u32(&mut buf, p, LC_SEGMENT_64);
        put_u32(&mut buf, p + 4, lc_data_size as u32);
        buf[p + 8..p + 14].copy_from_slice(b"__DATA");
        put_u64(&mut buf, p + 24, 0x1000);
        put_u64(&mut buf, p + 32, 0x2000);
        put_u64(&mut buf, p + 40, 0x1000);
        put_u64(&mut buf, p + 48, 0x2000);
        put_u32(&mut buf, p + 56, VM_PROT_READ | VM_PROT_WRITE);
        put_u32(&mut buf, p + 60, VM_PROT_READ | VM_PROT_WRITE);
        put_u32(&mut buf, p + 64, 4); // 4 sections

        let mut sp = p + 72;
        let write_sect = |b: &mut [u8], off: usize, name: &[u8], addr: u64, size: u64, foff: u32, align: u32, flags: u32| {
            b[off..off + name.len()].copy_from_slice(name);
            put_u64(b, off + 32, addr);
            put_u64(b, off + 40, size);
            put_u32(b, off + 48, foff);
            put_u32(b, off + 52, align);
            put_u32(b, off + 64, flags);
        };
        // __mod_init_func at 0x1000 (8B)
        write_sect(&mut buf, sp, b"__mod_init_func", 0x1000, 8, 0x1000, 3, S_MOD_INIT_FUNC_POINTERS);
        sp += 80;
        // __thread_data at 0x1020 (8B)
        write_sect(&mut buf, sp, b"__thread_data", 0x1020, 8, 0x1020, 3, S_THREAD_LOCAL_REGULAR);
        sp += 80;
        // __thread_bss at 0x1030 (8B)
        write_sect(&mut buf, sp, b"__thread_bss", 0x1030, 8, 0, 3, S_THREAD_LOCAL_ZEROFILL);
        sp += 80;
        // __thread_vars at 0x1040 (24B)
        write_sect(&mut buf, sp, b"__thread_vars", 0x1040, 24, 0x1040, 3, S_THREAD_LOCAL_VARIABLES);
        p += lc_data_size;

        // __mod_init_func[0] = 0x400 (rebased by dyld info)
        put_u64(&mut buf, 0x1000, 0x400);
        // __thread_data initial value
        put_u64(&mut buf, 0x1020, 0xCAFE_BABE_1234_5678);
        // __thread_vars descriptor: { thunk=0, key=0, offset=0 }
        put_u64(&mut buf, 0x1040 + 16, 0);

        // LC_SYMTAB at 0x1100 (1 symbol: _il2cpp_init -> 0x500), strtab at 0x1200
        let strtab = "\0_il2cpp_init\0";
        buf[0x1200..0x1200 + strtab.len()].copy_from_slice(strtab.as_bytes());
        put_u32(&mut buf, 0x1100, 1); // n_strx
        buf[0x1104] = N_SECT | N_EXT;
        put_u64(&mut buf, 0x1108, 0x500);

        put_u32(&mut buf, p, LC_SYMTAB);
        put_u32(&mut buf, p + 4, lc_symtab_size as u32);
        put_u32(&mut buf, p + 8, 0x1100);
        put_u32(&mut buf, p + 12, 1);
        put_u32(&mut buf, p + 16, 0x1200);
        put_u32(&mut buf, p + 20, strtab.len() as u32);
        p += lc_symtab_size;

        // Dyld rebase ops at 0x1300: rebase seg 1 (__DATA) offset 0 (__mod_init_func[0])
        let rebase_ops = [
            REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 1,
            0x00,
            REBASE_OPCODE_DO_REBASE_IMM_TIMES | 1,
            REBASE_OPCODE_DONE,
        ];
        buf[0x1300..0x1300 + rebase_ops.len()].copy_from_slice(&rebase_ops);

        // Dyld bind ops at 0x1320: bind _malloc into seg 1 (__DATA) offset 0x100 (0x1100? no 0x1080)
        let mut bind_ops = vec![
            BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM,
        ];
        bind_ops.extend_from_slice(b"_malloc\0");
        bind_ops.extend_from_slice(&[
            BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 1,
            0x60, // 0x1060
            BIND_OPCODE_DO_BIND,
            BIND_OPCODE_DONE,
        ]);
        buf[0x1320..0x1320 + bind_ops.len()].copy_from_slice(&bind_ops);

        // LC_DYLD_INFO_ONLY
        put_u32(&mut buf, p, LC_DYLD_INFO_ONLY);
        put_u32(&mut buf, p + 4, lc_dyld_info_size as u32);
        put_u32(&mut buf, p + 8, 0x1300);
        put_u32(&mut buf, p + 12, rebase_ops.len() as u32);
        put_u32(&mut buf, p + 16, 0x1320);
        put_u32(&mut buf, p + 20, bind_ops.len() as u32);

        buf
    }

    #[test]
    fn load_synthetic_macho64_thin_and_fat() {
        let thin = build_synthetic_macho64();
        let mut mem = GuestMemory::new();
        let loaded = load_macho64_arm64(&thin, &mut mem).expect("load macho64");

        assert_eq!(loaded.kind, BinaryKind::MachO64Arm64);
        assert_eq!(loaded.base, DEFAULT_MACHO_BASE);
        assert_eq!(
            loaded.exports.get("il2cpp_init"),
            Some(&(DEFAULT_MACHO_BASE + 0x500))
        );
        assert_eq!(loaded.init_addrs, vec![DEFAULT_MACHO_BASE + 0x400]);
        let malloc_stub = *loaded.stub_by_name.get("malloc").expect("malloc stub");
        assert_eq!(mem.read_u64(DEFAULT_MACHO_BASE + 0x1060).unwrap(), malloc_stub);

        let tlv_stub = *loaded
            .stub_by_name
            .get(TLV_BOOTSTRAP_SYMBOL)
            .expect("tlv bootstrap stub");
        assert_eq!(loaded.tlv_descriptors, vec![DEFAULT_MACHO_BASE + 0x1040]);
        assert_eq!(mem.read_u64(DEFAULT_MACHO_BASE + 0x1040).unwrap(), tlv_stub);

        let tls = loaded.tls_template.expect("tls template");
        // __thread_data at 0x1020 (8B) + 8B gap + __thread_bss at 0x1030 (8B) => 24B span
        assert_eq!(&tls.data[..8], &0xCAFE_BABE_1234_5678u64.to_le_bytes());
        assert_eq!(tls.mem_size, 24);
        assert_eq!(tls.align, 8);

        // Wrap in a FAT binary with a dummy x86_64 slice before arm64.
        let mut fat = vec![0u8; 0x100 + thin.len()];
        fat[0..4].copy_from_slice(&FAT_MAGIC.to_be_bytes());
        fat[4..8].copy_from_slice(&2u32.to_be_bytes());
        // slice 0: x86_64
        fat[8..12].copy_from_slice(&0x0100_0007u32.to_be_bytes());
        // slice 1: arm64 at 0x100
        fat[28..32].copy_from_slice(&CPU_TYPE_ARM64.to_be_bytes());
        fat[36..40].copy_from_slice(&0x100u32.to_be_bytes());
        fat[40..44].copy_from_slice(&(thin.len() as u32).to_be_bytes());
        fat[0x100..].copy_from_slice(&thin);

        let mut mem2 = GuestMemory::new();
        let loaded2 = load_macho64_arm64(&fat, &mut mem2).expect("load fat macho64");
        assert_eq!(loaded2.exports.get("il2cpp_init"), Some(&(DEFAULT_MACHO_BASE + 0x500)));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn load_real_clang_arm64_dylib() {
        use std::process::Command;
        let dir = std::env::temp_dir().join(format!("proscenia_wire_macho_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("tiny.c");
        let out = dir.join("libtiny.dylib");
        std::fs::write(
            &src,
            r#"
#include <stdlib.h>
int g_init = 0;
void *g_buf = 0;
__thread int t_val = 77;
int add_nums(int a, int b) { return a + b; }
void *alloc_wrap(size_t n) { return malloc(n); }
int get_tls(void) { return t_val; }
__attribute__((constructor)) void init_fn(void) { g_buf = malloc(16); g_init = 123; }
"#,
        )
        .unwrap();
        let status = Command::new("clang")
            .args(["-shared", "-arch", "arm64", "-O2", "-o"])
            .arg(&out)
            .arg(&src)
            .status()
            .expect("invoke clang");
        assert!(status.success(), "clang failed");
        let bytes = std::fs::read(&out).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(super::super::detect_binary_kind(&bytes), BinaryKind::MachO64Arm64);
        let mut mem = GuestMemory::new();
        let loaded = load_macho64_arm64(&bytes, &mut mem).expect("load real clang arm64 dylib");
        assert!(loaded.exports.contains_key("add_nums"), "missing add_nums export");
        assert!(loaded.exports.contains_key("alloc_wrap"), "missing alloc_wrap export");
        assert!(loaded.exports.contains_key("get_tls"), "missing get_tls export");
        assert!(loaded.stub_by_name.contains_key("malloc"), "missing malloc stub");
        assert!(!loaded.tlv_descriptors.is_empty(), "expected TLV descriptor");
        assert!(loaded.tls_template.is_some(), "expected TLS template");
        assert!(!loaded.init_addrs.is_empty(), "expected constructor init addr");
    }
}
