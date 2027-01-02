//! ELF64 little-endian AArch64 (`EM_AARCH64`, `ET_DYN`) loader into [`GuestMemory`].

use std::collections::HashMap;

use crate::ir::memory::{GuestMemory, Perm, DEFAULT_ELF_BASE, PAGE_SIZE};

use super::{
    align_down, align_up, alloc_import_stub, read_u16_le, read_u32_le, read_u64_le, BinaryKind,
    LoadedImage, LoadedPhdr, TlsTemplate, ELF_TCB_SIZE, TLSDESC_STUB_SYMBOL,
};

const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_DYN: u16 = 3;
const EM_AARCH64: u16 = 183;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_TLS: u32 = 7;

const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_DYNSYM: u32 = 11;
const SHN_UNDEF: u16 = 0;

const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STB_GNU_UNIQUE: u8 = 10;

const DT_NULL: u64 = 0;
const DT_PLTRELSZ: u64 = 2;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_INIT: u64 = 12;
const DT_JMPREL: u64 = 23;
const DT_INIT_ARRAY: u64 = 25;
const DT_INIT_ARRAYSZ: u64 = 27;
const DT_PREINIT_ARRAY: u64 = 32;
const DT_PREINIT_ARRAYSZ: u64 = 33;
const DT_GNU_HASH: u64 = 0x6FFF_FEF5;

const R_AARCH64_NONE: u32 = 0;
const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_JUMP_SLOT: u32 = 1026;
const R_AARCH64_RELATIVE: u32 = 1027;
const R_AARCH64_TLS_DTPMOD64: u32 = 1028;
const R_AARCH64_TLS_DTPREL64: u32 = 1029;
const R_AARCH64_TLS_TPREL64: u32 = 1030;
const R_AARCH64_TLSDESC: u32 = 1031;
const R_AARCH64_IRELATIVE: u32 = 1032;

#[derive(Clone, Copy, Debug)]
struct Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

#[derive(Default, Debug)]
struct DynInfo {
    symtab: Option<u64>,
    strtab: Option<u64>,
    strsz: u64,
    syment: u64,
    rela: Option<u64>,
    relasz: u64,
    relaent: u64,
    jmprel: Option<u64>,
    pltrelsz: u64,
    init: Option<u64>,
    init_array: Option<u64>,
    init_arraysz: u64,
    preinit_array: Option<u64>,
    preinit_arraysz: u64,
    dt_hash: Option<u64>,
    dt_gnu_hash: Option<u64>,
}

fn pf_to_perm(flags: u32) -> Perm {
    let mut bits = 0u8;
    if flags & PF_R != 0 {
        bits |= Perm::READ.0;
    }
    if flags & PF_W != 0 {
        bits |= Perm::WRITE.0;
    }
    if flags & PF_X != 0 {
        bits |= Perm::EXEC.0;
    }
    Perm(bits)
}

fn read_elf_sym(mem: &GuestMemory, addr: u64) -> Result<(u32, u8, u16, u64), String> {
    let st_name = mem.read_u32(addr)?;
    let st_info = mem.read_u8(addr + 4)?;
    let st_shndx = mem.read_u16(addr + 6)?;
    let st_value = mem.read_u64(addr + 8)?;
    Ok((st_name, st_info, st_shndx, st_value))
}

fn sym_count_from_gnu_hash(mem: &GuestMemory, gnu_hash_addr: u64) -> Result<usize, String> {
    let nbuckets = mem.read_u32(gnu_hash_addr)? as u64;
    let symoffset = mem.read_u32(gnu_hash_addr + 4)? as u64;
    let bloom_size = mem.read_u32(gnu_hash_addr + 8)? as u64;
    let buckets_addr = gnu_hash_addr + 16 + bloom_size.saturating_mul(8);
    let chains_addr = buckets_addr + nbuckets.saturating_mul(4);

    let mut max_sym = 0u64;
    for i in 0..nbuckets {
        let b = mem.read_u32(buckets_addr + i * 4)? as u64;
        if b > max_sym {
            max_sym = b;
        }
    }
    if max_sym < symoffset {
        return Ok(symoffset as usize);
    }
    let mut idx = max_sym;
    // Cap walk to avoid looping on malformed hashes.
    for _ in 0..1_000_000u64 {
        let chain = mem.read_u32(chains_addr + (idx - symoffset) * 4)?;
        idx += 1;
        if chain & 1 != 0 {
            return Ok(idx as usize);
        }
    }
    Err("DT_GNU_HASH chain did not terminate".to_string())
}

fn sym_count_from_shdr(bytes: &[u8], e_shoff: u64, e_shentsize: u16, e_shnum: u16) -> Option<usize> {
    if e_shoff == 0 || e_shnum == 0 || (e_shentsize as usize) < 64 {
        return None;
    }
    for i in 0..e_shnum as usize {
        let off = (e_shoff as usize).checked_add(i.checked_mul(e_shentsize as usize)?)?;
        let sh_type = read_u32_le(bytes, off + 4)?;
        if sh_type == SHT_DYNSYM {
            let sh_size = read_u64_le(bytes, off + 32)?;
            let sh_entsize = read_u64_le(bytes, off + 56)?;
            if sh_entsize > 0 {
                return Some((sh_size / sh_entsize) as usize);
            }
        }
    }
    None
}

fn max_reloc_sym_index(
    mem: &GuestMemory,
    table_addr: u64,
    table_size: u64,
    ent_size: u64,
) -> Result<usize, String> {
    let mut max_sym = 0usize;
    let count = table_size / ent_size;
    for i in 0..count {
        let r_info = mem.read_u64(table_addr + i * ent_size + 8)?;
        let r_sym = (r_info >> 32) as usize;
        if r_sym > max_sym {
            max_sym = r_sym;
        }
    }
    Ok(max_sym)
}

fn resolve_sym_name(mem: &GuestMemory, strtab: u64, strsz: u64, st_name: u32) -> Result<String, String> {
    if st_name == 0 {
        return Ok(String::new());
    }
    let max_len = if strsz > st_name as u64 {
        (strsz - st_name as u64) as usize
    } else {
        4096
    };
    mem.read_cstr(strtab + st_name as u64, max_len.max(1).min(4096))
}

fn apply_rela_table(
    mem: &mut GuestMemory,
    img: &mut LoadedImage,
    dyn_info: &DynInfo,
    slide: u64,
    tls_tcb_offset: u64,
    table_addr: u64,
    table_size: u64,
) -> Result<(), String> {
    let relaent = if dyn_info.relaent >= 24 {
        dyn_info.relaent
    } else {
        24
    };
    let syment = if dyn_info.syment >= 24 {
        dyn_info.syment
    } else {
        24
    };
    let count = table_size / relaent;

    for i in 0..count {
        let ent = table_addr + i * relaent;
        let r_offset = mem.read_u64(ent)?;
        let r_info = mem.read_u64(ent + 8)?;
        let r_addend = mem.read_u64(ent + 16)? as i64;
        let r_type = (r_info & 0xFFFF_FFFF) as u32;
        let r_sym = (r_info >> 32) as u64;
        let target = r_offset.wrapping_add(slide);

        match r_type {
            R_AARCH64_NONE => {}
            R_AARCH64_RELATIVE => {
                let val = (slide as i128).wrapping_add(r_addend as i128) as u64;
                mem.write_u64(target, val)?;
            }
            R_AARCH64_ABS64 | R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT => {
                let sym_addr = resolve_reloc_sym(mem, img, dyn_info, slide, syment, r_sym)?;
                let val = (sym_addr as i128).wrapping_add(r_addend as i128) as u64;
                mem.write_u64(target, val)?;
            }
            R_AARCH64_TLS_TPREL64 => {
                let sym_val = if r_sym != 0 {
                    let symtab = dyn_info.symtab.ok_or("R_AARCH64_TLS_TPREL64 without DT_SYMTAB")?;
                    let (_, _, _, st_value) = read_elf_sym(mem, symtab + r_sym * syment)?;
                    st_value
                } else {
                    0
                };
                let val = (tls_tcb_offset as i128)
                    .wrapping_add(sym_val as i128)
                    .wrapping_add(r_addend as i128) as u64;
                mem.write_u64(target, val)?;
            }
            R_AARCH64_TLSDESC => {
                let sym_val = if r_sym != 0 {
                    let symtab = dyn_info.symtab.ok_or("R_AARCH64_TLSDESC without DT_SYMTAB")?;
                    let (_, _, _, st_value) = read_elf_sym(mem, symtab + r_sym * syment)?;
                    st_value
                } else {
                    0
                };
                let offset = (tls_tcb_offset as i128)
                    .wrapping_add(sym_val as i128)
                    .wrapping_add(r_addend as i128) as u64;
                let stub = alloc_import_stub(img, TLSDESC_STUB_SYMBOL);
                mem.write_u64(target, stub)?;
                mem.write_u64(target + 8, offset)?;
            }
            R_AARCH64_TLS_DTPMOD64 => {
                mem.write_u64(target, 1)?;
            }
            R_AARCH64_TLS_DTPREL64 => {
                let sym_val = if r_sym != 0 {
                    let symtab = dyn_info.symtab.ok_or("R_AARCH64_TLS_DTPREL64 without DT_SYMTAB")?;
                    let (_, _, _, st_value) = read_elf_sym(mem, symtab + r_sym * syment)?;
                    st_value
                } else {
                    0
                };
                let val = (sym_val as i128).wrapping_add(r_addend as i128) as u64;
                mem.write_u64(target, val)?;
            }
            R_AARCH64_IRELATIVE => {
                // IFUNC resolvers are recorded safely as zero rather than running host/guest code
                // mid-loader.
                mem.write_u64(target, 0)?;
            }
            other => {
                return Err(format!("unsupported AArch64 ELF relocation type {other} at offset {r_offset:#x}"));
            }
        }
    }
    Ok(())
}

fn alloc_external_data_symbol(
    mem: &mut GuestMemory,
    img: &mut LoadedImage,
    name: &str,
) -> Result<Option<u64>, String> {
    if let Some(&addr) = img.data_symbols.get(name) {
        return Ok(Some(addr));
    }
    let addr_opt = match name {
        "__sF" | "__stdinp" | "__stdoutp" | "__stderrp" | "stdin" | "stdout" | "stderr" => {
            // Allocate 512B writable region for Bionic FILE[3] (__sF) or FILE* slot.
            let a = mem.alloc(512, 16)?;
            let zeros = [0u8; 512];
            mem.write_bytes(a, &zeros)?;
            Some(a)
        }
        "environ" => {
            let env_arr = mem.alloc(16, 8)?;
            mem.write_u64(env_arr, 0)?;
            mem.write_u64(env_arr + 8, 0)?;
            let env_ptr = mem.alloc(8, 8)?;
            mem.write_u64(env_ptr, env_arr)?;
            Some(env_ptr)
        }
        "__stack_chk_guard" => {
            let a = mem.alloc(8, 8)?;
            mem.write_u64(a, 0x595A_A595_DEAF_BEE0)?;
            Some(a)
        }
        "optarg" | "optind" | "opterr" | "optopt" | "__progname" => {
            let a = mem.alloc(16, 8)?;
            mem.write_u64(a, 0)?;
            mem.write_u64(a + 8, 0)?;
            Some(a)
        }
        _ => None,
    };
    if let Some(a) = addr_opt {
        img.data_symbols.insert(name.to_string(), a);
    }
    Ok(addr_opt)
}

fn resolve_reloc_sym(
    mem: &mut GuestMemory,
    img: &mut LoadedImage,
    dyn_info: &DynInfo,
    slide: u64,
    syment: u64,
    r_sym: u64,
) -> Result<u64, String> {
    if r_sym == 0 {
        return Ok(0);
    }
    let symtab = dyn_info.symtab.ok_or("ELF relocation references symbol without DT_SYMTAB")?;
    let strtab = dyn_info.strtab.ok_or("ELF relocation references symbol without DT_STRTAB")?;
    let (st_name, _st_info, st_shndx, st_value) = read_elf_sym(mem, symtab + r_sym * syment)?;
    if st_shndx != SHN_UNDEF {
        return Ok(st_value.wrapping_add(slide));
    }
    let name = resolve_sym_name(mem, strtab, dyn_info.strsz, st_name)?;
    if name.is_empty() {
        return Ok(0);
    }
    if let Some(data_addr) = alloc_external_data_symbol(mem, img, &name)? {
        return Ok(data_addr);
    }
    Ok(alloc_import_stub(img, &name))
}

/// Load a little-endian ELF64 AArch64 (`ET_DYN`) shared object into `mem`.
pub fn load_elf64_arm64(bytes: &[u8], mem: &mut GuestMemory) -> Result<LoadedImage, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7FELF" {
        return Err("not an ELF64 image".to_string());
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err("ELF image must be 64-bit little-endian".to_string());
    }
    let e_type = read_u16_le(bytes, 16).ok_or("truncated ELF e_type")?;
    let e_machine = read_u16_le(bytes, 18).ok_or("truncated ELF e_machine")?;
    if e_machine != EM_AARCH64 {
        return Err(format!("expected EM_AARCH64 (183), got {e_machine}"));
    }
    if e_type != ET_DYN {
        return Err(format!("expected ET_DYN (3), got {e_type}"));
    }

    let e_phoff = read_u64_le(bytes, 32).ok_or("truncated e_phoff")?;
    let e_shoff = read_u64_le(bytes, 40).ok_or("truncated e_shoff")?;
    let e_phentsize = read_u16_le(bytes, 54).ok_or("truncated e_phentsize")?;
    let e_phnum = read_u16_le(bytes, 56).ok_or("truncated e_phnum")?;
    let e_shentsize = read_u16_le(bytes, 58).ok_or("truncated e_shentsize")?;
    let e_shnum = read_u16_le(bytes, 60).ok_or("truncated e_shnum")?;

    if (e_phentsize as usize) < 56 {
        return Err(format!("invalid ELF64 e_phentsize {e_phentsize}"));
    }

    let mut all_phdrs = Vec::with_capacity(e_phnum as usize);
    let mut loads = Vec::new();
    let mut dynamic_phdr: Option<Phdr> = None;
    let mut tls_phdr: Option<Phdr> = None;

    for i in 0..e_phnum as usize {
        let off = (e_phoff as usize)
            .checked_add(i.checked_mul(e_phentsize as usize).ok_or("phdr offset overflow")?)
            .ok_or("phdr offset overflow")?;
        let p_paddr = read_u64_le(bytes, off + 24).ok_or("truncated phdr p_paddr")?;
        let ph = Phdr {
            p_type: read_u32_le(bytes, off).ok_or("truncated phdr p_type")?,
            p_flags: read_u32_le(bytes, off + 4).ok_or("truncated phdr p_flags")?,
            p_offset: read_u64_le(bytes, off + 8).ok_or("truncated phdr p_offset")?,
            p_vaddr: read_u64_le(bytes, off + 16).ok_or("truncated phdr p_vaddr")?,
            p_filesz: read_u64_le(bytes, off + 32).ok_or("truncated phdr p_filesz")?,
            p_memsz: read_u64_le(bytes, off + 40).ok_or("truncated phdr p_memsz")?,
            p_align: read_u64_le(bytes, off + 48).ok_or("truncated phdr p_align")?,
        };
        all_phdrs.push(LoadedPhdr {
            p_type: ph.p_type,
            p_flags: ph.p_flags,
            p_offset: ph.p_offset,
            p_vaddr: ph.p_vaddr,
            p_paddr,
            p_filesz: ph.p_filesz,
            p_memsz: ph.p_memsz,
            p_align: ph.p_align,
        });
        match ph.p_type {
            PT_LOAD => loads.push(ph),
            PT_DYNAMIC => dynamic_phdr = Some(ph),
            PT_TLS => tls_phdr = Some(ph),
            _ => {}
        }
    }

    if loads.is_empty() {
        return Err("ELF64 image has no PT_LOAD segments".to_string());
    }

    let min_vaddr = loads
        .iter()
        .map(|p| align_down(p.p_vaddr, PAGE_SIZE))
        .min()
        .unwrap_or(0);
    let max_vend = loads
        .iter()
        .map(|p| align_up(p.p_vaddr.saturating_add(p.p_memsz), PAGE_SIZE))
        .max()
        .unwrap_or(0);
    if max_vend <= min_vaddr {
        return Err("ELF64 PT_LOAD segments span empty range".to_string());
    }

    let slide = if min_vaddr < PAGE_SIZE {
        DEFAULT_ELF_BASE.wrapping_sub(min_vaddr)
    } else {
        0
    };
    let base = min_vaddr.wrapping_add(slide);
    let end = max_vend.wrapping_add(slide);

    // Map writable during loading and relocation so RELRO segments can be populated.
    mem.map_region(base, end - base, Perm::RW)?;

    let mut page_perms: HashMap<u64, u8> = HashMap::new();
    for seg in &loads {
        if seg.p_filesz > seg.p_memsz {
            return Err("ELF64 PT_LOAD p_filesz > p_memsz".to_string());
        }
        let file_start = seg.p_offset as usize;
        let file_end = file_start
            .checked_add(seg.p_filesz as usize)
            .ok_or("PT_LOAD file range overflow")?;
        if file_end > bytes.len() {
            return Err(format!(
                "PT_LOAD file range {file_start}..{file_end} exceeds image size {}",
                bytes.len()
            ));
        }
        if seg.p_filesz > 0 {
            mem.write_bytes(seg.p_vaddr.wrapping_add(slide), &bytes[file_start..file_end])?;
        }
        let seg_start = align_down(seg.p_vaddr.wrapping_add(slide), PAGE_SIZE);
        let seg_end = align_up(seg.p_vaddr.wrapping_add(seg.p_memsz).wrapping_add(slide), PAGE_SIZE);
        let pbits = pf_to_perm(seg.p_flags).0;
        let mut pg = seg_start;
        while pg < seg_end {
            *page_perms.entry(pg).or_insert(0) |= pbits;
            pg += PAGE_SIZE;
        }
    }

    let mut img = LoadedImage::new(BinaryKind::Elf64Arm64);
    img.base = base;
    img.end = end;
    img.slide = slide;
    img.phdrs = all_phdrs;

    // Extract PT_TLS template if present.
    let tls_tcb_offset = if let Some(tls) = tls_phdr {
        let start = tls.p_offset as usize;
        let fend = start
            .checked_add(tls.p_filesz as usize)
            .ok_or("PT_TLS file range overflow")?;
        if fend > bytes.len() {
            return Err("PT_TLS file range exceeds image size".to_string());
        }
        let align = tls.p_align.max(1);
        img.tls_template = Some(TlsTemplate {
            data: bytes[start..fend].to_vec(),
            mem_size: tls.p_memsz.max(tls.p_filesz),
            align,
        });
        align_up(ELF_TCB_SIZE, align)
    } else {
        ELF_TCB_SIZE
    };

    // Parse PT_DYNAMIC.
    let mut dyn_info = DynInfo::default();
    if let Some(dyn_ph) = dynamic_phdr {
        let dyn_addr = dyn_ph.p_vaddr.wrapping_add(slide);
        let count = dyn_ph.p_memsz / 16;
        for i in 0..count {
            let tag = mem.read_u64(dyn_addr + i * 16)?;
            let val = mem.read_u64(dyn_addr + i * 16 + 8)?;
            match tag {
                DT_NULL => break,
                DT_SYMTAB => dyn_info.symtab = Some(val.wrapping_add(slide)),
                DT_STRTAB => dyn_info.strtab = Some(val.wrapping_add(slide)),
                DT_STRSZ => dyn_info.strsz = val,
                DT_SYMENT => dyn_info.syment = val,
                DT_RELA => dyn_info.rela = Some(val.wrapping_add(slide)),
                DT_RELASZ => dyn_info.relasz = val,
                DT_RELAENT => dyn_info.relaent = val,
                DT_JMPREL => dyn_info.jmprel = Some(val.wrapping_add(slide)),
                DT_PLTRELSZ => dyn_info.pltrelsz = val,
                DT_INIT => {
                    if val != 0 {
                        dyn_info.init = Some(val.wrapping_add(slide));
                    }
                }
                DT_INIT_ARRAY => dyn_info.init_array = Some(val.wrapping_add(slide)),
                DT_INIT_ARRAYSZ => dyn_info.init_arraysz = val,
                DT_PREINIT_ARRAY => dyn_info.preinit_array = Some(val.wrapping_add(slide)),
                DT_PREINIT_ARRAYSZ => dyn_info.preinit_arraysz = val,
                DT_HASH => dyn_info.dt_hash = Some(val.wrapping_add(slide)),
                DT_GNU_HASH => dyn_info.dt_gnu_hash = Some(val.wrapping_add(slide)),
                _ => {}
            }
        }
    }

    // Collect defined dynamic exports.
    if let (Some(symtab), Some(strtab)) = (dyn_info.symtab, dyn_info.strtab) {
        let syment = if dyn_info.syment >= 24 {
            dyn_info.syment
        } else {
            24
        };
        let mut sym_count = if let Some(hash_addr) = dyn_info.dt_hash {
            mem.read_u32(hash_addr + 4)? as usize
        } else if let Some(gnu_hash_addr) = dyn_info.dt_gnu_hash {
            sym_count_from_gnu_hash(mem, gnu_hash_addr)?
        } else if let Some(cnt) = sym_count_from_shdr(bytes, e_shoff, e_shentsize, e_shnum) {
            cnt
        } else if strtab > symtab && (strtab - symtab) < (16 * 1024 * 1024) {
            ((strtab - symtab) / syment) as usize
        } else {
            0
        };

        // Ensure symbol count covers any symbol index referenced by DT_RELA / DT_JMPREL.
        let relaent = if dyn_info.relaent >= 24 {
            dyn_info.relaent
        } else {
            24
        };
        if let Some(rela) = dyn_info.rela {
            let max_idx = max_reloc_sym_index(mem, rela, dyn_info.relasz, relaent)?;
            sym_count = sym_count.max(max_idx.saturating_add(1));
        }
        if let Some(jmprel) = dyn_info.jmprel {
            let max_idx = max_reloc_sym_index(mem, jmprel, dyn_info.pltrelsz, relaent)?;
            sym_count = sym_count.max(max_idx.saturating_add(1));
        }

        let mut global_exports = std::collections::HashSet::new();
        for idx in 1..sym_count {
            let (st_name, st_info, st_shndx, st_value) = read_elf_sym(mem, symtab + (idx as u64) * syment)?;
            let bind = st_info >> 4;
            if st_shndx != SHN_UNDEF
                && st_name != 0
                && st_value != 0
                && (bind == STB_GLOBAL || bind == STB_WEAK || bind == STB_GNU_UNIQUE)
            {
                let name = resolve_sym_name(mem, strtab, dyn_info.strsz, st_name)?;
                if !name.is_empty() {
                    let is_strong = bind == STB_GLOBAL || bind == STB_GNU_UNIQUE;
                    if is_strong || !global_exports.contains(&name) {
                        if is_strong {
                            global_exports.insert(name.clone());
                        }
                        img.exports.insert(name, st_value.wrapping_add(slide));
                    }
                }
            }
        }
    }

    // Apply DT_RELA and DT_JMPREL relocations.
    if let Some(rela) = dyn_info.rela {
        apply_rela_table(mem, &mut img, &dyn_info, slide, tls_tcb_offset, rela, dyn_info.relasz)?;
    }
    if let Some(jmprel) = dyn_info.jmprel {
        apply_rela_table(mem, &mut img, &dyn_info, slide, tls_tcb_offset, jmprel, dyn_info.pltrelsz)?;
    }

    // Collect initialization functions after relocations have been applied.
    if let Some(init) = dyn_info.init {
        img.init_addrs.push(init);
    }
    for (arr_opt, arr_sz) in [
        (dyn_info.preinit_array, dyn_info.preinit_arraysz),
        (dyn_info.init_array, dyn_info.init_arraysz),
    ] {
        if let Some(arr) = arr_opt {
            let count = arr_sz / 8;
            for i in 0..count {
                let fn_ptr = mem.read_u64(arr + i * 8)?;
                if fn_ptr != 0 && fn_ptr != u64::MAX {
                    img.init_addrs.push(fn_ptr);
                }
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

    fn put_u16(b: &mut [u8], off: usize, v: u16) {
        b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// Build a minimal synthetic ELF64 AArch64 shared object exercising exports,
    /// PT_TLS, DT_INIT_ARRAY, DT_HASH, and RELATIVE/ABS64/GLOB_DAT/JUMP_SLOT/TLS_TPREL64/TLSDESC/IRELATIVE relocations.
    fn build_synthetic_elf64() -> Vec<u8> {
        let mut img = vec![0u8; 0x3000];
        // ELF header
        img[0..4].copy_from_slice(b"\x7FELF");
        img[4] = ELFCLASS64;
        img[5] = ELFDATA2LSB;
        img[6] = 1; // EI_VERSION
        put_u16(&mut img, 16, ET_DYN);
        put_u16(&mut img, 18, EM_AARCH64);
        put_u32(&mut img, 20, 1); // e_version
        put_u64(&mut img, 32, 64); // e_phoff
        put_u16(&mut img, 52, 64); // e_ehsize
        put_u16(&mut img, 54, 56); // e_phentsize
        put_u16(&mut img, 56, 4); // e_phnum (RX load, RW load, DYNAMIC, TLS)

        // phdr 0: PT_LOAD RX (0x0..0x1000)
        let ph0 = 64;
        put_u32(&mut img, ph0, PT_LOAD);
        put_u32(&mut img, ph0 + 4, PF_R | PF_X);
        put_u64(&mut img, ph0 + 8, 0);
        put_u64(&mut img, ph0 + 16, 0);
        put_u64(&mut img, ph0 + 32, 0x1000);
        put_u64(&mut img, ph0 + 40, 0x1000);
        put_u64(&mut img, ph0 + 48, 0x1000);

        // phdr 1: PT_LOAD RW (0x1000..0x3000)
        let ph1 = 64 + 56;
        put_u32(&mut img, ph1, PT_LOAD);
        put_u32(&mut img, ph1 + 4, PF_R | PF_W);
        put_u64(&mut img, ph1 + 8, 0x1000);
        put_u64(&mut img, ph1 + 16, 0x1000);
        put_u64(&mut img, ph1 + 32, 0x2000);
        put_u64(&mut img, ph1 + 40, 0x2000);
        put_u64(&mut img, ph1 + 48, 0x1000);

        // Layout inside RW segment:
        // 0x1000: DT_DYNAMIC (16 entries * 16B)
        // 0x1200: DT_STRTAB ("\0add_one\0malloc\0my_tls\0\0")
        // 0x1280: DT_SYMTAB (4 entries * 24B: 0=undef, 1=add_one, 2=malloc undef, 3=my_tls)
        // 0x1300: DT_HASH (nbucket=1, nchain=4)
        // 0x1400: DT_RELA (6 entries * 24B)
        // 0x1500: DT_JMPREL (1 entry * 24B)
        // 0x1600: DT_INIT_ARRAY (1 entry)
        // 0x1700: reloc target slots
        // 0x1800: PT_TLS data (8 bytes init, 16 bytes memsz, align 8)

        let strtab = "\0add_one\0malloc\0my_tls\0";
        img[0x1200..0x1200 + strtab.len()].copy_from_slice(strtab.as_bytes());
        // off 1: "add_one", off 9: "malloc", off 16: "my_tls"

        // sym 1: add_one @ 0x200 (global func, shndx=1)
        let s1 = 0x1280 + 24;
        put_u32(&mut img, s1, 1);
        img[s1 + 4] = STB_GLOBAL << 4 | 2;
        put_u16(&mut img, s1 + 6, 1);
        put_u64(&mut img, s1 + 8, 0x200);
        put_u64(&mut img, s1 + 16, 8);

        // sym 2: malloc (undef import)
        let s2 = 0x1280 + 48;
        put_u32(&mut img, s2, 9);
        img[s2 + 4] = STB_GLOBAL << 4 | 2;
        put_u16(&mut img, s2 + 6, 0);

        // sym 3: my_tls (TLS offset 4)
        let s3 = 0x1280 + 72;
        put_u32(&mut img, s3, 16);
        img[s3 + 4] = STB_GLOBAL << 4 | 6;
        put_u16(&mut img, s3 + 6, 2);
        put_u64(&mut img, s3 + 8, 4);

        // DT_HASH: nbucket=1, nchain=4
        put_u32(&mut img, 0x1300, 1);
        put_u32(&mut img, 0x1304, 4);

        // DT_RELA entries:
        let put_rela = |b: &mut [u8], idx: usize, off: u64, sym: u64, rtype: u32, addend: i64| {
            let p = 0x1400 + idx * 24;
            put_u64(b, p, off);
            put_u64(b, p + 8, (sym << 32) | rtype as u64);
            put_u64(b, p + 16, addend as u64);
        };
        // 0: RELATIVE into init_array[0] -> 0x300
        put_rela(&mut img, 0, 0x1600, 0, R_AARCH64_RELATIVE, 0x300);
        // 1: ABS64 -> add_one + 4
        put_rela(&mut img, 1, 0x1700, 1, R_AARCH64_ABS64, 4);
        // 2: GLOB_DAT -> malloc
        put_rela(&mut img, 2, 0x1708, 2, R_AARCH64_GLOB_DAT, 0);
        // 3: TLS_TPREL64 -> my_tls
        put_rela(&mut img, 3, 0x1710, 3, R_AARCH64_TLS_TPREL64, 0);
        // 4: TLSDESC -> my_tls (16B slot at 0x1720)
        put_rela(&mut img, 4, 0x1720, 3, R_AARCH64_TLSDESC, 0);
        // 5: IRELATIVE -> zeroed safely
        put_rela(&mut img, 5, 0x1730, 0, R_AARCH64_IRELATIVE, 0x200);
        put_u64(&mut img, 0x1730, 0xDEAD_BEEF);

        // DT_JMPREL: JUMP_SLOT -> malloc at 0x1738
        put_u64(&mut img, 0x1500, 0x1738);
        put_u64(&mut img, 0x1508, (2u64 << 32) | R_AARCH64_JUMP_SLOT as u64);
        put_u64(&mut img, 0x1510, 0);

        // DT_DYNAMIC
        let dyn_entries: &[(u64, u64)] = &[
            (DT_SYMTAB, 0x1280),
            (DT_SYMENT, 24),
            (DT_STRTAB, 0x1200),
            (DT_STRSZ, strtab.len() as u64),
            (DT_HASH, 0x1300),
            (DT_RELA, 0x1400),
            (DT_RELASZ, 6 * 24),
            (DT_RELAENT, 24),
            (DT_JMPREL, 0x1500),
            (DT_PLTRELSZ, 24),
            (DT_INIT_ARRAY, 0x1600),
            (DT_INIT_ARRAYSZ, 8),
            (DT_NULL, 0),
        ];
        for (i, &(k, v)) in dyn_entries.iter().enumerate() {
            put_u64(&mut img, 0x1000 + i * 16, k);
            put_u64(&mut img, 0x1000 + i * 16 + 8, v);
        }

        // PT_TLS template
        put_u64(&mut img, 0x1800, 0x1122_3344_5566_7788);

        // phdr 2: PT_DYNAMIC
        let ph2 = 64 + 2 * 56;
        put_u32(&mut img, ph2, PT_DYNAMIC);
        put_u32(&mut img, ph2 + 4, PF_R | PF_W);
        put_u64(&mut img, ph2 + 8, 0x1000);
        put_u64(&mut img, ph2 + 16, 0x1000);
        put_u64(&mut img, ph2 + 32, (dyn_entries.len() * 16) as u64);
        put_u64(&mut img, ph2 + 40, (dyn_entries.len() * 16) as u64);
        put_u64(&mut img, ph2 + 48, 8);

        // phdr 3: PT_TLS
        let ph3 = 64 + 3 * 56;
        put_u32(&mut img, ph3, PT_TLS);
        put_u32(&mut img, ph3 + 4, PF_R);
        put_u64(&mut img, ph3 + 8, 0x1800);
        put_u64(&mut img, ph3 + 16, 0x1800);
        put_u64(&mut img, ph3 + 32, 8);
        put_u64(&mut img, ph3 + 40, 16);
        put_u64(&mut img, ph3 + 48, 8);

        img
    }

    #[test]
    fn load_synthetic_elf64_relocations_and_tls() {
        let bytes = build_synthetic_elf64();
        let mut mem = GuestMemory::new();
        let loaded = load_elf64_arm64(&bytes, &mut mem).expect("load elf64");

        assert_eq!(loaded.kind, BinaryKind::Elf64Arm64);
        assert_eq!(loaded.base, DEFAULT_ELF_BASE);
        assert_eq!(loaded.exports.get("add_one"), Some(&(DEFAULT_ELF_BASE + 0x200)));
        assert_eq!(loaded.init_addrs, vec![DEFAULT_ELF_BASE + 0x300]);

        let malloc_stub = *loaded.stub_by_name.get("malloc").expect("malloc stub");
        let tlsdesc_stub = *loaded
            .stub_by_name
            .get(TLSDESC_STUB_SYMBOL)
            .expect("tlsdesc stub");

        assert_eq!(
            mem.read_u64(DEFAULT_ELF_BASE + 0x1700).unwrap(),
            DEFAULT_ELF_BASE + 0x204
        );
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1708).unwrap(), malloc_stub);
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1710).unwrap(), 16 + 4);
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1720).unwrap(), tlsdesc_stub);
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1728).unwrap(), 16 + 4);
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1730).unwrap(), 0);
        assert_eq!(mem.read_u64(DEFAULT_ELF_BASE + 0x1738).unwrap(), malloc_stub);

        let tls = loaded.tls_template.expect("tls template");
        assert_eq!(tls.data, 0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(tls.mem_size, 16);
        assert_eq!(tls.align, 8);
    }
}
