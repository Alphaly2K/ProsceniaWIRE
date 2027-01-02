//! Windows virtual memory contracts over checked 64-bit data pages.
use super::{
    Allocation, Memory, Page, COMMIT_BYTE_LIMIT, EXECUTE, MAPPING_BYTE_LIMIT, PAGE, READ,
    USER_END, WRITE,
};
use crate::mem::{MEM_COMMIT, MEM_FREE, MEM_PRIVATE, MEM_RESERVE, PAGE_GUARD};
use std::cell::Cell;
const GRANULARITY: u64 = 65536;
const APP_END: u64 = USER_END - GRANULARITY;
const FLAT_ALLOC_OFFSET: u64 = 0x1000_0000;
const FLAT_ALLOC_MARGIN: u64 = 0x1000_0000;
impl Memory {
    pub(crate) fn map_file_view(&mut self, address: u64, bytes: &[u8]) -> Result<u64, u32> {
        let span = (bytes.len() as u64).div_ceil(PAGE) * PAGE;
        let base = if address == 0 {
            self.find_free(span, false).ok_or(8u32)?
        } else {
            address
        };
        if !base.is_multiple_of(GRANULARITY) || !self.available(base, span) {
            return Err(487);
        }
        self.map(base, span, READ | WRITE).map_err(|_| 8u32)?;
        self.write(base, bytes).expect("owned file view copy");
        self.protect(base, span, READ)
            .expect("owned file view protection");
        let allocation = self.allocations.get_mut(&base).unwrap();
        allocation.kind = crate::mem::MEM_MAPPED;
        allocation.protection = 2;
        Ok(base)
    }
    pub(crate) fn update_file_view(
        &mut self,
        base: u64,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        let allocation = self
            .allocations
            .get(&base)
            .ok_or("missing file view allocation")?;
        if allocation.kind != crate::mem::MEM_MAPPED
            || allocation.guest
            || offset
                .checked_add(bytes.len() as u64)
                .is_none_or(|end| end > allocation.end - base)
        {
            return Err("invalid file view update".into());
        }
        // The retained section owns these pages. Updating backing data preserves guest
        // protections/guard status and never grants WRITE permission to the guest.
        let mut copied = 0;
        let mut executable_changed = false;
        while copied < bytes.len() {
            let at = base + offset + copied as u64;
            let page_base = at & !(PAGE - 1);
            let start = (at & (PAGE - 1)) as usize;
            let n = (4096 - start).min(bytes.len() - copied);
            let (is_flat, is_exec) = {
                let page = self
                    .pages
                    .get_mut(&page_base)
                    .ok_or("missing file view page")?;
                let is_flat = page.data.is_flat();
                let is_exec = page.permissions & EXECUTE != 0;
                if !is_flat {
                    page.data[start..start + n].copy_from_slice(&bytes[copied..copied + n]);
                }
                (is_flat, is_exec)
            };
            executable_changed |= is_exec;
            if is_flat {
                self.flat
                    .as_ref()
                    .expect("flat PageData requires FlatArena")
                    .write_bytes_force(at, &bytes[copied..copied + n])?;
            }
            copied += n;
        }
        self.invalidate_mapping(executable_changed);
        Ok(())
    }
    pub fn memory_status(&self) -> [u8; 64] {
        let total = COMMIT_BYTE_LIMIT;
        let used = self.pages.len() as u64 * PAGE;
        let virtual_total = APP_END - GRANULARITY;
        let reserved: u64 = self.allocations.iter().map(|(&base, a)| a.end - base).sum();
        let mut status = [0; 64];
        status[..4].copy_from_slice(&64u32.to_le_bytes());
        status[4..8].copy_from_slice(&((used * 100 / total) as u32).to_le_bytes());
        for (offset, value) in [
            (8, total),
            (16, total - used),
            (24, total),
            (32, total - used),
            (40, virtual_total),
            (48, virtual_total.saturating_sub(reserved)),
        ] {
            status[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        status
    }
    pub(super) fn windows_protection(permissions: u8) -> u32 {
        match permissions {
            0 => 1,
            READ => 2,
            EXECUTE => 16,
            p if p == READ | EXECUTE => 32,
            p if p & EXECUTE != 0 => 64,
            _ => 4,
        }
    }
    fn protection_permissions(protection: u32) -> Result<u8, u32> {
        if protection & !0x7ff != 0
            || protection & 0x600 == 0x600
            || protection & PAGE_GUARD != 0 && protection & 0xff == 1
        {
            return Err(87);
        }
        Ok(match protection & 0xff {
            1 => 0,
            2 => READ,
            4 => READ | WRITE,
            16 => EXECUTE,
            32 => READ | EXECUTE,
            64 => READ | WRITE | EXECUTE,
            _ => return Err(87), // Private WRITECOPY requires mapped-section semantics.
        })
    }
    pub(super) fn free_range(&self, start: u64, end: u64) -> bool {
        !self
            .allocations
            .range(..=start)
            .next_back()
            .is_some_and(|(_, a)| a.end > start)
            && !self.allocations.range(start..end).next().is_some()
    }
    pub(crate) fn reserve_runtime(&mut self, address: u64, size: u64) -> Result<(), String> {
        if !address.is_multiple_of(PAGE) || size == 0 || !size.is_multiple_of(PAGE) {
            return Err("invalid AMD64 runtime reservation".into());
        }
        let range = Self::range(
            address,
            size.try_into()
                .map_err(|_| "runtime reservation overflow")?,
        )?;
        if !self.free_range(range.start, range.end) {
            return Err("overlapping AMD64 runtime reservation".into());
        }
        self.allocations.insert(
            address,
            Allocation {
                end: range.end,
                protection: 1,
                kind: MEM_PRIVATE,
                guest: false,
                protection_locked: false,
            },
        );
        Ok(())
    }
    fn containing(&self, start: u64, end: u64) -> Result<(u64, Allocation), u32> {
        let (&base, allocation) = self.allocations.range(..=start).next_back().ok_or(487u32)?;
        if end > allocation.end {
            return Err(487);
        }
        Ok((base, *allocation))
    }
    fn rounded(address: u64, size: u64, alignment: u64) -> Result<(u64, u64), u32> {
        if size == 0 {
            return Err(87);
        }
        let start = address & !(alignment - 1);
        let end = address
            .checked_add(size)
            .and_then(|v| v.checked_add(PAGE - 1))
            .map(|v| v & !(PAGE - 1))
            .filter(|&v| v <= APP_END)
            .ok_or(487u32)?;
        if start < GRANULARITY || end <= start {
            return Err(487);
        }
        Ok((start, end))
    }
    pub(crate) fn find_free_in_window(
        &self,
        start: u64,
        end: u64,
        size: u64,
        align: u64,
    ) -> Option<u64> {
        debug_assert!(align.is_power_of_two() && align >= PAGE);
        let mask = align - 1;
        let mut cursor = start.checked_add(mask)? & !mask;
        if cursor >= end {
            return None;
        }
        if let Some((_, prev)) = self.allocations.range(..=cursor).next_back() {
            if prev.end > cursor {
                cursor = prev.end.checked_add(mask)? & !mask;
                if cursor >= end {
                    return None;
                }
            }
        }
        for (&base, allocation) in self.allocations.range(cursor..end) {
            if cursor.checked_add(size)? <= base {
                return Some(cursor);
            }
            if allocation.end > cursor {
                cursor = allocation.end.checked_add(mask)? & !mask;
                if cursor >= end {
                    return None;
                }
            }
        }
        if cursor.checked_add(size)? <= end {
            Some(cursor)
        } else {
            None
        }
    }
    fn find_free(&self, size: u64, top_down: bool) -> Option<u64> {
        if !top_down {
            if let Some((flat_base, flat_end)) = self.flat_bounds() {
                let flat_size = flat_end - flat_base;
                // Primary default VirtualAlloc(NULL) / map_file_view(0) window (> u32::MAX):
                //   Desktop: [0x1_1000_0000, 0x1_8000_0000)
                //   iOS:     [0x1_5000_0000, 0x1_8000_0000)
                // Keeps GameAssembly.dll (0x1_8000_0000) and Pages::allocate heap clear.
                let va_start = flat_base.saturating_add(FLAT_ALLOC_OFFSET);
                let va_mid = flat_base.saturating_add(flat_size / 2);
                if va_start < va_mid {
                    if let Some(addr) =
                        self.find_free_in_window(va_start, va_mid, size, GRANULARITY)
                    {
                        return Some(addr);
                    }
                }
                let va_hi_end = self
                    .flat_heap_window()
                    .map(|(heap_start, _)| heap_start)
                    .unwrap_or(flat_end.saturating_sub(FLAT_ALLOC_MARGIN));
                if va_mid < va_hi_end {
                    if let Some(addr) =
                        self.find_free_in_window(va_mid, va_hi_end, size, GRANULARITY)
                    {
                        return Some(addr);
                    }
                }
            }
            // Prefer > u32::MAX sparse fallback before dipping into low 32-bit addresses.
            if let Some(addr) =
                self.find_free_in_window(0x2_0000_0000, APP_END, size, GRANULARITY)
            {
                return Some(addr);
            }
            return self.find_free_in_window(GRANULARITY, APP_END, size, GRANULARITY);
        }
        let mut cursor = GRANULARITY;
        let mut found = None;
        for (&base, allocation) in &self.allocations {
            if base >= APP_END {
                break;
            }
            if cursor.checked_add(size)? <= base {
                found = Some((base - size) & !(GRANULARITY - 1));
            }
            cursor = cursor.max(allocation.end.div_ceil(GRANULARITY) * GRANULARITY);
        }
        if cursor.checked_add(size)? <= APP_END {
            return Some((APP_END - size) & !(GRANULARITY - 1));
        }
        found
    }
    fn commit(&mut self, start: u64, end: u64, protection: u32) -> Result<(), u32> {
        let permissions = Self::protection_permissions(protection)?;
        if end - start > MAPPING_BYTE_LIMIT {
            return Err(8);
        }
        let missing = (start..end)
            .step_by(PAGE as usize)
            .filter(|p| !self.pages.contains_key(p))
            .count();
        if !Self::commit_capacity(self.pages.len(), missing) {
            return Err(8);
        }
        let flat_span = if missing != 0 {
            self.flat_intersect(start, end)
        } else {
            None
        };
        if let Some((flat_start, flat_end)) = flat_span {
            let arena = self.flat.as_ref().unwrap();
            let fast_perm = Self::flat_perm_for_page(permissions, protection, 0);
            let host_perm = Self::flat_host_perm_for_page(permissions);
            let mut committed_runs: Vec<(u64, u64)> = Vec::new();
            let mut run_start: Option<u64> = None;
            let mut p = flat_start;
            while p < flat_end {
                if !self.pages.contains_key(&p) {
                    if run_start.is_none() {
                        run_start = Some(p);
                    }
                } else if let Some(rs) = run_start.take() {
                    if arena
                        .commit_pages_with_host(rs, p - rs, fast_perm, host_perm)
                        .is_err()
                    {
                        for (cs, cl) in committed_runs {
                            let _ = arena.decommit_pages(cs, cl);
                        }
                        return Err(8);
                    }
                    committed_runs.push((rs, p - rs));
                }
                p += PAGE;
            }
            if let Some(rs) = run_start {
                if arena
                    .commit_pages_with_host(rs, flat_end - rs, fast_perm, host_perm)
                    .is_err()
                {
                    for (cs, cl) in committed_runs {
                        let _ = arena.decommit_pages(cs, cl);
                    }
                    return Err(8);
                }
            }
        }
        for p in (start..end).step_by(PAGE as usize) {
            self.page_addresses.insert(p);
            if !self.pages.contains_key(&p) {
                let data = self.make_page_data(p);
                self.pages.insert(
                    p,
                    Page {
                        data,
                        permissions,
                        protection: Cell::new(protection),
                        generation: 0,
                    },
                );
            }
        }
        self.invalidate_mapping_new_pages(permissions & EXECUTE != 0 && missing != 0);
        Ok(())
    }
    pub fn virtual_alloc(
        &mut self,
        address: u64,
        size: u64,
        flags: u32,
        protection: u32,
    ) -> Result<u64, u32> {
        Self::protection_permissions(protection)?;
        if size == 0 || flags & 0x3000 == 0 {
            return Err(87);
        }
        if flags & !0x103000 != 0 {
            return Err(50);
        }
        if address == 0 || flags & MEM_RESERVE != 0 {
            let (start, end) = if address == 0 {
                let size = size
                    .checked_add(PAGE - 1)
                    .map(|v| v & !(PAGE - 1))
                    .ok_or(8u32)?;
                let start = self.find_free(size, flags & 0x100000 != 0).ok_or(8u32)?;
                (start, start + size)
            } else {
                Self::rounded(address, size, GRANULARITY)?
            };
            if !self.free_range(start, end) {
                return Err(487);
            }
            if flags & MEM_COMMIT != 0 {
                self.commit(start, end, protection)?;
            }
            self.allocations.insert(
                start,
                Allocation {
                    end,
                    protection,
                    kind: MEM_PRIVATE,
                    guest: true,
                    protection_locked: false,
                },
            );
            Ok(start)
        } else {
            let (start, end) = Self::rounded(address, size, PAGE)?;
            if !self.containing(start, end)?.1.guest {
                return Err(487);
            }
            self.commit(start, end, protection)?;
            Ok(start)
        }
    }
    pub fn virtual_free(&mut self, address: u64, size: u64, flags: u32) -> Result<(), u32> {
        let mut executable_changed = false;
        let (inv_start, inv_end, release) = if flags == 0x8000 {
            let allocation = self.allocations.get(&address).copied().ok_or(487u32)?;
            if size != 0 {
                return Err(87);
            }
            if !allocation.guest {
                return Err(487);
            }
            (address, allocation.end, true)
        } else if flags == 0x4000 {
            let (start, end) = if size == 0 {
                let allocation = self.allocations.get(&address).ok_or(487u32)?;
                (address, allocation.end)
            } else {
                Self::rounded(address, size, PAGE)?
            };
            if !self.containing(start, end)?.1.guest {
                return Err(487);
            }
            (start, end, false)
        } else {
            return Err(87);
        };
        // Coalesce actually-committed flat pages into contiguous decommit runs so
        // releasing large reserved-only ranges performs zero host mprotect/madvise syscalls.
        let mut flat_runs: Vec<(u64, u64)> = Vec::new();
        if let Some((flat_start, flat_end)) = self.flat_intersect(inv_start, inv_end) {
            for &p in self.page_addresses.range(flat_start..flat_end) {
                if let Some(last) = flat_runs.last_mut() {
                    if last.0 + last.1 == p {
                        last.1 += PAGE;
                        continue;
                    }
                }
                flat_runs.push((p, PAGE));
            }
        }
        self.pages.retain(|&p, page| {
            let keep = p < inv_start || p >= inv_end;
            executable_changed |= !keep && page.permissions & EXECUTE != 0;
            keep
        });
        self.page_addresses
            .retain(|&p| p < inv_start || p >= inv_end);
        if release {
            self.allocations.remove(&address);
        }
        if let Some(arena) = &self.flat {
            for (run_start, run_len) in flat_runs {
                let _ = arena.decommit_pages(run_start, run_len);
            }
        }
        self.invalidate_mapping_range(inv_start, inv_end, executable_changed);
        Ok(())
    }
    pub fn virtual_protect(
        &mut self,
        address: u64,
        size: u64,
        protection: u32,
    ) -> Result<u32, u32> {
        let old = self.validate_protect(address, size, protection)?;
        let permissions = Self::protection_permissions(protection)?;
        let (start, end) = Self::rounded(address, size, PAGE)?;
        self.protect_flat_range(start, end, permissions, protection)
            .map_err(|_| 8u32)?;
        let mut executable_changed = permissions & EXECUTE != 0;
        let mut changed_any = false;
        for p in (start..end).step_by(PAGE as usize) {
            let page = self.pages.get_mut(&p).unwrap();
            executable_changed |= page.permissions & EXECUTE != 0;
            if page.permissions != permissions || page.protection.get() != protection {
                changed_any = true;
            }
            page.permissions = permissions;
            page.protection.set(protection);
        }
        if changed_any {
            self.invalidate_mapping_range(start, end, executable_changed);
        }
        Ok(old)
    }
    pub(crate) fn validate_protect(
        &self,
        address: u64,
        size: u64,
        protection: u32,
    ) -> Result<u32, u32> {
        Self::protection_permissions(protection)?;
        let (start, end) = Self::rounded(address, size, PAGE)?;
        if self.containing(start, end)?.1.protection_locked && protection != 2 {
            return Err(5);
        }
        if self.containing(start, end)?.1.kind == crate::mem::MEM_MAPPED
            && !matches!(protection & 0xff, 1 | 2)
        {
            return Err(5);
        }
        self.containing(start, end)?;
        if (start..end)
            .step_by(PAGE as usize)
            .any(|p| !self.pages.contains_key(&p))
        {
            return Err(487);
        }
        Ok(self.pages[&start].protection.get())
    }
    /// x64 MEMORY_BASIC_INFORMATION, including required alignment padding.
    pub fn virtual_query(&self, address: u64) -> Result<[u8; 48], u32> {
        if address >= APP_END {
            return Err(87);
        }
        let start = address & !(PAGE - 1);
        let allocation = self
            .allocations
            .range(..=start)
            .next_back()
            .filter(|(_, a)| a.end > start);
        let (base, initial, state, protection, kind, end) =
            if let Some((&base, allocation)) = allocation {
                if let Some(page) = self.pages.get(&start) {
                    let protection = page.protection.get();
                    let mut end = start + PAGE;
                    while end < allocation.end
                        && self
                            .pages
                            .get(&end)
                            .is_some_and(|p| p.protection.get() == protection)
                    {
                        end += PAGE;
                    }
                    (
                        base,
                        allocation.protection,
                        MEM_COMMIT,
                        protection,
                        allocation.kind,
                        end,
                    )
                } else {
                    let end = self
                        .page_addresses
                        .range(start..allocation.end)
                        .next()
                        .copied()
                        .unwrap_or(allocation.end);
                    (
                        base,
                        allocation.protection,
                        MEM_RESERVE,
                        0,
                        allocation.kind,
                        end,
                    )
                }
            } else {
                let end = self
                    .allocations
                    .range(start..)
                    .next()
                    .map(|(&b, _)| b.min(APP_END))
                    .unwrap_or(APP_END);
                (0, 0, MEM_FREE, 0, 0, end)
            };
        let mut info = [0; 48];
        info[..8].copy_from_slice(&start.to_le_bytes());
        info[8..16].copy_from_slice(&base.to_le_bytes());
        info[16..20].copy_from_slice(&initial.to_le_bytes());
        info[24..32].copy_from_slice(&(end - start).to_le_bytes());
        info[32..36].copy_from_slice(&state.to_le_bytes());
        info[36..40].copy_from_slice(&protection.to_le_bytes());
        info[40..44].copy_from_slice(&kind.to_le_bytes());
        Ok(info)
    }
}
