//! Narrow access to the existing Win64 data-page allocation ledger.
use super::{Memory, Trace, PAGE, READ, WRITE};
use std::collections::BTreeMap;

pub(super) struct Pages<'a> {
    pub next: &'a mut u64,
    pub allocations: &'a mut BTreeMap<u64, (usize, u64)>,
    pub last_error: u64,
    pub trace: &'a mut Trace,
}

const DEFAULT_RUNTIME_NEXT_ALLOC: u64 = 0x4_0000_0000;
const SPARSE_HEAP_END: u64 = 0x7000_0000_0000;

impl Pages<'_> {
    pub fn set_error(&self, mem: &mut Memory, error: u32) -> Result<(), String> {
        mem.write_int(self.last_error, 4, error as u64)
    }

    pub fn allocate(&mut self, mem: &mut Memory, size: u64) -> Result<u64, String> {
        if size > 16 * 1024 * 1024 {
            self.set_error(mem, 8)?;
            return Ok(0);
        }
        let span = size.max(1).div_ceil(PAGE) * PAGE;
        // Prefer the high-base (> u32::MAX) FlatArena heap window so HeapAlloc /
        // LocalAlloc / CoTaskMemAlloc / BSTR allocations hit the O(1) flat fast path
        // while preserving contiguous bump semantics (`next_pointer == pointer + span`).
        if let Some((heap_start, heap_end)) = mem.flat_heap_window() {
            if *self.next >= DEFAULT_RUNTIME_NEXT_ALLOC
                && *self.next < DEFAULT_RUNTIME_NEXT_ALLOC + 0x1000_0000
            {
                if let Some(base) = mem.find_free_in_window(heap_start, heap_end, span, PAGE) {
                    *self.next = base;
                }
            } else if *self.next >= heap_start && *self.next < heap_end {
                let fits = self.next.checked_add(span).is_some_and(|e| e <= heap_end)
                    && mem.available(*self.next, span);
                if !fits {
                    if let Some(base) = mem.find_free_in_window(heap_start, heap_end, span, PAGE) {
                        *self.next = base;
                    } else if let Some(base) = mem.find_free_in_window(
                        DEFAULT_RUNTIME_NEXT_ALLOC,
                        SPARSE_HEAP_END,
                        span,
                        PAGE,
                    ) {
                        *self.next = base;
                    }
                }
            }
        }
        let address = *self.next;
        if let Err(error) = mem.map(address, span, READ | WRITE) {
            self.trace.note(format!(
                "Win64 allocation failed: address={address:#x} size={size} span={span}: {error}"
            ));
            self.set_error(mem, 8)?;
            return Ok(0);
        }
        *self.next += span;
        self.allocations.insert(address, (size as usize, span));
        Ok(address)
    }
}
