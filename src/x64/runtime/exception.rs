//! Software exceptions: real guest handlers, full AMD64 UNWIND_INFO virtual unwinding,
//! and checked AMD64 context records.
use super::{Cpu64, Memory, Runtime64, READ};

pub(super) struct Registrations {
    handlers: Vec<(u64, u64)>,
    next: u64,
    filter: u64,
}
impl Default for Registrations {
    fn default() -> Self {
        Self {
            handlers: Vec::new(),
            next: 0x7fff8000,
            filter: 0,
        }
    }
}
impl Registrations {
    pub(super) fn targets(&self) -> Vec<u64> {
        self.handlers.iter().map(|&(_, target)| target).collect()
    }
    pub(super) fn call(
        &mut self,
        mem: &mut Memory,
        id: crate::win32::catalog::ExceptionApi,
        args: &[u64],
        error_slot: u64,
    ) -> Result<u64, String> {
        use crate::win32::catalog::ExceptionApi::*;
        Ok(match id {
            AddVectored => {
                if args[1] == 0 {
                    mem.write_int(error_slot, 4, 87)?;
                    0
                } else if self.handlers.len() >= 64 || self.next >= 0x7fff8100 {
                    mem.write_int(error_slot, 4, 8)?;
                    0
                } else {
                    let handle = self.next;
                    self.next += 1;
                    if args[0] != 0 {
                        self.handlers.insert(0, (handle, args[1]));
                    } else {
                        self.handlers.push((handle, args[1]));
                    }
                    handle
                }
            }
            RemoveVectored => {
                if let Some(index) = self
                    .handlers
                    .iter()
                    .position(|&(handle, _)| handle == args[0])
                {
                    self.handlers.remove(index);
                    1
                } else {
                    0
                }
            }
            SetFilter => {
                let previous = self.filter;
                self.filter = args[0];
                previous
            }
            _ => unreachable!(
                "registration owner only handles vectored handlers and filter identity"
            ),
        })
    }
}
pub(crate) const CONTEXT_SIZE: usize = 1232;
pub(crate) fn capture(cpu: &Cpu64) -> [u8; CONTEXT_SIZE] {
    let mut data = [0; CONTEXT_SIZE];
    data[48..52].copy_from_slice(&0x10000bu32.to_le_bytes());
    data[52..56].copy_from_slice(&cpu.mxcsr.to_le_bytes());
    for (n, segment) in [0x33u16, 0x2b, 0x2b, 0x53, 0x2b, 0x2b]
        .into_iter()
        .enumerate()
    {
        data[56 + n * 2..58 + n * 2].copy_from_slice(&segment.to_le_bytes());
    }
    data[68..72].copy_from_slice(&(cpu.rflags as u32).to_le_bytes());
    for (n, value) in cpu.regs.iter().enumerate() {
        data[120 + n * 8..128 + n * 8].copy_from_slice(&value.to_le_bytes());
    }
    data[248..256].copy_from_slice(&cpu.rip.to_le_bytes());
    data[256..258].copy_from_slice(&cpu.fpu.cw.to_le_bytes());
    data[258..260].copy_from_slice(&cpu.fpu.sw.to_le_bytes());
    for n in 0..8 {
        if (cpu.fpu.tags >> (n * 2)) & 3 != 3 {
            data[260] |= 1 << n;
        }
        data[288 + n * 16..298 + n * 16].copy_from_slice(&cpu.fpu.st_bits(n).to_le_bytes()[..10]);
    }
    data[262..264].copy_from_slice(&cpu.fpu.opcode.to_le_bytes());
    data[264..272].copy_from_slice(&cpu.fpu.ip.to_le_bytes());
    data[272..280].copy_from_slice(&cpu.fpu.dp.to_le_bytes());
    data[280..284].copy_from_slice(&cpu.mxcsr.to_le_bytes());
    data[284..288].copy_from_slice(&0xffffu32.to_le_bytes());
    for n in 0..16 {
        data[416 + n * 16..432 + n * 16].copy_from_slice(&cpu.xmm[n]);
    }
    data
}
pub(crate) fn restore(mem: &Memory, pointer: u64, parent: &Cpu64) -> Result<Cpu64, String> {
    let mut data = [0; CONTEXT_SIZE];
    mem.read(pointer, &mut data)?;
    let word = |at| u16::from_le_bytes(data[at..at + 2].try_into().unwrap());
    let dword = |at| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    let qword = |at| u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
    let flags = dword(48);
    // Allow standard CONTEXT_AMD64 flags (CONTROL|INTEGER|SEGMENTS|FLOATING_POINT|DEBUG_REGISTERS|XSTATE).
    if flags & 0x100000 == 0 {
        return Err("unsupported AMD64 exception context components".into());
    }
    let mut cpu = parent.clone();
    if flags & 1 != 0 {
        if qword(248) >= 1 << 47 || qword(152) >= 1 << 47 {
            return Err("noncanonical AMD64 exception continuation".into());
        }
        const USER_FLAGS: u64 =
            1 | 4 | 16 | 64 | 128 | 256 | 1024 | 2048 | 65536 | 262144 | 2097152;
        if (dword(68) as u64 ^ cpu.rflags) & !USER_FLAGS != 0 {
            return Err("unsupported privileged AMD64 exception FLAGS change".into());
        }
        cpu.rflags = (cpu.rflags & !USER_FLAGS) | (dword(68) as u64 & USER_FLAGS);
        cpu.regs[4] = qword(152);
        cpu.rip = qword(248);
    }
    if flags & 2 != 0 {
        for n in 0..16 {
            if n != 4 {
                cpu.regs[n] = qword(120 + n * 8);
            }
        }
    }
    if flags & 8 != 0 {
        if dword(52) & !0xffff != 0 {
            return Err("invalid AMD64 exception MXCSR state".into());
        }
        cpu.mxcsr = dword(52);
        cpu.fpu.cw = word(256);
        cpu.fpu.sw = word(258);
        cpu.fpu.opcode = word(262);
        cpu.fpu.ip = qword(264);
        cpu.fpu.dp = qword(272);
        for n in 0..8 {
            let mut bits = [0; 16];
            bits[..10].copy_from_slice(&data[288 + n * 16..298 + n * 16]);
            cpu.fpu.set_st_bits(n, u128::from_le_bytes(bits));
        }
        for n in 0..8 {
            if data[260] & (1 << n) == 0 {
                cpu.fpu.tags |= 3 << (n * 2);
            }
        }
        for n in 0..16 {
            cpu.xmm[n].copy_from_slice(&data[416 + n * 16..432 + n * 16]);
        }
    }
    Ok(cpu)
}
#[derive(Clone)]
pub(crate) struct Handler {
    pub base: u64,
    pub entry: u64,
    pub frame: u64,
    pub target: u64,
    pub data: u64,
    pub ehandler: bool,
    pub unwind: bool,
}
#[derive(Clone)]
pub(crate) struct UnwindState {
    pub target_frame: u64,
    pub target_ip: u64,
    pub exc_record: u64,
    pub return_value: u64,
    pub orig_context_ptr: u64,
    pub current_cpu: Cpu64,
    pub next_cpu: Option<Cpu64>,
    pub at_target: bool,
    pub continuation: Option<Cpu64>,
    pub unwind_cb_cursor: usize,
    pub unwound_outer_callbacks: usize,
}
#[derive(Clone)]
pub(crate) enum Phase {
    Vectored,
    Language,
    Unwind,
    Consolidate,
}
#[derive(Clone)]
pub(crate) struct Exception {
    pub code: u32,
    pub flags: u32,
    pub block: u64,
    pub handler: Option<Handler>,
    pub phase: Phase,
    pub dll: String,
    pub args: Vec<u64>,
    pub search_cpu: Cpu64,
    pub next_search_cpu: Option<Cpu64>,
    pub search_depth: usize,
    pub search_cb_cursor: usize,
    pub unwind_state: Option<UnwindState>,
}
impl Exception {
    pub fn context(&self) -> u64 {
        self.block + 256
    }
    pub fn pointers(&self) -> u64 {
        self.block + 160
    }
    pub fn dispatcher(&self) -> u64 {
        self.block + 1536
    }
    pub fn search_context(&self) -> u64 {
        self.block + 1664
    }
}
impl Runtime64 {
    pub(crate) fn vectored_handlers(&self) -> Vec<u64> {
        self.exception_registrations.targets()
    }

    pub(crate) fn has_any_exception_handler(&self, mem: &Memory, cpu: &Cpu64) -> bool {
        let mut cur = cpu.clone();
        for _ in 0..256 {
            if cur.rip == 0
                || (cur.rip >= 0x7ffe10000000 && cur.rip < 0x7ffe10001000)
                || (cur.rip >= 0x7ffe20000000 && cur.rip < 0x7ffe21000000)
            {
                return false;
            }
            match self.virtual_unwind_step(mem, &cur) {
                Ok((Some(h), _, _)) if h.ehandler => return true,
                Ok((_, _, next)) => cur = next,
                Err(_) => return false,
            }
        }
        false
    }

    /// Unwinds a single AMD64 stack frame given its `ImageBase` and `RUNTIME_FUNCTION` entry.
    /// Supports UNWIND_INFO v1 & v2 (including `UWOP_EPILOG`) and chained unwind blocks.
    pub(crate) fn virtual_unwind_entry(
        &self,
        mem: &Memory,
        base: u64,
        entry: u64,
        cpu: &Cpu64,
    ) -> Result<(Option<Handler>, u64, Cpu64), String> {
        let pc = cpu.rip.saturating_sub(base);
        let mut cur_entry = entry;
        let mut cur_start = mem.read_int(entry, 4)?;
        let mut cur_unwind = base
            .checked_add(mem.read_int(entry + 8, 4)?)
            .ok_or("unwind address overflow")?;
        let mut caller = cpu.clone();
        let mut is_chained = false;
        let mut mach_frame = false;
        let mut establisher_frame = cpu.regs[4];
        let mut handler = None;

        for _ in 0..16 {
            let mut header = [0u8; 4];
            mem.read(cur_unwind, &mut header)?;
            let version = header[0] & 7;
            if version != 1 && version != 2 {
                return Err(format!("unsupported AMD64 UNWIND_INFO version {version}"));
            }
            let flags = header[0] >> 3;
            let prolog_size = header[1] as u64;
            let code_count = header[2] as usize;
            let frame_reg = (header[3] & 15) as usize;
            let frame_off = ((header[3] >> 4) as u64) * 16;
            if frame_reg == 0 && header[3] != 0 {
                return Err("invalid AMD64 unwind frame offset".into());
            }

            let frame_base = if frame_reg == 0 {
                caller.regs[4]
            } else {
                caller.regs[frame_reg]
                    .checked_sub(frame_off)
                    .ok_or("AMD64 exception establisher frame underflow")?
            };
            // Primary hop (or chained root if primary had no FP) sets establisher frame.
            if !is_chained || (flags & 4) == 0 {
                establisher_frame = frame_base;
            }

            let prolog_off = if is_chained {
                u64::MAX
            } else {
                pc.saturating_sub(cur_start)
            };

            let mut codes = vec![0u8; code_count * 2];
            if code_count > 0 {
                mem.check(cur_unwind + 4, code_count * 2, READ)?;
                mem.read(cur_unwind + 4, &mut codes)?;
            }

            let u16_slot = |slot: usize| -> Result<u16, String> {
                let off = slot * 2;
                if off + 2 > codes.len() {
                    return Err("truncated AMD64 UNWIND_CODE".into());
                }
                Ok(u16::from_le_bytes([codes[off], codes[off + 1]]))
            };
            let u32_slot = |slot: usize| -> Result<u32, String> {
                let lo = u16_slot(slot)? as u32;
                let hi = u16_slot(slot + 1)? as u32;
                Ok(lo | (hi << 16))
            };

            let mut idx = 0usize;
            while idx < code_count {
                let code_off = codes[idx * 2] as u64;
                let op_byte = codes[idx * 2 + 1];
                let op = op_byte & 0x0f;
                let info = (op_byte >> 4) as usize;
                let slots = match op {
                    0 | 2 | 3 | 6 | 10 => 1,
                    1 => {
                        if info == 0 {
                            2
                        } else {
                            3
                        }
                    }
                    4 | 7 | 8 => 2,
                    5 | 9 => 3,
                    _ => return Err(format!("unsupported AMD64 UNWIND_OP {op}")),
                };
                if op != 6 && op != 7 && code_off <= prolog_off {
                    match op {
                        0 => {
                            // UWOP_PUSH_NONVOL
                            let val = mem.read_int(caller.regs[4], 8)?;
                            caller.regs[info] = val;
                            caller.regs[4] = caller.regs[4]
                                .checked_add(8)
                                .ok_or("unwind RSP overflow")?;
                        }
                        1 => {
                            // UWOP_ALLOC_LARGE
                            let size = if info == 0 {
                                (u16_slot(idx + 1)? as u64) * 8
                            } else {
                                u32_slot(idx + 1)? as u64
                            };
                            caller.regs[4] = caller.regs[4]
                                .checked_add(size)
                                .ok_or("unwind RSP overflow")?;
                        }
                        2 => {
                            // UWOP_ALLOC_SMALL
                            let size = ((info as u64) + 1) * 8;
                            caller.regs[4] = caller.regs[4]
                                .checked_add(size)
                                .ok_or("unwind RSP overflow")?;
                        }
                        3 => {
                            // UWOP_SET_FPREG
                            caller.regs[4] = caller.regs[frame_reg]
                                .checked_sub(frame_off)
                                .ok_or("unwind SET_FPREG underflow")?;
                        }
                        4 => {
                            // UWOP_SAVE_NONVOL
                            let off = (u16_slot(idx + 1)? as u64) * 8;
                            caller.regs[info] = mem.read_int(caller.regs[4] + off, 8)?;
                        }
                        5 => {
                            // UWOP_SAVE_NONVOL_FAR
                            let off = u32_slot(idx + 1)? as u64;
                            caller.regs[info] = mem.read_int(caller.regs[4] + off, 8)?;
                        }
                        8 => {
                            // UWOP_SAVE_XMM128
                            let off = (u16_slot(idx + 1)? as u64) * 16;
                            mem.read(caller.regs[4] + off, &mut caller.xmm[info])?;
                        }
                        9 => {
                            // UWOP_SAVE_XMM128_FAR
                            let off = u32_slot(idx + 1)? as u64;
                            mem.read(caller.regs[4] + off, &mut caller.xmm[info])?;
                        }
                        10 => {
                            // UWOP_PUSH_MACHFRAME
                            let extra = if info != 0 { 8u64 } else { 0u64 };
                            let rip = mem.read_int(caller.regs[4] + extra, 8)?;
                            let rsp = mem.read_int(caller.regs[4] + extra + 24, 8)?;
                            caller.rip = rip;
                            caller.regs[4] = rsp;
                            mach_frame = true;
                        }
                        _ => {}
                    }
                }
                idx += slots;
            }

            let after = cur_unwind + (4 + code_count as u64 * 2).div_ceil(4) * 4;
            if (flags & 4) != 0 {
                // UNW_FLAG_CHAININFO: follow chained RUNTIME_FUNCTION
                cur_entry = after;
                cur_start = mem.read_int(after, 4)?;
                cur_unwind = base
                    .checked_add(mem.read_int(after + 8, 4)?)
                    .ok_or("chained unwind address overflow")?;
                is_chained = true;
                continue;
            }
            if (flags & 3) != 0 && (is_chained || prolog_off >= prolog_size) {
                let target = base
                    .checked_add(mem.read_int(after, 4)?)
                    .ok_or("handler address overflow")?;
                handler = Some(Handler {
                    base,
                    entry: cur_entry,
                    frame: establisher_frame,
                    target,
                    data: after + 4,
                    ehandler: (flags & 1) != 0,
                    unwind: (flags & 2) != 0,
                });
            }
            break;
        }

        if !mach_frame {
            let ret_addr = mem.read_int(caller.regs[4], 8)?;
            caller.regs[4] = caller.regs[4]
                .checked_add(8)
                .ok_or("unwind return RSP overflow")?;
            caller.rip = ret_addr;
        }
        Ok((handler, establisher_frame, caller))
    }

    /// Looks up `cpu.rip` in static/dynamic function tables and performs one virtual unwind step.
    /// Leaf functions (no `RUNTIME_FUNCTION` entry) unwind by popping the return address from `[RSP]`.
    pub(crate) fn virtual_unwind_step(
        &self,
        mem: &Memory,
        cpu: &Cpu64,
    ) -> Result<(Option<Handler>, u64, Cpu64), String> {
        for (table, base, count) in self.function_tables.arrays() {
            if cpu.rip < base || cpu.rip - base > u32::MAX as u64 {
                continue;
            }
            let pc = cpu.rip - base;
            let mut low = 0;
            let mut high = count as u64;
            while low < high {
                let mid = (low + high) / 2;
                if mem.read_int(table + mid * 12, 4)? <= pc {
                    low = mid + 1;
                } else {
                    high = mid;
                }
            }
            if low == 0 {
                continue;
            }
            let entry = table + (low - 1) * 12;
            let end = mem.read_int(entry + 4, 4)?;
            if pc >= end {
                continue;
            }
            return self.virtual_unwind_entry(mem, base, entry, cpu);
        }
        // Leaf function: no RUNTIME_FUNCTION entry, return address is at [RSP].
        let establisher_frame = cpu.regs[4];
        let mut caller = cpu.clone();
        let ret_addr = mem.read_int(caller.regs[4], 8)?;
        caller.regs[4] = caller.regs[4]
            .checked_add(8)
            .ok_or("leaf unwind RSP overflow")?;
        caller.rip = ret_addr;
        Ok((None, establisher_frame, caller))
    }

    pub(crate) fn prepare_exception(
        &mut self,
        mem: &mut Memory,
        cpu: &Cpu64,
        dll: String,
        args: Vec<u64>,
    ) -> Result<Exception, String> {
        let mut data = [0u8; 3072];
        let code = args[0] as u32 & !0x10000000; // RaiseException clears the reserved debugger bit.
        data[..4].copy_from_slice(&code.to_le_bytes());
        data[4..8].copy_from_slice(&(args[1] as u32).to_le_bytes());
        data[16..24].copy_from_slice(&cpu.rip.to_le_bytes());
        data[24..28].copy_from_slice(&(args[2] as u32).to_le_bytes());
        if args[2] > 0 && args[3] != 0 {
            mem.read(args[3], &mut data[32..32 + args[2] as usize * 8])?;
        }
        data[256..256 + CONTEXT_SIZE].copy_from_slice(&capture(cpu));
        let block = self.heap_alloc(mem, data.len() as u64)?;
        if block == 0 {
            return Err("AMD64 exception record allocation failed".into());
        }
        data[160..168].copy_from_slice(&block.to_le_bytes());
        data[168..176].copy_from_slice(&(block + 256).to_le_bytes());
        mem.write(block, &data)?;
        Ok(Exception {
            code,
            flags: args[1] as u32,
            block,
            handler: None,
            phase: Phase::Vectored,
            dll,
            args,
            search_cpu: cpu.clone(),
            next_search_cpu: None,
            search_depth: 0,
            search_cb_cursor: 0,
            unwind_state: None,
        })
    }
}
