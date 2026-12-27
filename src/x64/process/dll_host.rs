//! Host-callable export invocation, zero-JIT guest-to-host callback trampolines,
//! and guest memory marshaling for PE32+ DLLs.
use super::{
    Call, CallbackFrame, Context, Outcome, Process64, HOST_CALLBACK_BASE, HOST_CALLBACK_END,
    HOST_CALLBACK_STRIDE, HOST_NESTED_RETURN_BASE, RETURN,
};
use crate::x64::cpu::Cpu64;
use crate::x64::memory::{PAGE, WRITE};
use std::collections::VecDeque;

const MAX_HOST_CALL_DEPTH: usize = 200;

/// Saved outer guest state across a host-initiated `begin_host_call` / `end_host_call` pair.
/// Supports arbitrary nested re-entrancy when guest-to-host callbacks invoke `call_ex`.
pub struct SavedHostCallFrame {
    owner_thread: u64,
    /// Full CPU snapshot for nested calls (`host_call_depth > 0`) or non-idle outer state;
    /// `None` on the fast depth-0 path when the outer guest is parked at `RETURN`.
    cpu: Option<Cpu64>,
    saved_rip: u64,
    saved_cpu_rsp: u64,
    saved_rflags: u64,
    saved_gs_base: u64,
    saved_require_true: bool,
    saved_notify: bool,
    current: Option<Call>,
    calls: VecDeque<Call>,
    callbacks: Vec<CallbackFrame>,
    rsp: u64,
    exit_code: Option<u32>,
    loader_owner: Option<u64>,
    cleared_loader_owner: bool,
    host_return_pc: u64,
    host_call_owner: Option<u64>,
}

/// Win64 x64 register and stack snapshot captured when guest RIP enters a host callback stub.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostCallbackSnapshot {
    pub rcx: u64,
    pub rdx: u64,
    pub r8: u64,
    pub r9: u64,
    pub xmm0: u64,
    pub xmm1: u64,
    pub xmm2: u64,
    pub xmm3: u64,
    pub rsp: u64,
}

#[inline]
fn xmm_lo64(xmm: &[u8; 16]) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&xmm[..8]);
    u64::from_le_bytes(b)
}

impl Process64 {
    pub fn main_module_base(&self) -> u64 {
        self.runtime.main_base()
    }

    pub fn enable_avx_cpuid(&mut self, enabled: bool) {
        self.cpu.avx_cpuid = enabled;
    }

    pub fn find_export(&self, name: &str) -> Option<u64> {
        self.runtime.export_address(self.runtime.main_base(), name)
    }

    pub fn alloc_guest(&mut self, size: u64) -> Result<u64, String> {
        let addr = self
            .runtime
            .allocate_host_pages(&mut self.memory, size.max(1))?;
        if addr == 0 {
            return Err("guest allocation failed".into());
        }
        Ok(addr)
    }

    pub fn free_guest(&mut self, addr: u64) -> Result<(), String> {
        self.runtime.free_host_pages(&mut self.memory, addr)
    }

    pub fn write_guest(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        self.memory.write(addr, bytes)
    }

    pub fn read_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.memory.read(addr, out)
    }

    /// Allocates a pure No-JIT synthetic guest stub address in the reserved callback range.
    /// When guest RIP enters this address, `Process64::run` returns `Outcome::HostCallback(addr)`.
    pub fn register_host_callback(&mut self) -> Result<u64, String> {
        let addr = if let Some(reused) = self.free_host_callbacks.pop() {
            reused
        } else {
            let next = self.next_host_callback;
            if next >= HOST_CALLBACK_END {
                return Err("host callback stub capacity exhausted".into());
            }
            self.next_host_callback = next + HOST_CALLBACK_STRIDE;
            next
        };
        let idx = ((addr - HOST_CALLBACK_BASE) / HOST_CALLBACK_STRIDE) as usize;
        if idx >= self.host_callbacks.len() {
            self.host_callbacks.resize(idx + 1, false);
        }
        self.host_callbacks[idx] = true;
        Ok(addr)
    }

    /// Unregisters a previously allocated synthetic host callback stub address.
    pub fn unregister_host_callback(&mut self, addr: u64) -> bool {
        if addr < HOST_CALLBACK_BASE
            || addr >= HOST_CALLBACK_END
            || ((addr - HOST_CALLBACK_BASE) & (HOST_CALLBACK_STRIDE - 1)) != 0
        {
            return false;
        }
        let idx = ((addr - HOST_CALLBACK_BASE) / HOST_CALLBACK_STRIDE) as usize;
        if let Some(slot) = self.host_callbacks.get_mut(idx) {
            if *slot {
                *slot = false;
                self.free_host_callbacks.push(addr);
                return true;
            }
        }
        false
    }

    /// Captures Win64 ABI argument registers and guest RSP upon entering a host callback stub.
    pub fn snapshot_host_callback(&self) -> HostCallbackSnapshot {
        HostCallbackSnapshot {
            rcx: self.cpu.regs[1],
            rdx: self.cpu.regs[2],
            r8: self.cpu.regs[8],
            r9: self.cpu.regs[9],
            xmm0: xmm_lo64(&self.cpu.xmm[0]),
            xmm1: xmm_lo64(&self.cpu.xmm[1]),
            xmm2: xmm_lo64(&self.cpu.xmm[2]),
            xmm3: xmm_lo64(&self.cpu.xmm[3]),
            rsp: self.cpu.regs[4],
        }
    }

    /// Completes a host callback by writing return registers, popping the guest return address
    /// from `[saved_rsp]`, advancing `RSP += 8`, and resuming guest execution.
    pub fn complete_host_callback(
        &mut self,
        ret_rax: u64,
        ret_xmm0: u64,
        ret_flags: u32,
    ) -> Result<(), String> {
        let saved_rsp = self.cpu.regs[4];
        let ret_addr = self.memory.read_int(saved_rsp, 8)?;
        self.cpu.regs[0] = ret_rax;
        if (ret_flags & 1) != 0 {
            self.cpu.xmm[0] = [0u8; 16];
            self.cpu.xmm[0][..8].copy_from_slice(&ret_xmm0.to_le_bytes());
            self.cpu.ymm_hi[0] = [0u8; 16];
        }
        self.cpu.rip = ret_addr;
        self.cpu.regs[4] = saved_rsp
            .checked_add(8)
            .ok_or("host callback RSP overflow")?;
        self.cpu.work = self.cpu.work.saturating_add(1);
        Ok(())
    }

    /// Sets up a guest Win64 ABI call frame, supporting arbitrary nested re-entrancy.
    /// Must be paired with `end_host_call` on all exit paths.
    pub fn begin_host_call(
        &mut self,
        target: u64,
        args: &[u64],
        fp_args: &[u64; 4],
        fp_mask: u8,
    ) -> Result<SavedHostCallFrame, String> {
        if target == 0 {
            return Err("null export target".into());
        }
        if self.terminated.is_some() {
            return Err("process has already terminated".into());
        }
        if self.host_call_depth == 0 && !self.calls.is_empty() {
            return Err("DLL initialization has not completed yet".into());
        }
        if self.host_call_depth >= MAX_HOST_CALL_DEPTH {
            return Err("nested host call depth exceeded".into());
        }

        let stack_args = args.len().saturating_sub(4);
        let frame_bytes = (((32 + stack_args * 8) + 15) & !15) as u64;
        // Align callee entry so RSP % 16 == 8 with return sentinel stored at [RSP].
        let base_rsp = if self.host_call_depth == 0 {
            self.rsp.checked_sub(8).ok_or("stack overflow")?
        } else {
            // Allocate below the active guest RSP with a 128-byte safety margin.
            (self.cpu.regs[4].checked_sub(128).ok_or("stack overflow")?) & !15
        };
        let call_rsp = base_rsp
            .checked_sub(frame_bytes + 8)
            .ok_or("stack overflow")?;
        self.memory
            .check(call_rsp, (frame_bytes + 8) as usize, WRITE)?;

        let new_depth = self.host_call_depth + 1;
        let return_pc = if new_depth == 1 {
            RETURN
        } else {
            let pc = HOST_NESTED_RETURN_BASE + ((new_depth - 2) as u64) * 16;
            if pc >= RETURN + PAGE {
                return Err("nested host return sentinel exhausted".into());
            }
            pc
        };

        let owner_thread = self.runtime.active_thread();
        let cleared_loader_owner = self.loader_owner == Some(owner_thread);
        let fast_depth0 =
            self.host_call_depth == 0 && self.cpu.rip == RETURN && self.callbacks.is_empty();
        let saved = if fast_depth0 {
            let saved_require_true = self.current.require_true;
            let saved_notify = self.current.notify;
            self.current.require_true = false;
            self.current.notify = false;
            SavedHostCallFrame {
                owner_thread,
                cpu: None,
                saved_rip: self.cpu.rip,
                saved_cpu_rsp: self.cpu.regs[4],
                saved_rflags: self.cpu.rflags,
                saved_gs_base: self.cpu.gs_base,
                saved_require_true,
                saved_notify,
                current: None,
                calls: VecDeque::new(),
                callbacks: Vec::new(),
                rsp: self.rsp,
                exit_code: self.exit_code,
                loader_owner: self.loader_owner,
                cleared_loader_owner,
                host_return_pc: self.host_return_pc,
                host_call_owner: self.host_call_owner,
            }
        } else {
            let new_call = Call {
                name: String::new(),
                target,
                base: self.runtime.main_base(),
                notify: false,
                require_true: false,
                reason: 0,
                parameter: 0,
            };
            SavedHostCallFrame {
                owner_thread,
                cpu: Some(self.cpu.clone()),
                saved_rip: self.cpu.rip,
                saved_cpu_rsp: self.cpu.regs[4],
                saved_rflags: self.cpu.rflags,
                saved_gs_base: self.cpu.gs_base,
                saved_require_true: false,
                saved_notify: false,
                current: Some(std::mem::replace(&mut self.current, new_call)),
                calls: std::mem::take(&mut self.calls),
                callbacks: std::mem::take(&mut self.callbacks),
                rsp: self.rsp,
                exit_code: self.exit_code,
                loader_owner: self.loader_owner,
                cleared_loader_owner,
                host_return_pc: self.host_return_pc,
                host_call_owner: self.host_call_owner,
            }
        };

        let work = self.cpu.work;

        self.host_call_depth = new_depth;
        self.host_return_pc = return_pc;
        self.host_call_owner = Some(owner_thread);
        self.exit_code = None;
        if cleared_loader_owner {
            self.loader_owner = None;
        }
        self.quantum_start = work;

        // Reset CPU registers in-place without cloning or zeroing FPU / mxcsr / avx_cpuid /
        // retired / work.
        self.cpu.regs = [0; 16];
        self.cpu.regs[4] = call_rsp;
        self.cpu.xmm = [[0; 16]; 16];
        self.cpu.ymm_hi = [[0; 16]; 16];
        self.cpu.rip = target;
        self.cpu.rflags = 0x202;
        self.cpu.gs_base = self.runtime.teb();
        self.memory.write_int(call_rsp, 8, return_pc)?;
        for i in 0..4 {
            let v = args.get(i).copied().unwrap_or(0);
            let reg = match i {
                0 => 1, // RCX
                1 => 2, // RDX
                2 => 8, // R8
                _ => 9, // R9
            };
            if (fp_mask & (1u8 << i)) != 0 {
                self.cpu.xmm[i][..8].copy_from_slice(&fp_args[i].to_le_bytes());
                self.cpu.regs[reg] = fp_args[i];
            } else {
                self.cpu.regs[reg] = v;
            }
        }
        for (k, &v) in args.iter().skip(4).enumerate() {
            self.memory
                .write_int(call_rsp + 0x28 + (k as u64) * 8, 8, v)?;
        }
        Ok(saved)
    }

    /// Pushes a host call onto the pre-allocated internal frame stack (avoids returning/passing
    /// ~1 KiB `SavedHostCallFrame` by value across the FFI boundary).
    pub fn push_host_call(
        &mut self,
        target: u64,
        args: &[u64],
        fp_args: &[u64; 4],
        fp_mask: u8,
    ) -> Result<(), String> {
        let saved = self.begin_host_call(target, args, fp_args, fp_mask)?;
        self.host_call_frames.push(saved);
        Ok(())
    }

    /// Pops and restores the frame pushed by `push_host_call`, returning `(rax, xmm0_lo)`.
    pub fn pop_host_call(&mut self) -> (u64, u64) {
        let saved = self
            .host_call_frames
            .pop()
            .expect("pop_host_call without matching push_host_call");
        self.end_host_call(saved)
    }

    /// Restores the outer guest state saved by `begin_host_call` and returns `(rax, xmm0_lo)`
    /// produced by the completed call.
    pub fn end_host_call(&mut self, saved: SavedHostCallFrame) -> (u64, u64) {
        let ret_rax = self.cpu.regs[0];
        let ret_xmm0 = xmm_lo64(&self.cpu.xmm[0]);
        let retired = self.cpu.retired;
        let work = self.cpu.work;

        let current_tid = self.runtime.active_thread();
        if current_tid != saved.owner_thread {
            // Preserve whichever cooperative thread was running when `run()` returned via
            // error/budget/exit before switching active execution back to `saved.owner_thread`.
            if !self.scheduling && !self.runtime.thread_exited(current_tid) {
                self.contexts.insert(
                    current_tid,
                    Context {
                        cpu: self.cpu.clone(),
                        current: self.current.clone(),
                        calls: std::mem::take(&mut self.calls),
                        rsp: self.rsp,
                        exit_code: self.exit_code,
                        started: true,
                        callbacks: std::mem::take(&mut self.callbacks),
                    },
                );
            }
            let _ = self.contexts.remove(&saved.owner_thread);
            self.runtime.activate_thread(saved.owner_thread);
            self.scheduling = false;
        } else if self.scheduling {
            let _ = self.contexts.remove(&saved.owner_thread);
            self.scheduling = false;
        }
        // Clear any leftover blocking state on the restored owner thread if an inner call aborted.
        self.runtime.unblock();

        if let Some(saved_cpu) = saved.cpu {
            self.cpu = saved_cpu;
            self.cpu.retired = retired;
            self.cpu.work = work;
        } else {
            self.cpu.rip = saved.saved_rip;
            self.cpu.regs[4] = saved.saved_cpu_rsp;
            self.cpu.rflags = saved.saved_rflags;
            self.cpu.gs_base = saved.saved_gs_base;
        }
        if let Some(cur) = saved.current {
            self.current = cur;
        } else {
            self.current.require_true = saved.saved_require_true;
            self.current.notify = saved.saved_notify;
        }
        if !saved.calls.is_empty() || !self.calls.is_empty() {
            self.calls = saved.calls;
        }
        if !saved.callbacks.is_empty() || !self.callbacks.is_empty() {
            self.callbacks = saved.callbacks;
        }
        self.rsp = saved.rsp;
        self.exit_code = saved.exit_code;
        if saved.cleared_loader_owner {
            self.loader_owner = saved.loader_owner;
        }
        self.host_return_pc = saved.host_return_pc;
        self.host_call_owner = saved.host_call_owner;
        self.host_call_depth = self.host_call_depth.saturating_sub(1);
        self.quantum_start = work;
        (ret_rax, ret_xmm0)
    }

    /// Invokes a Windows x64 ABI export passing integer/pointer arguments via RCX, RDX, R8, R9
    /// and stack [RSP+0x28..].
    pub fn call_export(&mut self, target: u64, args: &[u64], budget: u64) -> Result<Outcome, String> {
        let (outcome, _) = self.call_export_ex(target, args, &[0; 4], 0, budget)?;
        Ok(outcome)
    }

    /// Extended Windows x64 ABI invocation supporting positional XMM0..XMM3 arguments (for any
    /// slot `i < 4` with `(fp_mask & (1 << i)) != 0`, raw IEEE-754 bits are placed in XMMi low 64
    /// bits; stack args >= 4 use `args[i]` raw 64-bit representation). Returns `(outcome, xmm0_lo)`.
    pub fn call_export_ex(
        &mut self,
        target: u64,
        args: &[u64],
        fp_args: &[u64; 4],
        fp_mask: u8,
        budget: u64,
    ) -> Result<(Outcome, u64), String> {
        let saved = self.begin_host_call(target, args, fp_args, fp_mask)?;
        let work0 = self.cpu.work;
        let outcome = self.run(work0.saturating_add(budget));
        let (_, xmm0) = self.end_host_call(saved);
        Ok((outcome?, xmm0))
    }
}
