//! Software-exception callbacks share the process budget and thread contexts.
//! Supports full multi-frame Win64 SEH / MSVC C++ exception search and `RtlUnwindEx` unwinding.
use super::{is_sentinel_pc, CallbackCall, CallbackFrame, Cpu64, Process64, CALLBACK_RETURN};
use crate::x64::runtime::exception::{self, Phase, UnwindState};
use std::collections::VecDeque;

const MAX_SEH_FRAMES: usize = 256;

impl Process64 {
    pub(super) fn raise_exception(
        &mut self,
        dll: String,
        args: Vec<u64>,
        caller: Cpu64,
    ) -> Result<(), String> {
        if self.callbacks.len() >= 32 {
            return Err("AMD64 exception/callback nesting capacity exceeded".into());
        }
        let state = self
            .runtime
            .prepare_exception(&mut self.memory, &caller, dll, args)?;
        let calls = self
            .runtime
            .vectored_handlers()
            .into_iter()
            .map(|target| CallbackCall {
                target,
                args: [state.pointers(), 0, 0, 0],
                require_true: false,
                label: Some("vectored exception handler".into()),
            })
            .collect();
        let block = state.block;
        self.callbacks.push(CallbackFrame {
            parent: caller,
            calls,
            active: None,
            release: vec![block],
            stop_on_false: false,
            return_boolean: false,
            window_call: None,
            loader_parent: None,
            load: None,
            lookup: None,
            exception: Some(state),
        });
        self.runtime.api_calls += 1;
        if self.callbacks.last().unwrap().calls.is_empty() {
            self.begin_language_exception()?;
        } else {
            self.begin_callback()?;
        }
        Ok(())
    }

    fn resume_cpu_below_callback(&self, cb_index: usize) -> Option<Cpu64> {
        let frame = self.callbacks.get(cb_index)?;
        if let Some(ex) = frame.exception.as_ref() {
            match ex.phase {
                Phase::Consolidate => {
                    if let Some(cont) = ex
                        .unwind_state
                        .as_ref()
                        .and_then(|u| u.continuation.as_ref())
                    {
                        return Some(cont.clone());
                    }
                }
                Phase::Unwind => {
                    if let Some(u) = ex.unwind_state.as_ref() {
                        return Some(u.current_cpu.clone());
                    }
                }
                Phase::Vectored | Phase::Language => {}
            }
        }
        Some(frame.parent.clone())
    }

    fn begin_language_exception(&mut self) -> Result<(), String> {
        let cb_top = self.callbacks.len().saturating_sub(1);
        let frame = self.callbacks.last().unwrap();
        let state = frame.exception.as_ref().unwrap();
        let parent = exception::restore(&self.memory, state.context(), &frame.parent)?;
        let frame = self.callbacks.last_mut().unwrap();
        frame.parent = parent.clone();
        let state = frame.exception.as_mut().unwrap();
        state.search_cpu = parent;
        state.next_search_cpu = None;
        state.search_depth = 0;
        state.search_cb_cursor = cb_top;
        state.phase = Phase::Language;
        self.search_next_language_handler()
    }

    fn search_next_language_handler(&mut self) -> Result<(), String> {
        loop {
            let (cur_cpu, depth, cb_cursor, code, block, context_ptr, search_ctx_ptr, dispatcher_ptr) = {
                let frame = self.callbacks.last().unwrap();
                let state = frame.exception.as_ref().unwrap();
                (
                    state.search_cpu.clone(),
                    state.search_depth,
                    state.search_cb_cursor,
                    state.code,
                    state.block,
                    state.context(),
                    state.search_context(),
                    state.dispatcher(),
                )
            };
            if depth < MAX_SEH_FRAMES && cur_cpu.rip == CALLBACK_RETURN && cb_cursor > 0 {
                let next_cursor = cb_cursor - 1;
                if let Some(outer_cpu) = self.resume_cpu_below_callback(next_cursor) {
                    let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
                    state.search_cb_cursor = next_cursor;
                    state.search_cpu = outer_cpu;
                    state.search_depth = depth + 1;
                    continue;
                }
            }
            if depth >= MAX_SEH_FRAMES || cur_cpu.rip == 0 || is_sentinel_pc(cur_cpu.rip) {
                let throw_rip = self.callbacks.last().map(|f| f.parent.rip).unwrap_or(0);
                return Err(format!(
                    "unhandled AMD64 exception code={code:#x} after searching {depth} frames (throw_rip={throw_rip:#x} stop_rip={:#x} rsp={:#x})",
                    cur_cpu.rip, cur_cpu.regs[4]
                ));
            }
            let (maybe_handler, _frame_addr, next_cpu) =
                self.runtime.virtual_unwind_step(&self.memory, &cur_cpu)?;

            if let Some(handler) = maybe_handler.filter(|h| h.ehandler) {
                // Capture current searched frame context into search_ctx_ptr (or context_ptr at depth 0).
                let disp_ctx = if depth == 0 {
                    context_ptr
                } else {
                    self.memory
                        .write(search_ctx_ptr, &exception::capture(&cur_cpu))?;
                    search_ctx_ptr
                };
                // Dispatcher context uses Windows AMD64 offsets, including ScopeIndex.
                let mut dispatcher = [0u8; 80];
                for (at, value) in [
                    (0, cur_cpu.rip),
                    (8, handler.base),
                    (16, handler.entry),
                    (24, handler.frame),
                    (40, disp_ctx),
                    (48, handler.target),
                    (56, handler.data),
                ] {
                    dispatcher[at..at + 8].copy_from_slice(&value.to_le_bytes());
                }
                self.memory.write(dispatcher_ptr, &dispatcher)?;
                let call = CallbackCall {
                    target: handler.target,
                    args: [block, handler.frame, context_ptr, dispatcher_ptr],
                    require_true: false,
                    label: Some("language exception handler".into()),
                };
                let frame = self.callbacks.last_mut().unwrap();
                frame.calls = VecDeque::from([call]);
                let state = frame.exception.as_mut().unwrap();
                state.handler = Some(handler);
                state.next_search_cpu = Some(next_cpu);
                state.search_depth = depth + 1;
                state.phase = Phase::Language;
                return self.begin_callback();
            }

            let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
            state.search_cpu = next_cpu;
            state.search_depth = depth + 1;
        }
    }

    fn finish_exception(&mut self, mut continuation: Cpu64) -> Result<(), String> {
        let frame = self.callbacks.pop().unwrap();
        let state = frame.exception.unwrap();
        let pop_outer = state
            .unwind_state
            .as_ref()
            .map(|u| u.unwound_outer_callbacks)
            .unwrap_or(0);
        self.runtime
            .release_callback_buffers(&mut self.memory, &frame.release)?;
        for _ in 0..pop_outer {
            if let Some(outer) = self.callbacks.pop() {
                self.runtime
                    .release_callback_buffers(&mut self.memory, &outer.release)?;
            }
        }
        self.runtime
            .complete_call(&state.dll, "RaiseException", &state.args, 0);
        continuation.retired = self.cpu.retired;
        continuation.work = self.cpu.work;
        self.cpu = continuation;
        Ok(())
    }

    fn step_unwind(&mut self) -> Result<(), String> {
        for _ in 0..MAX_SEH_FRAMES {
            let (
                cur_cpu,
                unwind_cb_cursor,
                target_frame,
                target_ip,
                exc_record,
                return_value,
                orig_ctx_ptr,
                orig_flags,
                fallback_ctx_ptr,
                search_ctx_ptr,
                dispatcher_ptr,
            ) = {
                let frame = self.callbacks.last().unwrap();
                let state = frame.exception.as_ref().unwrap();
                let u = state.unwind_state.as_ref().unwrap();
                (
                    u.current_cpu.clone(),
                    u.unwind_cb_cursor,
                    u.target_frame,
                    u.target_ip,
                    u.exc_record,
                    u.return_value,
                    u.orig_context_ptr,
                    state.flags,
                    state.context(),
                    state.search_context(),
                    state.dispatcher(),
                )
            };

            if cur_cpu.rip == CALLBACK_RETURN && unwind_cb_cursor > 0 {
                let next_cursor = unwind_cb_cursor - 1;
                if let Some(outer_cpu) = self.resume_cpu_below_callback(next_cursor) {
                    let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
                    let u = state.unwind_state.as_mut().unwrap();
                    u.unwind_cb_cursor = next_cursor;
                    u.unwound_outer_callbacks += 1;
                    u.current_cpu = outer_cpu;
                    continue;
                }
            }

            if cur_cpu.rip == 0 || is_sentinel_pc(cur_cpu.rip) {
                return Err(format!(
                    "RtlUnwindEx reached top of stack without finding target frame {target_frame:#x}"
                ));
            }

            let (maybe_handler, establisher_frame, next_cpu) =
                self.runtime.virtual_unwind_step(&self.memory, &cur_cpu)?;
            let is_target = establisher_frame == target_frame;

            if let Some(handler) = maybe_handler.filter(|h| h.unwind) {
                let flags = orig_flags | 0x02 | if is_target { 0x20 } else { 0 };
                self.memory.write_int(exc_record + 4, 4, flags as u64)?;
                let ctx_ptr = if orig_ctx_ptr != 0 {
                    orig_ctx_ptr
                } else if is_target {
                    fallback_ctx_ptr
                } else {
                    search_ctx_ptr
                };
                self.memory.write(ctx_ptr, &exception::capture(&cur_cpu))?;

                let mut dispatcher = [0u8; 80];
                for (at, value) in [
                    (0, cur_cpu.rip),
                    (8, handler.base),
                    (16, handler.entry),
                    (24, handler.frame),
                    (32, if is_target { target_ip } else { 0 }),
                    (40, ctx_ptr),
                    (48, handler.target),
                    (56, handler.data),
                ] {
                    dispatcher[at..at + 8].copy_from_slice(&value.to_le_bytes());
                }
                self.memory.write(dispatcher_ptr, &dispatcher)?;

                let call = CallbackCall {
                    target: handler.target,
                    args: [exc_record, handler.frame, ctx_ptr, dispatcher_ptr],
                    require_true: false,
                    label: Some(if is_target {
                        "target unwind handler".into()
                    } else {
                        "frame unwind handler".into()
                    }),
                };
                let frame = self.callbacks.last_mut().unwrap();
                frame.calls = VecDeque::from([call]);
                let state = frame.exception.as_mut().unwrap();
                state.handler = Some(handler);
                state.phase = Phase::Unwind;
                let u = state.unwind_state.as_mut().unwrap();
                u.next_cpu = Some(next_cpu);
                u.at_target = is_target;
                return self.begin_callback();
            }

            if is_target {
                let mut continuation = cur_cpu;
                if target_ip != 0 {
                    continuation.rip = target_ip;
                }
                continuation.regs[0] = return_value;
                if orig_ctx_ptr != 0 {
                    self.memory
                        .write(orig_ctx_ptr, &exception::capture(&continuation))?;
                }
                return self.finish_or_consolidate(continuation, exc_record, return_value);
            }

            let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
            state.unwind_state.as_mut().unwrap().current_cpu = next_cpu;
        }
        Err("RtlUnwindEx exceeded maximum unwind frame depth".into())
    }

    fn finish_or_consolidate(
        &mut self,
        continuation: Cpu64,
        exc_record: u64,
        return_value: u64,
    ) -> Result<(), String> {
        // STATUS_UNWIND_CONSOLIDATE (0x80000029): MSVC x64 C++ EH invokes
        // ExceptionInformation[0](ExceptionRecord) to execute the catch funclet
        // and obtain the real continuation RIP.
        let exc_code = self.memory.read_int(exc_record, 4)? as u32;
        if exc_code == 0x8000_0029 {
            let num_params = self.memory.read_int(exc_record + 24, 4)? as u32;
            if num_params >= 1 {
                let consolidate_fn = self.memory.read_int(exc_record + 32, 8)?;
                if consolidate_fn != 0 {
                    let call = CallbackCall {
                        target: consolidate_fn,
                        args: [exc_record, 0, 0, 0],
                        require_true: false,
                        label: Some("unwind consolidate callback".into()),
                    };
                    let frame = self.callbacks.last_mut().unwrap();
                    frame.calls = VecDeque::from([call]);
                    let state = frame.exception.as_mut().unwrap();
                    state.phase = Phase::Consolidate;
                    let u = state.unwind_state.as_mut().unwrap();
                    u.continuation = Some(continuation);
                    u.return_value = return_value;
                    return self.begin_callback();
                }
            }
        }
        self.finish_exception(continuation)
    }

    pub(super) fn resume_exception(&mut self) -> Result<(), String> {
        let phase = self
            .callbacks
            .last()
            .unwrap()
            .exception
            .as_ref()
            .unwrap()
            .phase
            .clone();
        let disposition = self.cpu.regs[0] as u32;
        match phase {
            Phase::Vectored if disposition == u32::MAX => {
                let frame = self.callbacks.last().unwrap();
                let state = frame.exception.as_ref().unwrap();
                if state.flags & 1 != 0 {
                    return Err("guest continued a noncontinuable AMD64 exception".into());
                }
                let continuation =
                    exception::restore(&self.memory, state.context(), &frame.parent)?;
                self.finish_exception(continuation)
            }
            Phase::Vectored if disposition == 0 => {
                if self.callbacks.last().unwrap().calls.is_empty() {
                    self.begin_language_exception()
                } else {
                    self.begin_callback()
                }
            }
            Phase::Language if disposition == 0 => {
                let frame = self.callbacks.last().unwrap();
                let state = frame.exception.as_ref().unwrap();
                if state.flags & 1 != 0 {
                    return Err("guest continued a noncontinuable AMD64 exception".into());
                }
                let continuation =
                    exception::restore(&self.memory, state.context(), &frame.parent)?;
                self.finish_exception(continuation)
            }
            Phase::Language if disposition == 1 => {
                let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
                let next = state
                    .next_search_cpu
                    .take()
                    .ok_or("missing next search frame in AMD64 exception dispatch")?;
                state.search_cpu = next;
                self.search_next_language_handler()
            }
            Phase::Unwind if disposition == 1 => {
                let (
                    at_target,
                    cur_cpu,
                    target_ip,
                    exc_record,
                    return_value,
                    orig_ctx_ptr,
                    dispatcher_ptr,
                ) = {
                    let state = self.callbacks.last().unwrap().exception.as_ref().unwrap();
                    let u = state.unwind_state.as_ref().unwrap();
                    (
                        u.at_target,
                        u.current_cpu.clone(),
                        u.target_ip,
                        u.exc_record,
                        u.return_value,
                        u.orig_context_ptr,
                        state.dispatcher(),
                    )
                };
                if at_target {
                    let disp_target_ip = self.memory.read_int(dispatcher_ptr + 32, 8)?;
                    let final_ip = if disp_target_ip != 0 {
                        disp_target_ip
                    } else {
                        target_ip
                    };
                    let mut continuation = if orig_ctx_ptr != 0 {
                        exception::restore(&self.memory, orig_ctx_ptr, &cur_cpu)?
                    } else {
                        cur_cpu
                    };
                    if final_ip != 0 {
                        continuation.rip = final_ip;
                    }
                    continuation.regs[0] = return_value;
                    self.finish_or_consolidate(continuation, exc_record, return_value)
                } else {
                    let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
                    let u = state.unwind_state.as_mut().unwrap();
                    let next = u
                        .next_cpu
                        .take()
                        .ok_or("missing next unwind frame in RtlUnwindEx")?;
                    u.current_cpu = next;
                    self.step_unwind()
                }
            }
            Phase::Consolidate => {
                let new_rip = self.cpu.regs[0];
                let (mut continuation, return_value) = {
                    let state = self.callbacks.last_mut().unwrap().exception.as_mut().unwrap();
                    let u = state.unwind_state.as_mut().unwrap();
                    let cont = u
                        .continuation
                        .take()
                        .ok_or("missing continuation in STATUS_UNWIND_CONSOLIDATE")?;
                    (cont, u.return_value)
                };
                continuation.rip = new_rip;
                continuation.regs[0] = return_value;
                self.finish_exception(continuation)
            }
            _ => Err(format!(
                "unsupported AMD64 {:?} exception disposition {disposition:#x}",
                match phase {
                    Phase::Vectored => "vectored",
                    Phase::Language => "language",
                    Phase::Unwind => "unwind",
                    Phase::Consolidate => "consolidate",
                }
            )),
        }
    }

    pub(super) fn unwind_exception(&mut self, dll: String, args: Vec<u64>) -> Result<(), String> {
        let frame = self
            .callbacks
            .last()
            .ok_or("RtlUnwindEx outside software exception dispatch is not implemented")?;
        let state = frame
            .exception
            .as_ref()
            .ok_or("RtlUnwindEx through nested callbacks is not implemented")?;
        if !matches!(state.phase, Phase::Language | Phase::Unwind) || args[0] == 0 {
            return Err(
                "RtlUnwindEx requires valid target frame inside active exception dispatch".into(),
            );
        }
        let start_cpu = match state.phase {
            Phase::Language => frame.parent.clone(),
            Phase::Unwind => state
                .unwind_state
                .as_ref()
                .map(|u| u.current_cpu.clone())
                .unwrap_or_else(|| frame.parent.clone()),
            Phase::Vectored | Phase::Consolidate => unreachable!(),
        };
        let exc_record = if args[2] != 0 { args[2] } else { state.block };
        let mut safe_rsp = self.cpu.regs[4].min(frame.parent.regs[4]);
        // Only lower callback RSP for stack-resident EXCEPTION_RECORDs (never heap blocks).
        if exc_record < safe_rsp && safe_rsp - exc_record < 64 * 1024 * 1024 {
            safe_rsp = exc_record.saturating_sub(64);
        }
        let unwind_cb_cursor = self.callbacks.len().saturating_sub(1);
        let unwind_state = UnwindState {
            target_frame: args[0],
            target_ip: args[1],
            exc_record,
            return_value: args[3],
            orig_context_ptr: args[4],
            current_cpu: start_cpu,
            next_cpu: None,
            at_target: false,
            continuation: None,
            unwind_cb_cursor,
            unwound_outer_callbacks: 0,
        };
        self.runtime.api_calls += 1;
        self.runtime
            .complete_call(&dll, "RtlUnwindEx", &args, args[3]);
        let frame = self.callbacks.last_mut().unwrap();
        // Ensure unwind handlers & STATUS_UNWIND_CONSOLIDATE callback allocate
        // below the handler's stack-resident EXCEPTION_RECORD and CONTEXT.
        if safe_rsp < frame.parent.regs[4] {
            frame.parent.regs[4] = safe_rsp;
        }
        let state = frame.exception.as_mut().unwrap();
        state.unwind_state = Some(unwind_state);
        state.phase = Phase::Unwind;
        self.step_unwind()
    }
}
