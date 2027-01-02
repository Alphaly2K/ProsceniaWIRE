//! PE32+ process bring-up: actual guest DLL imports, high-address exports, attach ordering,
//! unified `crate::ir::safepoint` registry, and 1:1 OS vCPU multicore execution.
use super::{
    cpu::Cpu64,
    lifter::{
        lift_x64_block_with_scratch, materialize_x64_flags, LiftScratch, X64_LF_A, X64_LF_B,
        X64_LF_OP, X64_LF_RES,
    },
    memory::{Memory, PAGE, READ, WRITE, X64_FLAT_GUEST_BASE},
    pe::{Exports64, Pe64},
    runtime::{Control, Runtime64, Spawn},
};
use crate::ir::{
    bcl_hle::{bcl_hle_jit_trampoline, dispatch as dispatch_bcl_hle, FlatMemView, HleResult},
    interp::{
        exec_chain_on_bus_hle, CachedBlock, ChainStop, IrCpuState, IrMemBus, SharedBlockCache,
    },
    jit_arm64::{
        JitCpuFrame, JitHelpers, JitTlbSlot, SharedJitCache, JIT_EXIT_BUDGET, JIT_EXIT_FAULT,
        JIT_EXIT_HLE_FALLBACK, JIT_EXIT_SAFEPOINT, TLB_ENTRIES, TLB_INVALID_TAG,
    },
    memory::FlatArena,
    ops::{IrBlock, WireOp},
    safepoint::{SafepointGuard, SafepointRegistry, VcpuSafepoint, WaitCvGuard},
    FxBuildHasher,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::c_void,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex, RwLock,
    },
    time::{Duration, Instant},
};
mod dll_host;
pub use dll_host::{HostCallbackSnapshot, SavedHostCallFrame};
mod exception;
mod mono_trace;
const STACK: u64 = 0x7ff000000000;
const RETURN: u64 = 0x7ffe10000000;
const CALLBACK_RETURN: u64 = RETURN + 16;
const HOST_NESTED_RETURN_BASE: u64 = RETURN + 32;
const HOST_CALLBACK_BASE: u64 = 0x7ffe20000000;
const HOST_CALLBACK_SIZE: u64 = 16 * 1024 * 1024;
const HOST_CALLBACK_END: u64 = HOST_CALLBACK_BASE + HOST_CALLBACK_SIZE;
const HOST_CALLBACK_STRIDE: u64 = 16;
#[inline]
fn is_nested_host_return(rip: u64) -> bool {
    rip >= HOST_NESTED_RETURN_BASE && rip < RETURN + PAGE
}
#[inline]
fn is_sentinel_range(start: u64, end: u64) -> bool {
    (start < RETURN + PAGE && end > RETURN)
        || (start < HOST_CALLBACK_END && end > HOST_CALLBACK_BASE)
}
#[inline]
fn is_sentinel_pc(rip: u64) -> bool {
    (rip >= RETURN && rip < RETURN + PAGE)
        || (rip >= HOST_CALLBACK_BASE && rip < HOST_CALLBACK_END)
}
#[derive(Clone)]
struct Call {
    name: String,
    target: u64,
    base: u64,
    notify: bool,
    require_true: bool,
    reason: u32,
    parameter: u64,
}
struct Context {
    cpu: Cpu64,
    current: Call,
    calls: VecDeque<Call>,
    rsp: u64,
    exit_code: Option<u32>,
    started: bool,
    callbacks: Vec<CallbackFrame>,
}
#[derive(Clone)]
struct CallbackFrame {
    parent: Cpu64,
    calls: VecDeque<CallbackCall>,
    active: Option<CallbackCall>,
    release: Vec<u64>,
    stop_on_false: bool,
    return_boolean: bool,
    window_call: Option<super::runtime::WindowCall>,
    loader_parent: Option<Option<u64>>,
    load: Option<(String, String, Vec<u64>, u64)>,
    lookup: Option<(String, u64, Vec<u64>)>,
    exception: Option<super::runtime::exception::Exception>,
}
#[derive(Clone)]
struct CallbackCall {
    target: u64,
    args: [u64; 4],
    require_true: bool,
    label: Option<String>,
}
struct Image {
    pe: Pe64,
    bytes: Vec<u8>,
    base: u64,
    name: String,
    main: bool,
}
#[derive(Default)]
struct Modules {
    exports: BTreeMap<String, Exports64>,
    ranges: Vec<(u64, u64)>,
    pending: Vec<Image>,
    mono_trace: Option<mono_trace::MonoTrace>,
}
fn provider(name: &str) -> bool {
    crate::modules::native_module(name)
        || matches!(
            name,
            "api-ms-win-core-synch-l1-2-0.dll"
                | "api-ms-win-core-fibers-l1-1-1.dll"
                | "api-ms-win-core-localization-l1-2-1.dll"
                | "api-ms-win-core-winrt-l1-1-0.dll"
                | "api-ms-win-core-winrt-string-l1-1-0.dll"
                | "api-ms-win-core-winrt-error-l1-1-0.dll"
                | "api-ms-win-core-winrt-robuffer-l1-1-0.dll"
        )
        || matches!(
            name,
            "kernelbase.dll"
                | "setupapi.dll"
                | "opengl32.dll"
                | "iphlpapi.dll"
                | "winhttp.dll"
                | "bcrypt.dll"
                | "cfgmgr32.dll"
                | "psapi.dll"
                | "dbghelp.dll"
                | "hid.dll"
                | "d3d11.dll"
                | "d3d12.dll"
                | "dxgi.dll"
                | "uiautomationcore.dll"
                | "crypt32.dll"
                | "dwmapi.dll"
                | "secur32.dll"
        )
}
impl Modules {
    fn load(
        &mut self,
        path: &Path,
        main: bool,
        fs: &crate::fs::GuestFs,
        mem: &mut Memory,
        runtime: &mut Runtime64,
        search: (u64, Option<&str>),
    ) -> Result<u64, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        self.load_with_bytes(path, bytes, main, fs, mem, runtime, search)
    }
    fn load_with_bytes(
        &mut self,
        path: &Path,
        bytes: Vec<u8>,
        main: bool,
        fs: &crate::fs::GuestFs,
        mem: &mut Memory,
        runtime: &mut Runtime64,
        search: (u64, Option<&str>),
    ) -> Result<u64, String> {
        if self.exports.len() >= 64 {
            return Err("AMD64 module capacity exceeded".into());
        }
        let name = path
            .file_name()
            .ok_or("DLL has no filename")?
            .to_string_lossy()
            .to_ascii_lowercase();
        if self.exports.contains_key(&name) {
            return Err(format!("duplicate AMD64 module request: {name}"));
        }
        let pe = Pe64::parse(&bytes)?;
        if !main && !pe.is_dll {
            return Err(format!("AMD64 dependency is not a DLL: {name}"));
        }
        let size = pe.size_of_image as u64;
        let available = |base| {
            mem.available(base, size)
                && self
                    .ranges
                    .iter()
                    .all(|&(a, b)| base + size <= a || base >= b)
        };
        let mut base = pe.image_base;
        if !available(base) {
            base = 0x180000000;
            while !available(base) {
                base = base
                    .checked_add(size.div_ceil(65536) * 65536)
                    .filter(|&a| a + size < 1 << 47)
                    .ok_or("AMD64 module address space exhausted")?;
            }
        }
        let prev_ranges = self.ranges.len();
        self.ranges.push((base, base + size));
        self.exports.insert(name.clone(), pe.exports(&bytes, base)?);
        let mapped = match pe.load_with_runtime(&bytes, base, |dll, function| {
            let dll = dll.to_ascii_lowercase();
            if provider(&dll) {
                runtime.register_provider(&dll);
                return Ok(runtime.register(
                    &dll,
                    &function
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("#{}", function.ordinal.unwrap_or(0))),
                ));
            }
            if !self.exports.contains_key(&dll) {
                let path = runtime
                    .module_path_with_search(fs, &dll, search.0, search.1)
                    .map_err(|e| format!("AMD64 DLL path error {e}: {dll}"))?;
                self.load(&path, false, fs, mem, runtime, search)?;
            }
            let exports = &self.exports[&dll];
            let address = if let Some(name) = &function.name {
                exports.names.get(name)
            } else {
                function.ordinal.and_then(|o| exports.ordinals.get(&o))
            };
            address
                .copied()
                .ok_or_else(|| format!("AMD64 export missing: {dll}!{:?}", function.name))
        }) {
            Ok(m) => m,
            Err(e) => {
                self.ranges.truncate(prev_ranges);
                self.exports.remove(&name);
                return Err(e);
            }
        };
        if let Some(dir) = pe.dirs.get(3) {
            if let Err(e) = runtime.register_static_functions(&mapped, base, dir.rva, dir.size) {
                self.ranges.truncate(prev_ranges);
                self.exports.remove(&name);
                return Err(e);
            }
        }
        mem.merge(mapped)?;
        mem.register_code_image(base, name.clone());
        if let Some(trace) = self.mono_trace.as_mut() {
            trace.register(&name, &self.exports[&name])?;
        }
        runtime.register_module(&name, base, pe.exports(&bytes, base)?);
        runtime.register_module_path(base, fs.guest_path(path));
        runtime.register_image(
            base,
            pe.size_of_image,
            if pe.entry_rva == 0 {
                0
            } else {
                base + pe.entry_rva as u64
            },
        );
        self.pending.push(Image {
            pe,
            bytes,
            base,
            name,
            main,
        });
        Ok(base)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_invalidated: u64,
    pub calls: u64,
    pub chained_calls: u64,
    pub retired: u64,
    pub patched_links: u64,
    pub faults: u64,
    pub tlb_misses: u64,
    pub compile_failures: u64,
}

pub struct Process64 {
    pub memory: Memory,
    pub cpu: Cpu64,
    pub runtime: Runtime64,
    pub modules: Vec<(String, u64)>,
    pub stages: Vec<(String, u64)>,
    calls: VecDeque<Call>,
    current: Call,
    rsp: u64,
    contexts: BTreeMap<u64, Context>,
    notifications: Vec<(String, u64, Vec<u64>, u64)>,
    loader_owner: Option<u64>,
    exit_code: Option<u32>,
    quantum_start: u64,
    terminated: Option<u32>,
    scheduling: bool,
    callbacks: Vec<CallbackFrame>,
    loader: Modules,
    host_fp: bool,
    aot: Option<super::aot::AotRuntime>,
    shared_blocks: Arc<SharedBlockCache>,
    shared_jit: Option<Arc<SharedJitCache>>,
    wire_ir: super::wire_ir::X64WireEngine,
    multicore_vcpus: bool,
    active_multicore: Option<Arc<MulticoreState>>,
    phase_timers: Option<PhaseTimers>,
    interp_profile: Option<InterpProfile>,
    host_return_pc: u64,
    host_call_owner: Option<u64>,
    host_call_depth: usize,
    host_call_frames: Vec<SavedHostCallFrame>,
    host_callbacks: Vec<bool>,
    next_host_callback: u64,
    free_host_callbacks: Vec<u64>,
}

impl Drop for Process64 {
    fn drop(&mut self) {
        self.shutdown_multicore_vcpus();
    }
}
struct InterpProfile {
    calls: u64,
    samples: u64,
    pages: HashMap<u64, u64>,
    rips: HashMap<u64, u64>,
}
impl InterpProfile {
    fn from_env() -> Option<Self> {
        std::env::var_os("WIRE_INTERP_PROFILE").map(|_| Self {
            calls: 0,
            samples: 0,
            pages: HashMap::new(),
            rips: HashMap::new(),
        })
    }
    #[inline]
    fn sample(&mut self, rip: u64, retired_delta: u64) {
        self.calls = self.calls.wrapping_add(1);
        if self.calls & 255 == 0 {
            let w = retired_delta.max(1);
            self.samples += w;
            *self.pages.entry(rip & !0xfff).or_insert(0) += w;
            *self.rips.entry(rip).or_insert(0) += w;
        }
    }
    fn format_report(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let total = self.samples.max(1);
        let mut pages: Vec<(u64, u64)> = self.pages.iter().map(|(&p, &c)| (p, c)).collect();
        pages.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        let static_samples: u64 = pages
            .iter()
            .filter(|&&(p, _)| (0x140000000..0x185000000).contains(&p))
            .map(|&(_, c)| c)
            .sum();
        let low_jit: u64 = pages
            .iter()
            .filter(|&&(p, _)| !(0x140000000..0x185000000).contains(&p))
            .map(|&(_, c)| c)
            .sum();
        writeln!(
            out,
            "AMD64 interp profile: total_samples={} (static_140_185={:.1}%, other={:.1}%), distinct_pages={}",
            self.samples,
            100.0 * static_samples as f64 / total as f64,
            100.0 * low_jit as f64 / total as f64,
            pages.len()
        )
        .unwrap();
        writeln!(out, "  top 48 interpreted pages:").unwrap();
        for (p, c) in pages.iter().take(48) {
            writeln!(
                out,
                "    {p:#011x}  {:9} ({:5.2}%)",
                c,
                100.0 * *c as f64 / total as f64
            )
            .unwrap();
        }
        let mut rips: Vec<(u64, u64)> = self.rips.iter().map(|(&r, &c)| (r, c)).collect();
        rips.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        writeln!(out, "  top 20 interpreted RIPs:").unwrap();
        for (r, c) in rips.iter().take(20) {
            writeln!(
                out,
                "    {r:#011x}  {:9} ({:5.2}%)",
                c,
                100.0 * *c as f64 / total as f64
            )
            .unwrap();
        }
        out
    }
}
struct PhaseTimers {
    aot_ns: u64,
    aot_calls: u64,
    interp_ns: u64,
    interp_calls: u64,
    interp_retired: u64,
    fallback_ns: u64,
    fallback_calls: u64,
    api_ns: u64,
    api_calls: u64,
    present_ns: u64,
    presents: u64,
    sched_ns: u64,
    sched_calls: u64,
    api_by_rip: HashMap<u64, (u64, u64, Box<str>)>,
}
impl PhaseTimers {
    fn from_env() -> Option<Self> {
        std::env::var_os("WIRE_PHASE_TIMERS").map(|_| Self {
            aot_ns: 0,
            aot_calls: 0,
            interp_ns: 0,
            interp_calls: 0,
            interp_retired: 0,
            fallback_ns: 0,
            fallback_calls: 0,
            api_ns: 0,
            api_calls: 0,
            present_ns: 0,
            presents: 0,
            sched_ns: 0,
            sched_calls: 0,
            api_by_rip: HashMap::new(),
        })
    }
    fn record_api(&mut self, rip: u64, name: &str, ns: u64) {
        self.api_ns += ns;
        self.api_calls += 1;
        if let Some(entry) = self.api_by_rip.get_mut(&rip) {
            entry.0 += 1;
            entry.1 += ns;
        } else {
            self.api_by_rip.insert(rip, (1, ns, name.into()));
        }
    }
    fn format_report(&self, total_ns: u64) -> String {
        use std::fmt::Write;
        let ms = |ns: u64| ns as f64 / 1e6;
        let pct = |ns: u64| {
            if total_ns == 0 {
                0.0
            } else {
                100.0 * ns as f64 / total_ns as f64
            }
        };
        let tracked = self.aot_ns
            + self.interp_ns
            + self.fallback_ns
            + self.api_ns
            + self.present_ns
            + self.sched_ns;
        let other = total_ns.saturating_sub(tracked);
        let mut out = String::new();
        writeln!(out, "AMD64 phase timers (total={:.2} ms):", ms(total_ns)).unwrap();
        writeln!(
            out,
            "  aot:      {:9.2} ms ({:5.2}%) calls={}",
            ms(self.aot_ns),
            pct(self.aot_ns),
            self.aot_calls
        )
        .unwrap();
        writeln!(
            out,
            "  interp:   {:9.2} ms ({:5.2}%) calls={} retired={}",
            ms(self.interp_ns),
            pct(self.interp_ns),
            self.interp_calls,
            self.interp_retired
        )
        .unwrap();
        writeln!(
            out,
            "  fallback: {:9.2} ms ({:5.2}%) calls={}",
            ms(self.fallback_ns),
            pct(self.fallback_ns),
            self.fallback_calls
        )
        .unwrap();
        writeln!(
            out,
            "  api:      {:9.2} ms ({:5.2}%) calls={}",
            ms(self.api_ns),
            pct(self.api_ns),
            self.api_calls
        )
        .unwrap();
        writeln!(
            out,
            "  present:  {:9.2} ms ({:5.2}%) calls={}",
            ms(self.present_ns),
            pct(self.present_ns),
            self.presents
        )
        .unwrap();
        writeln!(
            out,
            "  sched:    {:9.2} ms ({:5.2}%) calls={}",
            ms(self.sched_ns),
            pct(self.sched_ns),
            self.sched_calls
        )
        .unwrap();
        writeln!(
            out,
            "  other:    {:9.2} ms ({:5.2}%)",
            ms(other),
            pct(other)
        )
        .unwrap();
        let mut apis: Vec<(&str, u64, u64)> = self
            .api_by_rip
            .values()
            .map(|(c, ns, name)| (&**name, *c, *ns))
            .collect();
        apis.sort_unstable_by_key(|&(_, _, ns)| std::cmp::Reverse(ns));
        writeln!(out, "  top APIs by time:").unwrap();
        for (name, c, ns) in apis.iter().take(15) {
            writeln!(
                out,
                "    {:9.2} ms ({:5.2}%) {:10} calls  {name}",
                ms(*ns),
                pct(*ns),
                c
            )
            .unwrap();
        }
        apis.sort_unstable_by_key(|&(_, c, _)| std::cmp::Reverse(c));
        writeln!(out, "  top APIs by count:").unwrap();
        for (name, c, ns) in apis.iter().take(10) {
            writeln!(
                out,
                "    {:10} calls {:9.2} ms ({:5.2}%)  {name}",
                c,
                ms(*ns),
                pct(*ns)
            )
            .unwrap();
        }
        out
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Returned(u64),
    Exited(u32),
    Budget,
    HostCallback(u64),
}
impl Process64 {
    pub fn load(path: &Path, dll_only: bool) -> Result<Self, String> {
        let path = path.canonicalize().map_err(|e| e.to_string())?;
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let pe = Pe64::parse(&bytes)?;
        if pe.is_dll != dll_only {
            return Err("DLL startup requires --dll; EXE startup does not accept --dll".into());
        }
        let reserve = pe
            .stack_reserve
            .max(PAGE)
            .checked_add(PAGE - 1)
            .ok_or("stack reserve overflow")?
            / PAGE
            * PAGE;
        if reserve > 64 * 1024 * 1024 {
            return Err("AMD64 stack exceeds 64 MiB".into());
        }
        let rsp = STACK + reserve - 160 + 8; // Shadow space and up to sixteen stack/register arguments.
        let mut memory = Memory::default();
        memory.map(STACK, reserve, READ | WRITE)?;
        memory.reserve_runtime(RETURN, PAGE)?;
        memory.reserve_runtime(HOST_CALLBACK_BASE, HOST_CALLBACK_SIZE)?;
        let display = path
            .file_name()
            .ok_or("missing EXE name")?
            .to_string_lossy();
        let mut runtime = Runtime64::new(
            &mut memory,
            pe.image_base,
            STACK,
            reserve,
            &format!("\"C:\\{display}\""),
        )?;
        runtime.install_gateways(Default::default());
        let fs = crate::fs::GuestFs::new(path.parent().ok_or("missing game directory")?)
            .map_err(|e| e.to_string())?;
        let mut loaded = Modules::default();
        let main_base = loaded.load_with_bytes(
            &path,
            bytes,
            true,
            &fs,
            &mut memory,
            &mut runtime,
            (0, None),
        )?;
        runtime.set_main_base(&mut memory, main_base)?;
        let mut calls = VecDeque::new();
        let mut modules = Vec::new();
        let mut notifications = Vec::new();
        // Every module's TLS data exists before any callback/entry executes.
        let images = std::mem::take(&mut loaded.pending);
        for image in &images {
            let tls = image.pe.tls(&memory, image.base)?;
            runtime.install_delays(
                &mut memory,
                image.base,
                &image.pe.delay_imports(&image.bytes)?,
            )?;
            if let Some(tls) = tls {
                runtime.initialize_tls(&mut memory, &tls)?;
            }
        }
        for image in &images {
            modules.push((image.name.clone(), image.base));
            let mut callbacks = Vec::new();
            if let Some(tls) = image.pe.tls(&memory, image.base)? {
                for target in tls.callbacks {
                    callbacks.push(target);
                    calls.push_back(Call {
                        name: format!("{} TLS attach", image.name),
                        target,
                        base: image.base,
                        notify: true,
                        require_true: false,
                        reason: 1,
                        parameter: 0,
                    });
                }
            }
            if image.pe.entry_rva != 0 {
                calls.push_back(Call {
                    name: format!("{} entry", image.name),
                    target: image.base + image.pe.entry_rva as u64,
                    base: image.base,
                    notify: !image.main || dll_only,
                    require_true: !image.main || dll_only,
                    reason: 1,
                    parameter: 0,
                });
            } else if image.main && !dll_only {
                return Err("AMD64 executable has no entry point".into());
            }
            notifications.push((
                image.name.clone(),
                image.base,
                callbacks,
                if image.main && !dll_only || image.pe.entry_rva == 0 {
                    0
                } else {
                    image.base + image.pe.entry_rva as u64
                },
            ));
        }
        let current = calls.pop_front().unwrap_or(Call {
            name: "no DLL entry".into(),
            target: RETURN,
            base: pe.image_base,
            notify: false,
            require_true: false,
            reason: 1,
            parameter: 0,
        });
        runtime.set_filesystem(fs);
        runtime.prepare_user_profile()?;
        runtime.enable_scheduler();
        let shared_blocks = Arc::new(SharedBlockCache::new());
        let jit_from_env = std::env::var("WIRE_JIT").as_deref() == Ok("1");
        let mut wire_ir =
            super::wire_ir::X64WireEngine::with_shared_blocks(Arc::clone(&shared_blocks));
        let shared_jit = if jit_from_env && wire_ir.set_jit_enabled(true) {
            Some(Arc::new(SharedJitCache::with_flat_guest_base(
                X64_FLAT_GUEST_BASE,
            )))
        } else {
            None
        };
        let mut process = Self {
            memory,
            cpu: Cpu64::new(current.target, rsp),
            runtime,
            modules,
            stages: Vec::new(),
            calls,
            current,
            rsp,
            contexts: BTreeMap::new(),
            notifications,
            loader_owner: None,
            exit_code: None,
            quantum_start: 0,
            terminated: None,
            scheduling: false,
            callbacks: Vec::new(),
            loader: loaded,
            host_fp: false,
            aot: None,
            shared_blocks,
            shared_jit,
            wire_ir,
            multicore_vcpus: false,
            active_multicore: None,
            phase_timers: PhaseTimers::from_env(),
            interp_profile: InterpProfile::from_env(),
            host_return_pc: RETURN,
            host_call_owner: None,
            host_call_depth: 0,
            host_call_frames: Vec::with_capacity(32),
            host_callbacks: Vec::new(),
            next_host_callback: HOST_CALLBACK_BASE,
            free_host_callbacks: Vec::new(),
        };
        process.begin()?;
        Ok(process)
    }
    /// Enable compatible host ARM64 FP execution (with FPCR.AH when supported,
    /// mandatory MIN/MAX/CVTT fixes, and automatic APFloat fallback on unmasked #XM).
    pub fn enable_host_fp(&mut self, enabled: bool) {
        if self.host_fp != enabled {
            if let Some(jc) = self.shared_jit.as_ref() {
                jc.invalidate_all();
            }
            if let Some(mc) = self.active_multicore.as_ref() {
                mc.fast_fp.store(enabled, Ordering::Release);
            }
        }
        self.host_fp = enabled;
        self.wire_ir.set_fast_fp(enabled);
    }
    /// Load an optional precompiled `wire-ir` AOT `.dylib` for hybrid execution.
    pub fn enable_aot_dylib(&mut self, path: &Path) -> Result<(), String> {
        self.aot = Some(super::aot::AotRuntime::load(path)?);
        Ok(())
    }
    pub fn aot_stats(&self) -> Option<super::aot::AotStats> {
        self.aot.as_ref().map(|a| a.stats)
    }
    /// Enable or disable the native dynamic recompiler (JIT) when supported by the host.
    /// Returns true if JIT is active after this call.
    pub fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        let active = self.wire_ir.set_jit_enabled(enabled);
        if active {
            if self.shared_jit.is_none() {
                let jc = Arc::new(SharedJitCache::with_flat_guest_base(X64_FLAT_GUEST_BASE));
                for (guest_pc, entry) in self.shared_blocks.all_hle_entries() {
                    jc.install_bcl_hle_stub(
                        guest_pc,
                        entry.pack(),
                        Arc::clone(self.shared_blocks.hle_stats()),
                        bcl_hle_jit_trampoline,
                    );
                }
                self.shared_jit = Some(jc);
            }
        } else {
            self.shared_jit = None;
        }
        active
    }
    /// Register a standard `.NET BCL` native HLE shim at guest code address `addr`.
    pub fn register_bcl_hle(&self, addr: u64, entry: crate::ir::bcl_hle::BclHleEntry) {
        self.wire_ir.register_bcl_hle(addr, entry);
        if addr != 0 {
            if let Some(jc) = self.shared_jit.as_ref() {
                jc.install_bcl_hle_stub(
                    addr,
                    entry.pack(),
                    Arc::clone(self.shared_blocks.hle_stats()),
                    bcl_hle_jit_trampoline,
                );
            }
        }
    }
    /// Shared cooperative safepoint registry unified across cooperative and 1:1 OS vCPU modes.
    pub fn safepoints(&self) -> Arc<SafepointRegistry> {
        if let Some(mc) = self.active_multicore.as_ref() {
            Arc::clone(&mc.safepoints)
        } else {
            self.runtime.safepoints()
        }
    }
    /// Main thread (TID 1) safepoint handle.
    pub fn main_safepoint(&self) -> Arc<VcpuSafepoint> {
        self.safepoints()
            .get(1)
            .expect("main Win64 thread safepoint is always registered")
    }
    /// Shared `WireIR` lifted block cache shared across all vCPU workers.
    pub fn shared_blocks(&self) -> Arc<SharedBlockCache> {
        Arc::clone(&self.shared_blocks)
    }
    /// Shared ARM64 JIT code cache when JIT is enabled (`None` on No-JIT / iOS).
    pub fn shared_jit(&self) -> Option<Arc<SharedJitCache>> {
        self.shared_jit.as_ref().map(Arc::clone)
    }
    /// Borrow the unified lock-free `FlatArena` backing guest addresses inside `[guest_base, guest_end)`.
    pub fn flat_arena(&self) -> Option<Arc<FlatArena>> {
        if let Some(mc) = self.active_multicore.as_ref() {
            mc.flat.as_ref().map(Arc::clone)
        } else {
            self.memory.flat_arena().cloned()
        }
    }
    /// Opt in to 1:1 OS vCPU execution (`std::thread::Builder`) for Win32 `CreateThread`
    /// and host-spawned vCPU workers sharing `FlatArena`, `RwLock<Memory>`,
    /// `SharedBlockCache`, `SharedJitCache`, and `SafepointRegistry`.
    pub fn enable_multicore_vcpus(&mut self) {
        self.multicore_vcpus = true;
    }
    /// Whether 1:1 OS vCPU multicore execution is currently enabled.
    pub fn multicore_vcpus_enabled(&self) -> bool {
        self.multicore_vcpus
    }
    /// Read guest memory safely whether a multicore vCPU session is active or idle.
    pub fn read_shared_guest(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        if let Some(mc) = self.active_multicore.as_ref() {
            if let Some(flat) = mc.flat.as_ref() {
                if addr >= flat.guest_base()
                    && addr
                        .checked_add(out.len() as u64)
                        .is_some_and(|end| end <= flat.guest_end())
                    && flat.read_bytes(addr, out).is_ok()
                {
                    return Ok(());
                }
            }
            let mem = mc.memory.write().unwrap_or_else(|e| e.into_inner());
            mem.0.read(addr, out)
        } else {
            self.memory.read(addr, out)
        }
    }
    /// Write guest memory safely whether a multicore vCPU session is active or idle.
    pub fn write_shared_guest(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        if let Some(mc) = self.active_multicore.as_ref() {
            if let Some(flat) = mc.flat.as_ref() {
                if addr >= flat.guest_base()
                    && addr
                        .checked_add(data.len() as u64)
                        .is_some_and(|end| end <= flat.guest_end())
                    && flat.write_bytes(addr, data).is_ok()
                {
                    return Ok(());
                }
            }
            let mut mem = mc.memory.write().unwrap_or_else(|e| e.into_inner());
            let res = mem.0.write(addr, data);
            mc.sync_mem_epochs(&mem.0);
            res
        } else {
            self.memory.write(addr, data)
        }
    }
    /// Snapshot of a paused/suspended OS vCPU worker's `Cpu64` registers (`None` if not paused).
    pub fn vcpu_context(&self, tid: u64) -> Option<Cpu64> {
        let mc = self.active_multicore.as_ref()?;
        mc.paused_cpus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&tid)
            .cloned()
    }
    /// Total standard `.NET BCL` HLE invocations satisfied directly in native Rust.
    pub fn hle_hits(&self) -> u64 {
        self.wire_ir.hle_hits()
    }
    /// Total standard `.NET BCL` HLE invocations that fell back to real guest code.
    pub fn hle_fallbacks(&self) -> u64 {
        self.wire_ir.hle_fallbacks()
    }
    pub fn jit_stats(&self) -> Option<JitStats> {
        let jc = self.wire_ir.jit_cache_stats()?;
        let ws = self.wire_ir.stats();
        Some(JitStats {
            blocks_compiled: jc.blocks_compiled,
            blocks_invalidated: jc.blocks_invalidated,
            calls: jc.entries,
            chained_calls: 0,
            retired: ws.retired,
            patched_links: jc.patched_links,
            faults: ws.faults,
            tlb_misses: 0,
            compile_failures: jc.blocks_failed,
        })
    }
    pub fn jit_fail_histogram(&self) -> Option<String> {
        None
    }
    pub fn phase_timers_report(&self, total: std::time::Duration) -> Option<String> {
        self.phase_timers
            .as_ref()
            .map(|t| t.format_report(total.as_nanos() as u64))
    }
    pub fn interp_profile_report(&self) -> Option<String> {
        self.interp_profile.as_ref().map(|p| p.format_report())
    }
    fn begin(&mut self) -> Result<(), String> {
        self.stages
            .push((self.current.name.clone(), self.current.target));
        let retired = self.cpu.retired;
        let work = self.cpu.work;
        let mxcsr = self.cpu.mxcsr;
        let fpu = self.cpu.fpu;
        let avx_cpuid = self.cpu.avx_cpuid;
        self.cpu = Cpu64::new(self.current.target, self.rsp);
        self.cpu.retired = retired;
        self.cpu.work = work;
        self.cpu.mxcsr = mxcsr;
        self.cpu.fpu = fpu;
        self.cpu.avx_cpuid = avx_cpuid;
        self.cpu.gs_base = self.runtime.teb();
        self.memory.write_int(self.rsp, 8, RETURN)?;
        if self.current.notify {
            self.cpu.regs[1] = self.current.base;
            self.cpu.regs[2] = self.current.reason as u64;
            self.cpu.regs[8] = 0;
            self.loader_owner = Some(self.runtime.active_thread());
        } else {
            self.cpu.regs[1] = self.current.parameter;
            if self.loader_owner == Some(self.runtime.active_thread()) {
                self.loader_owner = None;
            }
        }
        if self.current.target == RETURN {
            self.cpu.regs[0] = 1;
        }
        Ok(())
    }
    /// Observe original guest Mono entries without replacing their VM or ABI.
    /// Disabled by default. Bounded samples perturb timing, not permissions.
    pub fn enable_mono_trace(&mut self) -> Result<(), String> {
        if self.loader.mono_trace.is_none() {
            let mut trace = mono_trace::MonoTrace::default();
            for (name, exports) in &self.loader.exports {
                trace.register(name, exports)?;
            }
            self.loader.mono_trace = Some(trace);
        }
        Ok(())
    }
    pub fn mono_trace_tsv(&self) -> Option<String> {
        self.loader.mono_trace.as_ref().map(|trace| trace.tsv())
    }
    pub fn phase(&self) -> &str {
        &self.current.name
    }
    fn thread_notifications(&self, reason: u32) -> VecDeque<Call> {
        let mut calls = VecDeque::new();
        let mut images: Vec<_> = self.notifications.iter().collect();
        if reason == 3 {
            images.reverse();
        }
        for (name, base, callbacks, entry) in images {
            for &target in callbacks {
                calls.push_back(Call {
                    name: format!("{name} TLS thread {reason}"),
                    target,
                    base: *base,
                    notify: true,
                    require_true: false,
                    reason,
                    parameter: 0,
                });
            }
            if *entry != 0 {
                calls.push_back(Call {
                    name: format!("{name} thread {reason}"),
                    target: *entry,
                    base: *base,
                    notify: true,
                    require_true: false,
                    reason,
                    parameter: 0,
                });
            }
        }
        calls
    }
    fn accept_threads(&mut self) -> Result<(), String> {
        for spawn in self.runtime.take_threads() {
            let current = Call {
                name: format!("thread {} entry", spawn.id),
                target: spawn.cpu.rip,
                base: 0,
                notify: false,
                require_true: false,
                reason: 0,
                parameter: spawn.parameter,
            };
            let rsp = spawn.cpu.regs[4];
            // begin() will set the callback arguments and return frame when first scheduled.
            self.contexts.insert(
                spawn.id,
                Context {
                    cpu: spawn.cpu,
                    current,
                    calls: VecDeque::new(),
                    rsp,
                    exit_code: None,
                    started: false,
                    callbacks: Vec::new(),
                },
            );
        }
        Ok(())
    }
    #[inline]
    fn is_waiting_for_host_unwind(
        &self,
        tid: u64,
        rip: u64,
        exit_code: Option<u32>,
        calls_empty: bool,
    ) -> bool {
        if rip == RETURN {
            tid == 1 && exit_code.is_none() && calls_empty && self.host_return_pc != RETURN
        } else if is_nested_host_return(rip) {
            rip != self.host_return_pc || self.host_call_owner != Some(tid)
        } else {
            false
        }
    }
    #[inline]
    fn context_blocked_by_host_or_loader(&self, tid: u64, context: &Context) -> bool {
        let loader_blocked = (context.current.notify
            || !context.started
            || context
                .callbacks
                .iter()
                .any(|frame| frame.loader_parent.is_some()))
            && self.loader_owner.is_some_and(|owner| owner != tid);
        loader_blocked
            || self.is_waiting_for_host_unwind(
                tid,
                context.cpu.rip,
                context.exit_code,
                context.calls.is_empty(),
            )
    }
    fn schedule(&mut self, finished: bool, budget: u64) -> Result<(), String> {
        self.accept_threads()?;
        let id = self.runtime.active_thread();
        let retired = self.cpu.retired;
        let priority_owner = (self.host_call_depth >= 2)
            .then_some(self.host_call_owner)
            .flatten();
        // Fast path: when staying on the current thread, avoid cloning Cpu64/String
        // and round-tripping through `self.contexts` (called every 10k instructions).
        if !finished && !self.scheduling {
            let mut next_other = None;
            if let Some(owner) = priority_owner {
                if owner != id {
                    if let Some(context) = self.contexts.get(&owner) {
                        if !self.context_blocked_by_host_or_loader(owner, context)
                            && self.runtime.thread_runnable(owner, &self.memory)?
                        {
                            next_other = Some(owner);
                        }
                    }
                }
            }
            if next_other.is_none() {
                for (&cand, context) in self
                    .contexts
                    .range((id + 1)..)
                    .chain(self.contexts.range(..id))
                {
                    if self.context_blocked_by_host_or_loader(cand, context) {
                        continue;
                    }
                    if self.runtime.thread_runnable(cand, &self.memory)? {
                        next_other = Some(cand);
                        break;
                    }
                }
            }
            if let Some(next) = next_other {
                self.contexts.insert(
                    id,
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
                let context = self.contexts.remove(&next).unwrap();
                self.runtime.activate_thread(next);
                let work = self.cpu.work;
                self.cpu = context.cpu;
                self.cpu.retired = retired;
                self.cpu.work = work;
                self.current = context.current;
                self.calls = context.calls;
                self.rsp = context.rsp;
                self.exit_code = context.exit_code;
                self.callbacks = context.callbacks;
                if !context.started {
                    let mut calls = self.thread_notifications(2);
                    calls.push_back(self.current.clone());
                    self.current = calls.pop_front().unwrap();
                    self.calls = calls;
                    self.begin()?;
                }
                self.quantum_start = work;
                self.scheduling = false;
                return Ok(());
            }
            let current_blocked = ((self.current.notify
                || self
                    .callbacks
                    .iter()
                    .any(|frame| frame.loader_parent.is_some()))
                && self.loader_owner.is_some_and(|owner| owner != id))
                || self.is_waiting_for_host_unwind(
                    id,
                    self.cpu.rip,
                    self.exit_code,
                    self.calls.is_empty(),
                );
            if !current_blocked && self.runtime.thread_runnable(id, &self.memory)? {
                self.quantum_start = self.cpu.work;
                return Ok(());
            }
            self.contexts.insert(
                id,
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
        self.scheduling = true;
        loop {
            // Stable round robin, with priority wakeup for the active nested host-call owner.
            let mut ids: Vec<_> = Vec::with_capacity(self.contexts.len());
            if let Some(owner) = priority_owner {
                if self.contexts.contains_key(&owner) {
                    ids.push(owner);
                }
            }
            for cand in self
                .contexts
                .range((id + 1)..)
                .map(|(&id, _)| id)
                .chain(self.contexts.range(..=id).map(|(&id, _)| id))
            {
                if Some(cand) != priority_owner {
                    ids.push(cand);
                }
            }
            for next in ids {
                if self.context_blocked_by_host_or_loader(next, &self.contexts[&next]) {
                    continue;
                }
                if !self.runtime.thread_runnable(next, &self.memory)? {
                    continue;
                }
                let context = self.contexts.remove(&next).unwrap();
                self.runtime.activate_thread(next);
                let work = self.cpu.work;
                self.cpu = context.cpu;
                self.cpu.retired = retired;
                self.cpu.work = work;
                self.current = context.current;
                self.calls = context.calls;
                self.rsp = context.rsp;
                self.exit_code = context.exit_code;
                self.callbacks = context.callbacks;
                // New contexts have no return frame yet. Their RIP is the user entry,
                // while current may be a TLS/DllMain notification preceding it.
                if !context.started {
                    let mut calls = self.thread_notifications(2);
                    calls.push_back(self.current.clone());
                    self.current = calls.pop_front().unwrap();
                    self.calls = calls;
                    self.begin()?;
                }
                self.quantum_start = work;
                self.scheduling = false;
                return Ok(());
            }
            if let Some(delay) = self.runtime.idle_delay() {
                if self.cpu.work >= budget {
                    return Ok(());
                }
                std::thread::sleep(delay);
                self.cpu.work += 1;
            } else {
                return Err("AMD64 guest deadlock: no runnable thread or timed wait".into());
            }
        }
    }
    fn exit_thread(&mut self, code: u32, budget: u64) -> Result<(), String> {
        // ExitThread does not return through a native callback's suspended API frame.
        for frame in std::mem::take(&mut self.callbacks) {
            self.runtime
                .release_callback_buffers(&mut self.memory, &frame.release)?;
        }
        self.exit_code = Some(code);
        self.calls = self
            .runtime
            .fls_destructors(&mut self.memory)?
            .into_iter()
            .map(|(target, parameter)| Call {
                name: "thread FLS destructor".into(),
                target,
                base: 0,
                notify: false,
                require_true: false,
                reason: 0,
                parameter,
            })
            .collect();
        self.calls.extend(self.thread_notifications(3));
        if let Some(call) = self.calls.pop_front() {
            self.current = call;
            self.begin()?;
        } else {
            self.runtime.finish_thread(&mut self.memory, code)?;
            if self.contexts.is_empty() {
                self.terminated = Some(code);
            } else {
                self.schedule(true, budget)?;
            }
        }
        Ok(())
    }
    fn begin_callback(&mut self) -> Result<(), String> {
        let frame = self.callbacks.last_mut().ok_or("missing callback frame")?;
        let call = frame.calls.pop_front().ok_or("missing callback call")?;
        let rsp = (frame.parent.regs[4]
            .checked_sub(48)
            .ok_or("callback stack underflow")?
            & !15)
            + 8;
        self.memory.check(rsp, 40, WRITE)?;
        self.memory.write_int(rsp, 8, CALLBACK_RETURN)?;
        let retired = self.cpu.retired;
        let work = self.cpu.work;
        self.cpu = frame.parent.clone();
        self.cpu.retired = retired;
        self.cpu.work = work;
        self.cpu.rip = call.target;
        self.cpu.regs[4] = rsp;
        for (reg, value) in [1, 2, 8, 9].into_iter().zip(call.args) {
            self.cpu.regs[reg] = value;
        }
        if let Some(label) = &call.label {
            self.stages.push((label.clone(), call.target));
        }
        frame.active = Some(call);
        Ok(())
    }
    fn load_module(
        &mut self,
        path: &str,
        search: (u64, Option<String>),
        dll: String,
        function: String,
        args: Vec<u64>,
    ) -> Result<(), String> {
        if self.callbacks.len() >= 32 {
            return Err("AMD64 native callback nesting capacity exceeded".into());
        }
        let rsp = (self.cpu.regs[4]
            .checked_sub(48)
            .ok_or("callback stack underflow")?
            & !15)
            + 8;
        self.memory.check(rsp, 40, WRITE)?;
        let fs = self.runtime.filesystem()?;
        let path = fs
            .resolve(path)
            .map_err(|error| format!("AMD64 DLL path error {error}: {path}"))?;
        let base = match self.loader.load(
            &path,
            false,
            &fs,
            &mut self.memory,
            &mut self.runtime,
            (search.0, search.1.as_deref()),
        ) {
            Ok(b) => b,
            Err(e) if e.starts_with("AMD64 DLL path error") => {
                self.runtime.set_error(&mut self.memory, 126)?;
                self.cpu.regs[0] = 0;
                self.runtime.complete_call(&dll, &function, &args, 0);
                return Ok(());
            }
            Err(e) if e == "invalid AMD64 image runtime function table" => {
                self.runtime.set_error(&mut self.memory, 193)?;
                self.cpu.regs[0] = 0;
                self.runtime.complete_call(&dll, &function, &args, 0);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let images = std::mem::take(&mut self.loader.pending);
        for image in &images {
            self.runtime.install_delays(
                &mut self.memory,
                image.base,
                &image.pe.delay_imports(&image.bytes)?,
            )?;
            if let Some(tls) = image.pe.tls(&self.memory, image.base)? {
                self.runtime.initialize_tls(&mut self.memory, &tls)?;
            }
        }
        let mut calls = VecDeque::new();
        for image in images {
            self.modules.push((image.name.clone(), image.base));
            let callbacks = image
                .pe
                .tls(&self.memory, image.base)?
                .map(|tls| tls.callbacks)
                .unwrap_or_default();
            for &target in &callbacks {
                calls.push_back(CallbackCall {
                    target,
                    args: [image.base, 1, 0, 0],
                    require_true: false,
                    label: Some(format!("{} dynamic TLS attach", image.name)),
                });
            }
            let entry = if image.pe.entry_rva == 0 {
                0
            } else {
                image.base + image.pe.entry_rva as u64
            };
            if entry != 0 {
                calls.push_back(CallbackCall {
                    target: entry,
                    args: [image.base, 1, 0, 0],
                    require_true: true,
                    label: Some(format!("{} dynamic entry", image.name)),
                });
            }
            self.notifications
                .push((image.name, image.base, callbacks, entry));
        }
        self.cpu.regs[0] = base;
        if calls.is_empty() {
            self.runtime.complete_call(&dll, &function, &args, base);
        } else {
            let owner = self.loader_owner.replace(self.runtime.active_thread());
            self.callbacks.push(CallbackFrame {
                parent: self.cpu.clone(),
                calls,
                active: None,
                release: Vec::new(),
                stop_on_false: false,
                return_boolean: false,
                window_call: None,
                loader_parent: Some(owner),
                load: Some((dll, function, args, base)),
                lookup: None,
                exception: None,
            });
            self.begin_callback()?;
        }
        Ok(())
    }
    pub fn run(&mut self, budget: u64) -> Result<Outcome, String> {
        if self.multicore_vcpus || self.active_multicore.is_some() {
            return self.run_multicore(budget);
        }
        let mut host_fp: Option<crate::simd::host::HostFpScope> = None;
        let res = self.run_inner(budget, &mut host_fp);
        if let Some(scope) = host_fp.take() {
            scope.exit(&mut self.cpu.mxcsr);
        }
        res
    }
    fn run_inner(
        &mut self,
        budget: u64,
        host_fp: &mut Option<crate::simd::host::HostFpScope>,
    ) -> Result<Outcome, String> {
        // The caller may have suspended the active context between slices.
        // Within this cooperative loop only a native gateway can change its
        // suspension state; ordinary guest instructions cannot do so.
        if self.cpu.work < budget && !self.scheduling && self.runtime.active_suspended() {
            if let Some(scope) = host_fp.take() {
                scope.exit(&mut self.cpu.mxcsr);
            }
            self.schedule(false, budget)?;
        }
        while self.cpu.work < budget {
            if let Some(code) = self.terminated {
                return Ok(Outcome::Exited(code));
            }
            if self.scheduling {
                if let Some(scope) = host_fp.take() {
                    scope.exit(&mut self.cpu.mxcsr);
                }
                self.schedule(false, budget)?;
                if self.scheduling {
                    return Ok(Outcome::Budget);
                }
                continue;
            }
            if self.cpu.rip >= HOST_CALLBACK_BASE && self.cpu.rip < HOST_CALLBACK_END {
                let off = self.cpu.rip - HOST_CALLBACK_BASE;
                if (off & (HOST_CALLBACK_STRIDE - 1)) == 0
                    && self
                        .host_callbacks
                        .get((off / HOST_CALLBACK_STRIDE) as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    return Ok(Outcome::HostCallback(self.cpu.rip));
                }
                return Err(format!(
                    "call to unregistered host callback stub {:#x}",
                    self.cpu.rip
                ));
            }
            if self.cpu.rip == CALLBACK_RETURN {
                if let Some(scope) = host_fp.take() {
                    scope.exit(&mut self.cpu.mxcsr);
                }
                if self
                    .callbacks
                    .last()
                    .is_some_and(|frame| frame.exception.is_some())
                {
                    self.resume_exception()?;
                    continue;
                }
                let frame = self.callbacks.last().ok_or("unexpected callback return")?;
                if frame.active.as_ref().is_some_and(|call| call.require_true)
                    && self.cpu.regs[0] as u32 == 0
                {
                    return Err(format!("{} DLL_PROCESS_ATTACH returned FALSE; dynamic load rollback is not implemented",
                        frame.active.as_ref().and_then(|call| call.label.as_deref()).unwrap_or("AMD64 dynamic DLL")));
                }
                let mut window_value = None;
                if let Some(call) = self.callbacks.last_mut().unwrap().window_call.as_mut() {
                    match self
                        .runtime
                        .window_resume(&mut self.memory, call, self.cpu.regs[0])?
                    {
                        super::runtime::WindowStep::Next(target, args) => {
                            self.callbacks
                                .last_mut()
                                .unwrap()
                                .calls
                                .push_front(CallbackCall {
                                    target,
                                    args,
                                    require_true: false,
                                    label: None,
                                });
                            self.begin_callback()?;
                            continue;
                        }
                        super::runtime::WindowStep::Returned(value) => window_value = Some(value),
                    }
                }
                let frame = self.callbacks.last().unwrap();
                if !frame.calls.is_empty() && !(frame.stop_on_false && self.cpu.regs[0] as u32 == 0)
                {
                    self.begin_callback()?;
                } else {
                    let lookup_value = if let Some((dll, base, args)) = &frame.lookup {
                        let value = self.runtime.finish_function_lookup(
                            &mut self.memory,
                            self.cpu.regs[0],
                            *base,
                            args[0],
                            args[1],
                        )?;
                        self.runtime
                            .complete_call(dll, "RtlLookupFunctionEntry", args, value);
                        Some(value)
                    } else if window_value.is_some() {
                        window_value
                    } else {
                        frame
                            .return_boolean
                            .then_some((self.cpu.regs[0] as u32 != 0) as u64)
                    };
                    let frame = self.callbacks.pop().unwrap();
                    if let Some(owner) = frame.loader_parent {
                        self.loader_owner = owner;
                    }
                    if let Some((dll, function, args, base)) = frame.load {
                        self.runtime.complete_call(&dll, &function, &args, base);
                    }
                    self.runtime
                        .release_callback_buffers(&mut self.memory, &frame.release)?;
                    let retired = self.cpu.retired;
                    let work = self.cpu.work;
                    self.cpu = frame.parent;
                    if let Some(value) = lookup_value {
                        self.cpu.regs[0] = value;
                    }
                    self.cpu.retired = retired;
                    self.cpu.work = work;
                }
                continue;
            }
            if is_nested_host_return(self.cpu.rip) {
                if self.cpu.rip == self.host_return_pc
                    && self.host_call_owner == Some(self.runtime.active_thread())
                {
                    return Ok(Outcome::Returned(self.cpu.regs[0]));
                }
                // An outer nested host call completed while a deeper nested host call is
                // active on the native host stack; park this thread until it unwinds.
                if let Some(scope) = host_fp.take() {
                    scope.exit(&mut self.cpu.mxcsr);
                }
                self.schedule(false, budget)?;
                continue;
            }
            if self.cpu.rip == RETURN {
                if self.runtime.active_thread() == 1
                    && self.exit_code.is_none()
                    && self.calls.is_empty()
                    && self.host_return_pc != RETURN
                {
                    // Outer depth-1 host call completed on thread 1 while a nested host call
                    // is still active on another thread; park thread 1 until it unwinds.
                    if let Some(scope) = host_fp.take() {
                        scope.exit(&mut self.cpu.mxcsr);
                    }
                    self.schedule(false, budget)?;
                    continue;
                }
                if self.current.require_true && self.cpu.regs[0] as u32 == 0 {
                    return Err(format!(
                        "{} DLL_PROCESS_ATTACH returned FALSE",
                        self.phase()
                    ));
                }
                if let Some(call) = self.calls.pop_front() {
                    self.current = call;
                    self.begin()?;
                    continue;
                }
                if self.runtime.active_thread() != 1 || self.exit_code.is_some() {
                    if let Some(code) = self.exit_code {
                        self.runtime.finish_thread(&mut self.memory, code)?;
                        if self.loader_owner == Some(self.runtime.active_thread()) {
                            self.loader_owner = None;
                        }
                        if self.contexts.is_empty() {
                            self.terminated = Some(code);
                        } else {
                            self.schedule(true, budget)?;
                        }
                    } else {
                        self.exit_thread(self.cpu.regs[0] as u32, budget)?;
                    }
                    continue;
                }
                return Ok(Outcome::Returned(self.cpu.regs[0]));
            }
            let is_hot = self.runtime.is_hot_gateway(self.cpu.rip);
            let gateway = if is_hot {
                None
            } else {
                self.runtime.gateways.binding(&self.cpu.rip)
            };
            let native_call = is_hot || gateway.is_some();
            if is_hot {
                let api_rip = self.cpu.rip;
                let t_api = self.phase_timers.as_ref().map(|_| Instant::now());
                let control = self
                    .runtime
                    .dispatch_hot_rip(&mut self.cpu, &mut self.memory)
                    .map_err(|error| {
                        if let Some(b) = self.runtime.gateways.binding(&api_rip) {
                            self.runtime.inventory_failure(&b.dll, &b.original_function);
                            format!("{}: {error}", b.export)
                        } else {
                            error
                        }
                    })?;
                if let (Some(timers), Some(t0)) = (self.phase_timers.as_mut(), t_api) {
                    let name = self
                        .runtime
                        .gateways
                        .binding_ref(api_rip)
                        .map_or("", |b| &*b.export);
                    timers.record_api(api_rip, name, t0.elapsed().as_nanos() as u64);
                }
                self.cpu.work += 1;
                match control {
                    Control::Returned => {
                        self.accept_threads()?;
                        if self.host_call_depth >= 2 {
                            if let Some(owner) = self.host_call_owner {
                                if owner != self.runtime.active_thread()
                                    && self
                                        .contexts
                                        .get(&owner)
                                        .is_some_and(|ctx| !self.context_blocked_by_host_or_loader(owner, ctx))
                                    && self.runtime.thread_runnable(owner, &self.memory)?
                                {
                                    if let Some(scope) = host_fp.take() {
                                        scope.exit(&mut self.cpu.mxcsr);
                                    }
                                    self.schedule(false, budget)?;
                                }
                            }
                        }
                    }
                    Control::Yielded | Control::Blocked => {
                        if let Some(scope) = host_fp.take() {
                            scope.exit(&mut self.cpu.mxcsr);
                        }
                        self.schedule(false, budget)?;
                    }
                    _ => unreachable!("hot gateway returned non-scalar control"),
                }
            } else if let Some(binding) = gateway {
                if let Some(scope) = host_fp.take() {
                    scope.exit(&mut self.cpu.mxcsr);
                }
                if !binding.valid {
                    return Err("invalid AMD64 gateway".into());
                }
                let (dll, function) = (&*binding.dll, &*binding.original_function);
                let name = &binding.export;
                let api_rip = self.cpu.rip;
                let t_api = self.phase_timers.as_ref().map(|_| Instant::now());
                let control = self
                    .runtime
                    .dispatch_bound(&binding, &mut self.cpu, &mut self.memory)
                    .map_err(|error| {
                        self.runtime.inventory_failure(dll, function);
                        format!("{name}: {error}")
                    })?;
                if let (Some(timers), Some(t0)) = (self.phase_timers.as_mut(), t_api) {
                    timers.record_api(api_rip, name, t0.elapsed().as_nanos() as u64);
                }
                self.cpu.work += 1;
                match control {
                    Control::Returned => {
                        self.accept_threads()?;
                        if self.host_call_depth >= 2 {
                            if let Some(owner) = self.host_call_owner {
                                if owner != self.runtime.active_thread()
                                    && self
                                        .contexts
                                        .get(&owner)
                                        .is_some_and(|ctx| !self.context_blocked_by_host_or_loader(owner, ctx))
                                    && self.runtime.thread_runnable(owner, &self.memory)?
                                {
                                    self.schedule(false, budget)?;
                                }
                            }
                        }
                    }
                    Control::Yielded | Control::Blocked => {
                        self.schedule(false, budget)?;
                    }
                    Control::SwitchThread(dll) => {
                        self.accept_threads()?;
                        let active = self.runtime.active_thread();
                        let mut switched = false;
                        for (&id, context) in &self.contexts {
                            if id == active || self.context_blocked_by_host_or_loader(id, context) {
                                continue;
                            }
                            if self.runtime.thread_runnable(id, &self.memory)? {
                                switched = true;
                                break;
                            }
                        }
                        self.cpu.regs[0] = switched as u64;
                        self.runtime
                            .complete_call(&dll, "SwitchToThread", &[], switched as u64);
                        if switched {
                            self.schedule(false, budget)?;
                        }
                    }
                    Control::ThreadExited(code) => {
                        self.exit_thread(code, budget)?;
                    }
                    Control::ThreadContext {
                        dll,
                        args,
                        thread,
                        flags,
                    } => {
                        self.accept_threads()?;
                        let context = self
                            .contexts
                            .get(&thread)
                            .ok_or("suspended guest thread has no CPU context")?;
                        let data = super::runtime::exception::capture(&context.cpu);
                        // Only requested groups are written; home slots and
                        // unrequested components keep the caller's bytes.
                        for (bit, ranges) in [
                            (1, &[(56, 58), (66, 72), (152, 160), (248, 256)][..]),
                            (2, &[(120, 152), (160, 248)][..]),
                            (4, &[(58, 66)][..]),
                            (8, &[(52, 56), (256, 768)][..]),
                            (16, &[(72, 120)][..]),
                        ] {
                            if flags & bit != 0 {
                                for &(start, end) in ranges {
                                    self.memory
                                        .write(args[1] + start as u64, &data[start..end])?;
                                }
                            }
                        }
                        self.runtime
                            .complete_call(&dll, "GetThreadContext", &args, 1);
                    }
                    Control::LoadModule {
                        path,
                        search,
                        dll,
                        function,
                        args,
                    } => {
                        self.load_module(&path, search, dll, function, args)?;
                    }
                    Control::FunctionLookup {
                        dll,
                        target,
                        context,
                        base,
                        args,
                    } => {
                        if self.callbacks.len() >= 32 {
                            return Err("AMD64 native callback nesting capacity exceeded".into());
                        }
                        self.callbacks.push(CallbackFrame {
                            parent: self.cpu.clone(),
                            calls: VecDeque::from([CallbackCall {
                                target,
                                args: [args[0], context, 0, 0],
                                require_true: false,
                                label: None,
                            }]),
                            active: None,
                            release: Vec::new(),
                            stop_on_false: false,
                            return_boolean: false,
                            window_call: None,
                            loader_parent: None,
                            load: None,
                            lookup: Some((dll, base, args)),
                            exception: None,
                        });
                        self.begin_callback()?;
                    }
                    Control::Callbacks {
                        calls,
                        release,
                        stop_on_false,
                        return_boolean,
                        window_call,
                    } => {
                        if calls.is_empty() {
                            self.runtime
                                .release_callback_buffers(&mut self.memory, &release)?;
                        } else {
                            if self.callbacks.len() >= 32 {
                                return Err(
                                    "AMD64 native callback nesting capacity exceeded".into()
                                );
                            }
                            self.callbacks.push(CallbackFrame {
                                parent: self.cpu.clone(),
                                calls: calls
                                    .into_iter()
                                    .map(|(target, args)| CallbackCall {
                                        target,
                                        args,
                                        require_true: false,
                                        label: None,
                                    })
                                    .collect(),
                                active: None,
                                release,
                                stop_on_false,
                                return_boolean,
                                window_call,
                                loader_parent: None,
                                load: None,
                                lookup: None,
                                exception: None,
                            });
                            self.begin_callback()?;
                        }
                    }
                    Control::Raise { dll, args, caller } => {
                        self.raise_exception(dll, args, *caller)?
                    }
                    Control::Unwind { dll, args } => self.unwind_exception(dll, args)?,
                    Control::Exited(code) => return Ok(Outcome::Exited(code)),
                }
            } else if is_sentinel_pc(self.cpu.rip) {
                return Err(format!(
                    "unexpected AMD64 sentinel PC {:#x} (host_return_pc={:#x})",
                    self.cpu.rip, self.host_return_pc
                ));
            } else {
                // Guest instructions cannot mutate host thread metadata or
                // dispatch an API. Keep the outer scheduler/callback machinery
                // outside this tight loop, with the same budget/UI/quantum
                // boundaries. Register segments also reject every interior
                // gateway/sentinel before skipping these per-step checks.
                let pin_owner = self.host_call_depth >= 2
                    && self.host_call_owner == Some(self.runtime.active_thread());
                let mut until = budget;
                if !self.contexts.is_empty() && !pin_owner {
                    until = until.min(self.quantum_start.saturating_add(10000));
                }
                if self.host_fp && host_fp.is_none() {
                    *host_fp = Some(crate::simd::host::HostFpScope::enter(self.cpu.mxcsr));
                }
                let loop_result: Result<(), String> = (|| {
                    if let Some(trace) = self.loader.mono_trace.as_mut() {
                        loop {
                            trace.record(&self.cpu, &self.memory, self.runtime.active_thread());
                            if !self.cpu.step_cached_guarded(
                                &mut self.memory,
                                until.saturating_sub(self.cpu.work).max(1),
                                |start, end| {
                                    !trace.has_entry(start, end)
                                        && !self.runtime.gateways.has_entry(start, end)
                                        && !is_sentinel_range(start, end)
                                },
                            )? {
                                self.cpu.step_fallback(&mut self.memory)?;
                            }
                            if self.cpu.work >= until
                                || is_sentinel_pc(self.cpu.rip)
                                || self.runtime.gateways.contains_key(&self.cpu.rip)
                                || trace.contains(self.cpu.rip)
                            {
                                break;
                            }
                        }
                    } else if let Some(aot) = self.aot.as_mut() {
                        if let Some(timers) = self.phase_timers.as_mut() {
                            let mut tick = timers.aot_calls.wrapping_add(timers.interp_calls);
                            loop {
                                let remaining = until.saturating_sub(self.cpu.work).max(1);
                                let sample = (tick & 127) == 0;
                                tick = tick.wrapping_add(1);
                                let t0 = sample.then(Instant::now);
                                match aot.try_execute(&mut self.cpu, &mut self.memory, remaining) {
                                    Some(true) => {
                                        if let Some(t0) = t0 {
                                            timers.aot_ns += (t0.elapsed().as_nanos() as u64) * 128;
                                        }
                                        timers.aot_calls += 1;
                                        let tf = sample.then(Instant::now);
                                        let r0 = self.cpu.retired;
                                        self.cpu.step_fallback(&mut self.memory)?;
                                        if let Some(tf) = tf {
                                            timers.fallback_ns +=
                                                (tf.elapsed().as_nanos() as u64) * 128;
                                        }
                                        timers.fallback_calls += 1;
                                        timers.interp_retired +=
                                            self.cpu.retired.saturating_sub(r0);
                                    }
                                    Some(false) => {
                                        if let Some(t0) = t0 {
                                            timers.aot_ns += (t0.elapsed().as_nanos() as u64) * 128;
                                        }
                                        timers.aot_calls += 1;
                                    }
                                    None => {
                                        let r0 = self.cpu.retired;
                                        if !self.cpu.step_cached_guarded(
                                            &mut self.memory,
                                            remaining,
                                            |start, end| {
                                                !self.runtime.gateways.has_entry(start, end)
                                                    && !is_sentinel_range(start, end)
                                            },
                                        )? {
                                            self.cpu.step_fallback(&mut self.memory)?;
                                        }
                                        if let Some(t0) = t0 {
                                            timers.interp_ns +=
                                                (t0.elapsed().as_nanos() as u64) * 128;
                                        }
                                        timers.interp_calls += 1;
                                        timers.interp_retired +=
                                            self.cpu.retired.saturating_sub(r0);
                                    }
                                }
                                if self.cpu.work >= until
                                    || is_sentinel_pc(self.cpu.rip)
                                    || self.runtime.gateways.contains_key(&self.cpu.rip)
                                {
                                    break;
                                }
                            }
                        } else {
                            let prof = self.interp_profile.as_mut();
                            if let Some(prof) = prof {
                                loop {
                                    let remaining = until.saturating_sub(self.cpu.work).max(1);
                                    match aot.try_execute(
                                        &mut self.cpu,
                                        &mut self.memory,
                                        remaining,
                                    ) {
                                        Some(true) => self.cpu.step_fallback(&mut self.memory)?,
                                        Some(false) => {}
                                        None => {
                                            let rip0 = self.cpu.rip;
                                            let r0 = self.cpu.retired;
                                            if !self.cpu.step_cached_guarded(
                                                &mut self.memory,
                                                remaining,
                                                |start, end| {
                                                    !self.runtime.gateways.has_entry(start, end)
                                                        && !is_sentinel_range(start, end)
                                                },
                                            )? {
                                                self.cpu.step_fallback(&mut self.memory)?;
                                            }
                                            prof.sample(rip0, self.cpu.retired.saturating_sub(r0));
                                        }
                                    }
                                    if self.cpu.work >= until
                                        || is_sentinel_pc(self.cpu.rip)
                                        || self.runtime.gateways.contains_key(&self.cpu.rip)
                                    {
                                        break;
                                    }
                                }
                            } else {
                                loop {
                                    let remaining = until.saturating_sub(self.cpu.work).max(1);
                                    match aot.try_execute(
                                        &mut self.cpu,
                                        &mut self.memory,
                                        remaining,
                                    ) {
                                        Some(true) => self.cpu.step_fallback(&mut self.memory)?,
                                        Some(false) => {}
                                        None => loop {
                                            let rem = until.saturating_sub(self.cpu.work).max(1);
                                            if !self.cpu.step_cached_guarded(
                                                &mut self.memory,
                                                rem,
                                                |start, end| {
                                                    !self.runtime.gateways.has_entry(start, end)
                                                        && !is_sentinel_range(start, end)
                                                },
                                            )? {
                                                self.cpu.step_fallback(&mut self.memory)?;
                                            }
                                            if self.cpu.work >= until
                                                || is_sentinel_pc(self.cpu.rip)
                                                || self.runtime.gateways.contains_key(&self.cpu.rip)
                                                || aot.may_contain(self.cpu.rip)
                                            {
                                                break;
                                            }
                                        },
                                    }
                                    if self.cpu.work >= until
                                        || is_sentinel_pc(self.cpu.rip)
                                        || self.runtime.gateways.contains_key(&self.cpu.rip)
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    } else {
                        let sentinel_floor = self
                            .runtime
                            .gateways
                            .first_addr()
                            .min(RETURN)
                            .min(HOST_CALLBACK_BASE);
                        let loop_until = until.max(self.cpu.work.saturating_add(1));
                        let gw = &self.runtime.gateways;
                        loop {
                            let rem = loop_until.saturating_sub(self.cpu.work).max(1);
                            match self.wire_ir.try_execute(
                                &mut self.cpu,
                                &mut self.memory,
                                rem,
                                sentinel_floor,
                                |pc| {
                                    pc >= sentinel_floor
                                        && (is_sentinel_pc(pc) || gw.contains_key(&pc))
                                },
                            ) {
                                Some(true) | None => self.cpu.step_fallback(&mut self.memory)?,
                                Some(false) => {}
                            }
                            if self.cpu.work >= loop_until
                                || (self.cpu.rip >= sentinel_floor
                                    && (is_sentinel_pc(self.cpu.rip)
                                        || gw.contains_key(&self.cpu.rip)))
                            {
                                break;
                            }
                        }
                    }
                    Ok(())
                })();
                loop_result?;
            }
            let pin_owner = self.host_call_depth >= 2
                && self.host_call_owner == Some(self.runtime.active_thread());
            if !self.scheduling
                && ((native_call && self.runtime.active_suspended())
                    || (!pin_owner
                        && self.cpu.work - self.quantum_start >= 10000
                        && !self.contexts.is_empty()))
            {
                if let Some(scope) = host_fp.take() {
                    scope.exit(&mut self.cpu.mxcsr);
                }
                let t_sched = self.phase_timers.as_ref().map(|_| Instant::now());
                self.schedule(false, budget)?;
                if let (Some(timers), Some(t0)) = (self.phase_timers.as_mut(), t_sched) {
                    timers.sched_ns += t0.elapsed().as_nanos() as u64;
                    timers.sched_calls += 1;
                }
            }
        }
        Ok(Outcome::Budget)
    }

    // -----------------------------------------------------------------------
    // 1:1 OS vCPU Multicore Execution Engine (Win64X64)
    // -----------------------------------------------------------------------

    fn ensure_multicore_state(&mut self) -> Arc<MulticoreState> {
        if let Some(mc) = self.active_multicore.as_ref() {
            return Arc::clone(mc);
        }
        let flat = self.memory.flat_arena().cloned();
        let mem_epoch = self.memory.aot_epoch();
        let code_epoch = self.memory.jit_code_epoch();
        let safepoints = self.runtime.safepoints();
        let sync_cv = self.runtime.sync_condvar();
        let moved_mem = std::mem::take(&mut self.memory);
        let moved_rt = std::mem::replace(&mut self.runtime, Runtime64::empty_placeholder());
        let mc = Arc::new(MulticoreState {
            flat,
            memory: Arc::new(RwLock::new(SendMemory(moved_mem))),
            runtime: Mutex::new(SendRuntime(moved_rt)),
            shared_blocks: Arc::clone(&self.shared_blocks),
            shared_jit: self.shared_jit.as_ref().map(Arc::clone),
            safepoints,
            sync_cv,
            atomic_op_lock: Mutex::new(()),
            atomic_bloom: std::array::from_fn(|_| AtomicU64::new(0)),
            mem_epoch: AtomicU64::new(mem_epoch),
            code_epoch: AtomicU64::new(code_epoch),
            paused_cpus: Mutex::new(HashMap::new()),
            workers: Mutex::new(HashMap::new()),
            terminated: Mutex::new(self.terminated),
            shutdown: Arc::new(AtomicBool::new(false)),
            first_error: Mutex::new(None),
            fast_fp: AtomicBool::new(self.host_fp),
            notifications: self.notifications.clone(),
        });
        self.active_multicore = Some(Arc::clone(&mc));
        mc
    }

    fn restore_multicore_state_if_idle(&mut self) {
        let can_restore = self.active_multicore.as_ref().is_some_and(|mc| {
            mc.workers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        });
        if can_restore {
            if let Some(mc) = self.active_multicore.take() {
                self.terminated = *mc.terminated.lock().unwrap_or_else(|e| e.into_inner());
                {
                    let mut mem_guard = mc.memory.write().unwrap_or_else(|e| e.into_inner());
                    std::mem::swap(&mut self.memory, &mut mem_guard.0);
                }
                {
                    let mut rt_guard = mc.runtime.lock().unwrap_or_else(|e| e.into_inner());
                    std::mem::swap(&mut self.runtime, &mut rt_guard.0);
                }
            }
        }
    }

    /// Spawn a dedicated 1:1 OS vCPU thread starting at `entry` with Win64 `RCX = parameter`.
    /// Returns the assigned guest thread ID (`tid`), registered in `self.safepoints()`.
    pub fn spawn_vcpu_thread(&mut self, entry: u64, parameter: u64) -> Result<u64, String> {
        self.spawn_vcpu_thread_inner(entry, parameter, false)
    }

    /// Spawn a dedicated 1:1 OS vCPU thread in the suspended state (`CREATE_SUSPENDED`).
    /// Resume via `self.safepoints().resume_suspended_thread(tid)` or Win32 `ResumeThread`.
    pub fn spawn_vcpu_thread_suspended(
        &mut self,
        entry: u64,
        parameter: u64,
    ) -> Result<u64, String> {
        self.spawn_vcpu_thread_inner(entry, parameter, true)
    }

    fn spawn_vcpu_thread_inner(
        &mut self,
        entry: u64,
        parameter: u64,
        suspended: bool,
    ) -> Result<u64, String> {
        self.multicore_vcpus = true;
        let mc = self.ensure_multicore_state();
        let spawn = {
            let mut rt = mc.runtime.lock().unwrap_or_else(|e| e.into_inner());
            let mut mem = mc.memory.write().unwrap_or_else(|e| e.into_inner());
            let (_, spawn) = rt
                .0
                .spawn_host_thread(&mut mem.0, entry, parameter, suspended)?;
            mc.sync_mem_epochs(&mem.0);
            spawn
        };
        let tid = spawn.id;
        spawn_pending_workers(&mc, vec![spawn])?;
        Ok(tid)
    }

    /// Join a single spawned 1:1 OS vCPU worker thread by guest `tid`, returning its exit code.
    /// Restores `self.memory` and `self.runtime` once the last worker has been joined.
    pub fn join_vcpu_thread(&mut self, tid: u64) -> Result<u32, String> {
        let Some(mc) = self.active_multicore.as_ref().map(Arc::clone) else {
            return Err(format!("no active multicore vCPU session for tid {tid}"));
        };
        let handle = {
            let mut workers = mc.workers.lock().unwrap_or_else(|e| e.into_inner());
            workers
                .remove(&tid)
                .ok_or_else(|| format!("unknown or already joined Win64 vCPU tid {tid}"))?
        };
        let res = match handle.join() {
            Ok(inner) => inner,
            Err(_) => Err(format!("Win64 OS vCPU worker tid {tid} panicked")),
        };
        self.restore_multicore_state_if_idle();
        res
    }

    /// Join all remaining spawned 1:1 OS vCPU workers cleanly and restore `self.memory`/`self.runtime`.
    pub fn join_all_vcpu_threads(&mut self) -> Result<Vec<(u64, u32)>, String> {
        let Some(mc) = self.active_multicore.as_ref().map(Arc::clone) else {
            return Ok(Vec::new());
        };
        let drained: Vec<(u64, std::thread::JoinHandle<Result<u32, String>>)> = {
            let mut workers = mc.workers.lock().unwrap_or_else(|e| e.into_inner());
            workers.drain().collect()
        };
        let mut results = Vec::with_capacity(drained.len());
        let mut first_err: Option<String> = None;
        for (tid, handle) in drained {
            match handle.join() {
                Ok(Ok(code)) => results.push((tid, code)),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(format!("Win64 OS vCPU worker tid {tid} panicked"));
                    }
                }
            }
        }
        self.restore_multicore_state_if_idle();
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(results)
    }

    /// Signal shutdown, wake all suspended/blocked OS vCPU threads, join them cleanly, and
    /// restore `self.memory` and `self.runtime`. Guaranteed zero hangs and zero leaked threads.
    pub fn shutdown_multicore_vcpus(&mut self) {
        let Some(mc) = self.active_multicore.take() else {
            return;
        };
        mc.shutdown.store(true, Ordering::Release);
        mc.safepoints.notify_all();
        mc.sync_cv.notify_all();
        loop {
            let drained: Vec<std::thread::JoinHandle<Result<u32, String>>> = {
                let mut workers = mc.workers.lock().unwrap_or_else(|e| e.into_inner());
                workers.drain().map(|(_, h)| h).collect()
            };
            if drained.is_empty() {
                break;
            }
            for h in drained {
                let _ = h.join();
            }
        }
        self.terminated = *mc.terminated.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut mem_guard = mc.memory.write().unwrap_or_else(|e| e.into_inner());
            std::mem::swap(&mut self.memory, &mut mem_guard.0);
        }
        {
            let mut rt_guard = mc.runtime.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::swap(&mut self.runtime, &mut rt_guard.0);
        }
    }

    fn run_multicore(&mut self, budget: u64) -> Result<Outcome, String> {
        let mc = self.ensure_multicore_state();
        mc.fast_fp.store(self.host_fp, Ordering::Release);
        let sp = mc
            .safepoints
            .get(1)
            .expect("main Win64 thread safepoint is always registered");
        let main_cfg = MainVcpuConfig {
            host_return_pc: self.host_return_pc,
            host_call_owner: self.host_call_owner,
            host_callbacks: &self.host_callbacks,
        };
        let mut cpu = self.cpu.clone();
        let mut current = self.current.clone();
        let mut calls = std::mem::take(&mut self.calls);
        let mut callbacks = std::mem::take(&mut self.callbacks);
        let mut rsp = self.rsp;
        let mut exit_code = self.exit_code;

        let loop_res = run_vcpu_loop(
            &mc,
            1,
            &sp,
            &mut cpu,
            &mut current,
            &mut calls,
            &mut callbacks,
            &mut rsp,
            &mut exit_code,
            budget,
            Some(&main_cfg),
        );

        self.cpu = cpu;
        self.current = current;
        self.calls = calls;
        self.callbacks = callbacks;
        self.rsp = rsp;
        self.exit_code = exit_code;

        let outcome = match loop_res {
            Ok(VcpuLoopOutcome::Returned(val)) => {
                // Ensure all spawned workers are shut down and joined before returning `self.memory`.
                self.shutdown_multicore_vcpus();
                if let Some(err) = mc.first_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    return Err(err);
                }
                Ok(Outcome::Returned(val))
            }
            Ok(VcpuLoopOutcome::Exited(code)) | Ok(VcpuLoopOutcome::ThreadFinished(code)) => {
                self.terminated = Some(code);
                self.shutdown_multicore_vcpus();
                if let Some(err) = mc.first_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    return Err(err);
                }
                Ok(Outcome::Exited(code))
            }
            Ok(VcpuLoopOutcome::Budget) => {
                self.restore_multicore_state_if_idle();
                Ok(Outcome::Budget)
            }
            Ok(VcpuLoopOutcome::HostCallback(pc)) => {
                self.restore_multicore_state_if_idle();
                Ok(Outcome::HostCallback(pc))
            }
            Ok(VcpuLoopOutcome::Shutdown) => {
                let code = (*mc.terminated.lock().unwrap_or_else(|e| e.into_inner())).unwrap_or(0);
                self.terminated = Some(code);
                self.shutdown_multicore_vcpus();
                if let Some(err) = mc.first_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    return Err(err);
                }
                Ok(Outcome::Exited(code))
            }
            Err(err) => {
                self.shutdown_multicore_vcpus();
                Err(err)
            }
        };
        outcome
    }
}

struct SendMemory(Memory);
// SAFETY: `Memory` uniquely owns its sparse pages, TLBs, and translation caches;
// its `Flat` pages reference `Arc<FlatArena>` (`Send + Sync`). All accesses to
// `SendMemory.0` in multicore mode go strictly through `RwLock::write()` so no
// two threads ever touch `Memory`'s internal `Cell`/`RefCell` fields concurrently.
// Lock-free concurrent guest memory access runs directly on `Arc<FlatArena>`.
unsafe impl Send for SendMemory {}
unsafe impl Sync for SendMemory {}

struct SendRuntime(Runtime64);
// SAFETY: `Runtime64` is exclusively owned inside `Mutex<SendRuntime>`; none of its
// internal `Rc<RefCell<_>>` directory cursors escape `Runtime64` or are accessed
// concurrently without holding the `Mutex`.
unsafe impl Send for SendRuntime {}

struct MulticoreState {
    flat: Option<Arc<FlatArena>>,
    memory: Arc<RwLock<SendMemory>>,
    runtime: Mutex<SendRuntime>,
    shared_blocks: Arc<SharedBlockCache>,
    shared_jit: Option<Arc<SharedJitCache>>,
    safepoints: Arc<SafepointRegistry>,
    sync_cv: Arc<Condvar>,
    atomic_op_lock: Mutex<()>,
    atomic_bloom: [AtomicU64; 64],
    mem_epoch: AtomicU64,
    code_epoch: AtomicU64,
    paused_cpus: Mutex<HashMap<u64, Cpu64>>,
    workers: Mutex<HashMap<u64, std::thread::JoinHandle<Result<u32, String>>>>,
    terminated: Mutex<Option<u32>>,
    shutdown: Arc<AtomicBool>,
    first_error: Mutex<Option<String>>,
    fast_fp: AtomicBool,
    notifications: Vec<(String, u64, Vec<u64>, u64)>,
}

impl MulticoreState {
    #[inline]
    fn flat_ptrs(&self) -> (*mut u8, *const u8, u64) {
        match self.flat.as_ref() {
            Some(arena) => arena.flat_arena_ptrs(),
            None => (std::ptr::null_mut(), std::ptr::null(), 0),
        }
    }

    #[inline]
    fn flat_guest_base(&self) -> u64 {
        self.flat.as_ref().map_or(0, |a| a.guest_base())
    }

    #[inline]
    fn flat_contains(&self, page_base: u64) -> bool {
        self.flat.as_ref().is_some_and(|a| a.contains_addr(page_base))
    }

    #[inline]
    fn sync_mem_epochs(&self, mem: &Memory) {
        let me = mem.aot_epoch();
        if self.mem_epoch.load(Ordering::Relaxed) != me {
            self.mem_epoch.store(me, Ordering::Release);
        }
        let ce = mem.jit_code_epoch();
        if self.code_epoch.load(Ordering::Relaxed) != ce {
            self.code_epoch.store(ce, Ordering::Release);
            self.shared_blocks.invalidate_all();
            if let Some(jc) = self.shared_jit.as_ref() {
                jc.invalidate_all();
            }
            for word in &self.atomic_bloom {
                word.store(0, Ordering::Release);
            }
        }
    }

    #[inline]
    fn mark_atomic_pc(&self, pc: u64) {
        let h = ((pc ^ (pc >> 12)) as usize) & 4095;
        self.atomic_bloom[h >> 6].fetch_or(1u64 << (h & 63), Ordering::Release);
    }

    #[inline(always)]
    fn may_be_atomic(&self, pc: u64) -> bool {
        let h = ((pc ^ (pc >> 12)) as usize) & 4095;
        (self.atomic_bloom[h >> 6].load(Ordering::Relaxed) & (1u64 << (h & 63))) != 0
    }

    fn record_error(&self, err: String) {
        let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
    }
}

struct MainVcpuConfig<'a> {
    host_return_pc: u64,
    host_call_owner: Option<u64>,
    host_callbacks: &'a [bool],
}

enum VcpuLoopOutcome {
    Returned(u64),
    ThreadFinished(u32),
    Exited(u32),
    Budget,
    HostCallback(u64),
    Shutdown,
}

const MC_PAGE_MASK: u64 = !(PAGE - 1);
const MC_TLB_MASK: usize = TLB_ENTRIES - 1;
const MC_L1_SIZE: usize = 8192;
const MC_L1_MASK: usize = MC_L1_SIZE - 1;
const MC_L1_INVALID_RIP: u64 = u64::MAX;

#[inline]
fn mc_tlb_index(addr: u64) -> usize {
    ((addr >> 12) as usize) & MC_TLB_MASK
}

#[inline]
fn mc_l1_index(rip: u64) -> usize {
    ((rip ^ (rip >> 13)) as usize) & MC_L1_MASK
}

#[inline]
fn cpu_to_safepoint_regs(cpu: &Cpu64) -> [u64; 32] {
    let mut snap = [0u64; 32];
    snap[..16].copy_from_slice(&cpu.regs);
    snap[16] = cpu.rip;
    snap[17] = cpu.rflags;
    snap[18] = cpu.gs_base;
    snap[31] = cpu.regs[4];
    snap
}

#[inline]
fn mc_block_has_atomic(ir: &IrBlock) -> bool {
    ir.ops.iter().any(|op| {
        matches!(
            op,
            WireOp::AtomicRmw { .. } | WireOp::AtomicCas { .. } | WireOp::StoreExclusive { .. }
        )
    })
}

#[inline]
fn mc_pack_canonical_nzcv(rflags: u64) -> u32 {
    let n = ((rflags >> 7) & 1) as u32;
    let z = ((rflags >> 6) & 1) as u32;
    let c = (((rflags & 1) ^ 1) & 1) as u32;
    let v = ((rflags >> 11) & 1) as u32;
    (n << 31) | (z << 30) | (c << 29) | (v << 28)
}

#[inline]
fn mc_sync_in_ir(cpu: &Cpu64, ir: &mut IrCpuState) {
    ir.gpr[..16].copy_from_slice(&cpu.regs);
    ir.gpr[X64_LF_OP as usize] = 0;
    ir.gpr[X64_LF_A as usize] = 0;
    ir.gpr[X64_LF_B as usize] = 0;
    ir.gpr[X64_LF_RES as usize] = 0;
    ir.zero_reg = 0;
    ir.tpidr_el0 = cpu.gs_base;
    ir.pc = cpu.rip;
    ir.nzcv = mc_pack_canonical_nzcv(cpu.rflags);
    ir.retired = 0;
}

#[inline]
fn mc_sync_xmm_in_ir(cpu: &Cpu64, ir: &mut IrCpuState) {
    for (dst, src) in ir.vec[..16].iter_mut().zip(cpu.xmm.iter()) {
        *dst = u128::from_le_bytes(*src);
    }
}

#[inline]
fn mc_sync_out_ir(ir: &IrCpuState, cpu: &mut Cpu64, xmm_synced: bool) {
    cpu.regs.copy_from_slice(&ir.gpr[..16]);
    if xmm_synced {
        for (dst, src) in cpu.xmm.iter_mut().zip(ir.vec[..16].iter()) {
            *dst = src.to_le_bytes();
        }
    }
    let lf_op = ir.gpr[X64_LF_OP as usize];
    if lf_op != 0 {
        materialize_x64_flags(
            cpu,
            lf_op,
            ir.gpr[X64_LF_A as usize],
            ir.gpr[X64_LF_B as usize],
            ir.gpr[X64_LF_RES as usize],
        );
    }
    cpu.rip = ir.pc;
    cpu.retired += ir.retired;
    cpu.work += ir.retired;
}

#[inline]
fn mc_sync_in_jit(cpu: &Cpu64, frame: &mut JitCpuFrame) {
    frame.gpr[..16].copy_from_slice(&cpu.regs);
    frame.gpr[X64_LF_OP as usize] = 0;
    frame.gpr[X64_LF_A as usize] = 0;
    frame.gpr[X64_LF_B as usize] = 0;
    frame.gpr[X64_LF_RES as usize] = 0;
    frame.tpidr_el0 = cpu.gs_base;
    frame.pc = cpu.rip;
    frame.nzcv = mc_pack_canonical_nzcv(cpu.rflags);
    frame.retired = 0;
}

#[inline]
fn mc_sync_xmm_in_jit(cpu: &Cpu64, frame: &mut JitCpuFrame) {
    for (dst, src) in frame.vec[..16].iter_mut().zip(cpu.xmm.iter()) {
        *dst = u128::from_le_bytes(*src);
    }
}

#[inline]
fn mc_sync_out_jit(frame: &JitCpuFrame, cpu: &mut Cpu64, xmm_synced: bool) {
    cpu.regs.copy_from_slice(&frame.gpr[..16]);
    if xmm_synced {
        for (dst, src) in cpu.xmm.iter_mut().zip(frame.vec[..16].iter()) {
            *dst = src.to_le_bytes();
        }
    }
    let lf_op = frame.gpr[X64_LF_OP as usize];
    if lf_op != 0 {
        materialize_x64_flags(
            cpu,
            lf_op,
            frame.gpr[X64_LF_A as usize],
            frame.gpr[X64_LF_B as usize],
            frame.gpr[X64_LF_RES as usize],
        );
    }
    cpu.rip = frame.pc;
    cpu.retired += frame.retired;
    cpu.work += frame.retired;
}

struct McL1Entry {
    rip: u64,
    has_atomic: bool,
    block: Option<Arc<CachedBlock>>,
}

struct VcpuLocalExec {
    ir_cpu: IrCpuState,
    jit_frame: JitCpuFrame,
    scratch: LiftScratch,
    l1: Box<[McL1Entry; MC_L1_SIZE]>,
    jit_tlb: Box<[JitTlbSlot; TLB_ENTRIES]>,
    lift_failed: HashSet<u64, FxBuildHasher>,
    jit_failed: HashSet<u64, FxBuildHasher>,
    cold_hits: HashMap<u64, u16, FxBuildHasher>,
    mem_epoch: u64,
    code_epoch: u64,
    blocks_epoch: u64,
    cache_any_xmm: bool,
    jit_any_xmm: bool,
    hot_threshold: u16,
}

impl VcpuLocalExec {
    fn new(state: &MulticoreState) -> Self {
        let l1: Box<[McL1Entry; MC_L1_SIZE]> = (0..MC_L1_SIZE)
            .map(|_| McL1Entry {
                rip: MC_L1_INVALID_RIP,
                has_atomic: false,
                block: None,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("MC L1 size");
        let jit_tlb: Box<[JitTlbSlot; TLB_ENTRIES]> = vec![JitTlbSlot::default(); TLB_ENTRIES]
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("MC TLB size");
        let hot_threshold = std::env::var("WIRE_JIT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8);
        Self {
            ir_cpu: IrCpuState::new(),
            jit_frame: JitCpuFrame::zeroed(),
            scratch: LiftScratch::new(),
            l1,
            jit_tlb,
            lift_failed: HashSet::with_hasher(FxBuildHasher),
            jit_failed: HashSet::with_hasher(FxBuildHasher),
            cold_hits: HashMap::with_hasher(FxBuildHasher),
            mem_epoch: state.mem_epoch.load(Ordering::Acquire),
            code_epoch: state.code_epoch.load(Ordering::Acquire),
            blocks_epoch: state.shared_blocks.epoch(),
            cache_any_xmm: false,
            jit_any_xmm: false,
            hot_threshold,
        }
    }

    #[inline]
    fn clear_l1(&mut self) {
        for e in self.l1.iter_mut() {
            e.rip = MC_L1_INVALID_RIP;
            e.has_atomic = false;
            e.block = None;
        }
    }

    #[inline]
    fn sync_epochs(&mut self, state: &MulticoreState) {
        let me = state.mem_epoch.load(Ordering::Acquire);
        if me != self.mem_epoch {
            self.jit_tlb.fill(JitTlbSlot::default());
            self.mem_epoch = me;
        }
        let ce = state.code_epoch.load(Ordering::Acquire);
        let be = state.shared_blocks.epoch();
        if ce != self.code_epoch || be != self.blocks_epoch {
            self.clear_l1();
            self.lift_failed.clear();
            self.jit_failed.clear();
            self.cold_hits.clear();
            self.jit_tlb.fill(JitTlbSlot::default());
            self.cache_any_xmm = false;
            self.jit_any_xmm = false;
            self.code_epoch = ce;
            self.blocks_epoch = be;
        }
    }

    fn fill_l1(
        &mut self,
        state: &MulticoreState,
        rip: u64,
        is_boundary: &impl Fn(u64) -> bool,
    ) -> bool {
        if rip == MC_L1_INVALID_RIP {
            return false;
        }
        let idx = mc_l1_index(rip);
        if let Some(block) = state.shared_blocks.get_cached(rip) {
            let has_atomic = mc_block_has_atomic(&block.ir);
            if has_atomic {
                state.mark_atomic_pc(rip);
            }
            if block.touches_xmm {
                self.cache_any_xmm = true;
            }
            self.l1[idx] = McL1Entry {
                rip,
                has_atomic,
                block: Some(block),
            };
            return true;
        }
        if self.lift_failed.contains(&rip) {
            return false;
        }
        let mut buf = [0u8; 512];
        let max_len = {
            let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
            if !mem.0.aot_entry_executable(rip) {
                return false;
            }
            let page_end = (rip & MC_PAGE_MASK).checked_add(PAGE);
            let page_rem = page_end
                .map(|pe| ((pe - rip) as usize).min(512))
                .unwrap_or(512);
            if page_end.is_some_and(|pe| mem.0.aot_entry_executable(pe)) {
                if mem.0.aot_read_checked(rip, &mut buf[..512]).is_some() {
                    512
                } else if mem.0.aot_read_checked(rip, &mut buf[..page_rem]).is_some() {
                    page_rem
                } else {
                    return false;
                }
            } else if mem.0.aot_read_checked(rip, &mut buf[..page_rem]).is_some() {
                page_rem
            } else {
                return false;
            }
        };
        let fast_fp = state.fast_fp.load(Ordering::Relaxed);
        let Some(block) = lift_x64_block_with_scratch(
            rip,
            &buf[..max_len],
            is_boundary,
            &mut self.scratch,
            fast_fp,
        ) else {
            self.lift_failed.insert(rip);
            return false;
        };
        let has_atomic = mc_block_has_atomic(&block);
        if has_atomic {
            // Publish bloom bit BEFORE making block visible in `SharedBlockCache` so no
            // concurrent No-JIT thread chains into an atomic block without locking.
            state.mark_atomic_pc(rip);
        }
        let cached = state.shared_blocks.insert_cached(rip, block);
        if cached.touches_xmm {
            self.cache_any_xmm = true;
        }
        self.l1[idx] = McL1Entry {
            rip,
            has_atomic,
            block: Some(cached),
        };
        true
    }
}

#[repr(C)]
struct McJitCtx<'a> {
    state: &'a MulticoreState,
    code_epoch: u64,
    smc_hit: bool,
}

unsafe extern "C" fn mc_hle_sparse_read(
    ctx: *const c_void,
    addr: u64,
    out: *mut u8,
    len: usize,
) -> bool {
    if ctx.is_null() {
        return false;
    }
    if len == 0 {
        return true;
    }
    if out.is_null() {
        return false;
    }
    let state = &*(ctx as *const MulticoreState);
    let mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
    let dst = std::slice::from_raw_parts_mut(out, len);
    mem.0.observe(addr, dst).is_ok()
}

extern "C" fn mc_mem_read_slow(
    ctx: *mut c_void,
    addr: u64,
    width: u32,
    signed: u32,
    out: *mut u64,
) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let sz = width as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let mut buf = [0u8; 8];
    {
        let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
        if mem.0.aot_read_checked(addr, &mut buf[..sz]).is_none() {
            return 0;
        }
    }
    let val = match sz {
        1 => {
            if signed != 0 {
                (buf[0] as i8 as i64) as u64
            } else {
                buf[0] as u64
            }
        }
        2 => {
            let v = u16::from_le_bytes([buf[0], buf[1]]);
            if signed != 0 {
                (v as i16 as i64) as u64
            } else {
                v as u64
            }
        }
        4 => {
            let v = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            if signed != 0 {
                (v as i32 as i64) as u64
            } else {
                v as u64
            }
        }
        8 => u64::from_le_bytes(buf),
        _ => unreachable!(),
    };
    unsafe {
        *out = val;
    }
    1
}

extern "C" fn mc_mem_write_slow(ctx: *mut c_void, addr: u64, width: u32, val: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let sz = width as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
    if !mem.0.aot_is_noncode_writable(addr, sz) {
        return 0;
    }
    let buf = val.to_le_bytes();
    if mem.0.aot_write_checked(addr, &buf[..sz]).is_none() {
        return 0;
    }
    if mem.0.jit_code_epoch() != ctx.code_epoch {
        ctx.smc_hit = true;
    }
    ctx.state.sync_mem_epochs(&mem.0);
    1
}

extern "C" fn mc_mem_read_u128_slow(ctx: *mut c_void, addr: u64, out: *mut u128) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let mut buf = [0u8; 16];
    {
        let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
        if mem.0.aot_read_checked(addr, &mut buf).is_none() {
            return 0;
        }
    }
    unsafe {
        *out = u128::from_le_bytes(buf);
    }
    1
}

extern "C" fn mc_mem_write_u128_slow(
    ctx: *mut c_void,
    addr: u64,
    val_lo: u64,
    val_hi: u64,
) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
    if !mem.0.aot_is_noncode_writable(addr, 16) {
        return 0;
    }
    let val = (val_lo as u128) | ((val_hi as u128) << 64);
    let buf = val.to_le_bytes();
    if mem.0.aot_write_checked(addr, &buf).is_none() {
        return 0;
    }
    if mem.0.jit_code_epoch() != ctx.code_epoch {
        ctx.smc_hit = true;
    }
    ctx.state.sync_mem_epochs(&mem.0);
    1
}

extern "C" fn mc_tlb_fill_rd(ctx: *mut c_void, tlb_state: *mut c_void, addr: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let page_base = addr & MC_PAGE_MASK;
    // Only cache FlatArena pages (backed by stable `Arc<FlatArena>` mmap) in per-vCPU TLBs;
    // sparse heap pages route through `mc_mem_read_slow` under `RwLock` to prevent any UAF.
    if !ctx.state.flat_contains(page_base) {
        return 0;
    }
    let ptr = {
        let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
        mem.0.wire_tlb_page_ptr(page_base, false)
    };
    if ptr.is_null() {
        return 0;
    }
    let slots = tlb_state as *mut JitTlbSlot;
    let slot = unsafe { &mut *slots.add(mc_tlb_index(addr)) };
    let keep_wr = slot.tag_wr == page_base && slot.page_ptr == ptr;
    *slot = JitTlbSlot {
        tag_rd: page_base,
        tag_wr: if keep_wr {
            page_base
        } else {
            TLB_INVALID_TAG
        },
        page_ptr: ptr,
        _pad: 0,
    };
    1
}

extern "C" fn mc_tlb_fill_wr(ctx: *mut c_void, tlb_state: *mut c_void, addr: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut McJitCtx<'_>) };
    let page_base = addr & MC_PAGE_MASK;
    if !ctx.state.flat_contains(page_base) {
        return 0;
    }
    let ptr = {
        let mut mem = ctx.state.memory.write().unwrap_or_else(|e| e.into_inner());
        mem.0.wire_tlb_page_ptr(page_base, true)
    };
    if ptr.is_null() {
        return 0;
    }
    let slots = tlb_state as *mut JitTlbSlot;
    let slot = unsafe { &mut *slots.add(mc_tlb_index(addr)) };
    let keep_rd = slot.tag_rd == page_base && slot.page_ptr == ptr;
    *slot = JitTlbSlot {
        tag_rd: if keep_rd {
            page_base
        } else {
            TLB_INVALID_TAG
        },
        tag_wr: page_base,
        page_ptr: ptr,
        _pad: 0,
    };
    1
}

static MC_JIT_HELPERS: JitHelpers = JitHelpers {
    mem_read_slow: mc_mem_read_slow,
    mem_write_slow: mc_mem_write_slow,
    mem_read_u128_slow: mc_mem_read_u128_slow,
    mem_write_u128_slow: mc_mem_write_u128_slow,
    tlb_fill_rd: mc_tlb_fill_rd,
    tlb_fill_wr: mc_tlb_fill_wr,
};

struct MultiCoreMemBus<'a> {
    state: &'a MulticoreState,
    flat_ptrs: (*mut u8, *const u8, u64),
    flat_guest_base: u64,
    tlb: &'a mut [JitTlbSlot; TLB_ENTRIES],
    code_epoch: u64,
    smc_hit: bool,
}

impl<'a> MultiCoreMemBus<'a> {
    #[inline]
    fn new(
        state: &'a MulticoreState,
        tlb: &'a mut [JitTlbSlot; TLB_ENTRIES],
        code_epoch: u64,
    ) -> Self {
        Self {
            state,
            flat_ptrs: state.flat_ptrs(),
            flat_guest_base: state.flat_guest_base(),
            tlb,
            code_epoch,
            smc_hit: false,
        }
    }

    #[inline(always)]
    fn page_in_flat(&self, page_base: u64) -> bool {
        page_base
            .checked_sub(self.flat_guest_base)
            .is_some_and(|off| off < self.flat_ptrs.2)
    }

    #[inline]
    fn read_checked<const N: usize>(&mut self, addr: u64) -> Result<[u8; N], String> {
        let offset = (addr & 0xFFF) as usize;
        let same_page = offset <= (4096 - N);
        let page_base = addr & MC_PAGE_MASK;
        let in_flat = same_page && self.page_in_flat(page_base);
        if in_flat {
            let slot = &self.tlb[mc_tlb_index(page_base)];
            if slot.tag_rd == page_base && !slot.page_ptr.is_null() {
                return Ok(unsafe {
                    std::ptr::read_unaligned(slot.page_ptr.add(offset) as *const [u8; N])
                });
            }
        }
        let mut mem = self.state.memory.write().unwrap_or_else(|e| e.into_inner());
        if in_flat {
            let ptr = mem.0.wire_tlb_page_ptr(page_base, false);
            if !ptr.is_null() {
                let slot = &mut self.tlb[mc_tlb_index(page_base)];
                let keep_wr = slot.tag_wr == page_base && slot.page_ptr == ptr;
                *slot = JitTlbSlot {
                    tag_rd: page_base,
                    tag_wr: if keep_wr {
                        page_base
                    } else {
                        TLB_INVALID_TAG
                    },
                    page_ptr: ptr,
                    _pad: 0,
                };
                return Ok(unsafe { std::ptr::read_unaligned(ptr.add(offset) as *const [u8; N]) });
            }
        }
        let mut buf = [0u8; N];
        if mem.0.aot_read_checked(addr, &mut buf).is_some() {
            Ok(buf)
        } else {
            Err(format!("AMD64 checked read fault at {addr:#x}"))
        }
    }

    #[inline]
    fn write_checked<const N: usize>(&mut self, addr: u64, bytes: [u8; N]) -> Result<(), String> {
        let offset = (addr & 0xFFF) as usize;
        let same_page = offset <= (4096 - N);
        let page_base = addr & MC_PAGE_MASK;
        let in_flat = same_page && self.page_in_flat(page_base);
        if in_flat {
            let slot = &self.tlb[mc_tlb_index(page_base)];
            if slot.tag_wr == page_base && !slot.page_ptr.is_null() {
                unsafe {
                    std::ptr::write_unaligned(slot.page_ptr.add(offset) as *mut [u8; N], bytes);
                }
                return Ok(());
            }
        }
        let mut mem = self.state.memory.write().unwrap_or_else(|e| e.into_inner());
        if in_flat {
            let ptr = mem.0.wire_tlb_page_ptr(page_base, true);
            if !ptr.is_null() {
                let slot = &mut self.tlb[mc_tlb_index(page_base)];
                let keep_rd = slot.tag_rd == page_base && slot.page_ptr == ptr;
                *slot = JitTlbSlot {
                    tag_rd: if keep_rd {
                        page_base
                    } else {
                        TLB_INVALID_TAG
                    },
                    tag_wr: page_base,
                    page_ptr: ptr,
                    _pad: 0,
                };
                unsafe {
                    std::ptr::write_unaligned(ptr.add(offset) as *mut [u8; N], bytes);
                }
                return Ok(());
            }
        }
        if !mem.0.aot_is_noncode_writable(addr, N) {
            return Err(format!("AMD64 checked write fault/SMC at {addr:#x}"));
        }
        if mem.0.aot_write_checked(addr, &bytes).is_some() {
            if mem.0.jit_code_epoch() != self.code_epoch {
                self.smc_hit = true;
            }
            self.state.sync_mem_epochs(&mem.0);
            Ok(())
        } else {
            Err(format!("AMD64 checked write fault at {addr:#x}"))
        }
    }
}

impl IrMemBus for MultiCoreMemBus<'_> {
    #[inline]
    fn read_u8(&mut self, addr: u64) -> Result<u8, String> {
        Ok(self.read_checked::<1>(addr)?[0])
    }
    #[inline]
    fn read_u16(&mut self, addr: u64) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_checked::<2>(addr)?))
    }
    #[inline]
    fn read_u32(&mut self, addr: u64) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_checked::<4>(addr)?))
    }
    #[inline]
    fn read_u64(&mut self, addr: u64) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_checked::<8>(addr)?))
    }
    #[inline]
    fn read_u128(&mut self, addr: u64) -> Result<u128, String> {
        Ok(u128::from_le_bytes(self.read_checked::<16>(addr)?))
    }
    #[inline]
    fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), String> {
        self.write_checked::<1>(addr, [val])
    }
    #[inline]
    fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), String> {
        self.write_checked::<2>(addr, val.to_le_bytes())
    }
    #[inline]
    fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), String> {
        self.write_checked::<4>(addr, val.to_le_bytes())
    }
    #[inline]
    fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), String> {
        self.write_checked::<8>(addr, val.to_le_bytes())
    }
    #[inline]
    fn write_u128(&mut self, addr: u64, val: u128) -> Result<(), String> {
        self.write_checked::<16>(addr, val.to_le_bytes())
    }
    #[inline]
    fn smc_invalidated(&self) -> bool {
        self.smc_hit
    }
    #[inline(always)]
    fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        self.flat_ptrs
    }
    #[inline(always)]
    fn flat_guest_base(&self) -> u64 {
        self.flat_guest_base
    }
    #[inline(always)]
    fn hle_sparse_read(
        &self,
    ) -> Option<(crate::ir::bcl_hle::SparseReadFn, *const c_void)> {
        Some((
            mc_hle_sparse_read,
            (self.state as *const MulticoreState) as *const c_void,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vcpu_wire_slice(
    state: &MulticoreState,
    vcpu: &mut VcpuLocalExec,
    sp: &VcpuSafepoint,
    cpu: &mut Cpu64,
    remaining: u64,
    sentinel_floor: u64,
    is_boundary: impl Fn(u64) -> bool,
) -> Option<bool> {
    if remaining == 0
        || sp.pending_signal_relaxed() != 0
        || state.shutdown.load(Ordering::Relaxed)
        || is_boundary(cpu.rip)
    {
        return None;
    }
    vcpu.sync_epochs(state);

    let jit_cache = state
        .shared_jit
        .as_ref()
        .filter(|_| SharedJitCache::is_supported() && remaining >= 16)
        .cloned();

    let stub_range = (sentinel_floor, u64::MAX);
    let mut needs_fallback = false;
    let mut xmm_synced = false;

    if let Some(jc) = jit_cache {
        mc_sync_in_jit(cpu, &mut vcpu.jit_frame);
        let mut ir_epoch = state.shared_blocks.epoch();
        let mut skip_hle_once = false;

        while vcpu.jit_frame.retired < remaining
            && sp.pending_signal_relaxed() == 0
            && !state.shutdown.load(Ordering::Relaxed)
            && !is_boundary(vcpu.jit_frame.pc)
        {
            let prev_pc = vcpu.jit_frame.pc;
            let prev_retired = vcpu.jit_frame.retired;

            let jit_entry = if skip_hle_once {
                None
            } else if let Some(ptr) = jc.lookup_fast(prev_pc) {
                Some(ptr)
            } else if vcpu.lift_failed.contains(&prev_pc) || vcpu.jit_failed.contains(&prev_pc) {
                None
            } else {
                let idx = mc_l1_index(prev_pc);
                if prev_pc == MC_L1_INVALID_RIP || vcpu.l1[idx].rip != prev_pc {
                    let _ = vcpu.fill_l1(state, prev_pc, &is_boundary);
                }
                if vcpu.l1[idx].rip == prev_pc {
                    let has_atomic = vcpu.l1[idx].has_atomic;
                    // Compile atomic blocks immediately so all JIT threads execute hardware LSE atomics.
                    let should_compile = if has_atomic || vcpu.hot_threshold == 0 {
                        true
                    } else {
                        let cnt = vcpu.cold_hits.entry(prev_pc).or_insert(0);
                        *cnt = cnt.saturating_add(1);
                        if *cnt >= vcpu.hot_threshold {
                            vcpu.cold_hits.remove(&prev_pc);
                            true
                        } else {
                            false
                        }
                    };
                    if should_compile {
                        let cached = vcpu.l1[idx].block.as_ref().unwrap();
                        match jc.get_or_compile(&cached.ir) {
                            Some(ptr) => {
                                if cached.touches_xmm {
                                    vcpu.jit_any_xmm = true;
                                }
                                Some(ptr)
                            }
                            None => {
                                vcpu.jit_failed.insert(prev_pc);
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(entry_ptr) = jit_entry {
                if !xmm_synced && vcpu.jit_any_xmm {
                    mc_sync_xmm_in_jit(cpu, &mut vcpu.jit_frame);
                    xmm_synced = true;
                }
                let (flat_mem_base, flat_perm_base, flat_arena_size) = state.flat_ptrs();
                vcpu.jit_frame.flat_mem_base = flat_mem_base;
                vcpu.jit_frame.flat_perm_base = flat_perm_base;
                vcpu.jit_frame.flat_arena_size = flat_arena_size;
                vcpu.jit_frame.flat_guest_base = state.flat_guest_base();
                vcpu.jit_frame.hle_sparse_read = Some(mc_hle_sparse_read);
                vcpu.jit_frame.hle_sparse_ctx =
                    (state as *const MulticoreState) as *const c_void;
                let mut ctx = McJitCtx {
                    state,
                    code_epoch: vcpu.code_epoch,
                    smc_hit: false,
                };
                let tlb_ptr = vcpu.jit_tlb.as_mut_ptr();
                let exit_code = jc.run_jit_frame_custom(
                    &mut vcpu.jit_frame,
                    tlb_ptr,
                    tlb_ptr as *mut c_void,
                    &MC_JIT_HELPERS,
                    &mut ctx as *mut McJitCtx<'_> as *mut c_void,
                    entry_ptr,
                    sentinel_floor,
                    stub_range,
                    remaining,
                    Some(sp.pending_ptr()),
                );
                vcpu.jit_frame.hle_sparse_ctx = std::ptr::null();
                vcpu.sync_epochs(state);
                ir_epoch = state.shared_blocks.epoch();

                match exit_code {
                    JIT_EXIT_FAULT => {
                        needs_fallback = true;
                        break;
                    }
                    JIT_EXIT_HLE_FALLBACK => {
                        skip_hle_once = true;
                        continue;
                    }
                    JIT_EXIT_BUDGET | JIT_EXIT_SAFEPOINT => break,
                    _ => {
                        if ctx.smc_hit
                            || sp.pending_signal_relaxed() != 0
                            || state.shutdown.load(Ordering::Relaxed)
                            || is_boundary(vcpu.jit_frame.pc)
                            || vcpu.jit_frame.retired >= remaining
                            || (vcpu.jit_frame.pc == prev_pc
                                && vcpu.jit_frame.retired == prev_retired)
                        {
                            break;
                        }
                    }
                }
            } else {
                let was_hle_fallback = skip_hle_once;
                skip_hle_once = false;
                let pc = vcpu.jit_frame.pc;
                let idx = mc_l1_index(pc);
                if pc == MC_L1_INVALID_RIP || vcpu.l1[idx].rip != pc {
                    if !vcpu.fill_l1(state, pc, &is_boundary) {
                        if was_hle_fallback {
                            needs_fallback = true;
                        } else if let Some(entry) = state.shared_blocks.lookup_hle(pc) {
                            let (fmem, fperm, fsize) = state.flat_ptrs();
                            let view = FlatMemView::from_raw_with_base_and_sparse(
                                fmem as *const u8,
                                fperm,
                                fsize,
                                state.flat_guest_base(),
                                Some((
                                    mc_hle_sparse_read,
                                    (state as *const MulticoreState) as *const c_void,
                                )),
                            );
                            if let HleResult::Handled { ret_pc } = dispatch_bcl_hle(
                                entry,
                                &mut vcpu.jit_frame.gpr,
                                view,
                                Some(state.shared_blocks.hle_stats().as_ref()),
                            ) {
                                vcpu.jit_frame.retired = vcpu.jit_frame.retired.saturating_add(1);
                                vcpu.jit_frame.pc = ret_pc;
                                continue;
                            }
                        }
                        break;
                    }
                }
                let has_atomic = vcpu.l1[idx].has_atomic;
                let cached = Arc::clone(vcpu.l1[idx].block.as_ref().unwrap());
                if was_hle_fallback {
                    let _ = jc.compile_hle_fallback_target(&cached.ir);
                    if cached.touches_xmm {
                        vcpu.jit_any_xmm = true;
                    }
                }
                let block_insns = cached.ir.guest_insns.max(1) as u64;
                if vcpu.jit_frame.retired.saturating_add(block_insns) > remaining {
                    break;
                }
                vcpu.ir_cpu.gpr[..20].copy_from_slice(&vcpu.jit_frame.gpr[..20]);
                if xmm_synced {
                    vcpu.ir_cpu.vec[..16].copy_from_slice(&vcpu.jit_frame.vec[..16]);
                } else if cached.touches_xmm || vcpu.cache_any_xmm {
                    mc_sync_xmm_in_ir(cpu, &mut vcpu.ir_cpu);
                    xmm_synced = true;
                }
                vcpu.ir_cpu.zero_reg = 0;
                vcpu.ir_cpu.tpidr_el0 = vcpu.jit_frame.tpidr_el0;
                vcpu.ir_cpu.pc = vcpu.jit_frame.pc;
                vcpu.ir_cpu.nzcv = vcpu.jit_frame.nzcv;
                vcpu.ir_cpu.retired = vcpu.jit_frame.retired;

                let rem_budget = (remaining - vcpu.ir_cpu.retired).min(64);
                let mut bus = MultiCoreMemBus::new(state, &mut vcpu.jit_tlb, vcpu.code_epoch);
                let stop = if has_atomic {
                    let _ag = state
                        .atomic_op_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    exec_chain_on_bus_hle(
                        &state.shared_blocks,
                        ir_epoch,
                        &cached,
                        &mut vcpu.ir_cpu,
                        &mut bus,
                        rem_budget,
                        u64::MAX,
                        !was_hle_fallback,
                        |_| true,
                    )
                } else {
                    exec_chain_on_bus_hle(
                        &state.shared_blocks,
                        ir_epoch,
                        &cached,
                        &mut vcpu.ir_cpu,
                        &mut bus,
                        rem_budget,
                        u64::MAX,
                        !was_hle_fallback,
                        |next_pc| {
                            sp.pending_signal_relaxed() != 0
                                || state.shutdown.load(Ordering::Relaxed)
                                || is_boundary(next_pc)
                                || state.may_be_atomic(next_pc)
                                || jc.lookup_fast(next_pc).is_some()
                                || next_pc == pc
                        },
                    )
                };
                let smc_hit = bus.smc_invalidated();
                vcpu.jit_frame.gpr[..20].copy_from_slice(&vcpu.ir_cpu.gpr[..20]);
                if xmm_synced {
                    vcpu.jit_frame.vec[..16].copy_from_slice(&vcpu.ir_cpu.vec[..16]);
                }
                vcpu.jit_frame.tpidr_el0 = vcpu.ir_cpu.tpidr_el0;
                vcpu.jit_frame.pc = vcpu.ir_cpu.pc;
                vcpu.jit_frame.nzcv = vcpu.ir_cpu.nzcv;
                vcpu.jit_frame.retired = vcpu.ir_cpu.retired;
                vcpu.sync_epochs(state);
                ir_epoch = state.shared_blocks.epoch();

                match stop {
                    ChainStop::Fault(_) => {
                        needs_fallback = true;
                        break;
                    }
                    ChainStop::StopPc(_) | ChainStop::Budget(_) | ChainStop::Miss(_) => {
                        if smc_hit
                            || sp.pending_signal_relaxed() != 0
                            || state.shutdown.load(Ordering::Relaxed)
                            || is_boundary(vcpu.jit_frame.pc)
                            || vcpu.jit_frame.retired >= remaining
                            || (vcpu.jit_frame.pc == prev_pc
                                && vcpu.jit_frame.retired == prev_retired)
                        {
                            break;
                        }
                    }
                }
            }
        }

        if needs_fallback {
            mc_sync_out_jit(&vcpu.jit_frame, cpu, xmm_synced);
            return Some(true);
        }
        if vcpu.jit_frame.retired == 0 {
            return None;
        }
        mc_sync_out_jit(&vcpu.jit_frame, cpu, xmm_synced);
        return Some(false);
    }

    // Pure No-JIT (iOS App Store safe) path: zero RWX / MAP_JIT, lock-free FlatArena fast path.
    mc_sync_in_ir(cpu, &mut vcpu.ir_cpu);
    let mut ir_epoch = state.shared_blocks.epoch();
    while vcpu.ir_cpu.retired < remaining
        && sp.pending_signal_relaxed() == 0
        && !state.shutdown.load(Ordering::Relaxed)
        && !is_boundary(vcpu.ir_cpu.pc)
    {
        let prev_pc = vcpu.ir_cpu.pc;
        let prev_retired = vcpu.ir_cpu.retired;

        let idx = mc_l1_index(prev_pc);
        if prev_pc == MC_L1_INVALID_RIP || vcpu.l1[idx].rip != prev_pc {
            if !vcpu.fill_l1(state, prev_pc, &is_boundary) {
                if let Some(entry) = state.shared_blocks.lookup_hle(prev_pc) {
                    let (fmem, fperm, fsize) = state.flat_ptrs();
                    let view = FlatMemView::from_raw_with_base_and_sparse(
                        fmem as *const u8,
                        fperm,
                        fsize,
                        state.flat_guest_base(),
                        Some((
                            mc_hle_sparse_read,
                            (state as *const MulticoreState) as *const c_void,
                        )),
                    );
                    if let HleResult::Handled { ret_pc } = dispatch_bcl_hle(
                        entry,
                        &mut vcpu.ir_cpu.gpr,
                        view,
                        Some(state.shared_blocks.hle_stats().as_ref()),
                    ) {
                        vcpu.ir_cpu.retired = vcpu.ir_cpu.retired.saturating_add(1);
                        vcpu.ir_cpu.pc = ret_pc;
                        continue;
                    }
                }
                break;
            }
        }
        let has_atomic = vcpu.l1[idx].has_atomic;
        let cached = Arc::clone(vcpu.l1[idx].block.as_ref().unwrap());
        let block_insns = cached.ir.guest_insns.max(1) as u64;
        if vcpu.ir_cpu.retired.saturating_add(block_insns) > remaining {
            break;
        }
        if !xmm_synced && (cached.touches_xmm || vcpu.cache_any_xmm) {
            mc_sync_xmm_in_ir(cpu, &mut vcpu.ir_cpu);
            xmm_synced = true;
        }
        let rem_budget = remaining - vcpu.ir_cpu.retired;
        let mut bus = MultiCoreMemBus::new(state, &mut vcpu.jit_tlb, vcpu.code_epoch);
        let stop = if has_atomic {
            let _ag = state
                .atomic_op_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            exec_chain_on_bus_hle(
                &state.shared_blocks,
                ir_epoch,
                &cached,
                &mut vcpu.ir_cpu,
                &mut bus,
                rem_budget,
                u64::MAX,
                true,
                |_| true,
            )
        } else {
            exec_chain_on_bus_hle(
                &state.shared_blocks,
                ir_epoch,
                &cached,
                &mut vcpu.ir_cpu,
                &mut bus,
                rem_budget,
                u64::MAX,
                true,
                |next_pc| {
                    sp.pending_signal_relaxed() != 0
                        || state.shutdown.load(Ordering::Relaxed)
                        || is_boundary(next_pc)
                        || state.may_be_atomic(next_pc)
                },
            )
        };
        let smc_hit = bus.smc_invalidated();
        vcpu.sync_epochs(state);
        ir_epoch = state.shared_blocks.epoch();

        match stop {
            ChainStop::Fault(_) => {
                needs_fallback = true;
                break;
            }
            ChainStop::StopPc(_) | ChainStop::Budget(_) => break,
            ChainStop::Miss(_) => {
                if smc_hit || (vcpu.ir_cpu.pc == prev_pc && vcpu.ir_cpu.retired == prev_retired) {
                    break;
                }
            }
        }
    }

    if needs_fallback {
        mc_sync_out_ir(&vcpu.ir_cpu, cpu, xmm_synced);
        return Some(true);
    }
    if vcpu.ir_cpu.retired == 0 {
        return None;
    }
    mc_sync_out_ir(&vcpu.ir_cpu, cpu, xmm_synced);
    Some(false)
}

fn mc_thread_notifications(state: &MulticoreState, reason: u32) -> VecDeque<Call> {
    let mut calls = VecDeque::new();
    let mut images: Vec<_> = state.notifications.iter().collect();
    if reason == 3 {
        images.reverse();
    }
    for (name, base, callbacks, entry) in images {
        for &target in callbacks {
            calls.push_back(Call {
                name: format!("{name} TLS thread {reason}"),
                target,
                base: *base,
                notify: true,
                require_true: false,
                reason,
                parameter: 0,
            });
        }
        if *entry != 0 {
            calls.push_back(Call {
                name: format!("{name} thread {reason}"),
                target: *entry,
                base: *base,
                notify: true,
                require_true: false,
                reason,
                parameter: 0,
            });
        }
    }
    calls
}

fn mc_begin_call(
    state: &MulticoreState,
    cpu: &mut Cpu64,
    current: &Call,
    rsp: u64,
    teb: u64,
) -> Result<(), String> {
    let retired = cpu.retired;
    let work = cpu.work;
    let mxcsr = cpu.mxcsr;
    let fpu = cpu.fpu;
    let avx_cpuid = cpu.avx_cpuid;
    *cpu = Cpu64::new(current.target, rsp);
    cpu.retired = retired;
    cpu.work = work;
    cpu.mxcsr = mxcsr;
    cpu.fpu = fpu;
    cpu.avx_cpuid = avx_cpuid;
    cpu.gs_base = teb;
    {
        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
        mem.0.write_int(rsp, 8, RETURN)?;
        state.sync_mem_epochs(&mem.0);
    }
    if current.notify {
        cpu.regs[1] = current.base;
        cpu.regs[2] = current.reason as u64;
        cpu.regs[8] = 0;
    } else {
        cpu.regs[1] = current.parameter;
    }
    if current.target == RETURN {
        cpu.regs[0] = 1;
    }
    Ok(())
}

fn mc_begin_callback(
    state: &MulticoreState,
    cpu: &mut Cpu64,
    callbacks: &mut [CallbackFrame],
) -> Result<(), String> {
    let frame = callbacks.last_mut().ok_or("missing callback frame")?;
    let call = frame.calls.pop_front().ok_or("missing callback call")?;
    let rsp = (frame.parent.regs[4]
        .checked_sub(48)
        .ok_or("callback stack underflow")?
        & !15)
        + 8;
    {
        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
        mem.0.check(rsp, 40, WRITE)?;
        mem.0.write_int(rsp, 8, CALLBACK_RETURN)?;
        state.sync_mem_epochs(&mem.0);
    }
    let retired = cpu.retired;
    let work = cpu.work;
    *cpu = frame.parent.clone();
    cpu.retired = retired;
    cpu.work = work;
    cpu.rip = call.target;
    cpu.regs[4] = rsp;
    for (reg, value) in [1, 2, 8, 9].into_iter().zip(call.args) {
        cpu.regs[reg] = value;
    }
    frame.active = Some(call);
    Ok(())
}

fn spawn_pending_workers(state: &Arc<MulticoreState>, spawns: Vec<Spawn>) -> Result<(), String> {
    for spawn in spawns {
        let tid = spawn.id;
        let sp = state
            .safepoints
            .get(tid)
            .ok_or_else(|| format!("missing VcpuSafepoint for spawned tid {tid}"))?;
        // Publish initial CPU snapshot before spawning so immediate `GetThreadContext`
        // on a `CREATE_SUSPENDED` thread succeeds without racing OS thread startup.
        sp.snapshot_regs(&cpu_to_safepoint_regs(&spawn.cpu));
        {
            let mut paused = state.paused_cpus.lock().unwrap_or_else(|e| e.into_inner());
            paused.insert(tid, spawn.cpu.clone());
        }
        let state_w = Arc::clone(state);
        let sp_w = Arc::clone(&sp);
        let handle = std::thread::Builder::new()
            .name(format!("wire-x64-vcpu-{tid}"))
            .spawn(move || run_worker_vcpu(state_w, spawn, sp_w))
            .map_err(|e| format!("failed to spawn Win64 OS vCPU thread {tid}: {e}"))?;
        state
            .workers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tid, handle);
    }
    Ok(())
}

fn run_worker_vcpu(
    state: Arc<MulticoreState>,
    spawn: Spawn,
    sp: Arc<VcpuSafepoint>,
) -> Result<u32, String> {
    let tid = spawn.id;
    let mut cpu = spawn.cpu;
    let mut rsp = cpu.regs[4];
    let teb = cpu.gs_base;

    // Honor `CREATE_SUSPENDED` before running `DLL_THREAD_ATTACH` or thread entry.
    if sp.is_suspended() {
        let snap = cpu_to_safepoint_regs(&cpu);
        if !sp.park_while_suspended(&snap, &state.shutdown) {
            sp.mark_exited_force(&snap);
            state
                .paused_cpus
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&tid);
            return Ok(0);
        }
    }

    let entry_call = Call {
        name: format!("thread {tid} entry"),
        target: cpu.rip,
        base: 0,
        notify: false,
        require_true: false,
        reason: 0,
        parameter: spawn.parameter,
    };
    let mut calls = mc_thread_notifications(&state, 2);
    calls.push_back(entry_call);
    let mut current = calls.pop_front().unwrap();
    if let Err(err) = mc_begin_call(&state, &mut cpu, &current, rsp, teb) {
        state.record_error(err.clone());
        sp.mark_exited_force(&cpu_to_safepoint_regs(&cpu));
        return Err(err);
    }

    let mut callbacks = Vec::new();
    let mut exit_code = None;
    let res = run_vcpu_loop(
        &state,
        tid,
        &sp,
        &mut cpu,
        &mut current,
        &mut calls,
        &mut callbacks,
        &mut rsp,
        &mut exit_code,
        u64::MAX,
        None,
    );

    let snap = cpu_to_safepoint_regs(&cpu);
    sp.mark_exited_force(&snap);
    state
        .paused_cpus
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&tid);

    match res {
        Ok(VcpuLoopOutcome::ThreadFinished(code)) | Ok(VcpuLoopOutcome::Exited(code)) => Ok(code),
        Ok(VcpuLoopOutcome::Returned(val)) => Ok(val as u32),
        Ok(VcpuLoopOutcome::Shutdown) | Ok(VcpuLoopOutcome::Budget) => Ok(0),
        Ok(VcpuLoopOutcome::HostCallback(pc)) => {
            let err = format!("unexpected HostCallback({pc:#x}) on worker tid {tid}");
            state.record_error(err.clone());
            Err(err)
        }
        Err(err) => {
            state.record_error(err.clone());
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vcpu_loop(
    state: &Arc<MulticoreState>,
    tid: u64,
    sp: &Arc<VcpuSafepoint>,
    cpu: &mut Cpu64,
    current: &mut Call,
    calls: &mut VecDeque<Call>,
    callbacks: &mut Vec<CallbackFrame>,
    rsp: &mut u64,
    exit_code: &mut Option<u32>,
    budget: u64,
    main_cfg: Option<&MainVcpuConfig<'_>>,
) -> Result<VcpuLoopOutcome, String> {
    let mut vcpu = VcpuLocalExec::new(state);
    let mut sentinel_floor = {
        let rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.0.gateways
            .first_addr()
            .min(RETURN)
            .min(HOST_CALLBACK_BASE)
    };

    loop {
        if state.shutdown.load(Ordering::Acquire) {
            return Ok(VcpuLoopOutcome::Shutdown);
        }
        if let Some(code) = *state.terminated.lock().unwrap_or_else(|e| e.into_inner()) {
            return Ok(VcpuLoopOutcome::Exited(code));
        }
        if main_cfg.is_some() && cpu.work >= budget {
            return Ok(VcpuLoopOutcome::Budget);
        }

        // Cooperative Win32 SuspendThread / STW safepoint parking (zero host signals).
        if sp.is_suspended() {
            let snap = cpu_to_safepoint_regs(cpu);
            {
                let mut paused = state.paused_cpus.lock().unwrap_or_else(|e| e.into_inner());
                paused.insert(tid, cpu.clone());
            }
            if !sp.park_while_suspended(&snap, &state.shutdown) {
                return Ok(VcpuLoopOutcome::Shutdown);
            }
            continue;
        }

        if let Some(cfg) = main_cfg {
            if cpu.rip >= HOST_CALLBACK_BASE && cpu.rip < HOST_CALLBACK_END {
                let off = cpu.rip - HOST_CALLBACK_BASE;
                if (off & (HOST_CALLBACK_STRIDE - 1)) == 0
                    && cfg
                        .host_callbacks
                        .get((off / HOST_CALLBACK_STRIDE) as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    return Ok(VcpuLoopOutcome::HostCallback(cpu.rip));
                }
                return Err(format!(
                    "call to unregistered host callback stub {:#x}",
                    cpu.rip
                ));
            }
            if is_nested_host_return(cpu.rip)
                && cpu.rip == cfg.host_return_pc
                && cfg.host_call_owner == Some(tid)
            {
                return Ok(VcpuLoopOutcome::Returned(cpu.regs[0]));
            }
        }

        if cpu.rip == CALLBACK_RETURN {
            let frame = callbacks.last().ok_or("unexpected callback return")?;
            if frame.active.as_ref().is_some_and(|call| call.require_true)
                && cpu.regs[0] as u32 == 0
            {
                return Err("AMD64 dynamic DLL callback returned FALSE".into());
            }
            if !frame.calls.is_empty() && !(frame.stop_on_false && cpu.regs[0] as u32 == 0) {
                mc_begin_callback(state, cpu, callbacks)?;
            } else {
                let frame = callbacks.pop().unwrap();
                let return_bool = frame
                    .return_boolean
                    .then_some((cpu.regs[0] as u32 != 0) as u64);
                if !frame.release.is_empty() {
                    let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                    rt.0.activate_thread(tid);
                    let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                    rt.0.release_callback_buffers(&mut mem.0, &frame.release)?;
                    state.sync_mem_epochs(&mem.0);
                }
                let retired = cpu.retired;
                let work = cpu.work;
                *cpu = frame.parent;
                if let Some(value) = return_bool {
                    cpu.regs[0] = value;
                }
                cpu.retired = retired;
                cpu.work = work;
            }
            continue;
        }

        if cpu.rip == RETURN {
            if current.require_true && cpu.regs[0] as u32 == 0 {
                return Err(format!(
                    "{} DLL_PROCESS_ATTACH returned FALSE",
                    current.name
                ));
            }
            if let Some(call) = calls.pop_front() {
                *current = call;
                let teb = cpu.gs_base;
                mc_begin_call(state, cpu, current, *rsp, teb)?;
                continue;
            }
            if main_cfg.is_none() || exit_code.is_some() {
                if let Some(code) = *exit_code {
                    {
                        let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                        rt.0.activate_thread(tid);
                        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                        rt.0.finish_thread(&mut mem.0, code)?;
                        state.sync_mem_epochs(&mem.0);
                    }
                    return Ok(VcpuLoopOutcome::ThreadFinished(code));
                } else {
                    let code = cpu.regs[0] as u32;
                    *exit_code = Some(code);
                    let fls = {
                        let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                        rt.0.activate_thread(tid);
                        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                        let destructors = rt.0.fls_destructors(&mut mem.0)?;
                        state.sync_mem_epochs(&mem.0);
                        destructors
                    };
                    *calls = fls
                        .into_iter()
                        .map(|(target, parameter)| Call {
                            name: "thread FLS destructor".into(),
                            target,
                            base: 0,
                            notify: false,
                            require_true: false,
                            reason: 0,
                            parameter,
                        })
                        .collect();
                    calls.extend(mc_thread_notifications(state, 3));
                    if let Some(call) = calls.pop_front() {
                        *current = call;
                        let teb = cpu.gs_base;
                        mc_begin_call(state, cpu, current, *rsp, teb)?;
                        continue;
                    }
                    {
                        let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                        rt.0.activate_thread(tid);
                        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                        rt.0.finish_thread(&mut mem.0, code)?;
                        state.sync_mem_epochs(&mem.0);
                    }
                    return Ok(VcpuLoopOutcome::ThreadFinished(code));
                }
            }
            return Ok(VcpuLoopOutcome::Returned(cpu.regs[0]));
        }

        // Check Win32 API gateway when RIP enters the reserved sentinel/gateway region.
        if cpu.rip >= sentinel_floor {
            let binding_opt = {
                let rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                rt.0.gateways.binding(&cpu.rip)
            };
            if let Some(binding) = binding_opt {
                if !binding.valid {
                    return Err("invalid AMD64 gateway".into());
                }
                let snap = cpu_to_safepoint_regs(cpu);
                {
                    let mut paused = state.paused_cpus.lock().unwrap_or_else(|e| e.into_inner());
                    paused.insert(tid, cpu.clone());
                }
                // Advertise safepoint across the entire Win32 API / blocking wait so STW
                // `SuspendThread` completes immediately without waiting for blocking waits.
                let _sp_guard = SafepointGuard::enter(Some(sp), &snap);

                loop {
                    if state.shutdown.load(Ordering::Acquire) {
                        return Ok(VcpuLoopOutcome::Shutdown);
                    }
                    if sp.is_suspended() {
                        let s = cpu_to_safepoint_regs(cpu);
                        {
                            let mut paused =
                                state.paused_cpus.lock().unwrap_or_else(|e| e.into_inner());
                            paused.insert(tid, cpu.clone());
                        }
                        if !sp.park_while_suspended(&s, &state.shutdown) {
                            return Ok(VcpuLoopOutcome::Shutdown);
                        }
                        continue;
                    }

                    let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                    rt.0.activate_thread(tid);
                    let ctrl = {
                        let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                        let res = rt.0.dispatch_bound(&binding, cpu, &mut mem.0);
                        state.sync_mem_epochs(&mem.0);
                        res
                    }
                    .map_err(|error| {
                        rt.0.inventory_failure(&binding.dll, &binding.original_function);
                        format!("{}: {error}", binding.export)
                    })?;
                    cpu.work = cpu.work.saturating_add(1);
                    sentinel_floor = rt
                        .0
                        .gateways
                        .first_addr()
                        .min(RETURN)
                        .min(HOST_CALLBACK_BASE);

                    match ctrl {
                        Control::Returned => {
                            let spawns = rt.0.take_threads();
                            let wait_suspend_tid = rt.0.take_pending_suspend_wait();
                            drop(rt);
                            if !spawns.is_empty() {
                                spawn_pending_workers(state, spawns)?;
                            }
                            if let Some(target_tid) = wait_suspend_tid {
                                // Target vCPU has already been signaled; wait with zero locks held.
                                let _ = state
                                    .safepoints
                                    .wait_for_safepoint(target_tid, Duration::from_secs(5));
                            }
                            break;
                        }
                        Control::Blocked => {
                            let deadline = rt.0.thread_wait_deadline(tid);
                            let cv = Arc::clone(&state.sync_cv);
                            let _wcv = WaitCvGuard::enter(Some(sp), &cv);
                            if let Some(dl) = deadline {
                                let now = Instant::now();
                                if now < dl {
                                    let wait_dur = dl
                                        .saturating_duration_since(now)
                                        .min(Duration::from_millis(50));
                                    let (_g, _) = cv
                                        .wait_timeout(rt, wait_dur)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                            } else {
                                let _g = cv.wait(rt).unwrap_or_else(|e| e.into_inner());
                            }
                            continue;
                        }
                        Control::Yielded => {
                            drop(rt);
                            std::thread::yield_now();
                            break;
                        }
                        Control::SwitchThread(dll) => {
                            let switched = rt.0.live_thread_count() > 1;
                            cpu.regs[0] = switched as u64;
                            rt.0.complete_call(&dll, "SwitchToThread", &[], switched as u64);
                            drop(rt);
                            if switched {
                                std::thread::yield_now();
                            }
                            break;
                        }
                        Control::ThreadExited(code) => {
                            drop(rt);
                            // Release any suspended callback buffers and trigger thread detach.
                            for frame in std::mem::take(callbacks) {
                                if !frame.release.is_empty() {
                                    let mut rt =
                                        state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                                    rt.0.activate_thread(tid);
                                    let mut mem =
                                        state.memory.write().unwrap_or_else(|e| e.into_inner());
                                    rt.0.release_callback_buffers(&mut mem.0, &frame.release)?;
                                    state.sync_mem_epochs(&mem.0);
                                }
                            }
                            *exit_code = Some(code);
                            let fls = {
                                let mut rt =
                                    state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                                rt.0.activate_thread(tid);
                                let mut mem =
                                    state.memory.write().unwrap_or_else(|e| e.into_inner());
                                let d = rt.0.fls_destructors(&mut mem.0)?;
                                state.sync_mem_epochs(&mem.0);
                                d
                            };
                            *calls = fls
                                .into_iter()
                                .map(|(target, parameter)| Call {
                                    name: "thread FLS destructor".into(),
                                    target,
                                    base: 0,
                                    notify: false,
                                    require_true: false,
                                    reason: 0,
                                    parameter,
                                })
                                .collect();
                            calls.extend(mc_thread_notifications(state, 3));
                            if let Some(call) = calls.pop_front() {
                                *current = call;
                                let teb = cpu.gs_base;
                                mc_begin_call(state, cpu, current, *rsp, teb)?;
                                break;
                            }
                            {
                                let mut rt =
                                    state.runtime.lock().unwrap_or_else(|e| e.into_inner());
                                rt.0.activate_thread(tid);
                                let mut mem =
                                    state.memory.write().unwrap_or_else(|e| e.into_inner());
                                rt.0.finish_thread(&mut mem.0, code)?;
                                state.sync_mem_epochs(&mem.0);
                            }
                            return Ok(VcpuLoopOutcome::ThreadFinished(code));
                        }
                        Control::ThreadContext {
                            dll,
                            args,
                            thread,
                            flags,
                        } => {
                            let target_cpu = state
                                .paused_cpus
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .get(&thread)
                                .cloned()
                                .ok_or("suspended guest thread has no published vCPU context")?;
                            let data = super::runtime::exception::capture(&target_cpu);
                            {
                                let mut mem =
                                    state.memory.write().unwrap_or_else(|e| e.into_inner());
                                for (bit, ranges) in [
                                    (1, &[(56, 58), (66, 72), (152, 160), (248, 256)][..]),
                                    (2, &[(120, 152), (160, 248)][..]),
                                    (4, &[(58, 66)][..]),
                                    (8, &[(52, 56), (256, 768)][..]),
                                    (16, &[(72, 120)][..]),
                                ] {
                                    if flags & bit != 0 {
                                        for &(start, end) in ranges {
                                            mem.0.write(
                                                args[1] + start as u64,
                                                &data[start..end],
                                            )?;
                                        }
                                    }
                                }
                                state.sync_mem_epochs(&mem.0);
                            }
                            rt.0.complete_call(&dll, "GetThreadContext", &args, 1);
                            drop(rt);
                            break;
                        }
                        Control::Callbacks {
                            calls: cb_calls,
                            release,
                            stop_on_false,
                            return_boolean,
                            window_call,
                        } => {
                            if cb_calls.is_empty() {
                                if !release.is_empty() {
                                    let mut mem =
                                        state.memory.write().unwrap_or_else(|e| e.into_inner());
                                    rt.0.release_callback_buffers(&mut mem.0, &release)?;
                                    state.sync_mem_epochs(&mem.0);
                                }
                                drop(rt);
                            } else {
                                drop(rt);
                                if callbacks.len() >= 32 {
                                    return Err(
                                        "AMD64 native callback nesting capacity exceeded".into(),
                                    );
                                }
                                callbacks.push(CallbackFrame {
                                    parent: cpu.clone(),
                                    calls: cb_calls
                                        .into_iter()
                                        .map(|(target, args)| CallbackCall {
                                            target,
                                            args,
                                            require_true: false,
                                            label: None,
                                        })
                                        .collect(),
                                    active: None,
                                    release,
                                    stop_on_false,
                                    return_boolean,
                                    window_call,
                                    loader_parent: None,
                                    load: None,
                                    lookup: None,
                                    exception: None,
                                });
                                mc_begin_callback(state, cpu, callbacks)?;
                            }
                            break;
                        }
                        Control::Exited(code) => {
                            *state.terminated.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(code);
                            state.shutdown.store(true, Ordering::Release);
                            drop(rt);
                            state.safepoints.notify_all();
                            state.sync_cv.notify_all();
                            return Ok(VcpuLoopOutcome::Exited(code));
                        }
                        Control::LoadModule { .. }
                        | Control::FunctionLookup { .. }
                        | Control::Raise { .. }
                        | Control::Unwind { .. } => {
                            return Err(format!(
                                "multicore Win64 vCPU does not yet support control {:?}",
                                binding.export
                            ));
                        }
                    }
                }
                continue;
            }
            if is_sentinel_pc(cpu.rip) {
                return Err(format!("unexpected AMD64 sentinel PC {:#x}", cpu.rip));
            }
        }

        // Execute guest x86-64 instructions in parallel using shared FlatArena / SharedBlockCache /
        // SharedJitCache with cooperative safepoint polling at block boundaries.
        let slice_budget = if main_cfg.is_some() {
            budget.saturating_sub(cpu.work).min(16_384).max(1)
        } else {
            16_384
        };
        match run_vcpu_wire_slice(
            state,
            &mut vcpu,
            sp,
            cpu,
            slice_budget,
            sentinel_floor,
            |pc| pc >= sentinel_floor,
        ) {
            Some(false) => {}
            Some(true) | None => {
                if sp.pending_signal_relaxed() != 0 || state.shutdown.load(Ordering::Relaxed) {
                    continue;
                }
                let mut mem = state.memory.write().unwrap_or_else(|e| e.into_inner());
                cpu.step_fallback(&mut mem.0)?;
                state.sync_mem_epochs(&mem.0);
            }
        }
    }
}
