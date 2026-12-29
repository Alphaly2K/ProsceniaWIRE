//! PE32+ process bring-up: actual guest DLL imports, high-address exports and attach ordering.
use super::{
    cpu::Cpu64,
    memory::{Memory, PAGE, READ, WRITE},
    pe::{Exports64, Pe64},
    runtime::{Control, Runtime64},
};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::Path,
    time::Instant,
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
    jit: Option<super::jit::JitRuntime>,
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
            jit: (std::env::var("WIRE_JIT").as_deref() == Ok("1")
                && super::jit::JitRuntime::is_supported())
                .then(super::jit::JitRuntime::new),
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
        self.host_fp = enabled;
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
        if enabled && super::jit::JitRuntime::is_supported() {
            if self.jit.is_none() {
                self.jit = Some(super::jit::JitRuntime::new());
            }
            true
        } else {
            self.jit = None;
            false
        }
    }
    pub fn jit_stats(&self) -> Option<super::jit::JitStats> {
        self.jit.as_ref().map(|j| j.stats())
    }
    pub fn jit_fail_histogram(&self) -> Option<String> {
        self.jit.as_ref().map(|j| j.format_fail_histogram())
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
                    } else if let Some(jit) = self.jit.as_mut() {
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
                            match jit.try_execute(&mut self.cpu, &mut self.memory, rem, |pc| {
                                pc >= sentinel_floor && (is_sentinel_pc(pc) || gw.contains_key(&pc))
                            }) {
                                Some(true) => self.cpu.step_fallback(&mut self.memory)?,
                                Some(false) => {}
                                None => {
                                    if !self.cpu.step_cached_guarded(
                                        &mut self.memory,
                                        1,
                                        |start, end| {
                                            !gw.has_entry(start, end)
                                                && !is_sentinel_range(start, end)
                                        },
                                    )? {
                                        self.cpu.step_fallback(&mut self.memory)?;
                                    }
                                }
                            }
                            if self.cpu.work >= loop_until
                                || (self.cpu.rip >= sentinel_floor
                                    && (is_sentinel_pc(self.cpu.rip)
                                        || gw.contains_key(&self.cpu.rip)))
                            {
                                break;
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
                        loop {
                            if !self.memory.run_cached_loop(
                                &mut self.cpu,
                                loop_until,
                                sentinel_floor,
                                |pc| is_sentinel_pc(pc) || self.runtime.gateways.contains_key(&pc),
                                |start, end| {
                                    !self.runtime.gateways.has_entry(start, end)
                                        && !is_sentinel_range(start, end)
                                },
                            )? {
                                self.cpu.step_fallback(&mut self.memory)?;
                            }
                            if self.cpu.work >= loop_until
                                || (self.cpu.rip >= sentinel_floor
                                    && (is_sentinel_pc(self.cpu.rip)
                                        || self.runtime.gateways.contains_key(&self.cpu.rip)))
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
}
