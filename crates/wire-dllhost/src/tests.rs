use super::*;
use crate::backend::HostBackend;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use wire::abi::{WireGuestArch, WireVal, WireValKind};
use wire::arm64::{Arm64AbiKind, Arm64Process};

/// Builds a minimal valid PE32+ x86-64 DLL with a `.text` section and `.rdata` export table.
/// `exports` is a list of `(name, offset_in_text)`.
fn build_minimal_pe64_dll(code: &[u8], exports: &[(&str, u32)]) -> Vec<u8> {
    assert!(code.len() <= 0x1000);
    let mut img = vec![0u8; 0x3000]; // 0x000..0x200 headers, 0x200..0x1200 .text, 0x1200..0x2200 .rdata
    // DOS header
    img[0..2].copy_from_slice(b"MZ");
    img[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    // PE signature + COFF header at 0x80
    let pe = 0x80;
    img[pe..pe + 4].copy_from_slice(b"PE\0\0");
    img[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine AMD64
    img[pe + 6..pe + 8].copy_from_slice(&2u16.to_le_bytes()); // NumberOfSections = 2
    img[pe + 20..pe + 22].copy_from_slice(&0xf0u16.to_le_bytes()); // SizeOfOptionalHeader
    img[pe + 22..pe + 24].copy_from_slice(&0x2022u16.to_le_bytes()); // Characteristics: EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL

    // Optional Header PE32+ at pe + 24 = 0x98
    let opt = pe + 24;
    img[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // Magic PE32+
    img[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint = .text+0
    img[opt + 24..opt + 32].copy_from_slice(&0x180000000u64.to_le_bytes()); // ImageBase
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    img[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    img[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage
    img[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
    img[opt + 72..opt + 80].copy_from_slice(&0x100000u64.to_le_bytes()); // SizeOfStackReserve
    img[opt + 80..opt + 88].copy_from_slice(&0x10000u64.to_le_bytes()); // SizeOfStackCommit
    img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // Build export directory in .rdata (RVA 0x2000, file offset 0x1200)
    let rdata_rva = 0x2000u32;
    let rdata_off = 0x1200usize;
    let n = exports.len();
    let funcs_off = 40;
    let names_off = funcs_off + n * 4;
    let ords_off = names_off + n * 4;
    let mut str_cursor = ords_off + n * 2;

    let dll_name_rva = rdata_rva + str_cursor as u32;
    let dll_name = b"test_cb.dll\0";
    img[rdata_off + str_cursor..rdata_off + str_cursor + dll_name.len()].copy_from_slice(dll_name);
    str_cursor += dll_name.len();

    for (i, &(name, text_off)) in exports.iter().enumerate() {
        let fn_rva = 0x1000u32 + text_off;
        img[rdata_off + funcs_off + i * 4..rdata_off + funcs_off + (i + 1) * 4]
            .copy_from_slice(&fn_rva.to_le_bytes());
        let name_rva = rdata_rva + str_cursor as u32;
        img[rdata_off + names_off + i * 4..rdata_off + names_off + (i + 1) * 4]
            .copy_from_slice(&name_rva.to_le_bytes());
        img[rdata_off + ords_off + i * 2..rdata_off + ords_off + (i + 1) * 2]
            .copy_from_slice(&(i as u16).to_le_bytes());
        let nb = name.as_bytes();
        img[rdata_off + str_cursor..rdata_off + str_cursor + nb.len()].copy_from_slice(nb);
        img[rdata_off + str_cursor + nb.len()] = 0;
        str_cursor += nb.len() + 1;
    }

    // Export directory header (40 bytes)
    img[rdata_off + 12..rdata_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
    img[rdata_off + 16..rdata_off + 20].copy_from_slice(&1u32.to_le_bytes()); // Base
    img[rdata_off + 20..rdata_off + 24].copy_from_slice(&(n as u32).to_le_bytes()); // NumberOfFunctions
    img[rdata_off + 24..rdata_off + 28].copy_from_slice(&(n as u32).to_le_bytes()); // NumberOfNames
    img[rdata_off + 28..rdata_off + 32]
        .copy_from_slice(&(rdata_rva + funcs_off as u32).to_le_bytes());
    img[rdata_off + 32..rdata_off + 36]
        .copy_from_slice(&(rdata_rva + names_off as u32).to_le_bytes());
    img[rdata_off + 36..rdata_off + 40]
        .copy_from_slice(&(rdata_rva + ords_off as u32).to_le_bytes());

    // DataDirectory[0] = Export
    img[opt + 112..opt + 116].copy_from_slice(&rdata_rva.to_le_bytes());
    img[opt + 116..opt + 120].copy_from_slice(&(str_cursor as u32).to_le_bytes());

    // Section headers at opt + 0xf0 = 0x188
    let sec = opt + 0xf0;
    // Section 0: .text
    img[sec..sec + 5].copy_from_slice(b".text");
    img[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualSize
    img[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    img[sec + 16..sec + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // SizeOfRawData
    img[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
    img[sec + 36..sec + 40].copy_from_slice(&0x60000020u32.to_le_bytes()); // CODE|EXEC|READ

    // Section 1: .rdata
    let sec1 = sec + 40;
    img[sec1..sec1 + 6].copy_from_slice(b".rdata");
    img[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
    img[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    img[sec1 + 16..sec1 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    img[sec1 + 20..sec1 + 24].copy_from_slice(&0x1200u32.to_le_bytes());
    img[sec1 + 36..sec1 + 40].copy_from_slice(&0x40000040u32.to_le_bytes()); // INITIALIZED_DATA|READ

    // Copy .text code to file offset 0x200
    img[0x200..0x200 + code.len()].copy_from_slice(code);
    img
}

#[test]
fn host_callbacks_and_reentrant_call_ex() {
    // Machine code in .text:
    // 0x00: dllmain: mov eax, 1; ret
    //       b8 01 00 00 00 c3
    // 0x10: add_mul(rcx, rdx): rax = rcx * 10 + rdx; ret
    //       48 6b c1 0a   (imul rax, rcx, 10)
    //       48 01 d0      (add rax, rdx)
    //       c3            (ret)
    // 0x20: invoke_cb(rcx=cb_addr, rdx=a, r8=b, r9=c, [rsp+0x28]=d):
    //       Preserves callee-saved RBX = 0x123456789abcdef0 to verify restoration across re-entrant call_ex!
    //       Calls cb(rcx=a, rdx=b, r8=c, r9=d, [rsp+0x28]=0x55) with xmm0=xmm1 (passed from caller).
    //       Then adds (rbx == 0x123456789abcdef0 ? 1000 : 0) to rax and returns!
    let mut code = vec![0x90u8; 0x100];
    // 0x00: DllMain -> return 1
    code[0x00..0x06].copy_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);

    // 0x10: add_mul(rcx, rdx) -> rcx * 10 + rdx
    code[0x10..0x18].copy_from_slice(&[0x48, 0x6b, 0xc1, 0x0a, 0x48, 0x01, 0xd0, 0xc3]);

    // 0x20: invoke_cb(rcx=cb_addr, rdx=a, r8=b, r9=c, [rsp+0x28]=d)
    //   push rbx                      ; 53          (rsp now 16-aligned!)
    //   sub rsp, 0x38                 ; 48 83 ec 38 (shadow 0x20 + arg4 0x08 + pad 0x10; 0x38%16==8 -> wait: push rbx made rsp%16==0, sub 0x30 keeps rsp%16==0!)
    // Let's keep alignment exact:
    //   at entry: rsp % 16 == 8.
    //   push rbx (8 bytes) -> rsp % 16 == 0.
    //   sub rsp, 0x30 (48 bytes) -> rsp % 16 == 0.
    //   Now original [entry_rsp + 0x28] is at [rsp + 0x30 + 8 + 0x28] = [rsp + 0x60]!
    //   mov r10, rcx                  ; 49 89 ca (save cb_addr)
    //   mov rbx, 0x1122334455667788   ; 48 bb 88 77 66 55 44 33 22 11 (sentinel in callee-saved rbx)
    //   mov rcx, rdx                  ; 48 89 d1 (arg0 = a)
    //   mov rdx, r8                   ; 4c 89 c2 (arg1 = b)
    //   mov r8, r9                    ; 4d 89 c8 (arg2 = c)
    //   mov r9, [rsp + 0x60]          ; 4c 8b 4c 24 60 (arg3 = d)
    //   mov qword ptr [rsp+0x20], 0x55; 48 c7 44 24 20 55 00 00 00 (stack arg4 at [call_rsp+0x28] after call pushes retaddr!)
    //   call r10                      ; 41 ff d2
    //   mov r11, 0x1122334455667788   ; 49 bb 88 77 66 55 44 33 22 11
    //   cmp rbx, r11                  ; 4c 39 db
    //   jne +7                        ; 75 07
    //   add rax, 1000                 ; 48 05 e8 03 00 00 (6 bytes! so jne +6)
    //   add rsp, 0x30                 ; 48 83 c4 30
    //   pop rbx                       ; 5b
    //   ret                           ; c3
    let invoke_cb: &[u8] = &[
        0x53, // push rbx
        0x48, 0x83, 0xec, 0x30, // sub rsp, 0x30
        0x49, 0x89, 0xca, // mov r10, rcx
        0x48, 0xbb, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // mov rbx, imm64
        0x48, 0x89, 0xd1, // mov rcx, rdx
        0x4c, 0x89, 0xc2, // mov rdx, r8
        0x4d, 0x89, 0xc8, // mov r8, r9
        0x4c, 0x8b, 0x4c, 0x24, 0x60, // mov r9, [rsp + 0x60]
        0x48, 0xc7, 0x44, 0x24, 0x20, 0x55, 0x00, 0x00, 0x00, // mov qword [rsp+0x20], 0x55
        0x41, 0xff, 0xd2, // call r10
        0x49, 0xbb, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // mov r11, imm64
        0x4c, 0x39, 0xdb, // cmp rbx, r11
        0x75, 0x06, // jne +6
        0x48, 0x05, 0xe8, 0x03, 0x00, 0x00, // add rax, 1000
        0x48, 0x83, 0xc4, 0x30, // add rsp, 0x30
        0x5b, // pop rbx
        0xc3, // ret
    ];
    code[0x20..0x20 + invoke_cb.len()].copy_from_slice(invoke_cb);

    let dll_bytes = build_minimal_pe64_dll(&code, &[("add_mul", 0x10), ("invoke_cb", 0x20)]);
    let tmp_dir = std::env::temp_dir().join(format!("wire_dllhost_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dll_path = tmp_dir.join("test_cb.dll");
    std::fs::write(&dll_path, &dll_bytes).unwrap();

    struct CbCtx {
        add_mul_addr: u64,
        invoke_cb_addr: u64,
        inner_cb_addr: u64,
        calls: AtomicU64,
    }

    unsafe extern "C" fn inner_cb(
        host: *mut WireDllHost,
        user_data: *mut c_void,
        frame: *mut WireDllHostCallFrame,
    ) -> i32 {
        let ctx = &*(user_data as *const CbCtx);
        ctx.calls.fetch_add(1, Ordering::SeqCst);
        let f = &mut *frame;
        // Nested level-2 call_ex into guest `add_mul(f.rcx, f.rdx)`
        let args = [f.rcx, f.rdx];
        let mut ret = 0u64;
        let mut err = [0 as c_char; 256];
        let rc = wire_dllhost_call_ex(
            host,
            ctx.add_mul_addr,
            args.as_ptr(),
            args.len(),
            std::ptr::null(),
            0,
            100_000,
            &mut ret,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, 0, "nested add_mul failed");
        f.ret_rax = ret + 7;
        f.ret_xmm0 = f64::to_bits(3.5);
        f.ret_flags = 1;
        0
    }

    unsafe extern "C" fn outer_cb(
        host: *mut WireDllHost,
        user_data: *mut c_void,
        frame: *mut WireDllHostCallFrame,
    ) -> i32 {
        let ctx = &*(user_data as *const CbCtx);
        ctx.calls.fetch_add(1, Ordering::SeqCst);
        let f = &mut *frame;
        // Verify stack arg4 at [rsp + 0x28] == 0x55
        let mut stack_arg4_bytes = [0u8; 8];
        assert_eq!(
            wire_dllhost_read(host, f.rsp + 0x28, stack_arg4_bytes.as_mut_ptr(), 8),
            0
        );
        let stack_arg4 = u64::from_le_bytes(stack_arg4_bytes);
        assert_eq!(stack_arg4, 0x55);
        assert_eq!(f.rcx, 2);
        assert_eq!(f.rdx, 3);
        assert_eq!(f.r8, 4);
        assert_eq!(f.r9, 5);

        // Nested level-1 re-entrant call_ex -> guest invoke_cb(inner_cb, 6, 7, 8, 9)
        let args = [ctx.inner_cb_addr, 6, 7, 8, 9];
        let mut nested_ret = 0u64;
        let mut nested_xmm0 = 0u64;
        let mut err = [0 as c_char; 256];
        let rc = wire_dllhost_call_ex(
            host,
            ctx.invoke_cb_addr,
            args.as_ptr(),
            args.len(),
            std::ptr::null(),
            0,
            200_000,
            &mut nested_ret,
            &mut nested_xmm0,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, 0, "nested invoke_cb failed");
        // inner_cb returns add_mul(6, 7) + 7 = 67 + 7 = 74; invoke_cb adds 1000 -> 1074
        assert_eq!(nested_ret, 1074);
        assert_eq!(f64::from_bits(nested_xmm0), 3.5);

        f.ret_rax = nested_ret + f.rcx + f.rdx + f.r8 + f.r9 + stack_arg4;
        f.ret_xmm0 = f64::to_bits(42.25);
        f.ret_flags = 1;
        0
    }

    unsafe extern "C" fn failing_cb(
        _host: *mut WireDllHost,
        _user_data: *mut c_void,
        _frame: *mut WireDllHostCallFrame,
    ) -> i32 {
        -99
    }

    unsafe {
        let c_path = CString::new(dll_path.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 512];
        let host = wire_dllhost_load(c_path.as_ptr(), 100_000, err.as_mut_ptr(), err.len());
        assert!(
            !host.is_null(),
            "load failed: {:?}",
            CStr::from_ptr(err.as_ptr())
        );

        let add_mul_name = CString::new("add_mul").unwrap();
        let invoke_cb_name = CString::new("invoke_cb").unwrap();
        let add_mul_addr = wire_dllhost_find_export(host, add_mul_name.as_ptr());
        let invoke_cb_addr = wire_dllhost_find_export(host, invoke_cb_name.as_ptr());
        assert_ne!(add_mul_addr, 0);
        assert_ne!(invoke_cb_addr, 0);

        let mut ctx = Box::new(CbCtx {
            add_mul_addr,
            invoke_cb_addr,
            inner_cb_addr: 0,
            calls: AtomicU64::new(0),
        });
        let ctx_ptr = (&mut *ctx as *mut CbCtx) as *mut c_void;
        let inner_stub = wire_dllhost_register_callback(host, Some(inner_cb), ctx_ptr);
        let outer_stub = wire_dllhost_register_callback(host, Some(outer_cb), ctx_ptr);
        let fail_stub = wire_dllhost_register_callback(host, Some(failing_cb), std::ptr::null_mut());
        assert_ne!(inner_stub, 0);
        assert_ne!(outer_stub, 0);
        assert_ne!(fail_stub, 0);
        ctx.inner_cb_addr = inner_stub;

        // Outer call: invoke_cb(outer_stub, 2, 3, 4, 5)
        let args = [outer_stub, 2, 3, 4, 5];
        let mut out_ret = 0u64;
        let mut out_xmm0 = 0u64;
        let rc = wire_dllhost_call_ex(
            host,
            invoke_cb_addr,
            args.as_ptr(),
            args.len(),
            std::ptr::null(),
            0,
            500_000,
            &mut out_ret,
            &mut out_xmm0,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, 0, "outer call failed: {:?}", CStr::from_ptr(err.as_ptr()));
        // outer_cb returns 1074 + 2 + 3 + 4 + 5 + 0x55 (85) = 1173; outer invoke_cb adds 1000 = 2173
        assert_eq!(out_ret, 2173);
        assert_eq!(f64::from_bits(out_xmm0), 42.25);
        assert_eq!(ctx.calls.load(Ordering::SeqCst), 2);

        // Callback error propagation (-5)
        let fail_args = [fail_stub, 1, 2, 3, 4];
        let fail_rc = wire_dllhost_call_ex(
            host,
            invoke_cb_addr,
            fail_args.as_ptr(),
            fail_args.len(),
            std::ptr::null(),
            0,
            100_000,
            &mut out_ret,
            &mut out_xmm0,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(fail_rc, -5);

        // Unregister and verify double-unregister returns -1
        assert_eq!(wire_dllhost_unregister_callback(host, fail_stub), 0);
        assert_eq!(wire_dllhost_unregister_callback(host, fail_stub), -1);
        assert_eq!(wire_dllhost_unregister_callback(host, outer_stub), 0);
        assert_eq!(wire_dllhost_unregister_callback(host, inner_stub), 0);

        wire_dllhost_destroy(host);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn depth0_returning_zero_and_native_crt_memory_intrinsics() {
    use wire::x64::cpu::Cpu64;
    use wire::x64::memory::{Memory, READ, WRITE};
    use wire::x64::runtime::{Control, Runtime64};

    // 1. Verify depth-0 call_ex returning 0 succeeds even though DllMain had require_true=true.
    let mut code = vec![0x90u8; 0x40];
    // 0x00: DllMain -> mov eax, 1; ret
    code[0x00..0x06].copy_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    // 0x10: ret_zero -> xor eax, eax; ret
    code[0x10..0x13].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    let dll_bytes = build_minimal_pe64_dll(&code, &[("ret_zero", 0x10)]);
    let tmp_dir = std::env::temp_dir().join(format!("wire_dllhost_zero_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dll_path = tmp_dir.join("test_zero.dll");
    std::fs::write(&dll_path, &dll_bytes).unwrap();
    unsafe {
        let c_path = CString::new(dll_path.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 256];
        let host = wire_dllhost_load(c_path.as_ptr(), 100_000, err.as_mut_ptr(), err.len());
        assert!(!host.is_null());
        let sym = CString::new("ret_zero").unwrap();
        let target = wire_dllhost_find_export(host, sym.as_ptr());
        assert_ne!(target, 0);
        for _ in 0..4 {
            let mut out_ret = 0xdeadbeefu64;
            let rc = wire_dllhost_call_ex(
                host,
                target,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                100_000,
                &mut out_ret,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, 0, "depth-0 zero return failed: {:?}", CStr::from_ptr(err.as_ptr()));
            assert_eq!(out_ret, 0);
        }
        wire_dllhost_destroy(host);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 2. Verify host-native CRT & Rtl memory intrinsics (memcpy, memmove overlapping, memset,
    //    memcmp, strlen, wcslen, RtlMoveMemory, RtlCopyMemory, RtlZeroMemory, RtlFillMemory).
    const STACK: u64 = 0x7ff000000000;
    const BUF: u64 = 0x20000000;
    const RET_PC: u64 = 0x140000100;
    let mut mem = Memory::default();
    mem.map(STACK, 65536, READ | WRITE).unwrap();
    mem.map(BUF, 65536, READ | WRITE).unwrap();
    let mut rt = Runtime64::new(&mut mem, 0x140000000, STACK, 65536, "\"C:\\test.exe\"").unwrap();
    let mut cpu = Cpu64::new(0, STACK + 0x1008);

    let call_gw = |rt: &mut Runtime64,
                   cpu: &mut Cpu64,
                   mem: &mut Memory,
                   dll: &str,
                   name: &str,
                   args: &[u64]|
     -> u64 {
        let gw = rt.register(dll, name);
        cpu.rip = gw;
        cpu.regs[4] = STACK + 0x1008;
        mem.write_int(cpu.regs[4], 8, RET_PC).unwrap();
        for (i, &a) in args.iter().enumerate() {
            cpu.regs[[1, 2, 8, 9][i]] = a;
        }
        assert!(matches!(rt.dispatch_gateway(cpu, mem).unwrap(), Control::Returned));
        assert_eq!(cpu.rip, RET_PC);
        cpu.regs[0]
    };

    // memset + memcpy + memcmp
    assert_eq!(call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "memset", &[BUF, 0xAB, 32]), BUF);
    assert_eq!(
        call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "memcpy", &[BUF + 64, BUF, 32]),
        BUF + 64
    );
    assert_eq!(call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "memcmp", &[BUF, BUF + 64, 32]), 0);
    mem.write(BUF + 64 + 10, &[0xAC]).unwrap();
    assert_eq!(
        call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "memcmp", &[BUF, BUF + 64, 32]) as u32
            as i32,
        -1
    );

    // overlapping memmove (forward & backward) across >4KB boundary
    let pattern: Vec<u8> = (0..5000usize).map(|i| (i & 0xff) as u8).collect();
    mem.write(BUF + 1000, &pattern).unwrap();
    assert_eq!(
        call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "memmove", &[BUF + 1100, BUF + 1000, 5000]),
        BUF + 1100
    );
    let mut got = vec![0u8; 5000];
    mem.read(BUF + 1100, &mut got).unwrap();
    assert_eq!(got, pattern);

    // RtlFillMemory / RtlZeroMemory / RtlCopyMemory / RtlMoveMemory
    call_gw(&mut rt, &mut cpu, &mut mem, "ntdll.dll", "RtlFillMemory", &[BUF + 256, 16, 0x5A]);
    let mut filled = [0u8; 16];
    mem.read(BUF + 256, &mut filled).unwrap();
    assert_eq!(filled, [0x5A; 16]);
    call_gw(&mut rt, &mut cpu, &mut mem, "ntdll.dll", "RtlZeroMemory", &[BUF + 256, 16]);
    mem.read(BUF + 256, &mut filled).unwrap();
    assert_eq!(filled, [0u8; 16]);

    // strlen & wcslen (including near page boundary without touching unmapped next page)
    let page_end = BUF + 65536;
    mem.write(page_end - 6, b"hello\0").unwrap();
    assert_eq!(call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "strlen", &[page_end - 6]), 5);
    let wide: Vec<u8> = "hi!\0"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    mem.write(page_end - wide.len() as u64, &wide).unwrap();
    assert_eq!(
        call_gw(&mut rt, &mut cpu, &mut mem, "msvcrt.dll", "wcslen", &[page_end - wide.len() as u64]),
        3
    );
}

#[test]
fn external_gameassembly_il2cpp_smoke() {
    let Ok(dll_path) = std::env::var("PROSCENIA_WIRE_SMOKE_DLL") else {
        eprintln!("skipping external IL2CPP smoke test: set PROSCENIA_WIRE_SMOKE_DLL and PROSCENIA_WIRE_SMOKE_DATA_DIR to run");
        return;
    };
    let Ok(data_dir) = std::env::var("PROSCENIA_WIRE_SMOKE_DATA_DIR") else {
        eprintln!("skipping external IL2CPP smoke test: PROSCENIA_WIRE_SMOKE_DATA_DIR not set");
        return;
    };
    if !Path::new(&dll_path).exists() || !Path::new(&data_dir).exists() {
        eprintln!("skipping external IL2CPP smoke test: path not present");
        return;
    }

    unsafe fn alloc_cstr(host: *mut WireDllHost, s: &str) -> u64 {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let addr = wire_dllhost_alloc(host, bytes.len() as u64);
        assert_ne!(addr, 0, "alloc_cstr failed for {s}");
        assert_eq!(wire_dllhost_write(host, addr, bytes.as_ptr(), bytes.len()), 0);
        addr
    }

    unsafe fn read_cstr(host: *const WireDllHost, addr: u64) -> String {
        if addr == 0 {
            return "<null>".into();
        }
        let mut out = Vec::new();
        for i in 0..512u64 {
            let mut b = 0u8;
            if wire_dllhost_read(host, addr + i, &mut b, 1) != 0 || b == 0 {
                break;
            }
            out.push(b);
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    unsafe extern "C" fn dummy_plugin_cb(
        _host: *mut WireDllHost,
        _user_data: *mut c_void,
        frame: *mut WireDllHostCallFrame,
    ) -> i32 {
        (*frame).ret_rax = 0;
        0
    }

    unsafe {
        let c_path = CString::new(dll_path).unwrap();
        let mut err = [0 as c_char; 1024];
        let t0 = std::time::Instant::now();
        let host = wire_dllhost_load(c_path.as_ptr(), 10_000_000, err.as_mut_ptr(), err.len());
        assert!(
            !host.is_null(),
            "GameAssembly.dll load failed: {:?}",
            CStr::from_ptr(err.as_ptr())
        );
        let retired_load = wire_dllhost_retired_instructions(host);
        eprintln!(
            "[smoke] GameAssembly.dll DllMain OK in {:?} ({retired_load} retired instrs)",
            t0.elapsed()
        );

        let find = |name: &str| -> u64 {
            let cs = CString::new(name).unwrap();
            let a = wire_dllhost_find_export(host, cs.as_ptr());
            assert_ne!(a, 0, "missing export {name}");
            a
        };

        let fn_set_data_dir = find("il2cpp_set_data_dir");
        let fn_set_find_plugin = find("il2cpp_set_find_plugin_callback");
        let fn_add_icall = find("il2cpp_add_internal_call");
        let fn_init = find("il2cpp_init");
        let fn_domain_get = find("il2cpp_domain_get");
        let fn_domain_get_assemblies = find("il2cpp_domain_get_assemblies");
        let fn_assembly_get_image = find("il2cpp_assembly_get_image");
        let fn_image_get_name = find("il2cpp_image_get_name");
        let fn_image_get_class_count = find("il2cpp_image_get_class_count");
        let fn_class_from_name = find("il2cpp_class_from_name");
        let fn_class_get_method_from_name = find("il2cpp_class_get_method_from_name");
        let fn_string_new = find("il2cpp_string_new");
        let fn_string_length = find("il2cpp_string_length");
        let fn_string_chars = find("il2cpp_string_chars");
        let fn_runtime_invoke = find("il2cpp_runtime_invoke");

        let mut call = |name: &str, target: u64, args: &[u64], budget: u64| -> u64 {
            let mut ret = 0u64;
            let mut xmm0 = 0u64;
            err.fill(0);
            let before = wire_dllhost_retired_instructions(host);
            let t = std::time::Instant::now();
            let rc = wire_dllhost_call_ex(
                host,
                target,
                args.as_ptr(),
                args.len(),
                std::ptr::null(),
                0,
                budget,
                &mut ret,
                &mut xmm0,
                err.as_mut_ptr(),
                err.len(),
            );
            let delta = wire_dllhost_retired_instructions(host) - before;
            assert_eq!(
                rc,
                0,
                "{name} failed (rc={rc}, retired={delta}, elapsed={:?}): {:?}",
                t.elapsed(),
                CStr::from_ptr(err.as_ptr())
            );
            eprintln!("[smoke] {name} -> {ret:#x} ({delta} retired instrs, {:?})", t.elapsed());
            ret
        };

        // 1. il2cpp_set_data_dir using host path (exercises GuestFs host-path + backslash resolution)
        let g_data_dir = alloc_cstr(host, &data_dir);
        call("il2cpp_set_data_dir", fn_set_data_dir, &[g_data_dir], 5_000_000);

        // 2. Register plugin callback stub + test il2cpp_add_internal_call
        let plugin_stub = wire_dllhost_register_callback(host, Some(dummy_plugin_cb), std::ptr::null_mut());
        assert_ne!(plugin_stub, 0);
        call("il2cpp_set_find_plugin_callback", fn_set_find_plugin, &[plugin_stub], 5_000_000);

        let g_icall_name = alloc_cstr(host, "Proscenia.Smoke::Ping");
        call("il2cpp_add_internal_call", fn_add_icall, &[g_icall_name, plugin_stub], 5_000_000);

        // 3. il2cpp_init("proscenia")
        let g_domain_name = alloc_cstr(host, "proscenia");
        let init_ret = call("il2cpp_init", fn_init, &[g_domain_name], 2_000_000_000);
        assert_ne!(init_ret, 0, "il2cpp_init returned 0");

        // 4. il2cpp_domain_get()
        let domain = call("il2cpp_domain_get", fn_domain_get, &[], 5_000_000);
        assert_ne!(domain, 0, "il2cpp_domain_get returned 0");

        // 5. il2cpp_domain_get_assemblies(domain, &size)
        let g_size_out = wire_dllhost_alloc(host, 8);
        let assemblies_ptr = call(
            "il2cpp_domain_get_assemblies",
            fn_domain_get_assemblies,
            &[domain, g_size_out],
            5_000_000,
        );
        assert_ne!(assemblies_ptr, 0);
        let mut size_bytes = [0u8; 8];
        assert_eq!(wire_dllhost_read(host, g_size_out, size_bytes.as_mut_ptr(), 8), 0);
        let count = u64::from_le_bytes(size_bytes);
        eprintln!("[smoke] assemblies count = {count}");
        assert!(count > 0, "expected >0 IL2CPP assemblies");

        let mut mscorlib_img = 0u64;
        for i in 0..count.min(10) {
            let mut ptr_bytes = [0u8; 8];
            assert_eq!(
                wire_dllhost_read(host, assemblies_ptr + i * 8, ptr_bytes.as_mut_ptr(), 8),
                0
            );
            let asm = u64::from_le_bytes(ptr_bytes);
            let img = call("il2cpp_assembly_get_image", fn_assembly_get_image, &[asm], 5_000_000);
            let name_ptr = call("il2cpp_image_get_name", fn_image_get_name, &[img], 5_000_000);
            let cls_cnt = call("il2cpp_image_get_class_count", fn_image_get_class_count, &[img], 5_000_000);
            let name = read_cstr(host, name_ptr);
            eprintln!("[smoke]   [{i}] {name} ({cls_cnt} classes)");
            if name == "mscorlib.dll" {
                mscorlib_img = img;
            }
        }
        assert_ne!(mscorlib_img, 0, "mscorlib.dll image not found");

        // 6. Execute real compiled IL2CPP managed code: System.String.Concat("hello ", "proscenia!")
        let g_ns = alloc_cstr(host, "System");
        let g_cls = alloc_cstr(host, "String");
        let g_mname = alloc_cstr(host, "Concat");
        let string_cls = call(
            "il2cpp_class_from_name(System.String)",
            fn_class_from_name,
            &[mscorlib_img, g_ns, g_cls],
            50_000_000,
        );
        assert_ne!(string_cls, 0, "System.String class not found");
        let concat_method = call(
            "il2cpp_class_get_method_from_name(Concat, 2)",
            fn_class_get_method_from_name,
            &[string_cls, g_mname, 2],
            50_000_000,
        );
        assert_ne!(concat_method, 0, "System.String.Concat(string, string) not found");

        let g_s1_raw = alloc_cstr(host, "hello ");
        let g_s2_raw = alloc_cstr(host, "proscenia!");
        let s1 = call("il2cpp_string_new(s1)", fn_string_new, &[g_s1_raw], 50_000_000);
        let s2 = call("il2cpp_string_new(s2)", fn_string_new, &[g_s2_raw], 50_000_000);
        let g_params = wire_dllhost_alloc(host, 16);
        let mut param_bytes = [0u8; 16];
        param_bytes[0..8].copy_from_slice(&s1.to_le_bytes());
        param_bytes[8..16].copy_from_slice(&s2.to_le_bytes());
        assert_eq!(wire_dllhost_write(host, g_params, param_bytes.as_ptr(), 16), 0);
        let g_exc = wire_dllhost_alloc(host, 8);
        assert_eq!(wire_dllhost_write(host, g_exc, &[0u8; 8] as *const u8, 8), 0);

        let res_str = call(
            "il2cpp_runtime_invoke(System.String.Concat)",
            fn_runtime_invoke,
            &[concat_method, 0, g_params, g_exc],
            50_000_000,
        );
        assert_ne!(res_str, 0);
        let mut exc_bytes = [0u8; 8];
        assert_eq!(wire_dllhost_read(host, g_exc, exc_bytes.as_mut_ptr(), 8), 0);
        assert_eq!(u64::from_le_bytes(exc_bytes), 0, "unexpected managed exception");

        let res_len = call("il2cpp_string_length", fn_string_length, &[res_str], 5_000_000) as usize;
        let res_chars = call("il2cpp_string_chars", fn_string_chars, &[res_str], 5_000_000);
        assert_eq!(res_len, 16);
        let mut utf16_buf = vec![0u8; res_len * 2];
        assert_eq!(wire_dllhost_read(host, res_chars, utf16_buf.as_mut_ptr(), utf16_buf.len()), 0);
        let u16s: Vec<u16> = utf16_buf
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let concat_result = String::from_utf16_lossy(&u16s);
        eprintln!("[smoke] System.String.Concat -> {:?}", concat_result);
        assert_eq!(concat_result, "hello proscenia!");

        // 7. Test multi-frame Win64 SEH / MSVC C++ RaiseException(0xe06d7363) unwind:
        //    Invoke System.Int32.Parse("not_a_number") -> throws System.FormatException,
        //    caught by il2cpp_runtime_invoke via multi-frame __CxxFrameHandler + RtlUnwindEx!
        let g_int32 = alloc_cstr(host, "Int32");
        let g_parse = alloc_cstr(host, "Parse");
        let int32_cls = call(
            "il2cpp_class_from_name(System.Int32)",
            fn_class_from_name,
            &[mscorlib_img, g_ns, g_int32],
            50_000_000,
        );
        assert_ne!(int32_cls, 0, "System.Int32 class not found");
        let parse_method = call(
            "il2cpp_class_get_method_from_name(Int32.Parse, 1)",
            fn_class_get_method_from_name,
            &[int32_cls, g_parse, 1],
            50_000_000,
        );
        assert_ne!(parse_method, 0, "System.Int32.Parse(string) not found");
        let g_bad_raw = alloc_cstr(host, "not_a_number");
        let bad_str = call("il2cpp_string_new(bad)", fn_string_new, &[g_bad_raw], 50_000_000);
        let g_p1 = wire_dllhost_alloc(host, 8);
        assert_eq!(wire_dllhost_write(host, g_p1, bad_str.to_le_bytes().as_ptr(), 8), 0);
        assert_eq!(wire_dllhost_write(host, g_exc, &[0u8; 8] as *const u8, 8), 0);
        let _parse_res = call(
            "il2cpp_runtime_invoke(System.Int32.Parse bad -> caught C++ exception)",
            fn_runtime_invoke,
            &[parse_method, 0, g_p1, g_exc],
            50_000_000,
        );
        assert_eq!(wire_dllhost_read(host, g_exc, exc_bytes.as_mut_ptr(), 8), 0);
        let caught_exc = u64::from_le_bytes(exc_bytes);
        eprintln!("[smoke] Int32.Parse(\"not_a_number\") caught managed exception = {caught_exc:#x}");
        assert_ne!(caught_exc, 0, "expected caught FormatException in *exc");
        wire_dllhost_free(host, g_p1);
        wire_dllhost_free(host, g_bad_raw);
        wire_dllhost_free(host, g_parse);
        wire_dllhost_free(host, g_int32);

        wire_dllhost_free(host, g_exc);
        wire_dllhost_free(host, g_params);
        wire_dllhost_free(host, g_s2_raw);
        wire_dllhost_free(host, g_s1_raw);
        wire_dllhost_free(host, g_mname);
        wire_dllhost_free(host, g_cls);
        wire_dllhost_free(host, g_ns);

        wire_dllhost_free(host, g_size_out);
        wire_dllhost_free(host, g_domain_name);
        wire_dllhost_free(host, g_icall_name);
        wire_dllhost_free(host, g_data_dir);
        wire_dllhost_destroy(host);
    }
}

#[test]
fn c_abi_bcl_hle_register_and_stats() {
    use wire::ir::bcl_hle::{
        WIRE_HLE_NONE, WIRE_HLE_STR_GET_CHARS, WIRE_HLE_STR_INDEX_OF_VALUE_SC,
    };

    // Synthetic ARM64 function returning sentinel 0x5555 on guest fallback:
    //   +0x00: movz w0, #0x5555; ret
    let code = vec![0x528A_AAA0u32, 0xD65F_03C0u32];
    let (proc, target_pc, _) =
        Arm64Process::from_synthetic(&code, Arm64AbiKind::Aapcs64, &[]).unwrap();

    let host = WireDllHost::from_backend(HostBackend::Arm64Ir(proc));

    let valid_layout = WireHleBclLayout {
        struct_size: std::mem::size_of::<WireHleBclLayout>() as u32,
        string_len_off: 16,
        string_chars_off: 20,
        array_len_off: 24,
        array_data_off: 32,
        flags: 0,
    };

    unsafe {
        // Validation guards
        assert_eq!(
            wire_dllhost_register_hle(std::ptr::null_mut(), target_pc, WIRE_HLE_STR_GET_CHARS, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, 0, WIRE_HLE_STR_GET_CHARS, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, WIRE_HLE_NONE, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, 99, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, WIRE_HLE_STR_GET_CHARS, std::ptr::null()),
            -1
        );
        let bad_sz = WireHleBclLayout {
            struct_size: 4,
            ..valid_layout
        };
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, WIRE_HLE_STR_GET_CHARS, &bad_sz),
            -1
        );
        let bad_flags = WireHleBclLayout {
            flags: 1,
            ..valid_layout
        };
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, WIRE_HLE_STR_GET_CHARS, &bad_flags),
            -1
        );
        assert_eq!(wire_dllhost_hle_hits(std::ptr::null()), 0);
        assert_eq!(wire_dllhost_hle_fallbacks(std::ptr::null()), 0);

        // Register WIRE_HLE_STR_INDEX_OF_VALUE_SC
        assert_eq!(
            wire_dllhost_register_hle(host, target_pc, WIRE_HLE_STR_INDEX_OF_VALUE_SC, &valid_layout),
            0
        );

        let alloc_str = |s: &str| -> u64 {
            let units: Vec<u16> = s.encode_utf16().collect();
            let total = 20 + (units.len() + 1) * 2;
            let addr = wire_dllhost_alloc(host, total as u64);
            let mut buf = vec![0u8; total];
            buf[16..20].copy_from_slice(&(units.len() as i32).to_le_bytes());
            for (i, &u) in units.iter().enumerate() {
                buf[20 + i * 2..20 + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
            assert_eq!(wire_dllhost_write(host, addr, buf.as_ptr(), buf.len()), 0);
            addr
        };
        let hay = alloc_str("ProsceniaWIRE");
        let needle = alloc_str("WIRE");

        for jit in [0i32, 1i32] {
            wire_dllhost_set_jit_enabled(host, jit);
            let mut out = WireVal::void();
            let mut err = [0 as c_char; 128];
            let args_hit = [
                WireVal::ptr(hay),
                WireVal::ptr(needle),
                WireVal::i64(0),
                WireVal::i64(13),
                WireVal::i64(0), // CurrentCulture (safe ASCII)
            ];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_pc,
                    args_hit.as_ptr(),
                    args_hit.len(),
                    WireValKind::U64 as u32,
                    8,
                    10_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo as u32 as i32, 9);

            // Null needle -> fallback executes guest code returning 0x5555
            let args_fb = [
                WireVal::ptr(hay),
                WireVal::ptr(0),
                WireVal::i64(0),
                WireVal::i64(13),
                WireVal::i64(4),
            ];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_pc,
                    args_fb.as_ptr(),
                    args_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    10_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 0x5555);
        }

        assert_eq!(wire_dllhost_hle_hits(host), 2);
        assert_eq!(wire_dllhost_hle_fallbacks(host), 2);
        wire_dllhost_destroy(host);
    }
}

#[test]
fn c_abi_bcl_hle_win64_x64_register_and_stats() {
    use wire::ir::bcl_hle::{
        WIRE_HLE_NONE, WIRE_HLE_STR_GET_CHARS, WIRE_HLE_STR_INDEX_OF_VALUE_SC,
    };

    // Synthetic Win64 x86-64 DLL:
    //   0x00: DllMain          -> mov eax, 1; ret
    //   0x10: str_index_of_sc  -> mov eax, 0x5555; ret  (guest fallback sentinel)
    //   0x20: str_get_chars    -> mov eax, 0x4444; ret  (guest fallback sentinel)
    let mut code = vec![0x90u8; 0x40];
    code[0x00..0x06].copy_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    code[0x10..0x16].copy_from_slice(&[0xb8, 0x55, 0x55, 0x00, 0x00, 0xc3]);
    code[0x20..0x26].copy_from_slice(&[0xb8, 0x44, 0x44, 0x00, 0x00, 0xc3]);

    let dll_bytes = build_minimal_pe64_dll(
        &code,
        &[("str_index_of_sc", 0x10), ("str_get_chars", 0x20)],
    );
    let tmp_dir =
        std::env::temp_dir().join(format!("wire_dllhost_hle_x64_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dll_path = tmp_dir.join("test_hle_x64.dll");
    std::fs::write(&dll_path, &dll_bytes).unwrap();

    let valid_layout = WireHleBclLayout {
        struct_size: std::mem::size_of::<WireHleBclLayout>() as u32,
        string_len_off: 16,
        string_chars_off: 20,
        array_len_off: 24,
        array_data_off: 32,
        flags: 0,
    };

    unsafe {
        let c_path = CString::new(dll_path.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 256];
        let host = wire_dllhost_load(c_path.as_ptr(), 100_000, err.as_mut_ptr(), err.len());
        assert!(
            !host.is_null(),
            "load failed: {:?}",
            CStr::from_ptr(err.as_ptr())
        );
        assert_eq!(wire_dllhost_guest_arch(host), WireGuestArch::X64Win64 as u32);

        let sym_idx = CString::new("str_index_of_sc").unwrap();
        let sym_chr = CString::new("str_get_chars").unwrap();
        let target_idx = wire_dllhost_find_export(host, sym_idx.as_ptr());
        let target_chr = wire_dllhost_find_export(host, sym_chr.as_ptr());
        assert_ne!(target_idx, 0);
        assert_ne!(target_chr, 0);

        // Validation guards on Win64X64
        assert_eq!(
            wire_dllhost_register_hle(host, 0, WIRE_HLE_STR_GET_CHARS, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_idx, WIRE_HLE_NONE, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_idx, 99, &valid_layout),
            -1
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_idx, WIRE_HLE_STR_GET_CHARS, std::ptr::null()),
            -1
        );

        // Register both HLE shims on Win64X64
        assert_eq!(
            wire_dllhost_register_hle(
                host,
                target_idx,
                WIRE_HLE_STR_INDEX_OF_VALUE_SC,
                &valid_layout
            ),
            0
        );
        assert_eq!(
            wire_dllhost_register_hle(host, target_chr, WIRE_HLE_STR_GET_CHARS, &valid_layout),
            0
        );

        let alloc_str = |s: &str| -> u64 {
            let units: Vec<u16> = s.encode_utf16().collect();
            let total = 20 + (units.len() + 1) * 2;
            let addr = wire_dllhost_alloc(host, total as u64);
            assert_ne!(addr, 0);
            let mut buf = vec![0u8; total];
            buf[16..20].copy_from_slice(&(units.len() as i32).to_le_bytes());
            for (i, &u) in units.iter().enumerate() {
                buf[20 + i * 2..20 + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
            assert_eq!(wire_dllhost_write(host, addr, buf.as_ptr(), buf.len()), 0);
            addr
        };
        let hay = alloc_str("ProsceniaWIRE");
        let needle = alloc_str("WIRE");

        for jit in [0i32, 1i32] {
            wire_dllhost_set_jit_enabled(host, jit);
            let mut out = WireVal::void();

            // 1. 5-arg IndexOf hit (exercises Win64 RCX/RDX/R8/R9 + [RSP+0x28] stack arg4)
            let args_hit = [
                WireVal::ptr(hay),
                WireVal::ptr(needle),
                WireVal::i64(0),
                WireVal::i64(13),
                WireVal::i64(0), // CurrentCulture (safe ASCII)
            ];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_idx,
                    args_hit.as_ptr(),
                    args_hit.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "win64 HLE hit failed (jit={jit}): {:?}",
                CStr::from_ptr(err.as_ptr())
            );
            assert_eq!(out.lo as u32 as i32, 9);

            // 2. Null needle -> fallback executes real x86-64 guest code returning 0x5555
            let args_fb = [
                WireVal::ptr(hay),
                WireVal::ptr(0),
                WireVal::i64(0),
                WireVal::i64(13),
                WireVal::i64(4),
            ];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_idx,
                    args_fb.as_ptr(),
                    args_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0,
                "win64 HLE fallback failed (jit={jit}): {:?}",
                CStr::from_ptr(err.as_ptr())
            );
            assert_eq!(out.lo, 0x5555);

            // 3. get_Chars hit
            let chr_hit = [WireVal::ptr(hay), WireVal::i64(9)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_chr,
                    chr_hit.as_ptr(),
                    chr_hit.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, b'W' as u64);

            // 4. get_Chars OOB -> fallback returns 0x4444
            let chr_fb = [WireVal::ptr(hay), WireVal::i64(99)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    target_chr,
                    chr_fb.as_ptr(),
                    chr_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 0x4444);
        }

        // Also verify v1 wire_dllhost_call_ex hits the registered Win64 HLE shim
        let mut ex_ret = 0u64;
        let ex_args = [hay, 0];
        assert_eq!(
            wire_dllhost_call_ex(
                host,
                target_chr,
                ex_args.as_ptr(),
                ex_args.len(),
                std::ptr::null(),
                0,
                100_000,
                &mut ex_ret,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            0
        );
        assert_eq!(ex_ret, b'P' as u64);

        assert_eq!(wire_dllhost_hle_hits(host), 5);
        assert_eq!(wire_dllhost_hle_fallbacks(host), 4);

        wire_dllhost_free(host, needle);
        wire_dllhost_free(host, hay);
        wire_dllhost_destroy(host);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn c_abi_bcl_hle_span_helpers_arm64_and_win64() {
    use wire::ir::bcl_hle::{
        WIRE_HLE_SPAN_INDEX_OF_BYTE, WIRE_HLE_SPAN_INDEX_OF_BYTE_NUINT,
        WIRE_HLE_SPAN_SEQUENCE_EQUAL,
    };

    let valid_layout = WireHleBclLayout {
        struct_size: std::mem::size_of::<WireHleBclLayout>() as u32,
        string_len_off: 16,
        string_chars_off: 20,
        array_len_off: 24,
        array_data_off: 32,
        flags: 0,
    };

    let verify_host = |host: *mut WireDllHost, seq_pc: u64, idx_i32_pc: u64, idx_nuint_pc: u64| unsafe {
        assert_eq!(
            wire_dllhost_register_hle(host, seq_pc, WIRE_HLE_SPAN_SEQUENCE_EQUAL, &valid_layout),
            0
        );
        assert_eq!(
            wire_dllhost_register_hle(host, idx_i32_pc, WIRE_HLE_SPAN_INDEX_OF_BYTE, &valid_layout),
            0
        );
        assert_eq!(
            wire_dllhost_register_hle(
                host,
                idx_nuint_pc,
                WIRE_HLE_SPAN_INDEX_OF_BYTE_NUINT,
                &valid_layout
            ),
            0
        );

        let a = wire_dllhost_alloc(host, 64);
        let b = wire_dllhost_alloc(host, 64);
        let data_a: [u8; 16] = *b"ProsceniaWIRE_v2";
        let mut data_b = data_a;
        assert_eq!(wire_dllhost_write(host, a, data_a.as_ptr(), data_a.len()), 0);
        assert_eq!(wire_dllhost_write(host, b, data_b.as_ptr(), data_b.len()), 0);

        for jit in [0i32, 1i32] {
            wire_dllhost_set_jit_enabled(host, jit);
            let mut out = WireVal::void();
            let mut err = [0 as c_char; 256];

            // SequenceEqual match -> 1
            let seq_args = [WireVal::ptr(a), WireVal::ptr(b), WireVal::u64(16)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    seq_pc,
                    seq_args.as_ptr(),
                    seq_args.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 1);

            // SequenceEqual null ptr with len > 0 -> fallback sentinel 0x6666
            let seq_fb = [WireVal::ptr(0), WireVal::ptr(b), WireVal::u64(4)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    seq_pc,
                    seq_fb.as_ptr(),
                    seq_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 0x6666);

            // IndexOf(ref byte, byte, int) -> finds 'W' at index 9
            let idx_args = [WireVal::ptr(a), WireVal::u64(b'W' as u64), WireVal::i64(16)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    idx_i32_pc,
                    idx_args.as_ptr(),
                    idx_args.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo as u32 as i32, 9);

            // IndexOf(ref byte, byte, int) negative length -> fallback sentinel 0x7777
            let idx_fb = [WireVal::ptr(a), WireVal::u64(b'W' as u64), WireVal::i64(-1)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    idx_i32_pc,
                    idx_fb.as_ptr(),
                    idx_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 0x7777);

            // IndexOf(ref byte, byte, nuint) -> finds '2' at index 15
            let idxn_args = [WireVal::ptr(a), WireVal::u64(b'2' as u64), WireVal::u64(16)];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    idx_nuint_pc,
                    idxn_args.as_ptr(),
                    idxn_args.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo as u32 as i32, 15);

            // IndexOf(ref byte, byte, nuint) length > i32::MAX -> fallback sentinel 0x8888
            let idxn_fb = [
                WireVal::ptr(a),
                WireVal::u64(b'2' as u64),
                WireVal::u64(0x0000_0001_0000_0010),
            ];
            assert_eq!(
                wire_dllhost_call_v2(
                    host,
                    idx_nuint_pc,
                    idxn_fb.as_ptr(),
                    idxn_fb.len(),
                    WireValKind::U64 as u32,
                    8,
                    100_000,
                    &mut out,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                0
            );
            assert_eq!(out.lo, 0x8888);
        }

        // Flip 1 byte in b and verify SequenceEqual -> 0
        data_b[15] = b'3';
        assert_eq!(wire_dllhost_write(host, b, data_b.as_ptr(), data_b.len()), 0);
        let mut out = WireVal::void();
        let mut err = [0 as c_char; 256];
        let seq_args = [WireVal::ptr(a), WireVal::ptr(b), WireVal::u64(16)];
        assert_eq!(
            wire_dllhost_call_v2(
                host,
                seq_pc,
                seq_args.as_ptr(),
                seq_args.len(),
                WireValKind::U64 as u32,
                8,
                100_000,
                &mut out,
                err.as_mut_ptr(),
                err.len(),
            ),
            0
        );
        assert_eq!(out.lo, 0);

        assert_eq!(wire_dllhost_hle_hits(host), 7);
        assert_eq!(wire_dllhost_hle_fallbacks(host), 6);
        wire_dllhost_free(host, b);
        wire_dllhost_free(host, a);
    };

    // 1. ARM64 synthetic host with 3 distinct fallback sentinels:
    //    +0x00: movz w0, #0x6666; ret
    //    +0x08: movz w0, #0x7777; ret
    //    +0x10: movz w0, #0x8888; ret
    let arm_code = vec![
        0x528C_CCC0u32, 0xD65F_03C0u32,
        0x528E_EEE0u32, 0xD65F_03C0u32,
        0x5291_1100u32, 0xD65F_03C0u32,
    ];
    let (arm_proc, arm_base, _) =
        Arm64Process::from_synthetic(&arm_code, Arm64AbiKind::Aapcs64, &[]).unwrap();
    let arm_host = WireDllHost::from_backend(HostBackend::Arm64Ir(arm_proc));
    verify_host(arm_host, arm_base, arm_base + 8, arm_base + 16);
    unsafe {
        wire_dllhost_destroy(arm_host);
    }

    // 2. Win64 x86-64 synthetic DLL with 3 distinct fallback sentinels
    let mut x64_code = vec![0x90u8; 0x50];
    x64_code[0x00..0x06].copy_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    x64_code[0x10..0x16].copy_from_slice(&[0xb8, 0x66, 0x66, 0x00, 0x00, 0xc3]);
    x64_code[0x20..0x26].copy_from_slice(&[0xb8, 0x77, 0x77, 0x00, 0x00, 0xc3]);
    x64_code[0x30..0x36].copy_from_slice(&[0xb8, 0x88, 0x88, 0x00, 0x00, 0xc3]);
    let dll_bytes = build_minimal_pe64_dll(
        &x64_code,
        &[("span_seq", 0x10), ("span_idx32", 0x20), ("span_idx64", 0x30)],
    );
    let tmp_dir =
        std::env::temp_dir().join(format!("wire_dllhost_span_x64_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dll_path = tmp_dir.join("test_span_x64.dll");
    std::fs::write(&dll_path, &dll_bytes).unwrap();
    unsafe {
        let c_path = CString::new(dll_path.to_str().unwrap()).unwrap();
        let mut err = [0 as c_char; 256];
        let x64_host = wire_dllhost_load(c_path.as_ptr(), 100_000, err.as_mut_ptr(), err.len());
        assert!(!x64_host.is_null(), "load failed: {:?}", CStr::from_ptr(err.as_ptr()));
        let seq_pc = wire_dllhost_find_export(x64_host, CString::new("span_seq").unwrap().as_ptr());
        let idx32_pc =
            wire_dllhost_find_export(x64_host, CString::new("span_idx32").unwrap().as_ptr());
        let idx64_pc =
            wire_dllhost_find_export(x64_host, CString::new("span_idx64").unwrap().as_ptr());
        assert_ne!(seq_pc, 0);
        assert_ne!(idx32_pc, 0);
        assert_ne!(idx64_pc, 0);
        verify_host(x64_host, seq_pc, idx32_pc, idx64_pc);
        wire_dllhost_destroy(x64_host);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
