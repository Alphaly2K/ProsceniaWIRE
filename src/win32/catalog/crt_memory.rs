use super::{ApiId, ArchitecturePlan, Contract, ExecutionPolicy, Parameter, ReturnConvention};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrtMemoryApi {
    Memcpy,
    Memmove,
    Memset,
    Memcmp,
    Strlen,
    Wcslen,
    RtlMoveMemory,
    RtlCopyMemory,
    RtlZeroMemory,
    RtlFillMemory,
}

const fn rtl_decl(
    id: CrtMemoryApi,
    name: &'static str,
    parameters: &'static [Parameter],
) -> Contract {
    Contract::new(
        ApiId::CrtMemory(id),
        name,
        parameters,
        ReturnConvention::Void,
        "Win64 checked guest memory block operation with exact guard-page and code-page invalidation semantics",
        [
            ArchitecturePlan {
                dlls: &[],
                execution: ExecutionPolicy::Absent,
            },
            ArchitecturePlan {
                dlls: &["ntdll.dll", "kernel32.dll", "kernelbase.dll"],
                execution: ExecutionPolicy::Typed,
            },
        ],
    )
}

const fn crt_decl(
    id: CrtMemoryApi,
    name: &'static str,
    parameters: &'static [Parameter],
    returns: ReturnConvention,
) -> Contract {
    Contract::new(
        ApiId::CrtMemory(id),
        name,
        parameters,
        returns,
        "Win64 checked guest CRT memory/string intrinsic with exact guard-page and code-page invalidation semantics",
        [
            ArchitecturePlan {
                dlls: &[],
                execution: ExecutionPolicy::Absent,
            },
            ArchitecturePlan {
                dlls: &["msvcrt.dll", "ntdll.dll", "vcruntime140.dll", "ucrtbase.dll"],
                execution: ExecutionPolicy::Typed,
            },
        ],
    )
}

use Parameter::{Int32 as I, Pointer as P, Uint8 as B};
use ReturnConvention::{Pointer as H, Uint32 as U};

pub static CRT_MEMORY_CONTRACTS: [Contract; 10] = [
    crt_decl(CrtMemoryApi::Memcpy, "memcpy", &[P, P, P], H),
    crt_decl(CrtMemoryApi::Memmove, "memmove", &[P, P, P], H),
    crt_decl(CrtMemoryApi::Memset, "memset", &[P, I, P], H),
    crt_decl(CrtMemoryApi::Memcmp, "memcmp", &[P, P, P], U),
    crt_decl(CrtMemoryApi::Strlen, "strlen", &[P], H),
    crt_decl(CrtMemoryApi::Wcslen, "wcslen", &[P], H),
    rtl_decl(CrtMemoryApi::RtlMoveMemory, "RtlMoveMemory", &[P, P, P]),
    rtl_decl(CrtMemoryApi::RtlCopyMemory, "RtlCopyMemory", &[P, P, P]),
    rtl_decl(CrtMemoryApi::RtlZeroMemory, "RtlZeroMemory", &[P, P]),
    rtl_decl(CrtMemoryApi::RtlFillMemory, "RtlFillMemory", &[P, P, B]),
];
