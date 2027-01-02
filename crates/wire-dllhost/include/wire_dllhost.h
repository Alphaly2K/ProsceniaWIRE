#ifndef WIRE_DLLHOST_H
#define WIRE_DLLHOST_H

/*
 * Pure C11 ABI contract for libwire_dllhost.{dylib,so}.
 * Headless, zero-JIT multi-architecture guest binary interpreter host built on
 * ProsceniaWIRE (Win64 x86-64 PE32+, Linux/Android ARM64 ELF64, macOS/iOS
 * ARM64 Mach-O 64).
 *
 * All v1 types and symbols remain intact for 100% backward compatibility.
 *
 * License: LGPL-2.1-only (see LICENSE).
 */

#include <stddef.h>
#include <stdint.h>

#define WIRE_DLLHOST_ABI_VERSION 2u

#define WIRE_DLLHOST_RET_FLAG_XMM0 (1u << 0)

/* Guest architecture / calling-convention ABI identifiers (v2). */
#define WIRE_GUEST_ARCH_UNKNOWN       0u
#define WIRE_GUEST_ARCH_X64_WIN64     1u
#define WIRE_GUEST_ARCH_ARM64_AAPCS64 2u
#define WIRE_GUEST_ARCH_ARM64_DARWIN  3u
#define WIRE_GUEST_ARCH_ARM64_WIN64   4u

/* Typed value kinds for wire_dllhost_val_t (v2). */
#define WIRE_VAL_VOID            0u
#define WIRE_VAL_I64             1u
#define WIRE_VAL_U64             2u
#define WIRE_VAL_F32             3u
#define WIRE_VAL_F64             4u
#define WIRE_VAL_PTR             5u
#define WIRE_VAL_VEC2            6u
#define WIRE_VAL_VEC3            7u
#define WIRE_VAL_VEC4            8u
#define WIRE_VAL_STRUCT_INDIRECT 9u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WireDllHost WireDllHost;

/*
 * Snapshot of Win64 x86-64 calling-convention state upon entering a registered
 * synthetic guest-to-host callback stub.
 *
 * On entry:
 *   rcx, rdx, r8, r9 : GP argument registers (slots 0..3)
 *   xmm0..xmm3       : low 64 bits of XMM0..XMM3 (FP slots 0..3)
 *   rsp              : guest RSP at function entry before prologue:
 *                        [rsp + 0x00] = guest return address
 *                        [rsp + 0x08..0x27] = 32-byte Win64 shadow space
 *                        [rsp + 0x28 + (k - 4) * 8] = argument slot k (k >= 4)
 *
 * On return from callback (return 0 for success; non-zero aborts with rc=-5):
 *   ret_rax          : value written to guest RAX
 *   ret_xmm0         : value written to low 64 bits of guest XMM0
 *   ret_flags        : set WIRE_DLLHOST_RET_FLAG_XMM0 to write ret_xmm0
 */
typedef struct wire_dllhost_call_frame {
    uint64_t rcx;
    uint64_t rdx;
    uint64_t r8;
    uint64_t r9;
    uint64_t xmm0;
    uint64_t xmm1;
    uint64_t xmm2;
    uint64_t xmm3;
    uint64_t rsp;
    uint64_t ret_rax;
    uint64_t ret_xmm0;
    uint32_t ret_flags;
    uint32_t reserved;
} wire_dllhost_call_frame_t;

typedef int32_t (*wire_dllhost_callback_fn)(
    WireDllHost *host,
    void *user_data,
    wire_dllhost_call_frame_t *frame
);

uint32_t wire_dllhost_abi_version(void);

WireDllHost *wire_dllhost_load(
    const char *dll_path,
    uint64_t init_budget,
    char *err,
    size_t err_cap
);

void wire_dllhost_destroy(WireDllHost *host);

uint64_t wire_dllhost_find_export(const WireDllHost *host, const char *name);

uint64_t wire_dllhost_alloc(WireDllHost *host, uint64_t size);

int32_t wire_dllhost_free(WireDllHost *host, uint64_t addr);

int32_t wire_dllhost_write(
    WireDllHost *host,
    uint64_t addr,
    const uint8_t *data,
    size_t len
);

int32_t wire_dllhost_read(
    const WireDllHost *host,
    uint64_t addr,
    uint8_t *out,
    size_t len
);

uint64_t wire_dllhost_register_callback(
    WireDllHost *host,
    wire_dllhost_callback_fn cb,
    void *user_data
);

int32_t wire_dllhost_unregister_callback(WireDllHost *host, uint64_t guest_addr);

int32_t wire_dllhost_call_ex(
    WireDllHost *host,
    uint64_t target,
    const uint64_t *args,
    size_t nargs,
    const uint64_t *fp_args,
    uint8_t fp_mask,
    uint64_t budget,
    uint64_t *out_ret,
    uint64_t *out_xmm0,
    char *err,
    size_t err_cap
);

int32_t wire_dllhost_set_jit_enabled(WireDllHost *host, int32_t enabled);

uint64_t wire_dllhost_retired_instructions(const WireDllHost *host);

/* -------------------------------------------------------------------------
 * v2 Architecture-Agnostic Typed Call & Callback ABI (additive)
 * ------------------------------------------------------------------------- */

typedef struct wire_dllhost_val {
    uint32_t kind; /* WIRE_VAL_* */
    uint32_t size; /* byte size for WIRE_VAL_STRUCT_INDIRECT / value width */
    uint64_t lo;   /* i64/u64/ptr/f32(lo32)/f64/vec.xy/struct_indirect addr */
    uint64_t hi;   /* vec.z(lo32)/vec.w(hi32) */
} wire_dllhost_val_t;

typedef struct wire_dllhost_sig {
    uint32_t ret_kind;               /* WIRE_VAL_* */
    uint32_t ret_size;               /* byte size for struct return */
    const uint32_t *param_kinds;     /* array of param_count WIRE_VAL_* */
    const uint32_t *param_sizes;     /* optional array of param_count byte sizes (NULL = default) */
    size_t param_count;
} wire_dllhost_sig_t;

typedef int32_t (*wire_dllhost_callback_v2_fn)(
    WireDllHost *host,
    void *user_data,
    const wire_dllhost_val_t *args,
    size_t nargs,
    wire_dllhost_val_t *out_ret
);

uint32_t wire_dllhost_guest_arch(const WireDllHost *host);

int32_t wire_dllhost_call_v2(
    WireDllHost *host,
    uint64_t target,
    const wire_dllhost_val_t *args,
    size_t nargs,
    uint32_t ret_kind,
    uint32_t ret_size,
    uint64_t budget,
    wire_dllhost_val_t *out_ret,
    char *err,
    size_t err_cap
);

uint64_t wire_dllhost_register_callback_v2(
    WireDllHost *host,
    const wire_dllhost_sig_t *sig,
    wire_dllhost_callback_v2_fn cb,
    void *user_data
);

/* -------------------------------------------------------------------------
 * Standard .NET BCL Native HLE Shim Extension (additive, pure C11)
 *
 * Strictly fail-closed leaf shims for hot standard .NET BCL methods on
 * AArch64 and Win64 x86-64 IL2CPP guests. Any null pointer, out-of-bounds
 * index/count, unsupported comparison option, non-ASCII / collation-sensitive
 * culture input, or unmapped/unreadable guest page falls back verbatim to the
 * real guest method without mutating any guest register or memory.
 * ------------------------------------------------------------------------- */

/* No-op / unregistered sentinel. */
#define WIRE_HLE_NONE                        0u
/* int System.String::IndexOf(string value, int startIndex, int count, StringComparison comparisonType)
 * AArch64 IL2CPP: x0=this, x1=value, w2=startIndex, w3=count, w4=comparisonType -> w0 (i32). */
#define WIRE_HLE_STR_INDEX_OF_VALUE_SC       1u
/* int System.String::IndexOf(string value, int startIndex, StringComparison comparisonType)
 * AArch64 IL2CPP: x0=this, x1=value, w2=startIndex, w3=comparisonType -> w0 (i32). */
#define WIRE_HLE_STR_INDEX_OF_VALUE_START_SC 2u
/* int System.String::IndexOf(char value, int startIndex, int count)
 * AArch64 IL2CPP: x0=this, w1=value(u16), w2=startIndex, w3=count -> w0 (i32). */
#define WIRE_HLE_STR_INDEX_OF_CHAR_COUNT     3u
/* char System.String::get_Chars(int index)
 * AArch64 IL2CPP: x0=this, w1=index -> w0 (zero-extended u16). */
#define WIRE_HLE_STR_GET_CHARS               4u
/* bool System.String::EqualsHelper(string strA, string strB)
 * (also exact for 2-arg ordinal String.Equals(a, b) / this.Equals(b); null either arg falls back)
 * AArch64 IL2CPP: x0=strA, x1=strB -> w0 (0 or 1). */
#define WIRE_HLE_STR_EQUALS_ORDINAL          5u
/* int System.String::CompareOrdinal(string strA, int indexA, string strB, int indexB, int length)
 * AArch64 IL2CPP: x0=strA, w1=indexA, x2=strB, w3=indexB, w4=length -> w0 (i32). */
#define WIRE_HLE_STR_COMPARE_ORDINAL         6u
/* int System.Globalization.CompareInfo::IndexOf(string source, string value, int startIndex, int count, CompareOptions options)
 * AArch64 IL2CPP: x0=this, x1=source, x2=value, w3=startIndex, w4=count, w5=options -> w0 (i32). */
#define WIRE_HLE_COMPARE_INFO_INDEX_OF_5     7u
/* int Mono.Globalization.Unicode.SimpleCollator::IndexOf(string s, string target, int start, int length, CompareOptions opt)
 * AArch64 IL2CPP: x0=this, x1=s, x2=target, w3=start, w4=length, w5=opt -> w0 (i32). */
#define WIRE_HLE_SIMPLE_COLLATOR_INDEX_OF_5  8u
/* bool System.SpanHelpers::SequenceEqual(ref byte first, ref byte second, nuint length)
 * AArch64 IL2CPP: x0=first, x1=second, x2=length(u64) -> w0 (0 or 1).
 * Win64 x86-64:   rcx=first, rdx=second, r8=length(u64) -> eax (0 or 1). */
#define WIRE_HLE_SPAN_SEQUENCE_EQUAL         9u
/* int System.SpanHelpers::IndexOf(ref byte searchSpace, byte value, int length)
 * AArch64 IL2CPP: x0=searchSpace, w1=value(u8), w2=length(i32) -> w0 (i32).
 * Win64 x86-64:   rcx=searchSpace, dl=value(u8), r8d=length(i32) -> eax (i32). */
#define WIRE_HLE_SPAN_INDEX_OF_BYTE          10u
/* int System.SpanHelpers::IndexOf(ref byte searchSpace, byte value, nuint length)
 * AArch64 IL2CPP: x0=searchSpace, w1=value(u8), x2=length(u64) -> w0 (i32).
 * Win64 x86-64:   rcx=searchSpace, dl=value(u8), r8=length(u64) -> eax (i32). */
#define WIRE_HLE_SPAN_INDEX_OF_BYTE_NUINT    11u

typedef struct wire_hle_bcl_layout {
    uint32_t struct_size;      /* MUST equal sizeof(wire_hle_bcl_layout_t) */
    uint32_t string_len_off;   /* byte offset of int32_t length in Il2CppString (e.g. 16) */
    uint32_t string_chars_off; /* byte offset of uint16_t chars[0] in Il2CppString (e.g. 20) */
    uint32_t array_len_off;    /* byte offset of length in Il2CppArray (0 if unused) */
    uint32_t array_data_off;   /* byte offset of data[0] in Il2CppArray (0 if unused) */
    uint32_t flags;            /* reserved, MUST be 0 */
} wire_hle_bcl_layout_t;

/*
 * Register a standard .NET BCL native HLE shim at guest code address `guest_pc`.
 * Returns 0 on success (including when WIRE_DISABLE_BCL_HLE=1 cleanly skips
 * registration for A/B testing), or -1 on invalid arguments / unsupported backend.
 */
int32_t wire_dllhost_register_hle(
    WireDllHost *host,
    uint64_t guest_pc,
    uint32_t hle_kind,
    const wire_hle_bcl_layout_t *layout
);

/* Total HLE invocations satisfied directly in native Rust across all guest vCPUs. */
uint64_t wire_dllhost_hle_hits(const WireDllHost *host);

/* Total HLE invocations that fell back cleanly to real guest code across all guest vCPUs. */
uint64_t wire_dllhost_hle_fallbacks(const WireDllHost *host);

#ifdef __cplusplus
}
#endif

#endif /* WIRE_DLLHOST_H */
