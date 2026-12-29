#ifndef WIRE_DLLHOST_H
#define WIRE_DLLHOST_H

/*
 * Pure C11 ABI contract for libwire_dllhost.{dylib,so}.
 * Headless, zero-JIT PE32+ (Win64 x86-64) DLL interpreter host built on
 * ProsceniaWIRE.
 *
 * License: LGPL-2.1-only (see LICENSE).
 */

#include <stddef.h>
#include <stdint.h>

#define WIRE_DLLHOST_ABI_VERSION 1u

#define WIRE_DLLHOST_RET_FLAG_XMM0 (1u << 0)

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

#ifdef __cplusplus
}
#endif

#endif /* WIRE_DLLHOST_H */
