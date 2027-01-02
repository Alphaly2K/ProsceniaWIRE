use std::path::PathBuf;
use std::process::Command;

fn has_clang_arm64() -> bool {
    cfg!(target_os = "macos")
        && Command::new("clang")
            .args(["--version"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
}

fn find_wire_dllhost_dylib() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_root = manifest.parent()?.parent()?;
    let candidates = [
        ws_root.join("target/release/libwire_dllhost.dylib"),
        ws_root.join("target/debug/libwire_dllhost.dylib"),
        manifest.join("target/release/libwire_dllhost.dylib"),
        manifest.join("target/debug/libwire_dllhost.dylib"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn live_arm64_macho_dylib_via_v2_abi() {
    if !has_clang_arm64() {
        eprintln!("skipping live_arm64_macho_dylib_via_v2_abi: clang/macOS unavailable");
        return;
    }
    let Some(dylib_path) = find_wire_dllhost_dylib() else {
        eprintln!("skipping live_arm64_macho_dylib_via_v2_abi: libwire_dllhost.dylib not built yet");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!("wire_arm64_live_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let guest_c = tmp_dir.join("guest.c");
    let guest_dylib = tmp_dir.join("libguest_arm64.dylib");
    std::fs::write(
        &guest_c,
        r#"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float x, y; } Vec2;
typedef struct { float x, y, z; } Vec3;
typedef struct { float x, y, z, w; } Vec4;

int64_t add_i64(int64_t a, int64_t b) { return a + b; }

float mix_f32(float a, float b, float c) { return a * b * c; }

double mix_f64(int32_t a, double b, int32_t c, double d) {
    return (double)a * b + (double)c * d;
}

Vec2 make_vec2(float x, float y) { Vec2 v = { x, y }; return v; }
Vec3 make_vec3(float x, float y, float z) { Vec3 v = { x, y, z }; return v; }
Vec4 make_vec4(float x, float y, float z, float w) { Vec4 v = { x, y, z, w }; return v; }

float dot_vec3(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

uint64_t heap_copy_sum(const uint8_t *src, size_t n) {
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) return 0;
    memcpy(buf, src, n);
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) s += buf[i];
    free(buf);
    return s;
}

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int64_t g_counter = 10;

int64_t mutex_inc(int64_t delta) {
    pthread_mutex_lock(&g_mu);
    g_counter += delta;
    int64_t v = g_counter;
    pthread_mutex_unlock(&g_mu);
    return v;
}

static __thread int64_t g_tls_val = 100;

int64_t tls_bump(int64_t delta) {
    g_tls_val += delta;
    return g_tls_val;
}

typedef double (*host_cb_t)(int64_t a, float b, Vec3 v);

double call_host_cb(host_cb_t cb, int64_t a, float b, Vec3 v) {
    return cb(a, b, v) + 0.5;
}
"#,
    )
    .unwrap();

    let st_guest = Command::new("clang")
        .args([
            "-shared",
            "-arch",
            "arm64",
            "-O1",
            "-o",
            guest_dylib.to_str().unwrap(),
            guest_c.to_str().unwrap(),
        ])
        .status()
        .expect("clang guest build");
    assert!(st_guest.success(), "failed to compile guest ARM64 dylib");

    let header_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    let host_c = tmp_dir.join("host_test.c");
    let host_bin = tmp_dir.join("host_test");
    std::fs::write(
        &host_c,
        r#"
#include "wire_dllhost.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bits_f32(uint64_t b) { uint32_t u = (uint32_t)b; float f; memcpy(&f, &u, 4); return f; }
static uint64_t f64_bits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static double bits_f64(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }

static int32_t test_cb(WireDllHost *host, void *ud, const wire_dllhost_val_t *args, size_t nargs, wire_dllhost_val_t *out) {
    (void)host;
    int *hits = (int *)ud;
    if (nargs != 3 || !args || !out) return -1;
    (*hits)++;
    int64_t a = (int64_t)args[0].lo;
    float b = bits_f32(args[1].lo);
    float vx = bits_f32(args[2].lo);
    float vy = bits_f32(args[2].lo >> 32);
    float vz = bits_f32(args[2].hi);
    double r = (double)a + (double)b + (double)(vx + vy + vz);
    out->kind = WIRE_VAL_F64;
    out->size = 8;
    out->lo = f64_bits(r);
    out->hi = 0;
    return 0;
}

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    void *dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    CHECK(dl != NULL, "dlopen libwire_dllhost");

    uint32_t (*fn_abi)(void) = dlsym(dl, "wire_dllhost_abi_version");
    WireDllHost *(*fn_load)(const char *, uint64_t, char *, size_t) = dlsym(dl, "wire_dllhost_load");
    void (*fn_destroy)(WireDllHost *) = dlsym(dl, "wire_dllhost_destroy");
    uint32_t (*fn_arch)(const WireDllHost *) = dlsym(dl, "wire_dllhost_guest_arch");
    uint64_t (*fn_find)(const WireDllHost *, const char *) = dlsym(dl, "wire_dllhost_find_export");
    uint64_t (*fn_alloc)(WireDllHost *, uint64_t) = dlsym(dl, "wire_dllhost_alloc");
    int32_t (*fn_free)(WireDllHost *, uint64_t) = dlsym(dl, "wire_dllhost_free");
    int32_t (*fn_write)(WireDllHost *, uint64_t, const uint8_t *, size_t) = dlsym(dl, "wire_dllhost_write");
    int32_t (*fn_call_v2)(WireDllHost *, uint64_t, const wire_dllhost_val_t *, size_t, uint32_t, uint32_t, uint64_t, wire_dllhost_val_t *, char *, size_t) = dlsym(dl, "wire_dllhost_call_v2");
    uint64_t (*fn_reg_v2)(WireDllHost *, const wire_dllhost_sig_t *, wire_dllhost_callback_v2_fn, void *) = dlsym(dl, "wire_dllhost_register_callback_v2");
    int32_t (*fn_unreg)(WireDllHost *, uint64_t) = dlsym(dl, "wire_dllhost_unregister_callback");

    CHECK(fn_abi && fn_abi() == 2u, "abi_version == 2");
    CHECK(fn_load && fn_destroy && fn_arch && fn_find && fn_call_v2 && fn_reg_v2, "v2 syms present");

    char err[512] = {0};
    WireDllHost *h = fn_load(argv[2], 1000000, err, sizeof(err));
    if (!h) { fprintf(stderr, "load err: %s\n", err); return 1; }
    CHECK(fn_arch(h) == WIRE_GUEST_ARCH_ARM64_DARWIN, "arch == ARM64_DARWIN");

    wire_dllhost_val_t ret = {0};
    /* 1. add_i64 */
    {
        uint64_t tgt = fn_find(h, "add_i64");
        CHECK(tgt != 0, "find add_i64");
        wire_dllhost_val_t args[2] = {
            { WIRE_VAL_I64, 8, (uint64_t)-15, 0 },
            { WIRE_VAL_I64, 8, 57, 0 },
        };
        CHECK(fn_call_v2(h, tgt, args, 2, WIRE_VAL_I64, 8, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK((int64_t)ret.lo == 42, "add_i64 == 42");
    }
    /* 2. mix_f32 */
    {
        uint64_t tgt = fn_find(h, "mix_f32");
        CHECK(tgt != 0, "find mix_f32");
        wire_dllhost_val_t args[3] = {
            { WIRE_VAL_F32, 4, f32_bits(2.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(10.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(0.25f), 0 },
        };
        CHECK(fn_call_v2(h, tgt, args, 3, WIRE_VAL_F32, 4, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabsf(bits_f32(ret.lo) - 5.0f) < 1e-5f, "mix_f32 == 5.0");
    }
    /* 3. mix_f64 */
    {
        uint64_t tgt = fn_find(h, "mix_f64");
        CHECK(tgt != 0, "find mix_f64");
        wire_dllhost_val_t args[4] = {
            { WIRE_VAL_I64, 8, 3, 0 },
            { WIRE_VAL_F64, 8, f64_bits(2.5), 0 },
            { WIRE_VAL_I64, 8, 4, 0 },
            { WIRE_VAL_F64, 8, f64_bits(1.25), 0 },
        };
        CHECK(fn_call_v2(h, tgt, args, 4, WIRE_VAL_F64, 8, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabs(bits_f64(ret.lo) - 12.5) < 1e-9, "mix_f64 == 12.5");
    }
    /* 4. Vec2 / Vec3 / Vec4 + dot_vec3 */
    {
        wire_dllhost_val_t args2[2] = {
            { WIRE_VAL_F32, 4, f32_bits(1.5f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(-2.5f), 0 },
        };
        CHECK(fn_call_v2(h, fn_find(h, "make_vec2"), args2, 2, WIRE_VAL_VEC2, 8, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabsf(bits_f32(ret.lo) - 1.5f) < 1e-5f && fabsf(bits_f32(ret.lo >> 32) - (-2.5f)) < 1e-5f, "make_vec2");

        wire_dllhost_val_t args3[3] = {
            { WIRE_VAL_F32, 4, f32_bits(1.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(2.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(3.0f), 0 },
        };
        CHECK(fn_call_v2(h, fn_find(h, "make_vec3"), args3, 3, WIRE_VAL_VEC3, 12, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabsf(bits_f32(ret.lo) - 1.0f) < 1e-5f && fabsf(bits_f32(ret.lo >> 32) - 2.0f) < 1e-5f && fabsf(bits_f32(ret.hi) - 3.0f) < 1e-5f, "make_vec3");

        wire_dllhost_val_t args4[4] = {
            { WIRE_VAL_F32, 4, f32_bits(1.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(2.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(3.0f), 0 },
            { WIRE_VAL_F32, 4, f32_bits(4.0f), 0 },
        };
        CHECK(fn_call_v2(h, fn_find(h, "make_vec4"), args4, 4, WIRE_VAL_VEC4, 16, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabsf(bits_f32(ret.hi >> 32) - 4.0f) < 1e-5f, "make_vec4");

        wire_dllhost_val_t dargs[2] = {
            { WIRE_VAL_VEC3, 12, (uint64_t)f32_bits(1.0f) | ((uint64_t)f32_bits(2.0f) << 32), f32_bits(3.0f) },
            { WIRE_VAL_VEC3, 12, (uint64_t)f32_bits(4.0f) | ((uint64_t)f32_bits(5.0f) << 32), f32_bits(6.0f) },
        };
        CHECK(fn_call_v2(h, fn_find(h, "dot_vec3"), dargs, 2, WIRE_VAL_F32, 4, 100000, &ret, err, sizeof(err)) == 0, err);
        CHECK(fabsf(bits_f32(ret.lo) - 32.0f) < 1e-5f, "dot_vec3 == 32.0");
    }
    /* 5. malloc / memcpy / free */
    {
        uint8_t data[5] = { 1, 2, 3, 4, 5 };
        uint64_t gptr = fn_alloc(h, sizeof(data));
        CHECK(gptr != 0, "alloc");
        CHECK(fn_write(h, gptr, data, sizeof(data)) == 0, "write");
        wire_dllhost_val_t args[2] = { { WIRE_VAL_PTR, 8, gptr, 0 }, { WIRE_VAL_U64, 8, 5, 0 } };
        CHECK(fn_call_v2(h, fn_find(h, "heap_copy_sum"), args, 2, WIRE_VAL_U64, 8, 200000, &ret, err, sizeof(err)) == 0, err);
        CHECK(ret.lo == 15, "heap_copy_sum == 15");
        CHECK(fn_free(h, gptr) == 0, "free");
    }
    /* 6. pthread_mutex */
    {
        wire_dllhost_val_t args[1] = { { WIRE_VAL_I64, 8, 7, 0 } };
        CHECK(fn_call_v2(h, fn_find(h, "mutex_inc"), args, 1, WIRE_VAL_I64, 8, 200000, &ret, err, sizeof(err)) == 0, err);
        CHECK((int64_t)ret.lo == 17, "mutex_inc == 17");
    }
    /* 7. __thread TLS */
    {
        wire_dllhost_val_t args[1] = { { WIRE_VAL_I64, 8, 23, 0 } };
        CHECK(fn_call_v2(h, fn_find(h, "tls_bump"), args, 1, WIRE_VAL_I64, 8, 200000, &ret, err, sizeof(err)) == 0, err);
        CHECK((int64_t)ret.lo == 123, "tls_bump == 123");
    }
    /* 8. v2 host callback */
    {
        int hits = 0;
        uint32_t pkinds[3] = { WIRE_VAL_I64, WIRE_VAL_F32, WIRE_VAL_VEC3 };
        wire_dllhost_sig_t sig = { WIRE_VAL_F64, 8, pkinds, NULL, 3 };
        uint64_t stub = fn_reg_v2(h, &sig, test_cb, &hits);
        CHECK(stub != 0, "register_callback_v2");
        wire_dllhost_val_t args[4] = {
            { WIRE_VAL_PTR, 8, stub, 0 },
            { WIRE_VAL_I64, 8, 10, 0 },
            { WIRE_VAL_F32, 4, f32_bits(2.5f), 0 },
            { WIRE_VAL_VEC3, 12, (uint64_t)f32_bits(1.0f) | ((uint64_t)f32_bits(2.0f) << 32), f32_bits(3.0f) },
        };
        CHECK(fn_call_v2(h, fn_find(h, "call_host_cb"), args, 4, WIRE_VAL_F64, 8, 200000, &ret, err, sizeof(err)) == 0, err);
        CHECK(hits == 1, "callback hit once");
        double got_cb = bits_f64(ret.lo);
        if (fabs(got_cb - 19.0) >= 1e-9) {
            fprintf(stderr, "call_host_cb got=%.17g (lo=0x%llx)\n", got_cb, (unsigned long long)ret.lo);
        }
        CHECK(fabs(got_cb - 19.0) < 1e-9, "call_host_cb == 19.0");
        CHECK(fn_unreg(h, stub) == 0, "unregister");
    }

    fn_destroy(h);
    printf("LIVE_ARM64_MACHO_V2_OK\n");
    return 0;
}
"#,
    )
    .unwrap();

    let st_host = Command::new("clang")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            &format!("-I{}", header_dir.display()),
            "-o",
            host_bin.to_str().unwrap(),
            host_c.to_str().unwrap(),
            "-lm",
        ])
        .status()
        .expect("clang host build");
    assert!(st_host.success(), "failed to compile host C11 test");

    let run = Command::new(&host_bin)
        .args([dylib_path.to_str().unwrap(), guest_dylib.to_str().unwrap()])
        .output()
        .expect("run host_test");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "live ARM64 test failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("LIVE_ARM64_MACHO_V2_OK"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
