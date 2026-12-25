use std::env;

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    // Keep the x64 IR segment executors' instruction layout page-aligned so
    // code-layout shifts in unrelated Win64 handlers do not disturb hot loops.
    println!("cargo:rustc-link-arg=-Wl,-sectalign,__TEXT,__wire_ir,0x1000");
    println!("cargo:rustc-link-arg=-Wl,-sectalign,__TEXT,__wire_irchk,0x1000");
    println!("cargo:rustc-link-arg=-Wl,-sectalign,__TEXT,__wire_irmix,0x1000");
}
