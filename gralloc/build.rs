// SPDX-License-Identifier: MIT
//! Linker flags for `libgbm_mesa_wrapper.so`: SONAME, `-z nodelete`, `-z defs`,
//! and the explicit four-symbol export version script.

use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"),
    );
    let version_script = manifest_dir.join("libgbm_mesa_wrapper.ver");
    println!("cargo:rerun-if-changed={}", version_script.display());

    // Only applied to the cdylib target; unit test binaries link normally.
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libgbm_mesa_wrapper.so");
    println!("cargo:rustc-cdylib-link-arg=-Wl,-z,defs");
    // minigbm dlclose()s the wrapper when its driver object dies; the process-wide
    // VkDevice must not be unloaded while exported dma-bufs or staging state live.
    println!("cargo:rustc-cdylib-link-arg=-Wl,-z,nodelete");
    println!(
        "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
        version_script.display()
    );
}
