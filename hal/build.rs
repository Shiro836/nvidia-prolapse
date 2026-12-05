// SPDX-License-Identifier: MIT
//! Linker flags (`SONAME`, `-z defs`, `-z nodelete`, single-symbol `HMI` version script) and
//! build-time generation of the pinned Mesa ASTC LUTs, `astc.spv`, and `etc2.spv` into `OUT_DIR`.

use std::{
    env,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const MESA_SHA: &str = "0b97dcdd9424fce130054e1972a610b765644003";
const SPIRV_MAGIC: u32 = 0x0723_0203;

fn git_show_mesa(mesa_repo: &Path, rel: &str, dest: &Path) {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).expect("create mesa extract directory");
    }
    let spec = format!("{MESA_SHA}:{rel}");
    let out = Command::new("git")
        .arg("-C")
        .arg(mesa_repo)
        .arg("show")
        .arg(&spec)
        .output()
        .expect("run git show on pinned Mesa repo");
    assert!(
        out.status.success(),
        "git -C {} show {} failed: {}",
        mesa_repo.display(),
        spec,
        String::from_utf8_lossy(&out.stderr)
    );
    fs::write(dest, &out.stdout).expect("write extracted Mesa source");
}

fn compile_spirv(glslang: &str, spirv_val: &str, src: &Path, spv: &Path) {
    let status = Command::new(glslang)
        .args(["-V", "-S", "comp", "-o"])
        .arg(spv)
        .arg(src)
        .status()
        .expect("run glslangValidator");
    assert!(
        status.success(),
        "{glslang} failed compiling {}",
        src.display()
    );
    let status = Command::new(spirv_val)
        .args(["--target-env", "vulkan1.0"])
        .arg(spv)
        .status()
        .expect("run spirv-val");
    assert!(
        status.success(),
        "{spirv_val} failed validating {}",
        spv.display()
    );
}

fn write_spv_rs(spv_path: &Path, const_name: &str, rs_path: &Path) {
    let bytes = fs::read(spv_path).expect("read compiled SPIR-V");
    assert!(
        bytes.len() >= 4 && bytes.len().is_multiple_of(4),
        "invalid SPIR-V byte length {}",
        bytes.len()
    );
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty(), "invalid SPIR-V byte length {}", bytes.len());
    let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
    assert_eq!(words[0], SPIRV_MAGIC, "SPIR-V magic mismatch");
    let mut out = String::with_capacity(words.len() * 12 + 128);
    out.push_str("// SPDX-License-Identifier: MIT\n");
    out.push_str("// Generated from validated SPIR-V by hal/build.rs; do not edit.\n");
    writeln!(out, "pub(crate) const {const_name}: &[u32] = &[").expect("write to String");
    for chunk in words.chunks(8) {
        out.push_str("    ");
        for (idx, w) in chunk.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let hi = w >> 16;
            let lo = w & 0xffff;
            write!(out, "0x{hi:04x}_{lo:04x},").expect("write to String");
        }
        out.push('\n');
    }
    out.push_str("];\n");
    fs::write(rs_path, out).expect("write generated SPIR-V Rust module");
}

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .expect("hal crate sits inside workspace root");

    let version_script = manifest_dir.join("vulkan.nvidia.ver");
    let etc2_comp = manifest_dir.join("src/etc2_decoder.comp");
    let luts_gen_cpp = manifest_dir.join("tools/astc-luts-gen.cpp");

    println!("cargo:rerun-if-changed={}", version_script.display());
    println!("cargo:rerun-if-changed={}", etc2_comp.display());
    println!("cargo:rerun-if-changed={}", luts_gen_cpp.display());
    println!("cargo:rerun-if-env-changed=MESA");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    println!("cargo:rerun-if-env-changed=SPIRV_VAL");
    println!("cargo:rerun-if-env-changed=HOSTCXX");

    // Linker flags apply only to the cdylib target; unit test binaries link normally.
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,vulkan.nvidia.so");
    println!("cargo:rustc-cdylib-link-arg=-Wl,-z,defs");
    // The ICD cannot be safely dlclosed before process exit; keep the HAL resident too.
    println!("cargo:rustc-cdylib-link-arg=-Wl,-z,nodelete");
    println!(
        "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
        version_script.display()
    );

    let mesa_repo =
        env::var_os("MESA").map_or_else(|| workspace_root.join("build/mesa-git"), PathBuf::from);
    let glslang = env::var("GLSLANG").unwrap_or_else(|_| String::from("glslangValidator"));
    let spirv_val = env::var("SPIRV_VAL").unwrap_or_else(|_| String::from("spirv-val"));
    let host_cxx = env::var("HOSTCXX").unwrap_or_else(|_| String::from("g++"));

    let gen_dir = out_dir.join("nvhal_gen");
    let mesa_out = gen_dir.join("mesa");
    let astc_glsl = mesa_out.join("src/compiler/glsl/astc_decoder.glsl");
    let luts_cpp = mesa_out.join("src/util/texcompress_astc_luts.cpp");
    let luts_h = mesa_out.join("src/util/texcompress_astc_luts.h");

    git_show_mesa(
        &mesa_repo,
        "src/compiler/glsl/astc_decoder.glsl",
        &astc_glsl,
    );
    git_show_mesa(&mesa_repo, "src/util/texcompress_astc_luts.cpp", &luts_cpp);
    git_show_mesa(&mesa_repo, "src/util/texcompress_astc_luts.h", &luts_h);

    let astc_spv = gen_dir.join("astc.spv");
    let etc2_spv = gen_dir.join("etc2.spv");
    compile_spirv(&glslang, &spirv_val, &astc_glsl, &astc_spv);
    compile_spirv(&glslang, &spirv_val, &etc2_comp, &etc2_spv);

    write_spv_rs(&astc_spv, "ASTC_SPV", &out_dir.join("astc_spv.rs"));
    write_spv_rs(&etc2_spv, "ETC2_SPV", &out_dir.join("etc2_spv.rs"));

    let luts_bin = gen_dir.join("astc-luts-gen");
    let status = Command::new(&host_cxx)
        .args(["-std=c++17", "-O1", "-Wall"])
        .arg(format!("-I{}", mesa_out.join("src/util").display()))
        .arg("-o")
        .arg(&luts_bin)
        .arg(&luts_gen_cpp)
        .arg(&luts_cpp)
        .status()
        .expect("compile astc-luts-gen");
    assert!(
        status.success(),
        "{host_cxx} failed compiling astc-luts-gen"
    );

    let astc_luts_rs = out_dir.join("astc_luts.rs");
    let status = Command::new(&luts_bin)
        .arg("--rust")
        .arg(&astc_luts_rs)
        .arg(MESA_SHA)
        .status()
        .expect("run astc-luts-gen --rust");
    assert!(status.success(), "astc-luts-gen --rust failed");
}
