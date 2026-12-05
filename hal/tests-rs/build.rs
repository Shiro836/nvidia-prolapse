// SPDX-License-Identifier: MIT
//! Build-time compilation of the pinned Mesa ASTC/ETC2 CPU reference decoders (`hal/test/astc-ref.cpp`,
//! `hal/test/etc2-ref.c`) and test compute shaders (`astc-sample.comp`, `etc2-sample.comp`,
//! `ahb-yuv.comp`) into `OUT_DIR`.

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

fn compile_spirv(glslang: &str, spirv_val: &str, src: &Path, spv: &Path, vk_env: &str) {
    let status = Command::new(glslang)
        .args(["-V", "--target-env", vk_env, "-S", "comp", "-o"])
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
        .args(["--target-env", vk_env])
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
    out.push_str("// Generated from validated SPIR-V by hal/tests-rs/build.rs; do not edit.\n");
    writeln!(out, "/// Validated SPIR-V words for `{const_name}`.").expect("write to String");
    writeln!(out, "pub const {const_name}: &[u32] = &[").expect("write to String");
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

fn find_ndk_bin(workspace_root: &Path) -> Option<PathBuf> {
    let candidates = [
        env::var_os("NDK").map(PathBuf::from),
        Some(PathBuf::from("/opt/android-ndk")),
        Some(workspace_root.join("build/android-work/ndk/android-ndk-r29")),
    ];
    for cand in candidates.into_iter().flatten() {
        let bin = cand.join("toolchains/llvm/prebuilt/linux-x86_64/bin");
        if bin.is_dir() {
            return Some(bin);
        }
    }
    None
}

fn configure_android_toolchain(build: &mut cc::Build, workspace_root: &Path, cpp: bool) {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "android" {
        return;
    }
    let target = env::var("TARGET").unwrap_or_default();
    let suffix = target.replace('-', "_");
    let cc_var = if cpp {
        format!("CXX_{suffix}")
    } else {
        format!("CC_{suffix}")
    };
    if let Some(ndk_bin) = find_ndk_bin(workspace_root) {
        if env::var_os(&cc_var).is_none() {
            let tool = match (target.as_str(), cpp) {
                ("x86_64-linux-android", false) => "x86_64-linux-android33-clang",
                ("x86_64-linux-android", true) => "x86_64-linux-android33-clang++",
                ("i686-linux-android", false) => "i686-linux-android33-clang",
                ("i686-linux-android", true) => "i686-linux-android33-clang++",
                _ => return,
            };
            let path = ndk_bin.join(tool);
            if path.is_file() {
                build.compiler(path);
            }
        }
        let ar = ndk_bin.join("llvm-ar");
        if ar.is_file() {
            build.archiver(ar);
        }
    }
}

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let hal_dir = manifest_dir
        .parent()
        .expect("tests-rs sits inside hal directory");
    let workspace_root = hal_dir.parent().expect("hal sits inside workspace root");
    let test_dir = hal_dir.join("test");

    let mesa_repo =
        env::var_os("MESA").map_or_else(|| workspace_root.join("build/mesa-git"), PathBuf::from);
    let glslang = env::var("GLSLANG").unwrap_or_else(|_| String::from("glslangValidator"));
    let spirv_val = env::var("SPIRV_VAL").unwrap_or_else(|_| String::from("spirv-val"));

    println!("cargo:rerun-if-env-changed=MESA");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    println!("cargo:rerun-if-env-changed=SPIRV_VAL");
    println!("cargo:rerun-if-env-changed=NDK");
    for rel in [
        "astc-ref.cpp",
        "etc2-ref.c",
        "astc-sample.comp",
        "etc2-sample.comp",
        "ahb-yuv.comp",
    ] {
        println!("cargo:rerun-if-changed={}", test_dir.join(rel).display());
    }

    let mesa_out = out_dir.join("mesa");
    for rel in [
        "src/mesa/main/texcompress_astc.cpp",
        "src/mesa/main/texcompress_etc.c",
        "src/util/format/texcompress_etc_tmp.h",
    ] {
        git_show_mesa(&mesa_repo, rel, &mesa_out.join(rel));
    }

    // Compile Mesa's ASTC CPU reference decoder without C++ runtime dependencies so Android
    // binaries stay bionic-only (no libstdc++/libc++ DT_NEEDED).
    let mut astc_cc = cc::Build::new();
    configure_android_toolchain(&mut astc_cc, workspace_root, true);
    astc_cc
        .cpp(true)
        .cpp_link_stdlib(None)
        .file(test_dir.join("astc-ref.cpp"))
        .include(test_dir.join("astc-ref"))
        .include(mesa_out.join("src/mesa/main"))
        .flag("-std=c++17")
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .warnings(false)
        .compile("astc_ref");

    let mut etc2_cc = cc::Build::new();
    configure_android_toolchain(&mut etc2_cc, workspace_root, false);
    etc2_cc
        .file(test_dir.join("etc2-ref.c"))
        .include(test_dir.join("etc2-ref"))
        .include(mesa_out.join("src"))
        .include(mesa_out.join("src/mesa/main"))
        .flag("-std=c11")
        .warnings(false)
        .compile("etc2_ref");

    for (src_name, vk_env, const_name, rs_name) in [
        (
            "astc-sample.comp",
            "vulkan1.0",
            "ASTC_SAMPLE_SPV",
            "astc_sample_spv.rs",
        ),
        (
            "etc2-sample.comp",
            "vulkan1.0",
            "ETC2_SAMPLE_SPV",
            "etc2_sample_spv.rs",
        ),
        ("ahb-yuv.comp", "vulkan1.1", "AHB_YUV_SPV", "ahb_yuv_spv.rs"),
    ] {
        let spv_path = out_dir.join(format!("{src_name}.spv"));
        compile_spirv(
            &glslang,
            &spirv_val,
            &test_dir.join(src_name),
            &spv_path,
            vk_env,
        );
        write_spv_rs(&spv_path, const_name, &out_dir.join(rs_name));
    }
}
