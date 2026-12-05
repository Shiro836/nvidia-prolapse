// SPDX-License-Identifier: MIT
//! Host test for CPU lock/unlock of CPU-mapped GPU render targets (`libgbm_mesa_wrapper.so`).
//!
//! Exercises block-linear + staging-copy CPU maps, stock EGL/GLES3 rendering, independent Vulkan
//! rendering, cross-process lazy-ICD mapping (`--child`), lock access flags (`get_gbm_map_flags_ops`),
//! timings, and 200-cycle leak checks.

use std::env;
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::slice;
use std::time::Instant;

use gralloc_sys::{GBM_MAP_FLAG_READ, GBM_MAP_FLAG_WRITE, GBM_MAP_FLAGS_OPS_VERSION, alloc_args};
use gralloc_tests::gbm::{GbmBo, GbmDevice, GbmLib};
#[cfg(not(target_os = "android"))]
use gralloc_tests::gl_verify::GlVerifier;
use gralloc_tests::patterns::{
    Colour, LOCK_FMT_565, LOCK_FMT_FP16, LOCK_FMT_R8, LOCK_FMT_RGBA8, LockFormat, Rect, Scene,
    get_px, is_nv_block_linear, lock_fmt_by_drm, lock_pat_px, set_px,
};
use gralloc_tests::sys_info::{
    Checks, count_fds, disable_mesa_shader_cache, elapsed_ms, fatal, gpu_mem_mib, median_f64,
    mem_available_mib, open_nvidia_render_node, resolve_abs_path, status_kb,
};
use gralloc_tests::vk_verify::{DmabufDesc, VkVerifier};
use nv_rm_core::conv::usize_from_u32;
use vk_probes::io_util::{errln, outln};
use vk_test_sys::{
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunMode {
    Full,
    SourceLinear,
    SourceModifiers,
    Modifiers,
    SourceStress,
}

struct TestCtx<'a> {
    lib_path: String,
    gpu_pci: String,
    gdev: &'a GbmDevice<'a>,
    vk: &'a VkVerifier,
    #[cfg(not(target_os = "android"))]
    gl: Option<&'a GlVerifier>,
    mode: RunMode,
    first_map_ms: f64,
    checks: Checks,
}

fn close_fd(fd: i32) {
    if fd >= 0 {
        // SAFETY: caller transfers ownership of `fd`.
        unsafe { libc::close(fd) };
    }
}

fn parse_u32_auto(s: &str) -> Option<u32> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

fn parse_u64_auto(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn exp_fill(width: u32, height: u32, fmt: LockFormat, seed: u32) -> Vec<u64> {
    let mut e = vec![0_u64; usize_from_u32(width) * usize_from_u32(height)];
    for y in 0..height {
        for x in 0..width {
            e[usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)] =
                lock_pat_px(fmt, seed, x, y);
        }
    }
    e
}

fn exp_rect(expected: &mut [u64], width: u32, rect: Rect, val: u64) {
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            expected[usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)] = val;
        }
    }
}

fn cmp_view(
    expected: &[u64],
    fmt: LockFormat,
    width: u32,
    height: u32,
    base: &[u8],
    pitch: usize,
) -> (u64, u32, u32, u64) {
    let mut bad = 0_u64;
    let mut first = (0_u32, 0_u32, 0_u64);
    for y in 0..height {
        let row = &base[usize_from_u32(y) * pitch..(usize_from_u32(y) + 1) * pitch];
        for x in 0..width {
            let v = get_px(row, fmt, x);
            if v != expected[usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)] {
                if bad == 0 {
                    first = (x, y, v);
                }
                bad += 1;
            }
        }
    }
    (bad, first.0, first.1, first.2)
}

fn map_check(
    bo: &GbmBo<'_>,
    scene: Scene,
    fmt: LockFormat,
    pitch: u32,
    what: &str,
    checks: &mut Checks,
) -> u64 {
    let m = match bo.map(scene.width, scene.height) {
        Ok(m) => m,
        Err(errno) => {
            checks.fail(format_args!("{what}: map failed (errno {errno})"));
            return u64::MAX;
        }
    };
    let pitch_u = usize_from_u32(pitch);
    let len = usize_from_u32(scene.height) * pitch_u;
    // SAFETY: `m.addr` covers `height * pitch` readable bytes until `unmap`.
    let bytes = unsafe { slice::from_raw_parts(m.addr, len) };
    let mm = scene.check(fmt, bytes, pitch_u);
    // SAFETY: `m` came from `bo.map`.
    unsafe { bo.unmap(m) };
    let bad = mm.map_or(0, |x| x.count);
    checks.expect(
        bad == 0,
        format_args!(
            "{what}: read through map: {bad}/{} pixels wrong",
            scene.width * scene.height
        ),
    );
    if let Some(mismatch) = mm {
        outln(format_args!(
            "    first bad ({},{}): 0x{:x} want 0x{:x}",
            mismatch.first_x,
            mismatch.first_y,
            mismatch.got,
            scene.expected_px(fmt, mismatch.first_x, mismatch.first_y)
        ));
    }
    bad
}

fn gpu_check(
    vk: &VkVerifier,
    fd: i32,
    a: &alloc_args,
    fmt: LockFormat,
    scene: Scene,
    what: &str,
    checks: &mut Checks,
) -> u64 {
    let Some(imp) = vk.import_dmabuf(DmabufDesc {
        fd,
        width: scene.width,
        height: scene.height,
        format: fmt.vk,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: false,
    }) else {
        checks.fail(format_args!("{what}: Vulkan import for the check"));
        return u64::MAX;
    };
    let row_bytes = usize_from_u32(scene.width) * usize_from_u32(fmt.bpp);
    let Some(mut hb) = vk.create_host_buf(
        row_bytes * usize_from_u32(scene.height),
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    ) else {
        fatal(format_args!("no host-visible coherent memory type"));
    };
    hb.as_mut_slice().fill(0xcd);
    vk.gpu_read(&imp, scene.width, scene.height, &hb);
    let mm = scene.check(fmt, hb.as_slice(), row_bytes);
    let bad = mm.map_or(0, |x| x.count);
    checks.expect(
        bad == 0,
        format_args!(
            "{what}: read on the GPU (independent Vulkan import): {bad}/{} pixels wrong",
            scene.width * scene.height
        ),
    );
    if let Some(mismatch) = mm {
        outln(format_args!(
            "    first bad ({},{}): 0x{:x} want 0x{:x}",
            mismatch.first_x,
            mismatch.first_y,
            mismatch.got,
            scene.expected_px(fmt, mismatch.first_x, mismatch.first_y)
        ));
    }
    vk.destroy_host_buf(hb);
    vk.unimport(imp);
    bad
}

fn gpu_cmp(vk: &VkVerifier, fd: i32, a: &alloc_args, fmt: LockFormat, expected: &[u64]) -> u64 {
    let (w, h) = (a.width, a.height);
    let Some(imp) = vk.import_dmabuf(DmabufDesc {
        fd,
        width: w,
        height: h,
        format: fmt.vk,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: false,
    }) else {
        return u64::MAX;
    };
    let row_bytes = usize_from_u32(w) * usize_from_u32(fmt.bpp);
    let Some(mut hb) = vk.create_host_buf(
        row_bytes * usize_from_u32(h),
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    ) else {
        fatal(format_args!("no host-visible coherent memory type"));
    };
    hb.as_mut_slice().fill(0xcd);
    vk.gpu_read(&imp, w, h, &hb);
    let (bad, fx, fy, got) = cmp_view(expected, fmt, w, h, hb.as_slice(), row_bytes);
    if bad != 0 {
        outln(format_args!(
            "    GPU view: first bad ({fx},{fy}): 0x{got:x} want 0x{:x}",
            expected[usize_from_u32(fy) * usize_from_u32(w) + usize_from_u32(fx)]
        ));
    }
    vk.destroy_host_buf(hb);
    vk.unimport(imp);
    bad
}

fn gpu_write_rect(
    vk: &VkVerifier,
    fd: i32,
    a: &alloc_args,
    fmt: LockFormat,
    rect: Rect,
    colour: Colour,
) -> bool {
    let Some(imp) = vk.import_dmabuf(DmabufDesc {
        fd,
        width: a.width,
        height: a.height,
        format: fmt.vk,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: true,
    }) else {
        return false;
    };
    vk.render_rect(&imp, fmt.vk, a.width, a.height, rect, colour);
    vk.unimport(imp);
    true
}

fn child_main(args: &[String]) -> i32 {
    if args.len() != 10 {
        return 100;
    }
    let lib_path = &args[2];
    let Ok(fd) = args[3].parse::<i32>() else {
        return 101;
    };
    let Some(drm_fmt) = parse_u32_auto(&args[4]) else {
        return 101;
    };
    let Some(fmt) = lock_fmt_by_drm(drm_fmt) else {
        return 101;
    };
    let (Ok(w), Ok(h), Ok(stride)) = (
        args[5].parse::<u32>(),
        args[6].parse::<u32>(),
        args[7].parse::<u32>(),
    ) else {
        return 101;
    };
    let (Some(mod_hi), Some(mod_lo)) = (parse_u64_auto(&args[8]), parse_u64_auto(&args[9])) else {
        return 101;
    };
    let modifier = (mod_hi << 32) | mod_lo;

    let Some(node) = open_nvidia_render_node() else {
        return 101;
    };
    let Ok(lib) = GbmLib::open(lib_path) else {
        return 101;
    };
    let Ok(gdev) = lib.create_device(node.fd.as_raw_fd()) else {
        return 101;
    };
    let Some(bo) = gdev.import_bo(fd, w, h, stride, modifier, fmt.drm) else {
        return 102;
    };
    let mut scene = Scene::new(w, h);
    scene.stage = 3;

    let t0 = Instant::now();
    let Ok(m) = bo.map(w, h) else {
        return 103;
    };
    let map_ms = elapsed_ms(t0);

    let stride_u = usize_from_u32(stride);
    let len = usize_from_u32(h) * stride_u;
    // SAFETY: `m.addr` covers `h * stride` writable bytes until `unmap`.
    let bytes = unsafe { slice::from_raw_parts_mut(m.addr, len) };
    let mm = scene.check(fmt, bytes, stride_u);
    if let Some(mismatch) = mm {
        outln(format_args!(
            "    child: {} pixels wrong, first ({},{}) 0x{:x} want 0x{:x}",
            mismatch.count,
            mismatch.first_x,
            mismatch.first_y,
            mismatch.got,
            scene.expected_px(fmt, mismatch.first_x, mismatch.first_y)
        ));
    }
    for y in scene.rect_d.y0..scene.rect_d.y1 {
        let row = &mut bytes[usize_from_u32(y) * stride_u..(usize_from_u32(y) + 1) * stride_u];
        for x in scene.rect_d.x0..scene.rect_d.x1 {
            set_px(row, fmt, x, lock_pat_px(fmt, 3, x, y));
        }
    }
    let t2 = Instant::now();
    // SAFETY: `m` came from `bo.map`.
    unsafe { bo.unmap(m) };
    let unmap_ms = elapsed_ms(t2);
    drop(bo);
    drop(gdev);
    outln(format_args!(
        "    child pid {}: first map {map_ms:.2} ms (lazy ICD bring-up + import + copy), unmap {unmap_ms:.2} ms; VmRSS {} kB",
        std::process::id(),
        status_kb("VmRSS:")
    ));
    i32::from(mm.is_some())
}

fn run_child(lib_path: &str, fd: i32, fmt: LockFormat, a: &alloc_args) -> bool {
    // SAFETY: temporarily clears `FD_CLOEXEC` so the exec'd child inherits `fd`.
    let orig_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if orig_flags >= 0 {
        // SAFETY: clears `FD_CLOEXEC` on `fd`.
        let _rc: i32 = unsafe { libc::fcntl(fd, libc::F_SETFD, orig_flags & !libc::FD_CLOEXEC) };
    }
    let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("/proc/self/exe"));
    let mod_hi = u32::try_from(a.out_modifier >> 32).unwrap_or(0);
    let mod_lo = u32::try_from(a.out_modifier & 0xffff_ffff).unwrap_or(0);
    let status = Command::new(exe)
        .args([
            "--child",
            lib_path,
            &fd.to_string(),
            &format!("0x{:x}", fmt.drm),
            &a.width.to_string(),
            &a.height.to_string(),
            &a.out_stride.to_string(),
            &format!("0x{mod_hi:x}"),
            &format!("0x{mod_lo:x}"),
        ])
        .status();
    if orig_flags >= 0 {
        // SAFETY: restores original descriptor flags.
        let _rc: i32 = unsafe { libc::fcntl(fd, libc::F_SETFD, orig_flags) };
    }
    status.is_ok_and(|s| s.success())
}

fn run_case_gl_and_vk_stages(
    ctx: &mut TestCtx<'_>,
    bo: &GbmBo<'_>,
    a: &alloc_args,
    fmt: LockFormat,
    pitch: u32,
    #[cfg_attr(
        target_os = "android",
        expect(unused_variables, reason = "GL verifier is host-only")
    )]
    expect_linear: bool,
    scene: &mut Scene,
) {
    let (w, h) = (scene.width, scene.height);
    #[cfg(not(target_os = "android"))]
    if let Some(gl) = ctx.gl
        && !expect_linear
    {
        match gl.import_dmabuf(a.out_fd, w, h, fmt, a.out_stride, a.out_modifier) {
            Ok(gimg) => {
                let err = gl.render_scene(&gimg, *scene);
                gl.unimport(gimg);
                ctx.checks.expect(
                    err == vk_test_sys::GL_NO_ERROR,
                    format_args!(
                        "GL import as GL_TEXTURE_2D render target + clear + draw (GL error 0x{err:x})"
                    ),
                );
                scene.stage = 2;
                map_check(bo, *scene, fmt, pitch, "after GL render", &mut ctx.checks);
            }
            Err(why) => {
                ctx.checks.fail(format_args!(
                    "GL import of the block-linear buffer as a render target: {why}"
                ));
            }
        }
    }

    let att_desc = DmabufDesc {
        fd: a.out_fd,
        width: w,
        height: h,
        format: fmt.vk,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: true,
    };
    if scene.stage < 2
        && let Some(imp) = ctx.vk.import_dmabuf(att_desc)
    {
        ctx.vk
            .render_rect(&imp, fmt.vk, w, h, scene.rect_a, Colour::Red);
        ctx.vk
            .render_rect(&imp, fmt.vk, w, h, scene.rect_a2, Colour::Blue);
        ctx.vk.unimport(imp);
        scene.stage = 2;
    }

    if let Some(imp) = ctx.vk.import_dmabuf(att_desc) {
        ctx.vk
            .render_rect(&imp, fmt.vk, w, h, scene.rect_b, Colour::Green);
        ctx.vk.unimport(imp);
        scene.stage = 3;
        map_check(
            bo,
            *scene,
            fmt,
            pitch,
            "after Vulkan render",
            &mut ctx.checks,
        );
    } else {
        ctx.checks
            .fail(format_args!("Vulkan import as a colour attachment"));
    }
}

fn run_case_child_and_gl_readback(
    ctx: &mut TestCtx<'_>,
    bo: &GbmBo<'_>,
    a: &alloc_args,
    fmt: LockFormat,
    pitch: u32,
    scene: &mut Scene,
) {
    let child_ok = run_child(&ctx.lib_path, a.out_fd, fmt, a);
    ctx.checks.expect(
        child_ok,
        format_args!("separate process (never allocated): map/check/CPU-write/unmap"),
    );
    scene.stage = 4;
    gpu_check(
        ctx.vk,
        a.out_fd,
        a,
        fmt,
        *scene,
        "after the child's CPU write",
        &mut ctx.checks,
    );
    map_check(
        bo,
        *scene,
        fmt,
        pitch,
        "after the child's CPU write",
        &mut ctx.checks,
    );

    #[cfg(not(target_os = "android"))]
    if let Some(gl) = ctx.gl
        && fmt == LOCK_FMT_RGBA8
    {
        let (w, h) = (scene.width, scene.height);
        match gl.import_dmabuf(a.out_fd, w, h, fmt, a.out_stride, a.out_modifier) {
            Ok(gimg) => {
                let mut px = vec![0_u8; usize_from_u32(w) * usize_from_u32(h) * 4];
                let err = gl.read_rgba8(&gimg, w, h, &mut px);
                let mm = scene.check(fmt, &px, usize_from_u32(w) * 4);
                let bad = mm.map_or(0, |x| x.count);
                ctx.checks.expect(
                    bad == 0 && err == vk_test_sys::GL_NO_ERROR,
                    format_args!("GL sees every write (glReadPixels): {bad} pixels wrong"),
                );
                gl.unimport(gimg);
            }
            Err(why) => {
                ctx.checks
                    .fail(format_args!("GL import for glReadPixels: {why}"));
            }
        }
    }
}

fn run_case(ctx: &mut TestCtx<'_>, fmt: LockFormat, w: u32, h: u32) {
    let expect_linear = ctx.mode == RunMode::SourceLinear
        || (ctx.mode == RunMode::SourceStress && (fmt == LOCK_FMT_R8 || fmt == LOCK_FMT_565));
    outln(format_args!(
        "[{} {w}x{h}] alloc as minigbm passes usage 0xb33 (needs_map_stride, !force_linear, scanout)",
        fmt.name
    ));
    let Ok(a) = ctx.gdev.alloc_sw_render(w, h, fmt.drm) else {
        ctx.checks.fail(format_args!("alloc failed"));
        return;
    };
    let mod_ok = if expect_linear {
        a.out_modifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR
    } else {
        is_nv_block_linear(a.out_modifier)
    };
    let kind = if expect_linear {
        "LINEAR"
    } else {
        "block-linear"
    };
    ctx.checks.expect(
        mod_ok
            && (a.out_map_stride == a.out_stride || (expect_linear && a.out_map_stride == 0))
            && a.out_stride % fmt.bpp == 0
            && a.out_stride >= w * fmt.bpp,
        format_args!(
            "{kind} 0x{:016x}, stride {}, map_stride {} (zero inherits stride, whole pixels, >= {})",
            a.out_modifier,
            a.out_stride,
            a.out_map_stride,
            w * fmt.bpp
        ),
    );
    let pitch = if a.out_map_stride != 0 {
        a.out_map_stride
    } else {
        a.out_stride
    };
    let mut scene = Scene::new(w, h);

    let Some(bo) = ctx
        .gdev
        .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm)
    else {
        ctx.checks.fail(format_args!("import"));
        close_fd(a.out_fd);
        return;
    };
    let t0 = Instant::now();
    let m = match bo.map(w, h) {
        Ok(m) => m,
        Err(errno) => {
            ctx.checks
                .fail(format_args!("first map failed (errno {errno})"));
            drop(bo);
            close_fd(a.out_fd);
            return;
        }
    };
    let dt = elapsed_ms(t0);
    if ctx.first_map_ms == 0.0 {
        ctx.first_map_ms = dt;
    }
    {
        let pitch_u = usize_from_u32(pitch);
        let len = usize_from_u32(h) * pitch_u;
        // SAFETY: `m.addr` covers `h * pitch` writable bytes until `unmap`.
        let bytes = unsafe { slice::from_raw_parts_mut(m.addr, len) };
        for y in 0..h {
            let row = &mut bytes[usize_from_u32(y) * pitch_u..(usize_from_u32(y) + 1) * pitch_u];
            for x in 0..w {
                set_px(row, fmt, x, lock_pat_px(fmt, 1, x, y));
            }
        }
    }
    // SAFETY: `m` came from `bo.map`.
    unsafe { bo.unmap(m) };
    gpu_check(
        ctx.vk,
        a.out_fd,
        &a,
        fmt,
        scene,
        "CPU write (P1)",
        &mut ctx.checks,
    );

    run_case_gl_and_vk_stages(ctx, &bo, &a, fmt, pitch, expect_linear, &mut scene);
    run_case_child_and_gl_readback(ctx, &bo, &a, fmt, pitch, &mut scene);

    drop(bo);
    close_fd(a.out_fd);
}

#[expect(
    clippy::too_many_arguments,
    reason = "access-flags sub-phase shares allocation geometry and expected buffer"
)]
fn access_flags_write_and_controls(
    ctx: &mut TestCtx<'_>,
    bo: &GbmBo<'_>,
    a: &alloc_args,
    fmt: LockFormat,
    pitch_u: usize,
    map_len: usize,
    rect_r: Rect,
    rect_w: Rect,
    expected: &mut [u64],
) {
    let (w, h) = (a.width, a.height);
    let rw_flags = GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE;

    let m3 = match bo.map_flags(w, h, GBM_MAP_FLAG_WRITE) {
        Ok(m) => m,
        Err((e, _)) => {
            ctx.checks
                .fail(format_args!("WRITE map failed (errno {e})"));
            return;
        }
    };
    {
        // SAFETY: `m3.addr` covers `h * pitch` writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(m3.addr, map_len) };
        for y in rect_w.y0..rect_w.y1 {
            let row = &mut dst[usize_from_u32(y) * pitch_u..(usize_from_u32(y) + 1) * pitch_u];
            for x in rect_w.x0..rect_w.x1 {
                let px = lock_pat_px(fmt, 7, x, y);
                set_px(row, fmt, x, px);
                expected[usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)] = px;
            }
        }
    }
    // SAFETY: `m3` came from `bo.map_flags`.
    unsafe { bo.unmap_flags(m3, GBM_MAP_FLAG_WRITE) };
    let bad = gpu_cmp(ctx.vk, a.out_fd, a, fmt, expected);
    ctx.checks.expect(
        bad == 0,
        format_args!("WRITE-only lock: its rect written back, everything else kept ({bad} wrong)"),
    );

    let m4 = match bo.map_flags(w, h, GBM_MAP_FLAG_READ) {
        Ok(m) => m,
        Err((e, _)) => {
            ctx.checks
                .fail(format_args!("READ map (widen) failed (errno {e})"));
            return;
        }
    };
    {
        // SAFETY: `m4.addr` covers `h * pitch` writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(m4.addr, map_len) };
        for y in rect_r.y0..rect_r.y1 {
            let row = &mut dst[usize_from_u32(y) * pitch_u..(usize_from_u32(y) + 1) * pitch_u];
            for x in rect_r.x0..rect_r.x1 {
                let px = lock_pat_px(fmt, 9, x, y);
                set_px(row, fmt, x, px);
                expected[usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)] = px;
            }
        }
    }
    // SAFETY: `m4` came from `bo.map_flags`; widened to READ|WRITE at unmap.
    unsafe { bo.unmap_flags(m4, rw_flags) };
    let bad = gpu_cmp(ctx.vk, a.out_fd, a, fmt, expected);
    ctx.checks.expect(
        bad == 0,
        format_args!(
            "READ map widened to READ|WRITE at unmap: CPU writes copied back ({bad} wrong)"
        ),
    );

    for (fl, col, label) in [
        (rw_flags, Colour::Blue, "READ|WRITE lock"),
        (0, Colour::Red, "plain gbm_ops map/unmap (READ|WRITE)"),
    ] {
        let mc = match bo.map_flags(w, h, fl) {
            Ok(m) => m,
            Err((e, _)) => {
                ctx.checks
                    .fail(format_args!("control map failed (errno {e})"));
                return;
            }
        };
        let ok = gpu_write_rect(ctx.vk, a.out_fd, a, fmt, rect_r, col);
        // SAFETY: `mc` came from `bo.map_flags`.
        unsafe { bo.unmap_flags(mc, fl) };
        let cbad = if ok {
            gpu_cmp(ctx.vk, a.out_fd, a, fmt, expected)
        } else {
            u64::MAX
        };
        ctx.checks.expect(
            cbad == 0,
            format_args!(
                "control, {label}: the copy-back overwrites a GPU write made during the lock ({cbad} wrong)"
            ),
        );
    }

    let inv = bo.map_flags(w, h, 4);
    let refused = matches!(inv, Err((e, true)) if e == libc::EINVAL);
    if let Ok(m) = inv {
        // SAFETY: unexpected success; unmap cleanly.
        unsafe { bo.unmap_flags(m, 4) };
    }
    ctx.checks
        .expect(refused, format_args!("map with flags 0x4 refused (EINVAL)"));
}

fn access_flags_read_check(
    ctx: &mut TestCtx<'_>,
    bo: &GbmBo<'_>,
    a: &alloc_args,
    fmt: LockFormat,
    rect_r: Rect,
    expected: &mut [u64],
) -> bool {
    let (w, h) = (a.width, a.height);
    let pitch_u = usize_from_u32(a.out_map_stride);
    let map_len = usize_from_u32(h) * pitch_u;
    let m2 = match bo.map_flags(w, h, GBM_MAP_FLAG_READ) {
        Ok(m) => m,
        Err((e, _)) => {
            ctx.checks.fail(format_args!("READ map failed (errno {e})"));
            return false;
        }
    };
    {
        // SAFETY: `m2.addr` covers `h * pitch` bytes until `unmap_flags`.
        let view = unsafe { slice::from_raw_parts_mut(m2.addr, map_len) };
        let (rbad, _, _, _) = cmp_view(expected, fmt, w, h, view, pitch_u);
        ctx.checks.expect(
            rbad == 0,
            format_args!("READ lock: the CPU view shows the buffer ({rbad} wrong)"),
        );
        let gw = gpu_write_rect(ctx.vk, a.out_fd, a, fmt, rect_r, Colour::Green);
        ctx.checks.expect(
            gw,
            format_args!(
                "GPU write (independent Vulkan device, fence-waited) between READ map and unmap"
            ),
        );
        view.fill(0x5a);
    }
    // SAFETY: `m2` came from `bo.map_flags`.
    unsafe { bo.unmap_flags(m2, GBM_MAP_FLAG_READ) };
    exp_rect(expected, w, rect_r, Colour::Green.encode(fmt));
    let bad = gpu_cmp(ctx.vk, a.out_fd, a, fmt, expected);
    ctx.checks.expect(
        bad == 0,
        format_args!(
            "READ lock does not write the buffer: the GPU write made during the lock survives its unlock, the CPU scribble is not copied back ({bad} wrong)"
        ),
    );
    true
}

fn access_flags_case(ctx: &mut TestCtx<'_>, fmt: LockFormat, w: u32, h: u32) {
    outln(format_args!(
        "[access flags {} {w}x{h}] 0xb33-style buffer, locks through get_gbm_map_flags_ops",
        fmt.name
    ));
    let Ok(a) = ctx.gdev.alloc_sw_render(w, h, fmt.drm) else {
        ctx.checks.fail(format_args!("alloc failed"));
        return;
    };
    let pitch = a.out_map_stride;
    let pitch_u = usize_from_u32(pitch);
    let map_len = usize_from_u32(h) * pitch_u;
    let Some(bo) = ctx
        .gdev
        .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm)
    else {
        ctx.checks.fail(format_args!("import"));
        close_fd(a.out_fd);
        return;
    };
    let mut expected = exp_fill(w, h, fmt, 1);
    let rect_r = Rect {
        x0: w / 4,
        y0: h / 4,
        x1: w / 4 + w.div_ceil(2),
        y1: h / 4 + h.div_ceil(2),
    };
    let rect_w = Rect {
        x0: 0,
        y0: h / 2,
        x1: w.div_ceil(2),
        y1: h,
    };

    let rw_flags = GBM_MAP_FLAG_READ | GBM_MAP_FLAG_WRITE;
    let m1 = match bo.map_flags(w, h, rw_flags) {
        Ok(m) => m,
        Err((e, _)) => {
            ctx.checks
                .fail(format_args!("READ|WRITE map failed (errno {e})"));
            drop(bo);
            close_fd(a.out_fd);
            return;
        }
    };
    {
        // SAFETY: `m1.addr` covers `h * pitch` writable bytes until `unmap_flags`.
        let dst = unsafe { slice::from_raw_parts_mut(m1.addr, map_len) };
        for y in 0..h {
            let row = &mut dst[usize_from_u32(y) * pitch_u..(usize_from_u32(y) + 1) * pitch_u];
            for x in 0..w {
                set_px(
                    row,
                    fmt,
                    x,
                    expected[usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)],
                );
            }
        }
    }
    // SAFETY: `m1` came from `bo.map_flags`.
    unsafe { bo.unmap_flags(m1, rw_flags) };
    let bad = gpu_cmp(ctx.vk, a.out_fd, &a, fmt, &expected);
    ctx.checks.expect(
        bad == 0,
        format_args!("READ|WRITE lock: CPU write reaches the buffer ({bad} wrong)"),
    );

    if access_flags_read_check(ctx, &bo, &a, fmt, rect_r, &mut expected) {
        access_flags_write_and_controls(
            ctx,
            &bo,
            &a,
            fmt,
            pitch_u,
            map_len,
            rect_r,
            rect_w,
            &mut expected,
        );
    }

    drop(bo);
    close_fd(a.out_fd);
}

fn access_flags_linear(ctx: &mut TestCtx<'_>) {
    let fmt = LOCK_FMT_RGBA8;
    let (w, h) = (333_u32, 17_u32);
    outln(format_args!(
        "[access flags LINEAR {} {w}x{h}] force_linear buffer, direct mmap",
        fmt.name
    ));
    let Ok(a) = ctx.gdev.alloc(w, h, fmt.drm, true, false, 0) else {
        ctx.checks.fail(format_args!("LINEAR alloc"));
        return;
    };
    if a.out_modifier != VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR {
        ctx.checks.fail(format_args!("LINEAR alloc"));
        close_fd(a.out_fd);
        return;
    }
    let bo = ctx
        .gdev
        .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm);
    let expected = exp_fill(w, h, fmt, 4);
    let stride_u = usize_from_u32(a.out_stride);
    let len = usize_from_u32(h) * stride_u;
    let mut bad = u64::MAX;
    let mut ok = false;
    if let Some(ref b) = bo
        && let Ok(mw) = b.map_flags(w, h, GBM_MAP_FLAG_WRITE)
    {
        {
            // SAFETY: `mw.addr` covers `h * out_stride` writable bytes.
            let dst = unsafe { slice::from_raw_parts_mut(mw.addr, len) };
            for y in 0..h {
                let row =
                    &mut dst[usize_from_u32(y) * stride_u..(usize_from_u32(y) + 1) * stride_u];
                for x in 0..w {
                    set_px(
                        row,
                        fmt,
                        x,
                        expected[usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)],
                    );
                }
            }
        }
        // SAFETY: `mw` came from `b.map_flags`.
        unsafe { b.unmap_flags(mw, GBM_MAP_FLAG_WRITE) };
        if let Ok(mr) = b.map_flags(w, h, GBM_MAP_FLAG_READ) {
            ok = true;
            // SAFETY: `mr.addr` covers `h * out_stride` readable bytes.
            let src = unsafe { slice::from_raw_parts(mr.addr, len) };
            bad = cmp_view(&expected, fmt, w, h, src, stride_u).0;
            // SAFETY: `mr` came from `b.map_flags`.
            unsafe { b.unmap_flags(mr, GBM_MAP_FLAG_READ) };
        }
    }
    ctx.checks.expect(
        ok && bad == 0,
        format_args!("LINEAR: WRITE lock then READ lock see the same pixels ({bad} wrong)"),
    );
    drop(bo);
    close_fd(a.out_fd);
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "MiB display calculation only"
)]
fn mib_f64(bytes: usize) -> f64 {
    bytes as f64 / 1_048_576.0
}

fn rebar_timing(vk: &VkVerifier, bytes_len: usize, sink: &mut u64) {
    if let Some(mut bar) = vk.create_host_buf(
        bytes_len,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        0,
    ) {
        let mut write_samples = [0.0_f64; 5];
        let mut read_samples = [0.0_f64; 5];
        for i in 0_usize..5 {
            let t0 = Instant::now();
            let [fill_byte, ..] = i.to_le_bytes();
            bar.as_mut_slice().fill(fill_byte);
            let t1 = Instant::now();
            let mut acc = 0_u64;
            for chunk in bar.as_slice().as_chunks::<8>().0 {
                acc = acc.wrapping_add(u64::from_ne_bytes(*chunk));
            }
            *sink = sink.wrapping_add(acc);
            let t2 = Instant::now();
            write_samples[i] = t1.duration_since(t0).as_secs_f64() * 1_000.0;
            read_samples[i] = t2.duration_since(t1).as_secs_f64() * 1_000.0;
        }
        let (write_med, _, _) = median_f64(&mut write_samples);
        let (read_med, _, _) = median_f64(&mut read_samples);
        outln(format_args!(
            "  for comparison, ReBAR (DEVICE_LOCAL|HOST_VISIBLE) mapping of {:.1} MiB: CPU write {write_med:.3} ms, CPU read {read_med:.3} ms (median of 5)",
            mib_f64(bar.size)
        ));
        vk.destroy_host_buf(bar);
    } else {
        outln(format_args!(
            "  no DEVICE_LOCAL|HOST_VISIBLE memory type (no ReBAR): BAR comparison skipped"
        ));
    }
}

fn timings(ctx: &mut TestCtx<'_>) {
    const N: usize = 30;
    let (w, h) = (2560_u32, 1412_u32);
    let fmt = LOCK_FMT_RGBA8;
    outln(format_args!(
        "[timing] {} {w}x{h} ({:.1} MiB), {N} lock/unlock cycles, median",
        fmt.name,
        mib_f64(usize_from_u32(w) * usize_from_u32(h) * 4)
    ));
    let Ok(a) = ctx.gdev.alloc_sw_render(w, h, fmt.drm) else {
        ctx.checks.fail(format_args!("alloc"));
        return;
    };
    let Some(bo) = ctx
        .gdev
        .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm)
    else {
        ctx.checks.fail(format_args!("import"));
        close_fd(a.out_fd);
        return;
    };
    let bytes_len = usize_from_u32(a.out_stride) * usize_from_u32(h);
    if let Ok(m) = bo.map(w, h) {
        // SAFETY: `m` came from `bo.map`.
        unsafe { bo.unmap(m) };
    }
    let mut tm = [0.0_f64; N];
    let mut tu = [0.0_f64; N];
    let mut tr = [0.0_f64; N];
    let mut tw = [0.0_f64; N];
    let mut sink = 0_u64;
    for i in 0..N {
        let t0 = Instant::now();
        let Ok(m) = bo.map(w, h) else {
            ctx.checks.fail(format_args!("timing map failed"));
            drop(bo);
            close_fd(a.out_fd);
            return;
        };
        let t1 = Instant::now();
        // SAFETY: `m.addr` covers `bytes_len` readable/writable bytes until `unmap`.
        let slice = unsafe { slice::from_raw_parts_mut(m.addr, bytes_len) };
        let mut acc = 0_u64;
        for chunk in slice.as_chunks::<8>().0 {
            acc = acc.wrapping_add(u64::from_ne_bytes(*chunk));
        }
        sink = sink.wrapping_add(acc);
        let t2 = Instant::now();
        let [fill_byte, ..] = i.to_le_bytes();
        slice.fill(fill_byte);
        let t3 = Instant::now();
        // SAFETY: `m` came from `bo.map`.
        unsafe { bo.unmap(m) };
        let t4 = Instant::now();
        tm[i] = t1.duration_since(t0).as_secs_f64() * 1_000.0;
        tr[i] = t2.duration_since(t1).as_secs_f64() * 1_000.0;
        tw[i] = t3.duration_since(t2).as_secs_f64() * 1_000.0;
        tu[i] = t4.duration_since(t3).as_secs_f64() * 1_000.0;
    }
    let (m_med, m_min, m_max) = median_f64(&mut tm);
    let (u_med, u_min, u_max) = median_f64(&mut tu);
    let (r_med, _, _) = median_f64(&mut tr);
    let (w_med, _, _) = median_f64(&mut tw);
    outln(format_args!(
        "  lock  (GPU copy tiled -> staging + wait): median {m_med:.3} ms (min {m_min:.3}, max {m_max:.3})"
    ));
    outln(format_args!(
        "  unlock (GPU copy staging -> tiled + wait): median {u_med:.3} ms (min {u_min:.3}, max {u_max:.3})"
    ));
    outln(format_args!(
        "  CPU read of the staging copy (cached sysmem): median {r_med:.3} ms"
    ));
    outln(format_args!(
        "  CPU write of the staging copy (memset): median {w_med:.3} ms"
    ));
    outln(format_args!(
        "  first lock of the process (ICD already up from alloc; import + staging + copy): {:.3} ms",
        ctx.first_map_ms
    ));
    drop(bo);
    close_fd(a.out_fd);

    rebar_timing(ctx.vk, bytes_len, &mut sink);
    std::hint::black_box(sink);
}

unsafe fn touch_u32_volatile(base: *mut u8, offset: usize, val: u32) {
    for (k, b) in val.to_le_bytes().into_iter().enumerate() {
        // SAFETY: caller guarantees `base.add(offset + k)` is within the mapped buffer.
        let p = unsafe { base.add(offset + k) };
        // SAFETY: `p` points to a valid writable byte inside the mapping.
        unsafe { std::ptr::write_volatile(p, b) };
    }
}

fn leaks(ctx: &mut TestCtx<'_>) {
    let (w, h) = (1920_u32, 1080_u32);
    let fmt = LOCK_FMT_RGBA8;
    let (cycles, warm) = (200_u32, 10_u32);
    outln(format_args!(
        "[leaks] {cycles} x (alloc 0xb33-style {w}x{h} -> import -> map -> CPU write -> unmap -> free -> close) + {cycles} x lock/unlock of one buffer"
    ));
    let mut errors = 0_u32;
    let mut fds0 = 0_i32;
    let mut rss0 = 0_i64;
    let mut gpu0 = 0_i64;
    let mut av0 = 0_i64;
    for pass in 0..2 {
        if pass == 1 {
            fds0 = count_fds();
            rss0 = status_kb("VmRSS:");
            gpu0 = gpu_mem_mib(&ctx.gpu_pci);
            av0 = mem_available_mib();
        }
        let n = if pass == 0 { warm } else { cycles };
        for i in 0..n {
            let Ok(a) = ctx.gdev.alloc_sw_render(w, h, fmt.drm) else {
                errors += 1;
                continue;
            };
            let bo = ctx
                .gdev
                .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm);
            if let Some(ref b) = bo
                && let Ok(m) = b.map(w, h)
            {
                let off = usize_from_u32(i) * 4;
                // SAFETY: `m.addr` is mapped for 1080p RGBA8 (well over `200 * 4` bytes).
                unsafe { touch_u32_volatile(m.addr, off, 0xdead_beef) };
                // SAFETY: `m` came from `b.map`.
                unsafe { b.unmap(m) };
            } else {
                errors += 1;
            }
            drop(bo);
            close_fd(a.out_fd);
        }
    }

    let one_alloc = ctx.gdev.alloc_sw_render(w, h, fmt.drm);
    let one_bo = one_alloc.as_ref().ok().and_then(|a| {
        ctx.gdev
            .import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, fmt.drm)
    });
    if let Some(ref b) = one_bo {
        for _ in 0..cycles {
            if let Ok(m) = b.map(w, h) {
                // SAFETY: `m` came from `b.map`.
                unsafe { b.unmap(m) };
            } else {
                errors += 1;
            }
        }
    } else {
        errors += 1;
    }
    let rss_one = status_kb("VmRSS:");
    drop(one_bo);
    if let Ok(a) = one_alloc {
        close_fd(a.out_fd);
    }

    let fds1 = count_fds();
    let rss1 = status_kb("VmRSS:");
    let gpu1 = gpu_mem_mib(&ctx.gpu_pci);
    let av1 = mem_available_mib();
    outln(format_args!(
        "  open fds {fds0} -> {fds1}; VmRSS {rss0} -> {rss1} kB ({rss_one} with one buffer + staging live); GPU {gpu0} -> {gpu1} MiB; MemAvailable {av0} -> {av1} MiB"
    ));
    ctx.checks
        .expect(errors == 0, format_args!("{errors} errors over the cycles"));
    ctx.checks
        .expect(fds1 == fds0, format_args!("no fd leak ({:+})", fds1 - fds0));
    ctx.checks.expect(
        rss1 - rss0 < 8 * 1024,
        format_args!(
            "VmRSS stable ({:+} kB; a staging leak would be >= +1.5 GiB)",
            rss1 - rss0
        ),
    );
    ctx.checks.expect(
        gpu0 >= 0 && gpu1 >= 0 && gpu1 - gpu0 <= 32,
        format_args!(
            "GPU memory stable ({:+} MiB, whole device; a buffer leak would be >= +1.5 GiB)",
            gpu1 - gpu0
        ),
    );
    ctx.checks.expect(
        av0 - av1 < 512,
        format_args!("MemAvailable stable ({:+} MiB, whole system)", av1 - av0),
    );
}

fn parse_mode(args: &[String]) -> Result<RunMode, ()> {
    if args.len() > 3 {
        return Err(());
    }
    let Some(flag) = args.get(2) else {
        return Ok(RunMode::Full);
    };
    match flag.as_str() {
        "--source-linear" => Ok(RunMode::SourceLinear),
        "--source-modifiers" => Ok(RunMode::SourceModifiers),
        "--modifiers" => Ok(RunMode::Modifiers),
        "--source-stress" => Ok(RunMode::SourceStress),
        _ => Err(()),
    }
}

fn run_suite(ctx: &mut TestCtx<'_>) {
    let requires_nvk = matches!(
        ctx.mode,
        RunMode::SourceLinear | RunMode::SourceModifiers | RunMode::SourceStress
    );
    if requires_nvk && !ctx.vk.is_nvk() {
        ctx.checks
            .fail(format_args!("source-native checks require NVIDIA Mesa NVK"));
        return;
    }
    if ctx.mode == RunMode::SourceLinear {
        run_case(ctx, LOCK_FMT_R8, 257, 129);
        run_case(ctx, LOCK_FMT_R8, 1, 1);
        run_case(ctx, LOCK_FMT_565, 333, 17);
        run_case(ctx, LOCK_FMT_565, 1280, 720);
        return;
    }

    #[cfg(not(target_os = "android"))]
    if let Some(gl) = ctx.gl {
        outln(format_args!(
            "GL: {} / {}; EGL dma-buf formats {}",
            gl.renderer, gl.version, gl.dmabuf_formats
        ));
    } else {
        ctx.checks.fail(format_args!(
            "stock EGL/GLES on the NVIDIA device (EGL_EXT_platform_device) unavailable"
        ));
    }

    if matches!(ctx.mode, RunMode::Modifiers | RunMode::SourceModifiers) {
        run_case(ctx, LOCK_FMT_RGBA8, 1001, 37);
        run_case(ctx, LOCK_FMT_RGBA8, 1, 1);
        run_case(ctx, LOCK_FMT_FP16, 64, 64);
        run_case(ctx, LOCK_FMT_FP16, 257, 129);
        return;
    }

    if ctx.mode == RunMode::SourceStress {
        run_case(ctx, LOCK_FMT_R8, 257, 129);
        run_case(ctx, LOCK_FMT_R8, 1, 1);
    }
    run_case(ctx, LOCK_FMT_RGBA8, 2560, 1412);
    run_case(ctx, LOCK_FMT_RGBA8, 1001, 37);
    run_case(ctx, LOCK_FMT_RGBA8, 1, 1);
    run_case(ctx, LOCK_FMT_565, 1280, 720);
    run_case(ctx, LOCK_FMT_565, 333, 17);
    run_case(ctx, LOCK_FMT_FP16, 257, 129);
    run_case(ctx, LOCK_FMT_FP16, 64, 64);

    access_flags_case(ctx, LOCK_FMT_RGBA8, 2560, 1412);
    access_flags_case(ctx, LOCK_FMT_RGBA8, 1001, 37);
    if ctx.mode != RunMode::SourceStress {
        access_flags_case(ctx, LOCK_FMT_565, 333, 17);
    }
    access_flags_case(ctx, LOCK_FMT_FP16, 64, 64);
    access_flags_linear(ctx);
    timings(ctx);
    leaks(ctx);
}

fn main() -> ExitCode {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(format_args!("{e}"));
    }
    let args: Vec<String> = env::args().collect();
    if args.get(1).is_some_and(|a| a == "--child") {
        let code = child_main(&args);
        return ExitCode::from(u8::try_from(code).unwrap_or(1));
    }
    let Ok(mode) = parse_mode(&args) else {
        errln(format_args!(
            "usage: {} [LIB] [--source-linear|--source-modifiers|--modifiers|--source-stress]",
            args.first().map_or("lock-test", String::as_str)
        ));
        return ExitCode::from(2);
    };
    let raw_lib = args
        .get(1)
        .map_or("out/host/libgbm_mesa_wrapper.so", String::as_str);
    let lib_path = resolve_abs_path(raw_lib);

    let node = open_nvidia_render_node()
        .unwrap_or_else(|| fatal(format_args!("no render node with sysfs vendor 0x10de")));
    outln(format_args!(
        "lock-test ({}-bit), library {lib_path}, GPU {}",
        usize::BITS,
        node.pci
    ));

    let lib = GbmLib::open(&lib_path).unwrap_or_else(|e| fatal(format_args!("{e}")));
    if lib.map_flags_ops().is_none() {
        fatal(format_args!(
            "get_gbm_map_flags_ops missing or not version {GBM_MAP_FLAGS_OPS_VERSION} (got {})",
            lib.map_flags_version()
        ));
    }
    let gdev = lib
        .create_device(node.fd.as_raw_fd())
        .unwrap_or_else(|e| fatal(format_args!("{e}")));
    let vk = VkVerifier::open(c"lock-test", node.rdev);

    #[cfg(not(target_os = "android"))]
    let gl_holder = if mode == RunMode::SourceLinear {
        None
    } else {
        GlVerifier::open(node.rdev)
    };

    let mut ctx = TestCtx {
        lib_path,
        gpu_pci: node.pci,
        gdev: &gdev,
        vk: &vk,
        #[cfg(not(target_os = "android"))]
        gl: gl_holder.as_ref(),
        mode,
        first_map_ms: 0.0,
        checks: Checks::new(),
    };

    run_suite(&mut ctx);
    let code = ctx.checks.finish();
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
