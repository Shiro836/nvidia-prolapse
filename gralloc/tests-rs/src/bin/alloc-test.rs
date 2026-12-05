// SPDX-License-Identifier: MIT
//! Host test for `libgbm_mesa_wrapper.so` driving the `get_gbm_ops()` / `get_gbm_alloc_flags_ops()`
//! C ABI and verifying every buffer through an independent system-loader Vulkan device.

use std::env;
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::slice;
use std::thread;

use gralloc_sys::{GBM_ALLOC_FLAG_CPU_READ_OFTEN, GBM_ALLOC_FLAGS_OPS_VERSION, alloc_args};
use gralloc_tests::gbm::{GbmDevice, GbmLib};
use gralloc_tests::patterns::{is_nv_block_linear, pat16, pat32};
use gralloc_tests::sys_info::{
    Checks, count_fds, dev_major, dev_minor, disable_mesa_shader_cache, fatal, fd_size,
    gpu_mem_mib, is_cloexec, is_dmabuf_fd, mem_available_mib, open_nvidia_render_node, status_kb,
};
use gralloc_tests::vk_verify::{DmabufDesc, VkVerifier};
use nv_rm_core::conv::usize_from_u32;
use vk_probes::io_util::outln;
use vk_test_sys::{
    VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_TEST_SYS_DRM_FORMAT_ABGR8888, VK_TEST_SYS_DRM_FORMAT_ABGR2101010,
    VK_TEST_SYS_DRM_FORMAT_ABGR16161616F, VK_TEST_SYS_DRM_FORMAT_ARGB8888,
    VK_TEST_SYS_DRM_FORMAT_ARGB2101010, VK_TEST_SYS_DRM_FORMAT_BGR888, VK_TEST_SYS_DRM_FORMAT_GR88,
    VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR, VK_TEST_SYS_DRM_FORMAT_NV12, VK_TEST_SYS_DRM_FORMAT_P010,
    VK_TEST_SYS_DRM_FORMAT_R8, VK_TEST_SYS_DRM_FORMAT_RGB565, VK_TEST_SYS_DRM_FORMAT_XBGR8888,
    VK_TEST_SYS_DRM_FORMAT_XBGR16161616F, VK_TEST_SYS_DRM_FORMAT_XRGB8888,
    VK_TEST_SYS_DRM_FORMAT_YVU420, VkFormat,
};

fn close_fd(fd: i32) {
    if fd >= 0 {
        // SAFETY: caller transfers ownership of `fd`.
        unsafe { libc::close(fd) };
    }
}

fn print_alloc(what: &str, a: &alloc_args) {
    let (_, link) = is_dmabuf_fd(a.out_fd);
    outln(format_args!(
        "  {what}: fd {} -> {link}, size {}, modifier 0x{:016x}, stride {}, map_stride {}",
        a.out_fd,
        fd_size(a.out_fd),
        a.out_modifier,
        a.out_stride,
        a.out_map_stride
    ));
}

fn patpx(bpp: u32, x: u32, y: u32) -> u32 {
    if bpp == 1 {
        (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) & 0xff
    } else if bpp == 2 {
        u32::from(pat16(x, y, 0))
    } else {
        pat32(x, y, 0)
    }
}

unsafe fn touch_u32_volatile(base: *mut u8, val: u32) {
    for (k, b) in val.to_le_bytes().into_iter().enumerate() {
        // SAFETY: caller guarantees `base` has at least 4 writable bytes.
        let p = unsafe { base.add(k) };
        // SAFETY: `p` points to a valid writable byte inside the mapping.
        unsafe { std::ptr::write_volatile(p, b) };
    }
}

fn getpx(row: &[u8], bpp: u32, x: u32) -> u32 {
    let b = usize_from_u32(bpp);
    let off = usize_from_u32(x) * b;
    match bpp {
        1 => u32::from(row[off]),
        2 => u32::from(u16::from_le_bytes([row[off], row[off + 1]])),
        _ => u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]),
    }
}

fn setpx(row: &mut [u8], bpp: u32, x: u32, val: u32) {
    let b = usize_from_u32(bpp);
    let off = usize_from_u32(x) * b;
    let bytes = val.to_le_bytes();
    row[off..off + b].copy_from_slice(&bytes[..b]);
}

fn test_race(gdev: &GbmDevice<'_>, checks: &mut Checks) {
    const N: usize = 8;
    outln(format_args!(
        "(0) {N} threads make the process's first allocations concurrently"
    ));
    let mut results = Vec::with_capacity(N);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(N);
        for i in 0..N {
            let idx = u32::try_from(i).unwrap_or(0);
            handles.push(s.spawn(move || {
                let cpu = (idx & 1) != 0;
                let res = gdev
                    .alloc(
                        640 + 16 * idx,
                        480,
                        VK_TEST_SYS_DRM_FORMAT_ARGB8888,
                        cpu,
                        false,
                        0,
                    )
                    .map(|a| (a.out_fd, a.out_modifier));
                (cpu, res)
            }));
        }
        for h in handles {
            if let Ok(r) = h.join() {
                results.push(r);
            }
        }
    });
    let mut ok = 0usize;
    for (cpu, res) in results {
        if let Ok((fd, modifier)) = res {
            let good = fd >= 0
                && if cpu {
                    modifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR
                } else {
                    is_nv_block_linear(modifier)
                };
            if good {
                ok += 1;
            }
            close_fd(fd);
        }
    }
    checks.expect(
        ok == N,
        format_args!("{ok}/{N} concurrent first allocations succeeded with the right layout"),
    );
}

fn verify_bl_gpu_roundtrip(
    vk: &VkVerifier,
    imp_a: &gralloc_tests::vk_verify::ImportedImage,
    imp_b: &gralloc_tests::vk_verify::ImportedImage,
    w: u32,
    h: u32,
    checks: &mut Checks,
) {
    let Some(mut hb) = vk.create_host_buf(
        usize_from_u32(w) * usize_from_u32(h) * 4,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    ) else {
        fatal(format_args!("no host-visible coherent memory type"));
    };

    let cc = [
        f32::from(0x11_u8) / 255.0,
        f32::from(0x22_u8) / 255.0,
        f32::from(0x33_u8) / 255.0,
        f32::from(0x44_u8) / 255.0,
    ];
    vk.gpu_write(imp_a, w, h, Some(cc), None);
    hb.as_mut_slice().fill(0);
    vk.gpu_read(imp_b, w, h, &hb);
    let mut bad = 0_u64;
    let mut px0 = 0_u32;
    for (idx, chunk) in hb.as_slice().as_chunks::<4>().0.iter().enumerate() {
        let v = u32::from_le_bytes(*chunk);
        if idx == 0 {
            px0 = v;
        }
        if v != 0x4433_2211 {
            bad += 1;
        }
    }
    checks.expect(
        bad == 0,
        format_args!(
            "GPU clear via import A read back via import B: {bad}/{} pixels wrong (px0 0x{px0:08x}, want 0x44332211)",
            w * h
        ),
    );

    {
        let dst = hb.as_mut_slice();
        for y in 0..h {
            for x in 0..w {
                let off = (usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)) * 4;
                dst[off..off + 4].copy_from_slice(&pat32(x, y, 0).to_le_bytes());
            }
        }
    }
    vk.gpu_write(imp_a, w, h, None, Some(&hb));
    hb.as_mut_slice().fill(0);
    vk.gpu_read(imp_b, w, h, &hb);
    bad = 0;
    let mut first = (0_u32, 0_u32, 0_u32);
    {
        let src = hb.as_slice();
        for y in 0..h {
            for x in 0..w {
                let off = (usize_from_u32(y) * usize_from_u32(w) + usize_from_u32(x)) * 4;
                let v = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                if v != pat32(x, y, 0) {
                    if bad == 0 {
                        first = (x, y, v);
                    }
                    bad += 1;
                }
            }
        }
    }
    let suffix = if bad == 0 {
        " (tiled layout consistent)"
    } else {
        ""
    };
    checks.expect(
        bad == 0,
        format_args!("pattern upload via A read back via B: {bad} pixels wrong{suffix}"),
    );
    if bad != 0 {
        outln(format_args!(
            "    first bad pixel ({},{}): 0x{:08x} want 0x{:08x}",
            first.0,
            first.1,
            first.2,
            pat32(first.0, first.1, 0)
        ));
    }
    vk.destroy_host_buf(hb);
}

fn test_a(gdev: &GbmDevice<'_>, vk: &VkVerifier, checks: &mut Checks) -> Option<alloc_args> {
    let (w, h) = (1280_u32, 800_u32);
    outln(format_args!("(a) GPU buffer {w}x{h} ABGR8888, use_scanout"));
    let a = match gdev.alloc(w, h, VK_TEST_SYS_DRM_FORMAT_ABGR8888, false, true, 0) {
        Ok(a) => a,
        Err(r) => {
            checks.fail(format_args!("alloc returned {r}"));
            return None;
        }
    };
    print_alloc("alloc", &a);
    let (is_db, link) = is_dmabuf_fd(a.out_fd);
    checks.expect(is_db, format_args!("fd is a dma-buf ({link})"));
    checks.expect(is_cloexec(a.out_fd), format_args!("fd is O_CLOEXEC"));
    checks.expect(
        is_nv_block_linear(a.out_modifier),
        format_args!(
            "modifier 0x{:016x} is NVIDIA block-linear (vendor 0x03, bit4, c=0), h={}",
            a.out_modifier,
            a.out_modifier & 0xf
        ),
    );
    checks.expect(
        a.out_stride >= w * 4,
        format_args!("stride {} >= width*4 = {}", a.out_stride, w * 4),
    );
    checks.expect(
        a.out_map_stride == 0,
        format_args!("map_stride 0 (= stride; GPU buffer)"),
    );

    let desc = DmabufDesc {
        fd: a.out_fd,
        width: w,
        height: h,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: false,
    };
    let Some(imp_a) = vk.import_dmabuf(desc) else {
        checks.fail(format_args!("import into the loader's Vulkan device"));
        close_fd(a.out_fd);
        return None;
    };
    let Some(imp_b) = vk.import_dmabuf(desc) else {
        vk.unimport(imp_a);
        checks.fail(format_args!("import into the loader's Vulkan device"));
        close_fd(a.out_fd);
        return None;
    };
    checks.pass(format_args!(
        "imported twice into a separate VkDevice (\"{}\", via loader), fd memoryTypeBits 0x{:x}",
        vk.name, imp_a.mem_type_bits
    ));

    verify_bl_gpu_roundtrip(vk, &imp_a, &imp_b, w, h, checks);
    vk.unimport(imp_a);
    vk.unimport(imp_b);
    Some(a)
}

#[derive(Clone, Copy)]
struct CpuCase {
    w: u32,
    h: u32,
    drm_fmt: u32,
    fname: &'static str,
    vkfmt: VkFormat,
    bpp: u32,
    alloc_flags: u32,
}

fn check_saved_bl(gdev: &GbmDevice<'_>, bl_args: alloc_args, checks: &mut Checks) {
    let (bw, bh, bs) = (bl_args.width, bl_args.height, bl_args.out_stride);
    let bo = gdev.import_bo(
        bl_args.out_fd,
        bw,
        bh,
        bs,
        bl_args.out_modifier,
        VK_TEST_SYS_DRM_FORMAT_ABGR8888,
    );
    let mut bbad = 0_u64;
    let mut mapped_ok = false;
    if let Some(ref b) = bo
        && let Ok(m) = b.map(bw, bh)
    {
        mapped_ok = true;
        let len = usize_from_u32(bh) * usize_from_u32(bs);
        // SAFETY: `m.addr` is mapped for `bh * bs` bytes until `unmap`.
        let bytes = unsafe { slice::from_raw_parts(m.addr, len) };
        for y in 0..bh {
            let row_off = usize_from_u32(y) * usize_from_u32(bs);
            let row = &bytes[row_off..row_off + usize_from_u32(bs)];
            for x in 0..bw {
                if getpx(row, 4, x) != pat32(x, y, 0) {
                    bbad += 1;
                }
            }
        }
        // SAFETY: `m` came from `b.map`.
        unsafe { b.unmap(m) };
    }
    checks.expect(
        bo.is_some() && mapped_ok && bbad == 0,
        format_args!(
            "map of the block-linear buffer from (a) through the staging copy: {bbad} pixels wrong"
        ),
    );
    drop(bo);
    close_fd(bl_args.out_fd);
}

fn verify_linear_gpu_and_cpu_roundtrip(
    vk: &VkVerifier,
    bo: &gralloc_tests::gbm::GbmBo<'_>,
    a: &alloc_args,
    case: CpuCase,
    map_stride: u32,
    checks: &mut Checks,
) {
    let (w, h, bpp) = (case.w, case.h, case.bpp);
    let Some(imp) = vk.import_dmabuf(DmabufDesc {
        fd: a.out_fd,
        width: w,
        height: h,
        format: case.vkfmt,
        stride: a.out_stride,
        modifier: a.out_modifier,
        as_attachment: false,
    }) else {
        checks.fail(format_args!(
            "import LINEAR into the loader's Vulkan device"
        ));
        return;
    };
    checks.pass(format_args!(
        "LINEAR imported into the verifying VkDevice, fd memoryTypeBits 0x{:x}",
        imp.mem_type_bits
    ));
    let Some(hb) = vk.create_host_buf(
        usize_from_u32(w) * usize_from_u32(h) * usize_from_u32(bpp),
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    ) else {
        fatal(format_args!("no host-visible coherent memory type"));
    };
    vk.gpu_read(&imp, w, h, &hb);
    let mut bad = 0_u32;
    {
        let src = hb.as_slice();
        let row_bytes = usize_from_u32(w) * usize_from_u32(bpp);
        for y in 0..h {
            let row = &src[usize_from_u32(y) * row_bytes..(usize_from_u32(y) + 1) * row_bytes];
            for x in 0..w {
                if getpx(row, bpp, x) != patpx(bpp, x, y) {
                    bad += 1;
                }
            }
        }
    }
    checks.expect(
        bad == 0,
        format_args!(
            "CPU-written pattern read on the GPU: {bad}/{} pixels wrong",
            w * h
        ),
    );

    let want = if bpp == 1 {
        0x11_u32
    } else if bpp == 2 {
        (0x0a_u32 << 11) | (0x28_u32 << 5) | 0x14_u32
    } else {
        0x4433_2211_u32
    };
    let cc = if bpp == 2 {
        [10.0 / 31.0, 40.0 / 63.0, 20.0 / 31.0, 1.0]
    } else {
        [
            f32::from(0x11_u8) / 255.0,
            f32::from(0x22_u8) / 255.0,
            f32::from(0x33_u8) / 255.0,
            f32::from(0x44_u8) / 255.0,
        ]
    };
    vk.gpu_write(&imp, w, h, Some(cc), None);
    let mut read_bad = 0_u32;
    let remap_ok = if let Ok(m2) = bo.map(w, h) {
        let len = usize_from_u32(h) * usize_from_u32(map_stride);
        // SAFETY: `m2.addr` covers `h * map_stride` readable bytes until `unmap`.
        let src = unsafe { slice::from_raw_parts(m2.addr, len) };
        for y in 0..h {
            let row_off = usize_from_u32(y) * usize_from_u32(map_stride);
            let row = &src[row_off..row_off + usize_from_u32(map_stride)];
            for x in 0..w {
                if getpx(row, bpp, x) != want {
                    read_bad += 1;
                }
            }
        }
        // SAFETY: `m2` came from `bo.map`.
        unsafe { bo.unmap(m2) };
        true
    } else {
        false
    };
    checks.expect(
        remap_ok && read_bad == 0,
        format_args!(
            "GPU clear read through map: {read_bad}/{} pixels wrong (want 0x{want:x})",
            w * h
        ),
    );

    vk.destroy_host_buf(hb);
    vk.unimport(imp);
}

fn test_b(
    gdev: &GbmDevice<'_>,
    vk: &VkVerifier,
    case: CpuCase,
    saved_bl: &mut Option<alloc_args>,
    checks: &mut Checks,
) {
    let (w, h, bpp) = (case.w, case.h, case.bpp);
    outln(format_args!(
        "(b) CPU buffer {w}x{h} {}, force_linear + needs_map_stride, alloc flags 0x{:x}",
        case.fname, case.alloc_flags
    ));
    let a = match gdev.alloc(w, h, case.drm_fmt, true, false, case.alloc_flags) {
        Ok(a) => a,
        Err(r) => {
            checks.fail(format_args!("alloc returned {r}"));
            return;
        }
    };
    print_alloc("alloc", &a);
    let (is_db, link) = is_dmabuf_fd(a.out_fd);
    checks.expect(is_db, format_args!("fd is a dma-buf ({link})"));
    checks.expect(
        a.out_modifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
        format_args!("modifier is LINEAR"),
    );
    checks.expect(
        a.out_stride >= w * bpp && a.out_stride % bpp == 0,
        format_args!(
            "stride {} >= width*{bpp} = {} and a whole number of pixels (stride % 128 = {}, % 256 = {})",
            a.out_stride,
            w * bpp,
            a.out_stride % 128,
            a.out_stride % 256
        ),
    );
    let map_stride = if a.out_map_stride != 0 {
        a.out_map_stride
    } else {
        a.out_stride
    };
    outln(format_args!(
        "  CPU stride used: {map_stride} (map_stride {} -> minigbm falls back to stride)",
        a.out_map_stride
    ));

    let bo = gdev.import_bo(a.out_fd, w, h, a.out_stride, a.out_modifier, case.drm_fmt);
    checks.expect(bo.is_some(), format_args!("import (mapper path)"));
    let Some(bo) = bo else {
        close_fd(a.out_fd);
        return;
    };
    let map_res = bo.map(w, h);
    let addr_ptr = map_res
        .as_ref()
        .map_or(libc::MAP_FAILED.cast::<u8>(), |m| m.addr);
    checks.expect(map_res.is_ok(), format_args!("map -> {addr_ptr:p}"));
    let Ok(m) = map_res else {
        drop(bo);
        close_fd(a.out_fd);
        return;
    };
    {
        let len = usize_from_u32(h) * usize_from_u32(map_stride);
        // SAFETY: `m.addr` covers `h * map_stride` writable bytes until `unmap`.
        let dst = unsafe { slice::from_raw_parts_mut(m.addr, len) };
        for y in 0..h {
            let row_off = usize_from_u32(y) * usize_from_u32(map_stride);
            let row = &mut dst[row_off..row_off + usize_from_u32(map_stride)];
            for x in 0..w {
                setpx(row, bpp, x, patpx(bpp, x, y));
            }
        }
    }
    // SAFETY: `m` came from `bo.map`.
    unsafe { bo.unmap(m) };

    verify_linear_gpu_and_cpu_roundtrip(vk, &bo, &a, case, map_stride, checks);
    drop(bo);
    close_fd(a.out_fd);

    if let Some(bl_args) = saved_bl.take() {
        check_saved_bl(gdev, bl_args, checks);
    }
}

fn test_r8_blob_carrier(gdev: &GbmDevice<'_>, checks: &mut Checks) {
    let blob = 1920_u32 * 1080 * 3 / 2;
    let bh = blob.div_ceil(4096);
    let a = match gdev.alloc(4096, bh, VK_TEST_SYS_DRM_FORMAT_R8, true, false, 0) {
        Ok(a) => a,
        Err(r) => {
            checks.fail(format_args!("R8 blob alloc 4096x{bh} returned {r}"));
            return;
        }
    };
    print_alloc("R8 blob 4096x", &a);
    let sz = fd_size(a.out_fd);
    checks.expect(
        a.out_modifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR
            && a.out_stride == 4096
            && sz >= u64::from(blob),
        format_args!(
            "R8 blob carrier 4096x{bh}: LINEAR, stride {}, dma-buf {sz} >= {blob} bytes",
            a.out_stride
        ),
    );
    let bo = gdev.import_bo(
        a.out_fd,
        4096,
        bh,
        a.out_stride,
        a.out_modifier,
        VK_TEST_SYS_DRM_FORMAT_R8,
    );
    let mut bad = 0_u32;
    let mut mapped_ok = false;
    if let Some(ref b) = bo
        && let Ok(m) = b.map(4096, bh)
    {
        {
            // SAFETY: `m.addr` covers at least `blob` writable bytes.
            let dst = unsafe { slice::from_raw_parts_mut(m.addr, usize_from_u32(blob)) };
            for (i, slot) in dst.iter_mut().enumerate() {
                let idx = u32::try_from(i).unwrap_or(0);
                let [byte, _, _, _] = idx.wrapping_mul(31).wrapping_add(idx >> 12).to_le_bytes();
                *slot = byte;
            }
        }
        // SAFETY: `m` came from `b.map`.
        unsafe { b.unmap(m) };
        if let Ok(m2) = b.map(4096, bh) {
            mapped_ok = true;
            // SAFETY: `m2.addr` covers at least `blob` readable bytes.
            let src = unsafe { slice::from_raw_parts(m2.addr, usize_from_u32(blob)) };
            for (i, &got) in src.iter().enumerate() {
                let idx = u32::try_from(i).unwrap_or(0);
                let [want, _, _, _] = idx.wrapping_mul(31).wrapping_add(idx >> 12).to_le_bytes();
                if got != want {
                    bad += 1;
                }
            }
            // SAFETY: `m2` came from `b.map`.
            unsafe { b.unmap(m2) };
        }
    }
    checks.expect(
        bo.is_some() && mapped_ok && bad == 0,
        format_args!("R8 blob CPU write/remap/read: {bad} bytes wrong"),
    );
    drop(bo);
    close_fd(a.out_fd);
}

fn test_c(gdev: &GbmDevice<'_>, checks: &mut Checks) {
    outln(format_args!("(c) formats"));
    let table: [(u32, &str, bool); 15] = [
        (VK_TEST_SYS_DRM_FORMAT_R8, "R8", true),
        (VK_TEST_SYS_DRM_FORMAT_RGB565, "RGB565", true),
        (VK_TEST_SYS_DRM_FORMAT_XRGB8888, "XRGB8888", true),
        (VK_TEST_SYS_DRM_FORMAT_ARGB8888, "ARGB8888", true),
        (VK_TEST_SYS_DRM_FORMAT_XBGR8888, "XBGR8888", true),
        (VK_TEST_SYS_DRM_FORMAT_ABGR8888, "ABGR8888", true),
        (VK_TEST_SYS_DRM_FORMAT_ABGR2101010, "ABGR2101010", true),
        (VK_TEST_SYS_DRM_FORMAT_ABGR16161616F, "ABGR16161616F", true),
        (VK_TEST_SYS_DRM_FORMAT_NV12, "NV12", false),
        (VK_TEST_SYS_DRM_FORMAT_YVU420, "YVU420", false),
        (VK_TEST_SYS_DRM_FORMAT_BGR888, "BGR888", false),
        (VK_TEST_SYS_DRM_FORMAT_GR88, "GR88", false),
        (VK_TEST_SYS_DRM_FORMAT_ARGB2101010, "ARGB2101010", false),
        (VK_TEST_SYS_DRM_FORMAT_XBGR16161616F, "XBGR16161616F", false),
        (VK_TEST_SYS_DRM_FORMAT_P010, "P010", false),
    ];
    for &(fmt, name, ok) in &table {
        let g = gdev.lib().get_gbm_format(fmt);
        let cond = if ok { g == fmt } else { g == 0 };
        checks.expect(cond, format_args!("get_gbm_format({name}) = 0x{g:08x}"));
    }
    for &(fmt, name, ok) in &table {
        if !ok {
            continue;
        }
        for cpu in [false, true] {
            let res = gdev.alloc(256, 256, fmt, cpu, false, 0);
            let (cond, modif, stride, sz) = match res {
                Ok(a) => {
                    let s = fd_size(a.out_fd);
                    close_fd(a.out_fd);
                    let m_ok = if cpu {
                        a.out_modifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR
                    } else {
                        is_nv_block_linear(a.out_modifier)
                    };
                    (m_ok, a.out_modifier, a.out_stride, s)
                }
                Err(_) => (false, 0, 0, 0),
            };
            let kind = if cpu { "CPU" } else { "GPU" };
            checks.expect(
                cond,
                format_args!(
                    "alloc 256x256 {name:<13} {kind}: modifier 0x{modif:016x} stride {stride} size {sz}"
                ),
            );
        }
    }
    test_r8_blob_carrier(gdev, checks);
}

struct MemSnap {
    avail0: i64,
    avail1: i64,
    gpu0: i64,
    gpu1: i64,
}

fn check_memory_sensitivity(
    gdev: &GbmDevice<'_>,
    gpu_pci: &str,
    w: u32,
    h: u32,
    snap: &MemSnap,
    checks: &mut Checks,
) {
    let (avail0, avail1, gpu0, gpu1) = (snap.avail0, snap.avail1, snap.gpu0, snap.gpu1);
    let mut cpu_held = Vec::with_capacity(20);
    for _ in 0..20 {
        let Ok(a) = gdev.alloc(w, h, VK_TEST_SYS_DRM_FORMAT_ABGR8888, true, false, 0) else {
            break;
        };
        cpu_held.push(a.out_fd);
    }
    let av_held = mem_available_mib();
    for fd in &cpu_held {
        close_fd(*fd);
    }
    let av_after = mem_available_mib();
    outln(format_args!(
        "  sensitivity: {} live 1080p CPU buffers -> MemAvailable {av_held} MiB, closed -> {av_after} MiB",
        cpu_held.len()
    ));
    checks.expect(
        cpu_held.len() == 20 && avail1 - av_held >= 20 * 7,
        format_args!(
            "MemAvailable sees live CPU dma-bufs (-{} MiB while held)",
            avail1 - av_held
        ),
    );
    checks.expect(
        avail0 - avail1 < 512,
        format_args!(
            "system memory stable over the cycles ({:+} MiB, whole system; a leak would be <= -1580 MiB)",
            avail1 - avail0
        ),
    );

    let mut gpu_held = Vec::with_capacity(20);
    for _ in 0..20 {
        let Ok(a) = gdev.alloc(w, h, VK_TEST_SYS_DRM_FORMAT_ABGR8888, false, true, 0) else {
            break;
        };
        gpu_held.push(a.out_fd);
    }
    let gpu_m_held = gpu_mem_mib(gpu_pci);
    for fd in &gpu_held {
        close_fd(*fd);
    }
    let gpu2 = gpu_mem_mib(gpu_pci);
    outln(format_args!(
        "  sensitivity: {} live 1080p GPU buffers -> {gpu_m_held} MiB, closed -> {gpu2} MiB",
        gpu_held.len()
    ));
    checks.expect(
        gpu_held.len() == 20 && gpu_m_held - gpu1 >= 20 * 8 && gpu2 - gpu1 <= 32,
        format_args!(
            "measurement sees live dma-bufs (+{} MiB while held, {:+} MiB after close)",
            gpu_m_held - gpu1,
            gpu2 - gpu1
        ),
    );
    if gpu0 < 0 || gpu1 < 0 {
        checks.fail(format_args!(
            "nvidia-smi memory.used not readable for GPU {gpu_pci}"
        ));
    } else {
        checks.expect(
            gpu1 - gpu0 <= 32,
            format_args!(
                "GPU memory stable ({:+} MiB, other processes included; a leak would be >= 1580 MiB)",
                gpu1 - gpu0
            ),
        );
    }
}

fn test_d(gdev: &GbmDevice<'_>, gpu_pci: &str, checks: &mut Checks) {
    let (cycles, warm) = (200_u32, 10_u32);
    let (w, h) = (1920_u32, 1080_u32);
    outln(format_args!(
        "(d) {cycles} alloc/free cycles of {w}x{h} (GPU ABGR8888 + CPU ABGR8888 with import/map/unmap/free)"
    ));
    let mut errors = 0_u32;
    let mut fds0 = 0_i32;
    let mut rss0 = 0_i64;
    let mut gpu0 = 0_i64;
    let mut avail0 = 0_i64;

    for pass in 0..2 {
        let n = if pass == 0 { warm } else { cycles };
        if pass == 1 {
            fds0 = count_fds();
            rss0 = status_kb("VmRSS:");
            gpu0 = gpu_mem_mib(gpu_pci);
            avail0 = mem_available_mib();
        }
        for _ in 0..n {
            match gdev.alloc(w, h, VK_TEST_SYS_DRM_FORMAT_ABGR8888, false, true, 0) {
                Ok(a) if is_nv_block_linear(a.out_modifier) => close_fd(a.out_fd),
                Ok(a) => {
                    close_fd(a.out_fd);
                    errors += 1;
                    continue;
                }
                Err(_) => {
                    errors += 1;
                    continue;
                }
            }
            let Ok(a) = gdev.alloc(w, h, VK_TEST_SYS_DRM_FORMAT_ABGR8888, true, false, 0) else {
                errors += 1;
                continue;
            };
            let bo = gdev.import_bo(
                a.out_fd,
                w,
                h,
                a.out_stride,
                a.out_modifier,
                VK_TEST_SYS_DRM_FORMAT_ABGR8888,
            );
            if let Some(ref b) = bo
                && let Ok(m) = b.map(w, h)
            {
                // SAFETY: `m.addr` is valid for at least 4 bytes (1080p RGBA8).
                unsafe { touch_u32_volatile(m.addr, 0xdead_beef) };
                // SAFETY: `m` came from `b.map`.
                unsafe { b.unmap(m) };
            } else {
                errors += 1;
            }
            drop(bo);
            close_fd(a.out_fd);
        }
    }

    let fds1 = count_fds();
    let rss1 = status_kb("VmRSS:");
    let gpu1 = gpu_mem_mib(gpu_pci);
    let avail1 = mem_available_mib();
    outln(format_args!("  open fds   {fds0} -> {fds1}"));
    outln(format_args!(
        "  VmRSS      {rss0} -> {rss1} kB (delta {:+} kB)",
        rss1 - rss0
    ));
    outln(format_args!(
        "  GPU memory {gpu0} -> {gpu1} MiB (nvidia-smi memory.used, GPU {gpu_pci}, whole device)"
    ));
    checks.expect(
        errors == 0,
        format_args!("{}/{} cycles succeeded", 2 * cycles - errors, 2 * cycles),
    );
    checks.expect(fds1 == fds0, format_args!("no fd leak ({:+})", fds1 - fds0));
    checks.expect(
        rss1 - rss0 < 8 * 1024,
        format_args!("RSS stable ({:+} kB < 8 MiB)", rss1 - rss0),
    );
    outln(format_args!(
        "  MemAvailable {avail0} -> {avail1} MiB (system-wide)"
    ));
    check_memory_sensitivity(
        gdev,
        gpu_pci,
        w,
        h,
        &MemSnap {
            avail0,
            avail1,
            gpu0,
            gpu1,
        },
        checks,
    );
}

fn run_cpu_read_often_cases(gdev: &GbmDevice<'_>, vk: &VkVerifier, checks: &mut Checks) {
    let has_af = gdev.lib().alloc_flags_ops().is_some();
    checks.expect(
        has_af,
        format_args!(
            "get_gbm_alloc_flags_ops exported, version {} (want {GBM_ALLOC_FLAGS_OPS_VERSION})",
            gdev.lib().alloc_flags_version()
        ),
    );
    if !has_af {
        return;
    }
    let cases = [
        CpuCase {
            w: 1001,
            h: 37,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_ABGR8888,
            fname: "ABGR8888",
            vkfmt: VK_FORMAT_R8G8B8A8_UNORM,
            bpp: 4,
            alloc_flags: GBM_ALLOC_FLAG_CPU_READ_OFTEN,
        },
        CpuCase {
            w: 333,
            h: 17,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_RGB565,
            fname: "RGB565",
            vkfmt: VK_FORMAT_R5G6B5_UNORM_PACK16,
            bpp: 2,
            alloc_flags: GBM_ALLOC_FLAG_CPU_READ_OFTEN,
        },
        CpuCase {
            w: 4096,
            h: 574,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_R8,
            fname: "R8",
            vkfmt: VK_FORMAT_R8_UNORM,
            bpp: 1,
            alloc_flags: GBM_ALLOC_FLAG_CPU_READ_OFTEN,
        },
    ];
    for c in cases {
        test_b(gdev, vk, c, &mut None, checks);
    }
    let bad_res = gdev.alloc(64, 64, VK_TEST_SYS_DRM_FORMAT_R8, true, false, 1_u32 << 31);
    let rc = match bad_res {
        Ok(a) => {
            close_fd(a.out_fd);
            0
        }
        Err(e) => e,
    };
    checks.expect(
        rc == -libc::EINVAL,
        format_args!("unknown allocation flag refused: {rc}"),
    );
}

fn main() -> ExitCode {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(format_args!("{e}"));
    }
    let lib_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "out/host/libgbm_mesa_wrapper.so".to_owned());

    let node = open_nvidia_render_node()
        .unwrap_or_else(|| fatal(format_args!("no render node with sysfs vendor 0x10de")));
    outln(format_args!(
        "NVIDIA render node by sysfs vendor 0x10de: {} ({}:{})",
        node.path,
        dev_major(node.rdev),
        dev_minor(node.rdev)
    ));

    let lib = GbmLib::open(&lib_path).unwrap_or_else(|e| fatal(format_args!("{e}")));
    let gdev = lib
        .create_device(node.fd.as_raw_fd())
        .unwrap_or_else(|e| fatal(format_args!("{e}")));
    let vk = VkVerifier::open(c"alloc-test", node.rdev);
    outln(format_args!(
        "verifier: \"{}\" via the system Vulkan loader",
        vk.name
    ));

    let mut checks = Checks::new();
    test_race(&gdev, &mut checks);
    let mut saved_bl = test_a(&gdev, &vk, &mut checks);

    let base_cases = [
        CpuCase {
            w: 64,
            h: 64,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_RGB565,
            fname: "RGB565",
            vkfmt: VK_FORMAT_R5G6B5_UNORM_PACK16,
            bpp: 2,
            alloc_flags: 0,
        },
        CpuCase {
            w: 1001,
            h: 37,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_ABGR8888,
            fname: "ABGR8888",
            vkfmt: VK_FORMAT_R8G8B8A8_UNORM,
            bpp: 4,
            alloc_flags: 0,
        },
        CpuCase {
            w: 333,
            h: 17,
            drm_fmt: VK_TEST_SYS_DRM_FORMAT_RGB565,
            fname: "RGB565",
            vkfmt: VK_FORMAT_R5G6B5_UNORM_PACK16,
            bpp: 2,
            alloc_flags: 0,
        },
    ];
    for (idx, c) in base_cases.into_iter().enumerate() {
        if idx == 0 {
            test_b(&gdev, &vk, c, &mut saved_bl, &mut checks);
        } else {
            test_b(&gdev, &vk, c, &mut None, &mut checks);
        }
    }
    run_cpu_read_often_cases(&gdev, &vk, &mut checks);
    test_c(&gdev, &mut checks);
    test_d(&gdev, &node.pci, &mut checks);

    if let Some(a) = saved_bl {
        close_fd(a.out_fd);
    }
    let code = checks.finish();
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
