// SPDX-License-Identifier: MIT
//! Host/Android test of the HAL's ETC2/EAC emulation against Mesa's CPU ETC2/EAC reference
//! decoder.
//!
//! Usage: `etc2-roundtrip [HAL.so] [--api 1.0]`

use std::env;
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::ptr;

use hal_tests::checks::{Checks, fatal, must};
use hal_tests::compressed::{
    ETC2_FIRST, ETC2_LAST, ETC2_NAMES, Etc2Generator, div_up, etc2_block_bytes, etc2_decoded_bytes,
    etc2_decoded_format, etc2_index, etc2_is_srgb, etc2_sample_mode, mip_dim,
};
use hal_tests::compressed_vk::{
    CompressedCodec, CompressedDevice, CompressedInstance, HostBuf, ImageBarrierSpec,
};
use hal_tests::ref_decoders::etc2_decode_block;
use hal_tests::shaders::ETC2_SAMPLE_SPV;
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use vk_probes::io_util::{outln, vk_version_major, vk_version_minor};
use vk_probes::vk::vk_null;
use vk_test_sys::{
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_FORMAT_NOT_SUPPORTED,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, VK_FILTER_NEAREST, VK_FORMAT_EAC_R11_SNORM_BLOCK,
    VK_FORMAT_EAC_R11_UNORM_BLOCK, VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
    VK_FORMAT_EAC_R11G11_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT,
    VK_FORMAT_FEATURE_BLIT_SRC_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32A32_UINT,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
    VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
    VK_IMAGE_CREATE_SPARSE_BINDING_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_TYPE_3D, VK_IMAGE_USAGE_HOST_TRANSFER_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_SPARSE_BINDING_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES, VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, VK_SUCCESS,
    VK_TEST_SYS_VK_API_VERSION_1_0, VK_TEST_SYS_VK_API_VERSION_1_1, VK_TEST_SYS_VK_API_VERSION_1_3,
    VK_TRUE, VkBufferImageCopy, VkCommandBuffer, VkComponentMapping, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDeviceSize, VkExtent3D, VkExternalImageFormatProperties, VkFormat, VkFormatProperties,
    VkFormatProperties2, VkFormatProperties3, VkImage, VkImageBlit, VkImageCopy,
    VkImageCreateFlags, VkImageCreateInfo, VkImageFormatListCreateInfo, VkImageFormatProperties,
    VkImageFormatProperties2, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkOffset3D, VkPhysicalDeviceExternalImageFormatInfo,
    VkPhysicalDeviceFeatures2, VkPhysicalDeviceImageFormatInfo2,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    mip: i32,
    layer: i32,
    w: u32,
    h: u32,
    base: u32,
    idx: u32,
    marker: u32,
    mode: u32,
}

#[derive(Clone, Copy)]
struct Etc2Case {
    fmt: VkFormat,
    w: u32,
    h: u32,
    mips: u32,
    layers: u32,
    extra: bool,
    sparse: VkImageCreateFlags,
}

struct Totals {
    texels: u32,
    bytes: u32,
}

fn ref_words(block: &[u8], fmt: VkFormat) -> [u32; 16] {
    let mut raw = [0_u8; 64];
    if etc2_decode_block(block, fmt, &mut raw) != 0 {
        fatal(format!("reference refuses VkFormat {fmt}"));
    }
    let mut out = [0_u32; 16];
    let db = etc2_decoded_bytes(fmt);
    for (i, slot) in out.iter_mut().enumerate() {
        if db == 2 {
            *slot = u32::from(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        } else {
            *slot =
                u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "compares sampled shader output buffer against per-subresource reference words"
)]
fn compare_words(
    checks: &mut Checks,
    totals: &mut Totals,
    what: &str,
    name: &str,
    w: u32,
    h: u32,
    layers: u32,
    expected: &[Vec<u32>],
    out: &HostBuf,
    mips: u32,
    marker0: u32,
) {
    let mut bad = 0_u32;
    let mut mbad = 0_u32;
    let mut n = 0_u32;
    let mut idx = 0_u32;
    let mut first_bad = true;
    let mut base = 0_u32;
    for m in 0..mips {
        for l in 0..layers {
            let mw = mip_dim(w, m);
            let mh = mip_dim(h, m);
            let got_m = out.mapped.read_u32(usize_from_u32(idx));
            if got_m != marker0 + idx {
                if first_bad {
                    outln(format_args!(
                        "    first mismatch: marker[{idx}] = 0x{got_m:08x}, expected 0x{:08x}",
                        marker0 + idx
                    ));
                }
                first_bad = false;
                mbad += 1;
            }
            let exp_slice = &expected[usize_from_u32(m * layers + l)];
            for i in 0..(mw * mh) {
                let gpu_word = out.mapped.read_u32(64 + usize_from_u32(base + i));
                let ev = exp_slice[usize_from_u32(i)];
                if gpu_word != ev {
                    if first_bad {
                        outln(format_args!(
                            "    first mismatch: mip {m} layer {l} texel ({},{}): GPU 0x{gpu_word:08x}, reference 0x{ev:08x}",
                            i % mw,
                            i / mw
                        ));
                    }
                    first_bad = false;
                    bad += 1;
                }
                n += 1;
            }
            base += mw * mh;
            idx += 1;
        }
    }
    totals.texels += n;
    checks.check(
        bad == 0 && mbad == 0,
        format_args!(
            "{name} {what}: {n} texels in {idx} subresource(s) vs the CPU reference: {bad} differ (bit-exact required); push-constant markers: {mbad} wrong"
        ),
    );
}

fn sample_all(
    ctx: &CompressedDevice,
    cb: VkCommandBuffer,
    c: &Etc2Case,
    mips: u32,
    marker0: u32,
    push_first: bool,
) {
    let mut base = 0_u32;
    let mut idx = 0_u32;
    for m in 0..mips {
        for l in 0..c.layers {
            let mw = mip_dim(c.w, m);
            let mh = mip_dim(c.h, m);
            let p = PushConstants {
                mip: m.cast_signed(),
                layer: l.cast_signed(),
                w: mw,
                h: mh,
                base,
                idx,
                marker: marker0 + idx,
                mode: etc2_sample_mode(c.fmt),
            };
            if idx != 0 || push_first {
                // SAFETY: `p` matches push constant size.
                unsafe {
                    (ctx.cmd_push)(
                        cb,
                        ctx.pl,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        const_u32_from_usize(size_of::<PushConstants>()),
                        (&raw const p).cast::<c_void>(),
                    );
                }
            }
            // SAFETY: compute pipeline and descriptor set are bound.
            unsafe { (ctx.cmd_dispatch)(cb, div_up(mw, 8), div_up(mh, 8), 1) };
            base += mw * mh;
            idx += 1;
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single ETC2/EAC case covering upload, raw readback, sampling, and copy/blit checks"
)]
fn run_case(
    ctx: &CompressedDevice,
    checks: &mut Checks,
    bgen: &mut Etc2Generator,
    totals: &mut Totals,
    c: &Etc2Case,
    ci_idx: u32,
) {
    let name = ETC2_NAMES[etc2_index(c.fmt)];
    let bb = etc2_block_bytes(c.fmt);
    let view_fmt = if etc2_is_srgb(c.fmt) {
        c.fmt - 1
    } else {
        c.fmt
    };
    outln(format_args!(
        "case {name}{}: {}x{}, {} mip(s), {} layer(s){}",
        if etc2_is_srgb(c.fmt) {
            " (UNORM view)"
        } else {
            ""
        },
        c.w,
        c.h,
        c.mips,
        c.layers,
        if c.sparse != 0 {
            ", sparse binding"
        } else {
            ""
        }
    ));

    let usage = VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    let flags = if view_fmt == c.fmt {
        0
    } else {
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
    } | c.sparse;
    let sp = c.sparse != 0;

    let img = ctx.mkimage(c.fmt, (c.w, c.h), (c.mips, c.layers), usage, flags);
    let mut mr = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    let mut mr_dec = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `img` is valid.
    unsafe { (ctx.get_img_req)(ctx.dev, img, &raw mut mr) };
    let di = ctx.mkimage(
        etc2_decoded_format(c.fmt),
        (c.w, c.h),
        (c.mips, c.layers),
        usage,
        0,
    );
    // SAFETY: `di` is valid.
    unsafe { (ctx.get_img_req)(ctx.dev, di, &raw mut mr_dec) };
    // SAFETY: `di` is no longer needed.
    unsafe { (ctx.destroy_image)(ctx.dev, di, ptr::null()) };
    checks.check(
        mr.size >= mr_dec.size && mr.memoryTypeBits != 0 && mr.alignment != 0,
        format_args!(
            "{name} memory requirements: {} B (the decoded format alone: {} B), alignment {}, types 0x{:x}",
            mr.size, mr_dec.size, mr.alignment, mr.memoryTypeBits
        ),
    );
    // SAFETY: `img` belongs to `ctx.dev` and is unbound.
    let mem = unsafe { ctx.image_memory(img, true, sp) };

    let mut bytes = 0_u64;
    let mut texels = 0_u64;
    for m in 0..c.mips {
        bytes += u64::from(div_up(mip_dim(c.w, m), 4))
            * u64::from(div_up(mip_dim(c.h, m), 4))
            * u64::from(bb)
            * u64::from(c.layers);
        texels += u64::from(mip_dim(c.w, m)) * u64::from(mip_dim(c.h, m)) * u64::from(c.layers);
    }
    let staging = ctx.mkbuf(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    let raw = ctx.mkbuf(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    let out = ctx.mkbuf(4 * (64 + texels), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    let mut expected: Vec<Vec<u32>> = Vec::with_capacity(usize_from_u32(c.mips * c.layers));
    let mut regions = Vec::with_capacity(usize_from_u32(c.mips));
    let mut off = 0_u64;
    let bb_us = usize_from_u32(bb);
    let mut stg_copy =
        vec![0_u8; usize::try_from(bytes).unwrap_or_else(|_| fatal("size overflow"))];
    for m in 0..c.mips {
        let mw = mip_dim(c.w, m);
        let mh = mip_dim(c.h, m);
        let bx = div_up(mw, 4);
        let by = div_up(mh, 4);
        regions.push(VkBufferImageCopy {
            bufferOffset: off,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: m,
                baseArrayLayer: 0,
                layerCount: c.layers,
            },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D {
                width: mw,
                height: mh,
                depth: 1,
            },
        });
        for _l in 0..c.layers {
            let mut e = vec![0_u32; usize_from_u32(mw * mh)];
            for y in 0..by {
                for x in 0..bx {
                    let mut blk = [0_u8; 16];
                    bgen.gen_block(&mut blk[..bb_us], c.fmt);
                    let byte_off =
                        usize::try_from(off).unwrap_or_else(|_| fatal("offset overflow"));
                    staging.mapped.write_bytes(byte_off, &blk[..bb_us]);
                    stg_copy[byte_off..byte_off + bb_us].copy_from_slice(&blk[..bb_us]);
                    let words = ref_words(&blk[..bb_us], c.fmt);
                    off += u64::from(bb);
                    for ty in 0..4_u32 {
                        for tx in 0..4_u32 {
                            let px = x * 4 + tx;
                            let py = y * 4 + ty;
                            if px < mw && py < mh {
                                e[usize_from_u32(py * mw + px)] =
                                    words[usize_from_u32(ty * 4 + tx)];
                            }
                        }
                    }
                }
            }
            expected.push(e);
        }
    }
    totals.bytes += u32::try_from(bytes).unwrap_or(0);

    let mut vci = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        image: img,
        viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        format: view_fmt,
        components: VkComponentMapping {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        },
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: c.mips,
            baseArrayLayer: 0,
            layerCount: c.layers,
        },
    };
    let mut view: VkImageView = vk_null();
    // SAFETY: `ctx.dev` and `vci` are valid.
    let vr = unsafe { (ctx.create_view)(ctx.dev, &raw const vci, ptr::null(), &raw mut view) };
    checks.check(
        vr == VK_SUCCESS,
        format_args!("{name}: vkCreateImageView(VkFormat {view_fmt}) -> {vr}"),
    );
    if vr != VK_SUCCESS {
        std::process::exit(2);
    }

    let ps = [
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 4,
        },
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 4,
        },
    ];
    let dpci = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        maxSets: 4,
        poolSizeCount: 2,
        pPoolSizes: ps.as_ptr(),
    };
    let mut dpool: VkDescriptorPool = vk_null();
    // SAFETY: `ctx.dev` and `dpci` are valid.
    must("vkCreateDescriptorPool", unsafe {
        (ctx.create_dpool)(ctx.dev, &raw const dpci, ptr::null(), &raw mut dpool)
    });
    let dsls = [ctx.dsl; 4];
    let dsai = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: ptr::null(),
        descriptorPool: dpool,
        descriptorSetCount: 4,
        pSetLayouts: dsls.as_ptr(),
    };
    let mut sets = [vk_null::<VkDescriptorSet>(); 4];
    // SAFETY: `sets` holds 4 slots.
    must("vkAllocateDescriptorSets", unsafe {
        (ctx.alloc_ds)(ctx.dev, &raw const dsai, sets.as_mut_ptr())
    });
    // SAFETY: `sets[0]`, `view`, and `out.buf` belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[0], view, out.buf) };

    let marker0 = 0xE7C2_0000_u32 + (ci_idx << 8);
    let cb = ctx.begin();
    // SAFETY: bind app compute state BEFORE upload to verify HAL state restore around decode.
    unsafe { (ctx.cmd_bind_pipe)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipe) };
    // SAFETY: bind descriptor set 0.
    unsafe {
        (ctx.cmd_bind_ds)(
            cb,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            ctx.pl,
            0,
            1,
            &raw const sets[0],
            0,
            ptr::null(),
        );
    }
    let p0 = PushConstants {
        mip: 0,
        layer: 0,
        w: c.w,
        h: c.h,
        base: 0,
        idx: 0,
        marker: marker0,
        mode: etc2_sample_mode(c.fmt),
    };
    // SAFETY: `p0` matches push constant size.
    unsafe {
        (ctx.cmd_push)(
            cb,
            ctx.pl,
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            const_u32_from_usize(size_of::<PushConstants>()),
            (&raw const p0).cast::<c_void>(),
        );
    }
    // SAFETY: `cb` is recording and `img` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            img,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_UNDEFINED,
                to: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_access: 0,
                dst_access: VK_ACCESS_TRANSFER_WRITE_BIT,
                src_stage: VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                dst_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
            },
        );
    }
    // SAFETY: upload blocks.
    unsafe {
        (ctx.cmd_copy_b2i)(
            cb,
            staging.buf,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            c.mips,
            regions.as_ptr(),
        );
    }
    // SAFETY: `cb` is recording and `img` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            img,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                to: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access: VK_ACCESS_TRANSFER_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
            },
        );
    }
    // SAFETY: raw block readback.
    unsafe {
        (ctx.cmd_copy_i2b)(
            cb,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            raw.buf,
            c.mips,
            regions.as_ptr(),
        );
    }
    // SAFETY: `cb` is recording and `img` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            img,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                to: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                src_access: VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                dst_access: VK_ACCESS_SHADER_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            },
        );
    }
    sample_all(ctx, cb, c, c.mips, marker0, false);
    // SAFETY: `cb` is recording.
    unsafe { ctx.host_barrier(cb) };
    // SAFETY: `cb` is recording on `ctx.cpool`.
    unsafe { ctx.submit(cb) };

    let mut raw_vec = vec![0_u8; stg_copy.len()];
    raw.mapped.read_bytes(0, &mut raw_vec);
    checks.check(
        raw_vec == stg_copy,
        format_args!("{name}: {bytes} B of blocks read back bit-exact (vkCmdCopyImageToBuffer)"),
    );
    compare_words(
        checks,
        totals,
        "upload + sample (compute state bound before the upload)",
        name,
        c.w,
        c.h,
        c.layers,
        &expected,
        &out,
        c.mips,
        marker0,
    );

    if c.extra {
        run_extra_copies(
            ctx, checks, totals, c, name, img, &mut vci, &sets, out.size, &expected, &stg_copy, bb,
            usage, flags, sp, marker0,
        );
    }

    // SAFETY: teardown per-case resources.
    unsafe { (ctx.destroy_dpool)(ctx.dev, dpool, ptr::null()) };
    // SAFETY: `view` is idle.
    unsafe { (ctx.destroy_view)(ctx.dev, view, ptr::null()) };
    // SAFETY: `img` is idle.
    unsafe { (ctx.destroy_image)(ctx.dev, img, ptr::null()) };
    // SAFETY: `mem` is unused.
    unsafe { (ctx.free_mem)(ctx.dev, mem, ptr::null()) };
    ctx.rmbuf(&staging);
    ctx.rmbuf(&raw);
    ctx.rmbuf(&out);
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "copy/blit and size-compatible compressed copy checks share the case's live state"
)]
fn run_extra_copies(
    ctx: &CompressedDevice,
    checks: &mut Checks,
    totals: &mut Totals,
    c: &Etc2Case,
    name: &str,
    img: VkImage,
    vci: &mut VkImageViewCreateInfo,
    sets: &[VkDescriptorSet; 4],
    out_size: VkDeviceSize,
    expected: &[Vec<u32>],
    stg_copy: &[u8],
    bb: u32,
    usage: u32,
    flags: u32,
    sp: bool,
    marker0: u32,
) {
    let bx0 = div_up(c.w, 4);
    let by0 = div_up(c.h, 4);
    let uf = if bb == 8 {
        VK_FORMAT_R32G32_UINT
    } else {
        VK_FORMAT_R32G32B32A32_UINT
    };
    let cross = etc2_index(c.fmt) == 4;
    let b2 = ctx.mkimage(c.fmt, (c.w, c.h), (c.mips, c.layers), usage, flags);
    let u = ctx.mkimage(uf, (bx0, by0), (1, c.layers), usage, 0);
    let c3 = ctx.mkimage(c.fmt, (c.w, c.h), (1, c.layers), usage, flags);
    let r = ctx.mkimage(
        etc2_decoded_format(c.fmt),
        (c.w, c.h),
        (1, 1),
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        0,
    );
    let x4 = if cross {
        Some(ctx.mkimage(
            VK_FORMAT_EAC_R11G11_UNORM_BLOCK,
            (c.w, c.h),
            (1, c.layers),
            usage,
            0,
        ))
    } else {
        None
    };

    // SAFETY: freshly created unbound images on `ctx.dev`.
    let m2 = unsafe { ctx.image_memory(b2, false, sp) };
    // SAFETY: `u` belongs to `ctx.dev`.
    let mu = unsafe { ctx.image_memory(u, false, false) };
    // SAFETY: `c3` belongs to `ctx.dev`.
    let m3 = unsafe { ctx.image_memory(c3, false, sp) };
    // SAFETY: `r` belongs to `ctx.dev`.
    let mrr = unsafe { ctx.image_memory(r, false, false) };
    let m4 = x4.map(|im| {
        // SAFETY: `im` belongs to `ctx.dev`.
        unsafe { ctx.image_memory(im, false, false) }
    });

    let mut v2: VkImageView = vk_null();
    let mut v3: VkImageView = vk_null();
    vci.image = b2;
    // SAFETY: `vci` targets `b2`.
    must("vkCreateImageView(b2)", unsafe {
        (ctx.create_view)(ctx.dev, &raw const *vci, ptr::null(), &raw mut v2)
    });
    vci.image = c3;
    vci.subresourceRange.levelCount = 1;
    // SAFETY: `vci` targets `c3`.
    must("vkCreateImageView(c3)", unsafe {
        (ctx.create_view)(ctx.dev, &raw const *vci, ptr::null(), &raw mut v3)
    });
    let v4 = x4.map(|im| {
        let mut xv = *vci;
        xv.image = im;
        xv.format = VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
        let mut v: VkImageView = vk_null();
        // SAFETY: `xv` targets `x4`.
        must("vkCreateImageView(x4)", unsafe {
            (ctx.create_view)(ctx.dev, &raw const xv, ptr::null(), &raw mut v)
        });
        v
    });

    let out2 = ctx.mkbuf(out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    let out3 = ctx.mkbuf(out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    let out4 = ctx.mkbuf(out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    let rb = ctx.mkbuf(
        u64::from(c.w) * u64::from(c.h) * u64::from(etc2_decoded_bytes(c.fmt)),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    );
    // SAFETY: descriptor sets, views, and output buffers belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[1], v2, out2.buf) };
    // SAFETY: `sets[2]`, `v3`, and `out3.buf` belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[2], v3, out3.buf) };
    if let Some(v4_h) = v4 {
        // SAFETY: `sets[3]`, `v4_h`, and `out4.buf` belong to `ctx.dev`.
        unsafe { ctx.bind_set(sets[3], v4_h, out4.buf) };
    }

    let cb = ctx.begin();
    let rw = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    let tr = VK_PIPELINE_STAGE_TRANSFER_BIT;
    // SAFETY: `cb` is recording and `img` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            img,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                to: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access: VK_ACCESS_SHADER_READ_BIT,
                dst_access: VK_ACCESS_TRANSFER_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage: tr,
            },
        );
    }
    for dst in [b2, u, c3, r] {
        // SAFETY: `cb` is recording and `dst` belongs to `ctx.dev`.
        unsafe {
            ctx.barrier(
                cb,
                dst,
                ImageBarrierSpec {
                    from: VK_IMAGE_LAYOUT_UNDEFINED,
                    to: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_access: 0,
                    dst_access: rw,
                    src_stage: VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    dst_stage: tr,
                },
            );
        }
    }
    if let Some(im) = x4 {
        // SAFETY: `cb` is recording and `im` belongs to `ctx.dev`.
        unsafe {
            ctx.barrier(
                cb,
                im,
                ImageBarrierSpec {
                    from: VK_IMAGE_LAYOUT_UNDEFINED,
                    to: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_access: 0,
                    dst_access: rw,
                    src_stage: VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    dst_stage: tr,
                },
            );
        }
    }

    let ic: Vec<VkImageCopy> = (0..c.mips)
        .map(|m| VkImageCopy {
            srcSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: m,
                baseArrayLayer: 0,
                layerCount: c.layers,
            },
            srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: m,
                baseArrayLayer: 0,
                layerCount: c.layers,
            },
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D {
                width: mip_dim(c.w, m),
                height: mip_dim(c.h, m),
                depth: 1,
            },
        })
        .collect();
    // SAFETY: same-format compressed copy.
    unsafe {
        (ctx.cmd_copy_img)(
            cb,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            b2,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            c.mips,
            ic.as_ptr(),
        );
    }
    let cu = VkImageCopy {
        srcSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: c.layers,
        },
        srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        dstSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: c.layers,
        },
        dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        extent: VkExtent3D {
            width: c.w,
            height: c.h,
            depth: 1,
        },
    };
    // SAFETY: compressed -> uncompressed copy.
    unsafe {
        (ctx.cmd_copy_img)(
            cb,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            u,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const cu,
        );
    }
    if let Some(im) = x4 {
        // SAFETY: size-compatible compressed -> compressed copy.
        unsafe {
            (ctx.cmd_copy_img)(
                cb,
                img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                im,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const cu,
            );
        }
    }
    // SAFETY: `cb` is recording and `u` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            u,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                to: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access: rw,
                dst_access: rw,
                src_stage: tr,
                dst_stage: tr,
            },
        );
    }
    let uc = VkImageCopy {
        extent: VkExtent3D {
            width: bx0,
            height: by0,
            depth: 1,
        },
        ..cu
    };
    // SAFETY: uncompressed -> compressed copy.
    unsafe {
        (ctx.cmd_copy_img)(
            cb,
            u,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            c3,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const uc,
        );
    }
    let bl = VkImageBlit {
        srcSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        srcOffsets: [
            VkOffset3D { x: 0, y: 0, z: 0 },
            VkOffset3D {
                x: c.w.cast_signed(),
                y: c.h.cast_signed(),
                z: 1,
            },
        ],
        dstSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        dstOffsets: [
            VkOffset3D { x: 0, y: 0, z: 0 },
            VkOffset3D {
                x: c.w.cast_signed(),
                y: c.h.cast_signed(),
                z: 1,
            },
        ],
    };
    // SAFETY: blit to decoded format.
    unsafe {
        (ctx.cmd_blit_img)(
            cb,
            img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            r,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const bl,
            VK_FILTER_NEAREST,
        );
    }
    // SAFETY: `cb` is recording and `r` belongs to `ctx.dev`.
    unsafe {
        ctx.barrier(
            cb,
            r,
            ImageBarrierSpec {
                from: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                to: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access: rw,
                dst_access: rw,
                src_stage: tr,
                dst_stage: tr,
            },
        );
    }
    let rr = VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        imageExtent: VkExtent3D {
            width: c.w,
            height: c.h,
            depth: 1,
        },
    };
    // SAFETY: copy blitted result to host buffer.
    unsafe {
        (ctx.cmd_copy_i2b)(
            cb,
            r,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            rb.buf,
            1,
            &raw const rr,
        );
    }
    for sampled in [b2, c3] {
        // SAFETY: `cb` is recording and `sampled` belongs to `ctx.dev`.
        unsafe {
            ctx.barrier(
                cb,
                sampled,
                ImageBarrierSpec {
                    from: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    to: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    src_access: rw,
                    dst_access: VK_ACCESS_SHADER_READ_BIT,
                    src_stage: tr,
                    dst_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                },
            );
        }
    }
    if let Some(im) = x4 {
        // SAFETY: `cb` is recording and `im` belongs to `ctx.dev`.
        unsafe {
            ctx.barrier(
                cb,
                im,
                ImageBarrierSpec {
                    from: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    to: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    src_access: rw,
                    dst_access: VK_ACCESS_SHADER_READ_BIT,
                    src_stage: tr,
                    dst_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                },
            );
        }
    }

    // SAFETY: bind sampling pipeline.
    unsafe { (ctx.cmd_bind_pipe)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipe) };
    let max_s = if cross { 3 } else { 2 };
    for (s, set) in sets.iter().enumerate().take(max_s + 1).skip(1) {
        // SAFETY: bind descriptor set `s`.
        unsafe {
            (ctx.cmd_bind_ds)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                ctx.pl,
                0,
                1,
                set,
                0,
                ptr::null(),
            );
        }
        let mut cc = *c;
        if s == 3 {
            cc.fmt = VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
        }
        sample_all(ctx, cb, &cc, if s == 1 { c.mips } else { 1 }, marker0, true);
    }
    // SAFETY: `cb` is recording.
    unsafe { ctx.host_barrier(cb) };
    // SAFETY: `cb` is recording on `ctx.cpool`.
    unsafe { ctx.submit(cb) };

    compare_words(
        checks,
        totals,
        "vkCmdCopyImage -> same format, sampled",
        name,
        c.w,
        c.h,
        c.layers,
        expected,
        &out2,
        c.mips,
        marker0,
    );
    let what = format!(
        "vkCmdCopyImage -> {} -> back (decoded), sampled",
        if bb == 8 {
            "R32G32_UINT"
        } else {
            "R32G32B32A32_UINT"
        }
    );
    compare_words(
        checks, totals, &what, name, c.w, c.h, c.layers, expected, &out3, 1, marker0,
    );

    if cross {
        let mut ex4: Vec<Vec<u32>> = Vec::with_capacity(usize_from_u32(c.layers));
        let mut blk_off = 0_usize;
        for _l in 0..c.layers {
            let mut layer = vec![0_u32; usize_from_u32(c.w * c.h)];
            for y in 0..by0 {
                for x in 0..bx0 {
                    let words = ref_words(
                        &stg_copy[blk_off..blk_off + 16],
                        VK_FORMAT_EAC_R11G11_UNORM_BLOCK,
                    );
                    blk_off += 16;
                    for (t_idx, &w_val) in words.iter().enumerate() {
                        let t = u32::try_from(t_idx).unwrap_or(0);
                        let px = x * 4 + (t % 4);
                        let py = y * 4 + (t / 4);
                        if px < c.w && py < c.h {
                            layer[usize_from_u32(py * c.w + px)] = w_val;
                        }
                    }
                }
            }
            ex4.push(layer);
        }
        compare_words(
            checks,
            totals,
            "vkCmdCopyImage -> EAC_R11G11_UNORM (decoded as RG11), sampled",
            name,
            c.w,
            c.h,
            c.layers,
            &ex4,
            &out4,
            1,
            marker0,
        );
    }

    let db = usize_from_u32(etc2_decoded_bytes(c.fmt));
    let mut bad = 0_u32;
    for (i, &ev) in expected[0].iter().enumerate() {
        let mut g_bytes = [0_u8; 4];
        rb.mapped.read_bytes(i * db, &mut g_bytes[..db]);
        let g = u32::from_le_bytes(g_bytes);
        if g != ev {
            bad += 1;
        }
    }
    checks.check(
        bad == 0,
        format_args!(
            "{name} vkCmdBlitImage -> VkFormat {} (nearest): {} texels, {bad} differ",
            etc2_decoded_format(c.fmt),
            c.w * c.h
        ),
    );

    // SAFETY: teardown extra objects.
    unsafe { (ctx.destroy_view)(ctx.dev, v2, ptr::null()) };
    // SAFETY: `v3` is idle.
    unsafe { (ctx.destroy_view)(ctx.dev, v3, ptr::null()) };
    if let Some(v4_h) = v4 {
        // SAFETY: `v4` is idle.
        unsafe { (ctx.destroy_view)(ctx.dev, v4_h, ptr::null()) };
    }
    for (im, mm) in [(b2, m2), (u, mu), (c3, m3), (r, mrr)] {
        // SAFETY: `im` is idle.
        unsafe { (ctx.destroy_image)(ctx.dev, im, ptr::null()) };
        // SAFETY: `mm` is unused.
        unsafe { (ctx.free_mem)(ctx.dev, mm, ptr::null()) };
    }
    if let Some(im) = x4 {
        // SAFETY: `x4` is idle.
        unsafe { (ctx.destroy_image)(ctx.dev, im, ptr::null()) };
    }
    if let Some(mm) = m4 {
        // SAFETY: `m4` is unused.
        unsafe { (ctx.free_mem)(ctx.dev, mm, ptr::null()) };
    }
    ctx.rmbuf(&out2);
    ctx.rmbuf(&out3);
    ctx.rmbuf(&out4);
    ctx.rmbuf(&rb);
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential ETC2/EAC feature, format, refusal, and pixel test phases"
)]
fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut halpath = String::from("out/host/vulkan.nvidia.so");
    let mut api = VK_TEST_SYS_VK_API_VERSION_1_3;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--api" && i + 1 < args.len() && args[i + 1] == "1.0" {
            api = VK_TEST_SYS_VK_API_VERSION_1_0;
            i += 2;
        } else {
            halpath.clone_from(&args[i]);
            i += 1;
        }
    }
    outln(format_args!(
        "etc2-roundtrip: HAL {halpath}, API {}.{}",
        vk_version_major(api),
        vk_version_minor(api)
    ));

    let ci = CompressedInstance::open(c"etc2-roundtrip", &halpath, api);
    let mut checks = Checks::new();

    checks.check(
        ci.features.textureCompressionETC2 == VK_TRUE,
        format_args!(
            "vkGetPhysicalDeviceFeatures: textureCompressionETC2 = {}",
            ci.features.textureCompressionETC2
        ),
    );
    if let Some(get_f2) = ci.get_features2 {
        let mut f2: VkPhysicalDeviceFeatures2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        // SAFETY: `ci.pd` and `f2` are valid.
        unsafe { get_f2(ci.pd, &raw mut f2) };
        checks.check(
            f2.features.textureCompressionETC2 == VK_TRUE,
            format_args!(
                "vkGetPhysicalDeviceFeatures2: textureCompressionETC2 = {}",
                f2.features.textureCompressionETC2
            ),
        );
    }

    let need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_BLIT_SRC_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    let mut fmt_bad = 0_u32;
    let mut seen = 0_u32;
    for fm in ETC2_FIRST..=ETC2_LAST {
        let mut fp: VkFormatProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `ci.pd` and `fp` are valid.
        unsafe { (ci.get_fmt_props)(ci.pd, fm, &raw mut fp) };
        seen |= fp.optimalTilingFeatures;
        if (fp.optimalTilingFeatures & need) != need
            || fp.linearTilingFeatures != 0
            || fp.bufferFeatures != 0
        {
            fmt_bad += 1;
        }
        if let Some(get_fp2) = ci.get_fmt_props2 {
            let mut f3 = VkFormatProperties3 {
                sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
                pNext: ptr::null_mut(),
                linearTilingFeatures: 0,
                optimalTilingFeatures: 0,
                bufferFeatures: 0,
            };
            let mut fp2: VkFormatProperties2 = {
                // SAFETY: plain C struct.
                unsafe { zeroed() }
            };
            fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
            if api >= VK_TEST_SYS_VK_API_VERSION_1_3 {
                fp2.pNext = (&raw mut f3).cast::<c_void>();
            }
            // SAFETY: `ci.pd` and `fp2` are valid.
            unsafe { get_fp2(ci.pd, fm, &raw mut fp2) };
            if fp2.formatProperties.optimalTilingFeatures != fp.optimalTilingFeatures {
                fmt_bad += 1;
            }
            if api >= VK_TEST_SYS_VK_API_VERSION_1_3
                && (f3.optimalTilingFeatures != u64::from(fp.optimalTilingFeatures)
                    || f3.linearTilingFeatures != 0
                    || (f3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT)
                        != 0)
            {
                fmt_bad += 1;
            }
        }
    }
    checks.check(
        fmt_bad == 0,
        format_args!(
            "10 ETC2/EAC formats: optimal features 0x{seen:x} include SAMPLED|BLIT_SRC|FILTER_LINEAR|TRANSFER_SRC|TRANSFER_DST, no linear/buffer features{}",
            if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
                ", FormatProperties2/3 agree, no HOST_IMAGE_TRANSFER"
            } else {
                ""
            }
        ),
    );

    let mut ifp: VkImageFormatProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    let su = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // SAFETY: 2D optimal ETC2 query.
    let r_ok = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            su,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            &raw mut ifp,
        )
    };
    checks.check(
        r_ok == VK_SUCCESS
            && ifp.maxMipLevels >= 15
            && ifp.maxArrayLayers >= 6
            && ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
        format_args!(
            "vkGetPhysicalDeviceImageFormatProperties(ETC2_R8G8B8_UNORM 2D OPTIMAL SAMPLED|TRANSFER_DST, CUBE_COMPATIBLE) -> {r_ok}, max {}x{}, {} mips, {} layers, samples 0x{:x}",
            ifp.maxExtent.width,
            ifp.maxExtent.height,
            ifp.maxMipLevels,
            ifp.maxArrayLayers,
            ifp.sampleCounts
        ),
    );
    // SAFETY: refusal queries for LINEAR, 3D, STORAGE, HOST_TRANSFER.
    let r_lin = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_EAC_R11_SNORM_BLOCK,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_LINEAR,
            su,
            0,
            &raw mut ifp,
        )
    };
    // SAFETY: 3D query.
    let r_3d = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_EAC_R11_SNORM_BLOCK,
            VK_IMAGE_TYPE_3D,
            VK_IMAGE_TILING_OPTIMAL,
            su,
            0,
            &raw mut ifp,
        )
    };
    // SAFETY: STORAGE query.
    let r_st = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_STORAGE_BIT,
            0,
            &raw mut ifp,
        )
    };
    // SAFETY: HOST_TRANSFER query.
    let r_host_xfer = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
            0,
            &raw mut ifp,
        )
    };
    checks.check(
        r_lin == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r_3d == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r_st == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r_host_xfer == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!(
            "vkGetPhysicalDeviceImageFormatProperties refuses LINEAR ({r_lin}), 3D ({r_3d}), STORAGE ({r_st}), HOST_TRANSFER ({r_host_xfer})"
        ),
    );

    if let Some(get_ifp2) = ci.get_img_fmt_props2 {
        let mut ext = VkPhysicalDeviceExternalImageFormatInfo {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            pNext: ptr::null(),
            handleType: 0,
        };
        let mut q = VkPhysicalDeviceImageFormatInfo2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            pNext: (&raw const ext).cast::<c_void>(),
            format: VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,
            type_: VK_IMAGE_TYPE_2D,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: su,
            flags: VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
        };
        let mut ep: VkExternalImageFormatProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        ep.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        let mut p2: VkImageFormatProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        p2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        p2.pNext = (&raw mut ep).cast::<c_void>();
        // SAFETY: `q` and `p2` are valid.
        let r1 = unsafe { get_ifp2(ci.pd, &raw const q, &raw mut p2) };
        ext.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        q.pNext = (&raw const ext).cast::<c_void>();
        // SAFETY: external memory refusal check.
        let r2 = unsafe { get_ifp2(ci.pd, &raw const q, &raw mut p2) };
        checks.check(
            r1 == VK_SUCCESS && r2 == VK_ERROR_FORMAT_NOT_SUPPORTED,
            format_args!(
                "vkGetPhysicalDeviceImageFormatProperties2(ETC2_R8G8B8A1_SRGB, MUTABLE): no handle type -> {r1}, OPAQUE_FD -> {r2}"
            ),
        );
    }

    ci.check_deqp_format_combinations(&mut checks, ETC2_FIRST, ETC2_LAST, "10 formats");

    let ctx = CompressedDevice::create(
        &ci,
        &mut checks,
        CompressedCodec::Etc2,
        ETC2_SAMPLE_SPV,
        const_u32_from_usize(size_of::<PushConstants>()),
    );

    // Refusals: LINEAR, STORAGE, 3D, BLOCK_TEXEL_VIEW_COMPATIBLE, R11 UNORM with SNORM view format.
    let mut lci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
        extent: VkExtent3D {
            width: 64,
            height: 64,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_LINEAR,
        usage: VK_IMAGE_USAGE_SAMPLED_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut li: VkImage = vk_null();
    // SAFETY: LINEAR refusal.
    let rl = unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) };
    lci.tiling = VK_IMAGE_TILING_OPTIMAL;
    lci.usage = VK_IMAGE_USAGE_STORAGE_BIT;
    // SAFETY: STORAGE refusal.
    let rs = unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) };
    lci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    lci.imageType = VK_IMAGE_TYPE_3D;
    lci.extent.depth = 4;
    // SAFETY: 3D refusal.
    let r3 = unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) };
    lci.imageType = VK_IMAGE_TYPE_2D;
    lci.extent.depth = 1;
    lci.flags = VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT
        | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
        | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    let rb = if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
        // SAFETY: BLOCK_TEXEL_VIEW_COMPATIBLE refusal.
        unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) }
    } else {
        VK_ERROR_FORMAT_NOT_SUPPORTED
    };
    let vf = [VK_FORMAT_EAC_R11_UNORM_BLOCK, VK_FORMAT_EAC_R11_SNORM_BLOCK];
    let fl = VkImageFormatListCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        pNext: ptr::null(),
        viewFormatCount: 2,
        pViewFormats: vf.as_ptr(),
    };
    lci.pNext = if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
        (&raw const fl).cast::<c_void>()
    } else {
        ptr::null()
    };
    lci.format = VK_FORMAT_EAC_R11_UNORM_BLOCK;
    lci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    let rv = if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
        // SAFETY: R11 UNORM with SNORM view refusal.
        unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) }
    } else {
        VK_ERROR_FORMAT_NOT_SUPPORTED
    };
    checks.check(
        rl == VK_ERROR_FORMAT_NOT_SUPPORTED
            && rs == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r3 == VK_ERROR_FORMAT_NOT_SUPPORTED
            && rb == VK_ERROR_FORMAT_NOT_SUPPORTED
            && rv == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!(
            "vkCreateImage(ETC2/EAC) refused with VK_ERROR_FORMAT_NOT_SUPPORTED (and an error line): LINEAR {rl}, STORAGE {rs}, 3D {r3}, BLOCK_TEXEL_VIEW_COMPATIBLE {rb}, R11 UNORM with an R11 SNORM view format {rv}"
        ),
    );

    let sb = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
    let sa = VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    let cases = [
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
            w: 20,
            h: 12,
            mips: 3,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
            w: 17,
            h: 9,
            mips: 2,
            layers: 3,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,
            w: 33,
            h: 18,
            mips: 3,
            layers: 1,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,
            w: 64,
            h: 64,
            mips: 7,
            layers: 1,
            extra: false,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
            w: 21,
            h: 13,
            mips: 3,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
            w: 300,
            h: 260,
            mips: 4,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_EAC_R11_UNORM_BLOCK,
            w: 19,
            h: 7,
            mips: 3,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_EAC_R11_SNORM_BLOCK,
            w: 40,
            h: 24,
            mips: 2,
            layers: 1,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_EAC_R11G11_UNORM_BLOCK,
            w: 5,
            h: 3,
            mips: 2,
            layers: 1,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
            w: 128,
            h: 96,
            mips: 5,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        Etc2Case {
            fmt: VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
            w: 300,
            h: 260,
            mips: 4,
            layers: 2,
            extra: true,
            sparse: sb | sa,
        },
        Etc2Case {
            fmt: VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
            w: 200,
            h: 120,
            mips: 3,
            layers: 1,
            extra: false,
            sparse: sb,
        },
    ];

    let mut bgen = Etc2Generator::new();
    let mut totals = Totals {
        texels: 0,
        bytes: 0,
    };
    for (idx, c) in cases.iter().enumerate() {
        let can_sparse = ci.features.sparseBinding != 0
            && (ctx.qflags & VK_QUEUE_SPARSE_BINDING_BIT) != 0
            && ((c.sparse & sa) == 0 || ci.features.sparseResidencyAliased != 0);
        if c.sparse != 0 && !can_sparse {
            outln(format_args!(
                "case {}: skipped, the device has no sparse binding",
                ETC2_NAMES[etc2_index(c.fmt)]
            ));
            continue;
        }
        let ci_idx = u32::try_from(idx).unwrap_or(0);
        run_case(&ctx, &mut checks, &mut bgen, &mut totals, c, ci_idx);
    }

    outln(format_args!(
        "  blocks: colour modes individual {}, differential {}, T {}, H {}, planar {}; punchthrough transparent (opaque bit 0): differential {}, T {}, H {}, planar {}; EAC multiplier 0: {}, base 0x80: {}",
        bgen.mode_counts[0],
        bgen.mode_counts[1],
        bgen.mode_counts[2],
        bgen.mode_counts[3],
        bgen.mode_counts[4],
        bgen.mode_counts[6],
        bgen.mode_counts[7],
        bgen.mode_counts[8],
        bgen.mode_counts[9],
        bgen.eac_mult0,
        bgen.eac_m128,
    ));
    checks.check(
        bgen.all_modes_covered(),
        format_args!("every ETC2 mode and EAC corner case was exercised"),
    );
    outln(format_args!(
        "  totals: {} texels compared bit-exact, {} B of blocks round-tripped",
        totals.texels, totals.bytes
    ));

    ctx.destroy();
    ci.destroy();
    outln(format_args!(
        "etc2-roundtrip: {} ({} failure(s))",
        if checks.failures() != 0 {
            "FAILED"
        } else {
            "all checks passed"
        },
        checks.failures()
    ));
    std::process::exit(checks.exit_code());
}
