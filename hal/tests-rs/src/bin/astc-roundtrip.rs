// SPDX-License-Identifier: MIT
//! Host/Android test of the HAL's ASTC LDR emulation against Mesa's CPU ASTC reference decoder.
//!
//! Usage: `astc-roundtrip [HAL.so] [--api 1.0]`

use std::env;
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::ptr;

use hal_tests::checks::{Checks, fatal, must};
use hal_tests::compressed::{
    ASTC_DIMS, Xorshift64, astc_void_extent_block, div_up, is_astc_error_colour, mip_dim,
};
use hal_tests::compressed_vk::{
    CompressedCodec, CompressedDevice, CompressedInstance, HostBuf, ImageBarrierSpec,
};
use hal_tests::ref_decoders::astc_decode_block;
use hal_tests::shaders::ASTC_SAMPLE_SPV;
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use vk_probes::io_util::{outln, vk_version_major, vk_version_minor};
use vk_probes::vk::vk_null;
use vk_test_sys::{
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_FORMAT_NOT_SUPPORTED,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, VK_FILTER_NEAREST,
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK, VK_FORMAT_ASTC_5x4_UNORM_BLOCK,
    VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK, VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
    VK_FORMAT_ASTC_12x12_SRGB_BLOCK, VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
    VK_FORMAT_FEATURE_BLIT_SRC_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_LINEAR,
    VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_SPARSE_BINDING_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES, VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, VK_SUCCESS,
    VK_TEST_SYS_VK_API_VERSION_1_0, VK_TEST_SYS_VK_API_VERSION_1_1, VK_TEST_SYS_VK_API_VERSION_1_3,
    VK_TRUE, VkBufferImageCopy, VkComponentMapping, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDeviceSize, VkExtent3D,
    VkExternalImageFormatProperties, VkFormat, VkFormatProperties, VkFormatProperties2,
    VkFormatProperties3, VkImage, VkImageBlit, VkImageCopy, VkImageCreateFlags, VkImageCreateInfo,
    VkImageFormatProperties, VkImageFormatProperties2, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkOffset3D,
    VkPhysicalDeviceExternalImageFormatInfo, VkPhysicalDeviceFeatures2,
    VkPhysicalDeviceImageFormatInfo2,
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
}

#[derive(Clone, Copy)]
struct AstcCase {
    name: &'static str,
    fmt: VkFormat,
    view: VkFormat,
    w: u32,
    h: u32,
    mips: u32,
    layers: u32,
    extra: bool,
    sparse: VkImageCreateFlags,
}

struct BlockGen {
    rng: Xorshift64,
    n_void: u32,
    n_random: u32,
}

impl BlockGen {
    fn gen_block(&mut self, bw: u32, bh: u32, srgb: bool, texels: &mut [u8]) -> [u8; 16] {
        if self.rng.next_u64().is_multiple_of(4) {
            let blk = astc_void_extent_block(self.rng.next_u64());
            self.n_void += 1;
            if astc_decode_block(&blk, bw, bh, srgb, texels) != 0 {
                fatal("reference rejects a void-extent block");
            }
            return blk;
        }
        for _ in 0..4096 {
            let x0 = self.rng.next_u64();
            let x1 = self.rng.next_u64();
            if (x0 & 0x1ff) == 0x1fc && ((x0 >> 10) & 3) != 3 {
                continue;
            }
            let mut blk = [0_u8; 16];
            blk[..8].copy_from_slice(&x0.to_le_bytes());
            blk[8..].copy_from_slice(&x1.to_le_bytes());
            if astc_decode_block(&blk, bw, bh, srgb, texels) == 0
                && !is_astc_error_colour(texels, usize_from_u32(bw * bh))
            {
                self.n_random += 1;
                return blk;
            }
        }
        let blk = astc_void_extent_block(self.rng.next_u64());
        self.n_void += 1;
        if astc_decode_block(&blk, bw, bh, srgb, texels) != 0 {
            fatal("reference rejects a void-extent block");
        }
        blk
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "test assertion helper comparing GPU output buffer against CPU reference slices"
)]
fn compare_output(
    checks: &mut Checks,
    what: &str,
    c: &AstcCase,
    expected: &[Vec<u8>],
    out: &HostBuf,
    mips: u32,
    marker0: u32,
    tol: u32,
) {
    let mut bad = 0_u32;
    let mut mbad = 0_u32;
    let mut maxd = 0_u32;
    let mut n = 0_u32;
    let mut idx = 0_u32;
    let mut first_bad = true;
    let mut base = 0_u32;
    for m in 0..mips {
        for l in 0..c.layers {
            let mw = mip_dim(c.w, m);
            let mh = mip_dim(c.h, m);
            let got_marker = out.mapped.read_u32(usize_from_u32(idx));
            if got_marker != marker0 + idx {
                if first_bad {
                    outln(format_args!(
                        "    first mismatch: marker[{idx}] = 0x{got_marker:08x}, expected 0x{:08x}",
                        marker0 + idx
                    ));
                }
                first_bad = false;
                mbad += 1;
            }
            let exp_slice = &expected[usize_from_u32(m * c.layers + l)];
            for i in 0..(mw * mh) {
                let gpu_word = out.mapped.read_u32(64 + usize_from_u32(base + i));
                for k in 0..4_u32 {
                    let dg = (gpu_word >> (8 * k)) & 0xff;
                    let de = u32::from(exp_slice[usize_from_u32(4 * i + k)]);
                    let diff = dg.abs_diff(de);
                    if diff > maxd {
                        maxd = diff;
                    }
                    if diff > tol {
                        if first_bad {
                            outln(format_args!(
                                "    first mismatch: mip {m} layer {l} texel ({},{}) channel {k}: GPU {dg}, reference {de} (GPU texel 0x{gpu_word:08x})",
                                i % mw,
                                i / mw
                            ));
                        }
                        first_bad = false;
                        bad += 1;
                    }
                }
                n += 1;
            }
            base += mw * mh;
            idx += 1;
        }
    }
    checks.check(
        bad == 0 && mbad == 0,
        format_args!(
            "{} {what}: {n} texels in {idx} subresource(s) vs the CPU reference: {bad} channel(s) off (max |diff| {maxd}, tolerance {tol}); push-constant markers: {mbad} wrong",
            c.name
        ),
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "single ASTC case covering upload, raw readback, sampling, and copy/blit sub-checks"
)]
fn run_case(
    ctx: &CompressedDevice,
    checks: &mut Checks,
    bgen: &mut BlockGen,
    c: &AstcCase,
    ci_idx: u32,
) {
    let t = usize_from_u32((c.fmt - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) / 2);
    let bw = ASTC_DIMS[t][0];
    let bh = ASTC_DIMS[t][1];
    let srgb = ((c.fmt - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) & 1) != 0;
    outln(format_args!(
        "case {}: {}x{}, {} mip(s), {} layer(s), view format {}",
        c.name, c.w, c.h, c.mips, c.layers, c.view
    ));

    let usage = VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    let flags = if c.view == c.fmt {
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
    let mut mr_rgba = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `img` is valid.
    unsafe { (ctx.get_img_req)(ctx.dev, img, &raw mut mr) };
    let rgba = ctx.mkimage(
        VK_FORMAT_R8G8B8A8_UNORM,
        (c.w, c.h),
        (c.mips, c.layers),
        usage,
        0,
    );
    // SAFETY: `rgba` is valid.
    unsafe { (ctx.get_img_req)(ctx.dev, rgba, &raw mut mr_rgba) };
    // SAFETY: `rgba` is unused after query.
    unsafe { (ctx.destroy_image)(ctx.dev, rgba, ptr::null()) };
    checks.check(
        mr.size >= mr_rgba.size && mr.memoryTypeBits != 0 && mr.alignment != 0,
        format_args!(
            "{} memory requirements: {} B (an RGBA8 image alone: {} B), alignment {}, types 0x{:x}",
            c.name, mr.size, mr_rgba.size, mr.alignment, mr.memoryTypeBits
        ),
    );
    // SAFETY: `img` belongs to `ctx.dev` and is unbound.
    let mem = unsafe { ctx.image_memory(img, true, sp) };

    let mut bytes = 0_u64;
    let mut texels = 0_u64;
    for m in 0..c.mips {
        bytes += u64::from(div_up(mip_dim(c.w, m), bw))
            * u64::from(div_up(mip_dim(c.h, m), bh))
            * 16
            * u64::from(c.layers);
        texels += u64::from(mip_dim(c.w, m)) * u64::from(mip_dim(c.h, m)) * u64::from(c.layers);
    }
    let staging = ctx.mkbuf(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    let raw = ctx.mkbuf(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    let out = ctx.mkbuf(4 * (64 + texels), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    let mut expected: Vec<Vec<u8>> = Vec::with_capacity(usize_from_u32(c.mips * c.layers));
    let mut regions = Vec::with_capacity(usize_from_u32(c.mips));
    let mut off = 0_u64;
    let mut blk_tex = [0_u8; 12 * 12 * 4];
    for m in 0..c.mips {
        let mw = mip_dim(c.w, m);
        let mh = mip_dim(c.h, m);
        let bx = div_up(mw, bw);
        let by = div_up(mh, bh);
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
            let mut e = vec![0_u8; usize_from_u32(mw * mh * 4)];
            for y in 0..by {
                for x in 0..bx {
                    let blk = bgen.gen_block(bw, bh, srgb, &mut blk_tex);
                    let byte_off =
                        usize::try_from(off).unwrap_or_else(|_| fatal("offset overflow"));
                    staging.mapped.write_bytes(byte_off, &blk);
                    off += 16;
                    for ty in 0..bh {
                        for tx in 0..bw {
                            let px = x * bw + tx;
                            let py = y * bh + ty;
                            if px < mw && py < mh {
                                let dst = usize_from_u32(4 * (py * mw + px));
                                let src = usize_from_u32(4 * (ty * bw + tx));
                                e[dst..dst + 4].copy_from_slice(&blk_tex[src..src + 4]);
                            }
                        }
                    }
                }
            }
            expected.push(e);
        }
    }

    let mut vci = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        image: img,
        viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        format: c.view,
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
        format_args!(
            "{}: vkCreateImageView(ASTC format {}) -> {vr}",
            c.name, c.view
        ),
    );
    if vr != VK_SUCCESS {
        std::process::exit(2);
    }

    let ps = [
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 3,
        },
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 3,
        },
    ];
    let dpci = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        maxSets: 3,
        poolSizeCount: 2,
        pPoolSizes: ps.as_ptr(),
    };
    let mut dpool: VkDescriptorPool = vk_null();
    // SAFETY: `ctx.dev` and `dpci` are valid.
    must("vkCreateDescriptorPool", unsafe {
        (ctx.create_dpool)(ctx.dev, &raw const dpci, ptr::null(), &raw mut dpool)
    });
    let dsls = [ctx.dsl; 3];
    let dsai = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: ptr::null(),
        descriptorPool: dpool,
        descriptorSetCount: 3,
        pSetLayouts: dsls.as_ptr(),
    };
    let mut sets = [vk_null::<VkDescriptorSet>(); 3];
    // SAFETY: `sets` holds 3 slots.
    must("vkAllocateDescriptorSets", unsafe {
        (ctx.alloc_ds)(ctx.dev, &raw const dsai, sets.as_mut_ptr())
    });
    // SAFETY: `sets[0]`, `view`, and `out.buf` belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[0], view, out.buf) };

    let marker0 = 0xA57C_0000_u32 + (ci_idx << 8);
    let cb = ctx.begin();
    // SAFETY: bind app compute state BEFORE upload to verify the HAL restores it around decode.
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
    // SAFETY: `regions` holds `c.mips` entries.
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
    let mut base = 0_u32;
    let mut idx = 0_u32;
    for m in 0..c.mips {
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
            };
            if idx != 0 {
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
    // SAFETY: `cb` is recording.
    unsafe { ctx.host_barrier(cb) };
    // SAFETY: `cb` is recording on `ctx.cpool`.
    unsafe { ctx.submit(cb) };

    let bytes_us = usize::try_from(bytes).unwrap_or_else(|_| fatal("size overflow"));
    let mut raw_vec = vec![0_u8; bytes_us];
    let mut stg_vec = vec![0_u8; bytes_us];
    raw.mapped.read_bytes(0, &mut raw_vec);
    staging.mapped.read_bytes(0, &mut stg_vec);
    checks.check(
        raw_vec == stg_vec,
        format_args!(
            "{}: {bytes} B of ASTC blocks read back bit-exact (vkCmdCopyImageToBuffer)",
            c.name
        ),
    );
    let tol = u32::from(!srgb);
    compare_output(
        checks,
        "upload + sample (compute state bound before the upload)",
        c,
        &expected,
        &out,
        c.mips,
        marker0,
        tol,
    );

    if c.extra {
        run_extra_copies(
            ctx, checks, c, img, &mut vci, &sets, out.size, &expected, bw, bh, srgb, usage, flags,
            sp, marker0, tol,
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
    reason = "copy/blit sub-checks share the case's live image, views, and expected texels"
)]
fn run_extra_copies(
    ctx: &CompressedDevice,
    checks: &mut Checks,
    c: &AstcCase,
    img: VkImage,
    vci: &mut VkImageViewCreateInfo,
    sets: &[VkDescriptorSet; 3],
    out_size: VkDeviceSize,
    expected: &[Vec<u8>],
    bw: u32,
    bh: u32,
    srgb: bool,
    usage: u32,
    flags: u32,
    sp: bool,
    marker0: u32,
    tol: u32,
) {
    let bx0 = div_up(c.w, bw);
    let by0 = div_up(c.h, bh);
    let b2 = ctx.mkimage(c.fmt, (c.w, c.h), (c.mips, c.layers), usage, flags);
    let u = ctx.mkimage(
        VK_FORMAT_R32G32B32A32_UINT,
        (bx0, by0),
        (1, c.layers),
        usage,
        0,
    );
    let c3 = ctx.mkimage(c.fmt, (c.w, c.h), (1, c.layers), usage, flags);
    let rf = if srgb {
        VK_FORMAT_R8G8B8A8_SRGB
    } else {
        VK_FORMAT_R8G8B8A8_UNORM
    };
    let r = ctx.mkimage(
        rf,
        (c.w, c.h),
        (1, 1),
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        0,
    );
    // SAFETY: freshly created unbound images on `ctx.dev`.
    let m2 = unsafe { ctx.image_memory(b2, false, sp) };
    // SAFETY: `u` belongs to `ctx.dev`.
    let mu = unsafe { ctx.image_memory(u, false, false) };
    // SAFETY: `c3` belongs to `ctx.dev`.
    let m3 = unsafe { ctx.image_memory(c3, false, sp) };
    // SAFETY: `r` belongs to `ctx.dev`.
    let mrr = unsafe { ctx.image_memory(r, false, false) };

    let mut v2: VkImageView = vk_null();
    let mut v3: VkImageView = vk_null();
    vci.image = b2;
    // SAFETY: `vci` points to `b2`.
    must("vkCreateImageView(b2)", unsafe {
        (ctx.create_view)(ctx.dev, &raw const *vci, ptr::null(), &raw mut v2)
    });
    vci.image = c3;
    vci.subresourceRange.levelCount = 1;
    // SAFETY: `vci` points to `c3`.
    must("vkCreateImageView(c3)", unsafe {
        (ctx.create_view)(ctx.dev, &raw const *vci, ptr::null(), &raw mut v3)
    });

    let out2 = ctx.mkbuf(out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    let out3 = ctx.mkbuf(out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    let rb = ctx.mkbuf(
        u64::from(c.w) * u64::from(c.h) * 4,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    );
    // SAFETY: descriptor sets, views, and output buffers belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[1], v2, out2.buf) };
    // SAFETY: `sets[2]`, `v3`, and `out3.buf` belong to `ctx.dev`.
    unsafe { ctx.bind_set(sets[2], v3, out3.buf) };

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
    // SAFETY: ASTC -> ASTC copy.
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
    // SAFETY: blit ASTC -> RGBA8.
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
    // SAFETY: read back blitted RGBA8 image.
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
    // SAFETY: bind sampling pipeline.
    unsafe { (ctx.cmd_bind_pipe)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipe) };
    for (s, set) in sets.iter().enumerate().skip(1) {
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
        let mut base = 0_u32;
        let mut idx = 0_u32;
        let mcount = if s == 1 { c.mips } else { 1 };
        for m in 0..mcount {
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
                };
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
                // SAFETY: dispatch sampling compute shader.
                unsafe { (ctx.cmd_dispatch)(cb, div_up(mw, 8), div_up(mh, 8), 1) };
                base += mw * mh;
                idx += 1;
            }
        }
    }
    // SAFETY: `cb` is recording.
    unsafe { ctx.host_barrier(cb) };
    // SAFETY: `cb` is recording on `ctx.cpool`.
    unsafe { ctx.submit(cb) };

    compare_output(
        checks,
        "vkCmdCopyImage ASTC -> ASTC, sampled",
        c,
        expected,
        &out2,
        c.mips,
        marker0,
        tol,
    );
    compare_output(
        checks,
        "vkCmdCopyImage ASTC -> R32G32B32A32_UINT -> ASTC (decoded), sampled",
        c,
        expected,
        &out3,
        1,
        marker0,
        tol,
    );

    let mut bad = 0_u32;
    let mut maxd = 0_u32;
    let exp0 = &expected[0];
    for (i, &ev) in exp0.iter().enumerate() {
        let gv = rb.mapped.read_u8(i);
        let d = u32::from(gv.abs_diff(ev));
        if d > maxd {
            maxd = d;
        }
        if d > tol {
            bad += 1;
        }
    }
    checks.check(
        bad == 0,
        format_args!(
            "{} vkCmdBlitImage ASTC -> {} (nearest): {} texels match (max |diff| {maxd})",
            c.name,
            if srgb {
                "R8G8B8A8_SRGB"
            } else {
                "R8G8B8A8_UNORM"
            },
            c.w * c.h
        ),
    );

    // SAFETY: teardown extra images and views.
    unsafe { (ctx.destroy_view)(ctx.dev, v2, ptr::null()) };
    // SAFETY: `v3` is idle.
    unsafe { (ctx.destroy_view)(ctx.dev, v3, ptr::null()) };
    for (im, mm) in [(b2, m2), (u, mu), (c3, m3), (r, mrr)] {
        // SAFETY: `im` is idle.
        unsafe { (ctx.destroy_image)(ctx.dev, im, ptr::null()) };
        // SAFETY: `mm` is unused.
        unsafe { (ctx.free_mem)(ctx.dev, mm, ptr::null()) };
    }
    ctx.rmbuf(&out2);
    ctx.rmbuf(&out3);
    ctx.rmbuf(&rb);
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential ASTC feature, format, refusal, and pixel test phases"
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
        "astc-roundtrip: HAL {halpath}, API {}.{}",
        vk_version_major(api),
        vk_version_minor(api)
    ));

    let ci = CompressedInstance::open(c"astc-roundtrip", &halpath, api);
    let mut checks = Checks::new();

    checks.check(
        ci.features.textureCompressionASTC_LDR == VK_TRUE,
        format_args!(
            "vkGetPhysicalDeviceFeatures: textureCompressionASTC_LDR = {}",
            ci.features.textureCompressionASTC_LDR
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
            f2.features.textureCompressionASTC_LDR == VK_TRUE,
            format_args!(
                "vkGetPhysicalDeviceFeatures2: textureCompressionASTC_LDR = {}",
                f2.features.textureCompressionASTC_LDR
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
    for fm in VK_FORMAT_ASTC_4x4_UNORM_BLOCK..=VK_FORMAT_ASTC_12x12_SRGB_BLOCK {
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
                    || f3.linearTilingFeatures != 0)
            {
                fmt_bad += 1;
            }
        }
    }
    checks.check(
        fmt_bad == 0,
        format_args!(
            "28 ASTC LDR formats: optimal features 0x{seen:x} include SAMPLED|BLIT_SRC|FILTER_LINEAR|TRANSFER_SRC|TRANSFER_DST, no linear/buffer features{}",
            if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
                ", FormatProperties2/3 agree"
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
    // SAFETY: querying 2D optimal ASTC image format properties.
    let r_ok = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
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
            "vkGetPhysicalDeviceImageFormatProperties(ASTC_4x4_UNORM 2D OPTIMAL SAMPLED|TRANSFER_DST, CUBE_COMPATIBLE) -> {r_ok}, max {}x{}, {} mips, {} layers, samples 0x{:x}",
            ifp.maxExtent.width,
            ifp.maxExtent.height,
            ifp.maxMipLevels,
            ifp.maxArrayLayers,
            ifp.sampleCounts
        ),
    );
    // SAFETY: refusal queries for LINEAR, 3D, STORAGE.
    let r_lin = unsafe {
        (ci.get_img_fmt_props)(
            ci.pd,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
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
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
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
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_STORAGE_BIT,
            0,
            &raw mut ifp,
        )
    };
    checks.check(
        r_lin == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r_3d == VK_ERROR_FORMAT_NOT_SUPPORTED
            && r_st == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!(
            "vkGetPhysicalDeviceImageFormatProperties refuses LINEAR ({r_lin}), 3D ({r_3d}), STORAGE ({r_st})"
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
            format: VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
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
        // SAFETY: re-query with OPAQUE_FD handleType.
        let r2 = unsafe { get_ifp2(ci.pd, &raw const q, &raw mut p2) };
        checks.check(
            r1 == VK_SUCCESS && r2 == VK_ERROR_FORMAT_NOT_SUPPORTED,
            format_args!(
                "vkGetPhysicalDeviceImageFormatProperties2(ASTC_8x8_SRGB, MUTABLE): no handle type -> {r1}, OPAQUE_FD -> {r2}"
            ),
        );
    }

    ci.check_deqp_format_combinations(
        &mut checks,
        VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
        VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
        "28 formats",
    );

    let ctx = CompressedDevice::create(
        &ci,
        &mut checks,
        CompressedCodec::AstcLdr,
        ASTC_SAMPLE_SPV,
        const_u32_from_usize(size_of::<PushConstants>()),
    );

    // Refusals: LINEAR, STORAGE, BLOCK_TEXEL_VIEW_COMPATIBLE.
    let mut lci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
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
    // SAFETY: refusal check for LINEAR ASTC.
    let rl = unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) };
    lci.tiling = VK_IMAGE_TILING_OPTIMAL;
    lci.usage = VK_IMAGE_USAGE_STORAGE_BIT;
    // SAFETY: refusal check for STORAGE ASTC.
    let rs = unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) };
    lci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    lci.flags = VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT
        | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
        | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    let rb = if api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
        // SAFETY: refusal check for BLOCK_TEXEL_VIEW_COMPATIBLE.
        unsafe { (ctx.create_image)(ctx.dev, &raw const lci, ptr::null(), &raw mut li) }
    } else {
        VK_ERROR_FORMAT_NOT_SUPPORTED
    };
    checks.check(
        rl == VK_ERROR_FORMAT_NOT_SUPPORTED
            && rs == VK_ERROR_FORMAT_NOT_SUPPORTED
            && rb == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!(
            "vkCreateImage(ASTC) refused with VK_ERROR_FORMAT_NOT_SUPPORTED (and an R8 error line): LINEAR {rl}, STORAGE {rs}, BLOCK_TEXEL_VIEW_COMPATIBLE {rb}"
        ),
    );

    let cases = [
        AstcCase {
            name: "ASTC_4x4_UNORM",
            fmt: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            view: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            w: 20,
            h: 12,
            mips: 3,
            layers: 2,
            extra: true,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_8x8_SRGB (UNORM view)",
            fmt: VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
            view: VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
            w: 40,
            h: 24,
            mips: 2,
            layers: 1,
            extra: true,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_12x12_UNORM",
            fmt: VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
            view: VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
            w: 30,
            h: 30,
            mips: 1,
            layers: 1,
            extra: false,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_6x5_UNORM",
            fmt: VK_FORMAT_ASTC_6x5_UNORM_BLOCK,
            view: VK_FORMAT_ASTC_6x5_UNORM_BLOCK,
            w: 64,
            h: 64,
            mips: 7,
            layers: 1,
            extra: false,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_5x4_SRGB (UNORM view)",
            fmt: VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
            view: VK_FORMAT_ASTC_5x4_UNORM_BLOCK,
            w: 17,
            h: 9,
            mips: 2,
            layers: 3,
            extra: true,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_4x4_UNORM 300x260",
            fmt: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            view: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            w: 300,
            h: 260,
            mips: 4,
            layers: 2,
            extra: false,
            sparse: 0,
        },
        AstcCase {
            name: "ASTC_4x4_UNORM SPARSE_BINDING|SPARSE_ALIASED",
            fmt: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            view: VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
            w: 300,
            h: 260,
            mips: 4,
            layers: 2,
            extra: true,
            sparse: VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
        },
        AstcCase {
            name: "ASTC_8x8_SRGB SPARSE_BINDING (UNORM view)",
            fmt: VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
            view: VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
            w: 200,
            h: 120,
            mips: 3,
            layers: 1,
            extra: false,
            sparse: VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
        },
    ];
    let mut bgen = BlockGen {
        rng: Xorshift64::new(),
        n_void: 0,
        n_random: 0,
    };
    for (idx, c) in cases.iter().enumerate() {
        let can_sparse = ci.features.sparseBinding != 0
            && (ctx.qflags & VK_QUEUE_SPARSE_BINDING_BIT) != 0
            && ((c.sparse & VK_IMAGE_CREATE_SPARSE_ALIASED_BIT) == 0
                || ci.features.sparseResidencyAliased != 0);
        if c.sparse != 0 && !can_sparse {
            outln(format_args!(
                "case {}: skipped, the device has no sparse binding",
                c.name
            ));
            continue;
        }
        let ci_idx = u32::try_from(idx).unwrap_or(0);
        run_case(&ctx, &mut checks, &mut bgen, c, ci_idx);
    }
    outln(format_args!(
        "  blocks: {} random valid (accepted by the CPU reference), {} void-extent",
        bgen.n_random, bgen.n_void
    ));

    ctx.destroy();
    ci.destroy();
    outln(format_args!(
        "astc-roundtrip: {} ({} failure(s))",
        if checks.failures() != 0 {
            "FAILED"
        } else {
            "all checks passed"
        },
        checks.failures()
    ));
    std::process::exit(checks.exit_code());
}
