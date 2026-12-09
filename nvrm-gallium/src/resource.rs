// SPDX-License-Identifier: MIT
//! Gallium `pipe_resource` allocation, BO recycling, and `pipe_transfer` map/unmap paths
//! (linear GART/BAR1 buffers, tiled block-linear VRAM images, Blackwell separate Z/S planes).

use core::ffi::{c_uint, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use nv_rm_abi::nv_rm_map;
use nv_rm_core::conv::usize_from_u32;
use nvrm_logic::mthd::class;
use nvrm_logic::state::{
    Domain, Inval, buffer_domain, image_dim_for_target, recyclable_buffer_size,
};
use nvrm_sys::{
    NIL_IMAGE_DIM_2D, NIL_IMAGE_USAGE_2D_VIEW_BIT, NIL_IMAGE_USAGE_UNCOMPRESSED_BIT,
    PIPE_BIND_DEPTH_STENCIL, PIPE_BIND_DISPLAY_TARGET, PIPE_BIND_LINEAR, PIPE_BIND_RENDER_TARGET,
    PIPE_BIND_SCANOUT, PIPE_BIND_SHARED, PIPE_BUFFER, PIPE_FORMAT_S8_UINT,
    PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, PIPE_MAP_DISCARD_RANGE,
    PIPE_MAP_DISCARD_WHOLE_RESOURCE, PIPE_MAP_PERSISTENT, PIPE_MAP_READ, PIPE_MAP_THREAD_SAFE,
    PIPE_MAP_UNSYNCHRONIZED, PIPE_MAP_WRITE, PIPE_TEXTURE_2D, PIPE_TEXTURE_3D, PIPE_TEXTURE_RECT,
    PIPE_USAGE_STAGING, nil_Extent4D_Pixels, nil_format, nil_format_supports_color_targets,
    nil_format_supports_depth_stencil, nil_format_supports_texturing, nil_image, nil_image_init,
    nil_image_init_info, nvrm_mesa_pipe_buffer_create, nvrm_mesa_pipe_resource_reference, pipe_box,
    pipe_context, pipe_resource, pipe_screen, pipe_transfer, u_default_buffer_subdata,
    u_default_texture_subdata, u_default_transfer_flush_region, u_upload_alloc_ref,
};

use crate::bo::{Bo, bo_alloc, bo_alloc_image, bo_cache_get, bo_cache_put, bo_free, wait_token};
use crate::context::{NvrmContext, keep, kept, resource_busy, resource_wait_idle};
use crate::copy::{
    copy_image_linear_plane_sync, copy_image_upload_plane, push_copy_buffer, push_render_wfi,
};
use crate::diag::{Diag, fatal, log_err};
use crate::format::{
    blockheight, blocksize, blockwidth, depth_only, is_depth_and_stencil, is_depth_or_stencil,
    nblocksy, short_name, stride as format_stride,
};
use crate::handle::{DRM_FORMAT_MOD_INVALID, DRM_FORMAT_MOD_LINEAR};
use crate::object::{BaseObject, from_base, from_base_mut, into_base_ptr, take_from_base};
use crate::screen::NvrmScreen;

/// Driver resource object embedding Mesa's `pipe_resource` at offset 0.
#[repr(C)]
pub(crate) struct NvrmResource {
    pub(crate) base: pipe_resource,
    pub(crate) bo: Bo,
    pub(crate) stride: u32,
    pub(crate) tiled: bool,
    pub(crate) linear_image: bool,
    pub(crate) imported: bool,
    pub(crate) has_modifier: bool,
    pub(crate) recycle: bool,
    pub(crate) separate_zs: bool,
    pub(crate) compressed: bool,
    pub(crate) domain: Domain,
    pub(crate) modifier: u64,
    pub(crate) plane_offset_b: u32,
    pub(crate) image: nil_image,
    pub(crate) stencil_image: nil_image,
    pub(crate) stencil_bo: Bo,
    pub(crate) render_shadow: AtomicPtr<pipe_resource>,
    pub(crate) last_token: AtomicU64,
}

// SAFETY: `#[repr(C)]` with `pipe_resource` at offset 0.
unsafe impl BaseObject for NvrmResource {
    type Base = pipe_resource;
}

impl NvrmResource {
    /// Recovers a shared reference from a non-null Mesa `pipe_resource` pointer.
    ///
    /// # Safety
    /// `pres` must point to a live `NvrmResource` allocated by this driver.
    pub(crate) unsafe fn from_pipe<'a>(pres: *const pipe_resource) -> &'a Self {
        // SAFETY: caller guarantees `pres` is a live `NvrmResource`.
        match unsafe { from_base::<Self>(pres) } {
            Some(r) => r,
            None => fatal(format_args!("null pipe_resource pointer")),
        }
    }

    /// Recovers a mutable reference from a non-null Mesa `pipe_resource` pointer.
    ///
    /// # Safety
    /// `pres` must point to a live `NvrmResource` with exclusive access.
    pub(crate) unsafe fn from_pipe_mut<'a>(pres: *mut pipe_resource) -> &'a mut Self {
        // SAFETY: caller guarantees `pres` is a live `NvrmResource` with exclusive access.
        match unsafe { from_base_mut::<Self>(pres) } {
            Some(r) => r,
            None => fatal(format_args!("null pipe_resource pointer")),
        }
    }

    /// Initializes an `NvrmResource` shell from a Gallium template.
    pub(crate) fn new_from_template(pscreen: *mut pipe_screen, templ: &pipe_resource) -> Self {
        let mut base = *templ;
        base.screen = pscreen;
        base.__bindgen_anon_1.reference.count = 1;
        // SAFETY: zero-initialized plain C struct before `nil_image_init`.
        let image = unsafe { MaybeUninit::<nil_image>::zeroed().assume_init() };
        // SAFETY: zero-initialized plain C struct before `nil_image_init`.
        let stencil_image = unsafe { MaybeUninit::<nil_image>::zeroed().assume_init() };
        Self {
            base,
            bo: Bo::default(),
            stride: 0,
            tiled: false,
            linear_image: false,
            imported: false,
            has_modifier: false,
            recycle: false,
            separate_zs: false,
            compressed: false,
            domain: Domain::Gart,
            modifier: DRM_FORMAT_MOD_INVALID,
            plane_offset_b: 0,
            image,
            stencil_image,
            stencil_bo: Bo::default(),
            render_shadow: AtomicPtr::new(core::ptr::null_mut()),
            last_token: AtomicU64::new(0),
        }
    }
}

/// Active CPU transfer mapping embedding Mesa's `pipe_transfer` at offset 0.
#[repr(C)]
struct NvrmTransfer {
    base: pipe_transfer,
    staging: *mut pipe_resource,
    staging_offset: u32,
    staging_z: *mut pipe_resource,
    staging_s: *mut pipe_resource,
    stride_z: u32,
    stride_s: u32,
    packed: Vec<u8>,
}

// SAFETY: `#[repr(C)]` with `pipe_transfer` at offset 0.
unsafe impl BaseObject for NvrmTransfer {
    type Base = pipe_transfer;
}

fn alloc_separate_stencil(
    screen: &NvrmScreen,
    res: &mut NvrmResource,
    info: &mut nil_image_init_info,
    fmt: nvrm_sys::pipe_format,
) -> bool {
    info.format = nil_format {
        p_format: PIPE_FORMAT_S8_UINT,
    };
    info.usage |= u8::try_from(NIL_IMAGE_USAGE_UNCOMPRESSED_BIT).unwrap_or(0);
    // SAFETY: `screen.info`, `res.stencil_image`, and `info` are valid.
    let s_ok = unsafe {
        nil_image_init(
            &raw const screen.info,
            &raw mut res.stencil_image,
            &raw const *info,
        )
    };
    let s_bo = if s_ok {
        bo_alloc_image(screen, &res.stencil_image, false)
    } else {
        None
    };
    let Some(stencil_bo) = s_bo else {
        log_err(format_args!(
            "resource_create: stencil plane of {} failed",
            short_name(fmt)
        ));
        bo_free(screen, &mut res.bo);
        return false;
    };
    res.stencil_bo = stencil_bo;
    true
}

fn image_allows_vram_compression(
    screen: &NvrmScreen,
    templ: &pipe_resource,
    modifier: u64,
) -> bool {
    // Compressible block-linear VRAM for non-exported render targets on Turing+ (and depth
    // targets on Blackwell+, where NIL uses generic kinds), matching NVK `nvk_image.c:926-944`.
    screen.info.cls_eng3d >= class::TURING_A
        && modifier == DRM_FORMAT_MOD_INVALID
        && (templ.bind
            & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_LINEAR))
            == 0
        && (templ.bind & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL)) != 0
        && (screen.info.cls_eng3d >= class::BLACKWELL_A || !is_depth_or_stencil(templ.format()))
}

fn create_tiled_image(
    screen: &NvrmScreen,
    mut res: NvrmResource,
    templ: &pipe_resource,
    modifier: u64,
) -> *mut pipe_resource {
    let target = templ.target();
    let fmt = templ.format();

    // SAFETY: `screen.info` is valid.
    let ok_tex = unsafe { nil_format_supports_texturing(&raw const screen.info, fmt) };
    // SAFETY: `screen.info` is valid.
    let ok_rt = unsafe { nil_format_supports_color_targets(&raw const screen.info, fmt) };
    // SAFETY: `screen.info` is valid.
    let ok_ds = unsafe { nil_format_supports_depth_stencil(&raw const screen.info, fmt) };
    if !ok_tex && !ok_rt && !ok_ds {
        log_err(format_args!(
            "resource_create: format {} unknown to nil",
            short_name(fmt)
        ));
        return core::ptr::null_mut();
    }

    res.separate_zs = is_depth_and_stencil(fmt) && screen.info.cls_eng3d >= class::BLACKWELL_A;
    let plane0_fmt = if res.separate_zs {
        depth_only(fmt)
    } else {
        fmt
    };
    let allow_compress = image_allows_vram_compression(screen, templ, modifier);
    let usage = if allow_compress {
        0
    } else {
        NIL_IMAGE_USAGE_UNCOMPRESSED_BIT
    } | if target == PIPE_TEXTURE_3D {
        NIL_IMAGE_USAGE_2D_VIEW_BIT
    } else {
        0
    };
    let mut info = nil_image_init_info {
        dim: image_dim_for_target(target),
        format: nil_format {
            p_format: plane0_fmt,
        },
        extent_px: nil_Extent4D_Pixels {
            width: templ.width0,
            height: templ.height0,
            depth: u32::from(templ.depth0),
            array_len: u32::from(templ.array_size),
        },
        levels: u32::from(templ.last_level) + 1,
        samples: u32::from(templ.nr_samples).max(1),
        usage: u8::try_from(usage).unwrap_or(0),
        modifier,
        explicit_row_stride_B: 0,
        max_alignment_B: 0,
    };

    if modifier != DRM_FORMAT_MOD_INVALID
        && (info.dim != NIL_IMAGE_DIM_2D
            || info.levels != 1
            || info.samples != 1
            || info.extent_px.array_len != 1
            || is_depth_or_stencil(fmt))
    {
        log_err(format_args!(
            "resource_create: modifier 0x{modifier:x} needs a single-level 2D colour image (got {}, {} levels, {} samples, {} layers)",
            short_name(fmt),
            info.levels,
            info.samples,
            info.extent_px.array_len
        ));
        return core::ptr::null_mut();
    }

    // SAFETY: `screen.info`, `res.image`, and `info` are valid structs.
    if !unsafe { nil_image_init(&raw const screen.info, &raw mut res.image, &raw const info) } {
        log_err(format_args!(
            "resource_create: nil_image_init refused {} {}x{}x{} x{} levels {}",
            short_name(fmt),
            templ.width0,
            templ.height0,
            templ.depth0,
            templ.array_size,
            u32::from(templ.last_level) + 1
        ));
        return core::ptr::null_mut();
    }

    let use_compressed = allow_compress && res.image.compressed_pte_kind != 0;
    if use_compressed {
        res.image.pte_kind = res.image.compressed_pte_kind;
        res.image.align_B = res.image.align_B.max(1u32 << 16);
        res.image.size_B = res
            .image
            .size_B
            .next_multiple_of(u64::from(res.image.align_B));
    }

    let Some(bo) = bo_alloc_image(screen, &res.image, use_compressed) else {
        return core::ptr::null_mut();
    };
    res.bo = bo;
    res.compressed = use_compressed;

    if res.separate_zs && !alloc_separate_stencil(screen, &mut res, &mut info, fmt) {
        return core::ptr::null_mut();
    }

    res.tiled = true;
    if modifier != DRM_FORMAT_MOD_INVALID {
        res.has_modifier = true;
        res.modifier = modifier;
    }
    into_base_ptr(res)
}

/// Allocates a resource with an explicit DRM modifier (`DRM_FORMAT_MOD_INVALID` lets NIL pick).
pub(crate) fn resource_create_modifier(
    pscreen: *mut pipe_screen,
    templ: &pipe_resource,
    modifier: u64,
) -> *mut pipe_resource {
    // SAFETY: `pscreen` is a live `NvrmScreen`.
    let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
    let target = templ.target();
    let fmt = templ.format();

    if templ.nr_samples > 1
        && (target == PIPE_BUFFER || (templ.bind & PIPE_BIND_LINEAR) != 0 || templ.last_level != 0)
    {
        log_err(format_args!(
            "resource_create: {} samples on a buffer/linear/mipmapped resource",
            templ.nr_samples
        ));
        return core::ptr::null_mut();
    }

    let mut res = NvrmResource::new_from_template(pscreen, templ);

    if target == PIPE_BUFFER {
        let usage = templ.usage();
        let domain = buffer_domain(screen.bar_full, usage, templ.bind, templ.flags);
        res.domain = domain;
        res.recycle = (templ.bind & PIPE_BIND_SHARED) == 0;
        let size = if res.recycle {
            let rounded = recyclable_buffer_size(u64::from(templ.width0), usage);
            if let Some(bo) = bo_cache_get(screen, rounded, domain) {
                res.bo = bo;
                return into_base_ptr(res);
            }
            rounded
        } else {
            u64::from(templ.width0)
        };
        let Some(bo) = bo_alloc(screen, size, domain) else {
            return core::ptr::null_mut();
        };
        res.bo = bo;
        return into_base_ptr(res);
    }

    if (templ.bind & PIPE_BIND_LINEAR) != 0 || modifier == DRM_FORMAT_MOD_LINEAR {
        if target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT {
            log_err(format_args!(
                "resource_create: linear {target}-target texture not implemented"
            ));
            return core::ptr::null_mut();
        }
        if templ.last_level != 0 || templ.array_size != 1 || is_depth_or_stencil(fmt) {
            log_err(format_args!(
                "resource_create: linear textures are single-level 2D colour"
            ));
            return core::ptr::null_mut();
        }
        res.stride = format_stride(fmt, templ.width0).next_multiple_of(128);
        let size = u64::from(res.stride) * u64::from(nblocksy(fmt, templ.height0));
        let Some(bo) = bo_alloc(screen, size, Domain::Gart) else {
            return core::ptr::null_mut();
        };
        res.bo = bo;
        if modifier == DRM_FORMAT_MOD_LINEAR {
            res.has_modifier = true;
            res.modifier = DRM_FORMAT_MOD_LINEAR;
        }
        return into_base_ptr(res);
    }

    create_tiled_image(screen, res, templ, modifier)
}

extern "C" fn resource_create_cb(
    pscreen: *mut pipe_screen,
    templ: *const pipe_resource,
) -> *mut pipe_resource {
    nv_ffi::guard::<Diag, _>("nvrm_resource_create", None, core::ptr::null_mut, || {
        if templ.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `templ` is a valid Gallium resource template.
        let t = unsafe { &*templ };
        resource_create_modifier(pscreen, t, DRM_FORMAT_MOD_INVALID)
    })
}

extern "C" fn resource_destroy_cb(pscreen: *mut pipe_screen, pres: *mut pipe_resource) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_resource_destroy", || {
        // SAFETY: `pres` was created by `into_base_ptr` and its refcount reached 0.
        let Some(mut res) = (unsafe { take_from_base::<NvrmResource>(pres) }) else {
            return;
        };
        // SAFETY: `pscreen` is a live `NvrmScreen`.
        let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
        let mut shadow = res
            .render_shadow
            .swap(core::ptr::null_mut(), Ordering::AcqRel);
        if !shadow.is_null() {
            // SAFETY: dropping our reference to `render_shadow`.
            unsafe { nvrm_mesa_pipe_resource_reference(&raw mut shadow, core::ptr::null_mut()) };
        }
        if res.recycle && res.bo.is_valid() {
            let token = res.last_token.load(Ordering::Acquire);
            bo_cache_put(screen, res.bo, res.domain, token);
            return;
        }
        bo_free(screen, &mut res.bo);
        bo_free(screen, &mut res.stencil_bo);
    });
}

/// Wires resource creation and teardown onto `pipe_screen`.
pub(crate) fn init_resource_functions(pscreen: &mut pipe_screen) {
    pscreen.resource_create = Some(resource_create_cb);
    pscreen.resource_destroy = Some(resource_destroy_cb);
}

// ---- Transfers --------------------------------------------------------------

fn zs_copy(ctx: &mut NvrmContext, xfer: &NvrmTransfer, to_image: bool) {
    let pres = xfer.base.resource;
    // SAFETY: `xfer.base.resource` is a live separate-Z/S `NvrmResource`.
    let res = unsafe { NvrmResource::from_pipe(pres) };
    let fmt = res.base.format();
    let z_fmt = depth_only(fmt);
    let box_ = &xfer.base.box_;
    let h = u64::try_from(box_.height).unwrap_or(0);
    let lz = u64::from(xfer.stride_z) * h;
    let ls = u64::from(xfer.stride_s) * h;
    let z_img = res.image;
    let z_va = res.bo.va;
    let s_img = res.stencil_image;
    let s_va = res.stencil_bo.va;
    if to_image {
        copy_image_upload_plane(
            ctx,
            &z_img,
            z_va,
            z_fmt,
            pres,
            xfer.base.level(),
            box_,
            xfer.staging_z,
            xfer.stride_z,
            lz,
        );
        copy_image_upload_plane(
            ctx,
            &s_img,
            s_va,
            PIPE_FORMAT_S8_UINT,
            pres,
            xfer.base.level(),
            box_,
            xfer.staging_s,
            xfer.stride_s,
            ls,
        );
    } else {
        // SAFETY: `xfer.staging_z` is a live GART staging buffer.
        let depth_staging_va = unsafe { NvrmResource::from_pipe(xfer.staging_z) }.bo.va;
        // SAFETY: `xfer.staging_s` is a live GART staging buffer.
        let stencil_staging_va = unsafe { NvrmResource::from_pipe(xfer.staging_s) }.bo.va;
        copy_image_linear_plane_sync(
            ctx,
            &z_img,
            z_va,
            z_fmt,
            xfer.base.level(),
            box_,
            depth_staging_va,
            xfer.stride_z,
            lz,
            false,
        );
        copy_image_linear_plane_sync(
            ctx,
            &s_img,
            s_va,
            PIPE_FORMAT_S8_UINT,
            xfer.base.level(),
            box_,
            stencil_staging_va,
            xfer.stride_s,
            ls,
            false,
        );
    }
}

/// Packs (planes -> packed) or unpacks (packed -> planes) Blackwell separate Z/S transfers.
fn zs_interleave(xfer: &mut NvrmTransfer, pack: bool) {
    let box_ = xfer.base.box_;
    // SAFETY: `xfer.base.resource` is live.
    let fmt = unsafe { NvrmResource::from_pipe(xfer.base.resource) }
        .base
        .format();
    // SAFETY: `xfer.staging_z` is a live CPU-mapped GART buffer.
    let z_bo = unsafe { NvrmResource::from_pipe(xfer.staging_z) }.bo;
    // SAFETY: `xfer.staging_s` is a live CPU-mapped GART buffer.
    let s_bo = unsafe { NvrmResource::from_pipe(xfer.staging_s) }.bo;

    let depth = usize::try_from(box_.depth).unwrap_or(0);
    let height = usize::try_from(box_.height).unwrap_or(0);
    let width = usize::try_from(box_.width).unwrap_or(0);
    let stride_z = usize_from_u32(xfer.stride_z);
    let stride_s = usize_from_u32(xfer.stride_s);
    let p_stride = usize_from_u32(xfer.base.stride);
    let p_layer_stride = xfer.base.layer_stride;
    let total_z = depth * height * stride_z;
    let total_s = depth * height * stride_s;

    // SAFETY: `z_bo.map` is a valid GART mapping of at least `total_z` bytes.
    let z_bytes = unsafe { core::slice::from_raw_parts_mut(z_bo.map.cast::<u8>(), total_z) };
    // SAFETY: `s_bo.map` is a valid GART mapping of at least `total_s` bytes.
    let s_bytes = unsafe { core::slice::from_raw_parts_mut(s_bo.map.cast::<u8>(), total_s) };

    for l in 0..depth {
        for y in 0..height {
            let row = l * height + y;
            let p_off = l * p_layer_stride + y * p_stride;
            let z_off = row * stride_z;
            let s_off = row * stride_s;
            for i in 0..width {
                if fmt == PIPE_FORMAT_Z24_UNORM_S8_UINT {
                    let po = p_off + i * 4;
                    let zo = z_off + i * 4;
                    if pack {
                        let zv = u32::from_ne_bytes([
                            z_bytes[zo],
                            z_bytes[zo + 1],
                            z_bytes[zo + 2],
                            z_bytes[zo + 3],
                        ]);
                        let sv = u32::from(s_bytes[s_off + i]);
                        let pv = (zv & 0x00ff_ffff) | (sv << 24);
                        xfer.packed[po..po + 4].copy_from_slice(&pv.to_ne_bytes());
                    } else {
                        let pv = u32::from_ne_bytes([
                            xfer.packed[po],
                            xfer.packed[po + 1],
                            xfer.packed[po + 2],
                            xfer.packed[po + 3],
                        ]);
                        let zv = pv & 0x00ff_ffff;
                        z_bytes[zo..zo + 4].copy_from_slice(&zv.to_ne_bytes());
                        s_bytes[s_off + i] = u8::try_from(pv >> 24).unwrap_or(0);
                    }
                } else {
                    // PIPE_FORMAT_Z32_FLOAT_S8X24_UINT
                    let po = p_off + i * 8;
                    let zo = z_off + i * 4;
                    if pack {
                        xfer.packed[po..po + 4].copy_from_slice(&z_bytes[zo..zo + 4]);
                        let sv = u32::from(s_bytes[s_off + i]);
                        xfer.packed[po + 4..po + 8].copy_from_slice(&sv.to_ne_bytes());
                    } else {
                        z_bytes[zo..zo + 4].copy_from_slice(&xfer.packed[po..po + 4]);
                        let sv = u32::from_ne_bytes([
                            xfer.packed[po + 4],
                            xfer.packed[po + 5],
                            xfer.packed[po + 6],
                            xfer.packed[po + 7],
                        ]);
                        s_bytes[s_off + i] = u8::try_from(sv & 0xff).unwrap_or(0);
                    }
                }
            }
        }
    }
}

fn buffer_map_staging(
    ctx: &mut NvrmContext,
    pres: *mut pipe_resource,
    usage: u32,
    box_: &pipe_box,
    mut xfer: Box<NvrmTransfer>,
    out: *mut *mut pipe_transfer,
) -> *mut c_void {
    if (usage & PIPE_MAP_PERSISTENT) != 0 {
        fatal(format_args!(
            "persistent map of a VRAM buffer without MAP_PERSISTENT flags"
        ));
    }
    let width = u32::try_from(box_.width).unwrap_or(0);
    if (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) != 0 {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `stream_uploader` is live; `staging_offset`, `staging`, `ptr` are valid outputs.
        unsafe {
            u_upload_alloc_ref(
                ctx.base.stream_uploader,
                0,
                width,
                256,
                &raw mut xfer.staging_offset,
                &raw mut xfer.staging,
                &raw mut ptr,
            );
        }
        if xfer.staging.is_null() || ptr.is_null() {
            log_err(format_args!(
                "buffer map: {} B upload window allocation failed",
                box_.width
            ));
            // SAFETY: dropping staging/resource refs before freeing `xfer`.
            unsafe {
                nvrm_mesa_pipe_resource_reference(&raw mut xfer.staging, core::ptr::null_mut());
            }
            // SAFETY: dropping base resource ref.
            unsafe {
                nvrm_mesa_pipe_resource_reference(
                    &raw mut xfer.base.resource,
                    core::ptr::null_mut(),
                );
            }
            // SAFETY: `out` is valid.
            unsafe { *out = core::ptr::null_mut() };
            return core::ptr::null_mut();
        }
        let xfer_ptr = crate::object::into_base_ptr_box(xfer);
        // SAFETY: `out` is valid.
        unsafe { *out = xfer_ptr };
        return ptr;
    }

    // SAFETY: `ctx.base.screen` is live.
    xfer.staging =
        unsafe { nvrm_mesa_pipe_buffer_create(ctx.base.screen, 0, PIPE_USAGE_STAGING, width) };
    if xfer.staging.is_null() {
        log_err(format_args!(
            "buffer map: {} B GART staging allocation failed",
            box_.width
        ));
        // SAFETY: dropping base resource ref.
        unsafe {
            nvrm_mesa_pipe_resource_reference(&raw mut xfer.base.resource, core::ptr::null_mut());
        }
        // SAFETY: `out` is valid.
        unsafe { *out = core::ptr::null_mut() };
        return core::ptr::null_mut();
    }
    xfer.staging_offset = 0;

    // SAFETY: `pres` and `xfer.staging` are live `NvrmResource`s.
    let res_va = unsafe { NvrmResource::from_pipe(pres) }.bo.va;
    // SAFETY: `xfer.staging` is a live GART staging buffer.
    let st_bo = unsafe { NvrmResource::from_pipe(xfer.staging) }.bo;

    if (usage & PIPE_MAP_UNSYNCHRONIZED) == 0 || kept(ctx, pres) {
        ctx.flush_self(core::ptr::null_mut(), 0);
    }
    keep(ctx, pres);
    keep(ctx, xfer.staging);
    push_render_wfi(ctx);
    let x_off = u64::try_from(box_.x).unwrap_or(0);
    push_copy_buffer(ctx, st_bo.va, res_va + x_off, u64::from(width));
    ctx.flush_self(core::ptr::null_mut(), 0);
    // SAFETY: `ctx.base.screen` is a live `NvrmScreen`.
    let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
    if !wait_token(screen, ctx.last_token) {
        fatal(format_args!("buffer download did not complete"));
    }
    let xfer_ptr = crate::object::into_base_ptr_box(xfer);
    // SAFETY: `out` is valid.
    unsafe { *out = xfer_ptr };
    st_bo.map
}

fn buffer_unmap_staging(ctx: &mut NvrmContext, xfer: &NvrmTransfer) {
    let pres = xfer.base.resource;
    let (res_va, bind) = {
        // SAFETY: `pres` is a live `NvrmResource`.
        let r = unsafe { NvrmResource::from_pipe(pres) };
        (r.bo.va, r.base.bind)
    };
    // SAFETY: `xfer.staging` is a live `NvrmResource`.
    let st_va = unsafe { NvrmResource::from_pipe(xfer.staging) }.bo.va;
    keep(ctx, pres);
    keep(ctx, xfer.staging);
    if (bind & nvrm_sys::PIPE_BIND_STREAM_OUTPUT) != 0 {
        push_render_wfi(ctx);
    }
    let x_off = u64::try_from(xfer.base.box_.x).unwrap_or(0);
    let width = u64::try_from(xfer.base.box_.width).unwrap_or(0);
    push_copy_buffer(
        ctx,
        res_va + x_off,
        st_va + u64::from(xfer.staging_offset),
        width,
    );
    ctx.inval.insert(Inval::CONSTANT.union(Inval::GLOBAL));
}

fn map_linear_resource(
    ctx: &mut NvrmContext,
    pres: *mut pipe_resource,
    usage: c_uint,
    box_: &pipe_box,
    mut xfer: Box<NvrmTransfer>,
    out: *mut *mut pipe_transfer,
) -> *mut c_void {
    let (target, fmt, height0, stride, plane_off) = {
        // SAFETY: `pres` is a live linear `NvrmResource`.
        let r = unsafe { NvrmResource::from_pipe(pres) };
        (
            r.base.target(),
            r.base.format(),
            r.base.height0,
            r.stride,
            r.plane_offset_b,
        )
    };
    if (usage & PIPE_MAP_UNSYNCHRONIZED) == 0 {
        if target != PIPE_BUFFER {
            ctx.flush_self(core::ptr::null_mut(), 0);
            // SAFETY: `ctx.base.screen` is a live `NvrmScreen`.
            let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
            if !wait_token(screen, ctx.last_token) {
                fatal(format_args!("map: wait for the context's GPU work failed"));
            }
        }
        resource_wait_idle(ctx, pres);
    }
    // SAFETY: `pres` is a live `NvrmResource` (may populate lazy CPU map for imported linear dma-buf).
    let res_mut = unsafe { NvrmResource::from_pipe_mut(pres) };
    if res_mut.bo.map.is_null() {
        if (usage & PIPE_MAP_THREAD_SAFE) != 0 {
            fatal(format_args!(
                "PIPE_MAP_THREAD_SAFE reached unmapped linear resource (lazy nv_rm_map is not thread-safe)"
            ));
        }
        // SAFETY: `ctx.base.screen` is live.
        let screen = unsafe { NvrmScreen::from_pipe(ctx.base.screen) };
        let mut cpu: usize = 0;
        // SAFETY: `screen.rm` and `res_mut.bo.mem` are live.
        let status = unsafe { nv_rm_map(screen.rm, res_mut.bo.mem, &raw mut cpu) };
        if status != 0 || cpu == 0 {
            log_err(format_args!(
                "map of imported linear resource: nv_rm_map failed: {status}"
            ));
            // SAFETY: dropping base resource ref.
            unsafe {
                nvrm_mesa_pipe_resource_reference(
                    &raw mut xfer.base.resource,
                    core::ptr::null_mut(),
                );
            }
            // SAFETY: `out` is valid.
            unsafe { *out = core::ptr::null_mut() };
            return core::ptr::null_mut();
        }
        res_mut.bo.map = core::ptr::with_exposed_provenance_mut(cpu);
    }
    let base_map = res_mut.bo.map;
    xfer.base.stride = stride;
    xfer.base.layer_stride = usize_from_u32(stride) * usize_from_u32(height0);
    let xfer_ptr = crate::object::into_base_ptr_box(xfer);
    // SAFETY: `out` is valid.
    unsafe { *out = xfer_ptr };

    let off = if target == PIPE_BUFFER {
        usize_from_u32(plane_off) + usize::try_from(box_.x).unwrap_or(0)
    } else {
        let by = usize::try_from(box_.y).unwrap_or(0) / usize_from_u32(blockheight(fmt));
        let bx = usize::try_from(box_.x).unwrap_or(0) / usize_from_u32(blockwidth(fmt));
        usize_from_u32(plane_off)
            + by * usize_from_u32(stride)
            + bx * usize_from_u32(blocksize(fmt))
    };
    // SAFETY: `off` lies within the mapped resource's allocation.
    unsafe { base_map.cast::<u8>().add(off).cast() }
}

fn map_tiled_resource(
    ctx: &mut NvrmContext,
    pres: *mut pipe_resource,
    level: c_uint,
    usage: c_uint,
    box_: &pipe_box,
    mut xfer: Box<NvrmTransfer>,
    out: *mut *mut pipe_transfer,
) -> *mut c_void {
    let (fmt, separate_zs) = {
        // SAFETY: `pres` is a live tiled `NvrmResource`.
        let r = unsafe { NvrmResource::from_pipe(pres) };
        (r.base.format(), r.separate_zs)
    };
    let bw = u32::try_from(box_.width).unwrap_or(0);
    let bh = u32::try_from(box_.height).unwrap_or(0);
    let bd = u32::try_from(box_.depth).unwrap_or(0);

    if separate_zs {
        if fmt != PIPE_FORMAT_Z24_UNORM_S8_UINT && fmt != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT {
            fatal(format_args!(
                "map of separate-plane depth/stencil {} is not implemented",
                short_name(fmt)
            ));
        }
        xfer.stride_z = (bw * 4).next_multiple_of(64);
        xfer.stride_s = bw.next_multiple_of(64);
        xfer.base.stride = format_stride(fmt, bw);
        xfer.base.layer_stride = usize_from_u32(xfer.base.stride) * usize_from_u32(bh);
        let z_sz = u32::try_from(u64::from(xfer.stride_z) * u64::from(bh) * u64::from(bd))
            .unwrap_or(u32::MAX);
        let s_sz = u32::try_from(u64::from(xfer.stride_s) * u64::from(bh) * u64::from(bd))
            .unwrap_or(u32::MAX);
        // SAFETY: `ctx.base.screen` is live.
        xfer.staging_z =
            unsafe { nvrm_mesa_pipe_buffer_create(ctx.base.screen, 0, PIPE_USAGE_STAGING, z_sz) };
        // SAFETY: `ctx.base.screen` is live.
        xfer.staging_s =
            unsafe { nvrm_mesa_pipe_buffer_create(ctx.base.screen, 0, PIPE_USAGE_STAGING, s_sz) };
        xfer.packed = vec![0u8; xfer.base.layer_stride * usize_from_u32(bd)];
        if xfer.staging_z.is_null() || xfer.staging_s.is_null() {
            fatal(format_args!("separate Z/S map staging allocation failed"));
        }
        if (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) == 0 {
            zs_copy(ctx, &xfer, false);
            zs_interleave(&mut xfer, true);
        }
        let ptr = xfer.packed.as_mut_ptr().cast::<c_void>();
        let xfer_ptr = crate::object::into_base_ptr_box(xfer);
        // SAFETY: `out` is valid.
        unsafe { *out = xfer_ptr };
        return ptr;
    }

    let st_stride = format_stride(fmt, bw).next_multiple_of(64);
    let layer_stride = u64::from(st_stride) * u64::from(nblocksy(fmt, bh));
    let size = u32::try_from(layer_stride * u64::from(bd)).unwrap_or(u32::MAX);
    // SAFETY: `ctx.base.screen` is live.
    xfer.staging =
        unsafe { nvrm_mesa_pipe_buffer_create(ctx.base.screen, 0, PIPE_USAGE_STAGING, size) };
    if xfer.staging.is_null() {
        // SAFETY: dropping base resource ref.
        unsafe {
            nvrm_mesa_pipe_resource_reference(&raw mut xfer.base.resource, core::ptr::null_mut());
        }
        // SAFETY: `out` is valid.
        unsafe { *out = core::ptr::null_mut() };
        return core::ptr::null_mut();
    }
    xfer.base.stride = st_stride;
    xfer.base.layer_stride = usize::try_from(layer_stride).unwrap_or(usize::MAX);
    // SAFETY: `xfer.staging` is a live GART buffer.
    let st_bo = unsafe { NvrmResource::from_pipe(xfer.staging) }.bo;
    if (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) == 0 {
        let (img, va) = {
            // SAFETY: `pres` is a live tiled `NvrmResource`.
            let r = unsafe { NvrmResource::from_pipe(pres) };
            (r.image, r.bo.va)
        };
        copy_image_linear_plane_sync(
            ctx,
            &img,
            va,
            fmt,
            level,
            box_,
            st_bo.va,
            st_stride,
            layer_stride,
            false,
        );
    }
    let xfer_ptr = crate::object::into_base_ptr_box(xfer);
    // SAFETY: `out` is valid.
    unsafe { *out = xfer_ptr };
    st_bo.map
}

extern "C" fn resource_map_cb(
    pctx: *mut pipe_context,
    pres: *mut pipe_resource,
    level: c_uint,
    usage: c_uint,
    box_ptr: *const pipe_box,
    out: *mut *mut pipe_transfer,
) -> *mut c_void {
    nv_ffi::guard::<Diag, _>("nvrm_resource_map", None, core::ptr::null_mut, || {
        if pres.is_null() || box_ptr.is_null() || out.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        // SAFETY: `box_ptr` is a valid transfer box.
        let box_ = unsafe { *box_ptr };

        // SAFETY: zeroed `pipe_transfer` base before initializing fields.
        let mut tbase = unsafe { MaybeUninit::<pipe_transfer>::zeroed().assume_init() };
        tbase.set_level(level);
        tbase.set_usage(usage);
        tbase.box_ = box_;
        // SAFETY: taking a reference on `pres` for `tbase.resource`.
        unsafe { nvrm_mesa_pipe_resource_reference(&raw mut tbase.resource, pres) };

        let xfer = Box::new(NvrmTransfer {
            base: tbase,
            staging: core::ptr::null_mut(),
            staging_offset: 0,
            staging_z: core::ptr::null_mut(),
            staging_s: core::ptr::null_mut(),
            stride_z: 0,
            stride_s: 0,
            packed: Vec::new(),
        });

        let (target, bo_map, bo_vram, imported, tiled) = {
            // SAFETY: `pres` is a live `NvrmResource`.
            let r = unsafe { NvrmResource::from_pipe(pres) };
            (r.base.target(), r.bo.map, r.bo.vram, r.imported, r.tiled)
        };

        if target == PIPE_BUFFER && bo_map.is_null() && bo_vram {
            if (usage & PIPE_MAP_THREAD_SAFE) != 0 {
                fatal(format_args!(
                    "PIPE_MAP_THREAD_SAFE reached unmapped VRAM buffer staging path"
                ));
            }
            return buffer_map_staging(ctx, pres, usage, &box_, xfer, out);
        }

        if target == PIPE_BUFFER
            && !imported
            && (usage & PIPE_MAP_WRITE) != 0
            && (usage & (PIPE_MAP_READ | PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_PERSISTENT)) == 0
            && (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) != 0
            && resource_busy(ctx, pres)
        {
            return buffer_map_staging(ctx, pres, usage, &box_, xfer, out);
        }

        if !tiled {
            return map_linear_resource(ctx, pres, usage, &box_, xfer, out);
        }
        if (usage & PIPE_MAP_THREAD_SAFE) != 0 {
            fatal(format_args!(
                "PIPE_MAP_THREAD_SAFE reached tiled resource staging path"
            ));
        }
        map_tiled_resource(ctx, pres, level, usage, &box_, xfer, out)
    })
}

extern "C" fn resource_unmap_cb(pctx: *mut pipe_context, ptrans: *mut pipe_transfer) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_resource_unmap", || {
        // SAFETY: `ptrans` was allocated by `resource_map_cb` and is being released.
        let Some(mut xfer) = (unsafe { take_from_base::<NvrmTransfer>(ptrans) }) else {
            return;
        };
        // SAFETY: `pctx` is a live `NvrmContext`.
        let ctx = unsafe { NvrmContext::from_pipe_mut(pctx) };
        let usage = xfer.base.usage();
        if !xfer.packed.is_empty() {
            if (usage & PIPE_MAP_WRITE) != 0 {
                zs_interleave(&mut xfer, false);
                zs_copy(ctx, &xfer, true);
            }
            // SAFETY: dropping `staging_z` ref.
            unsafe {
                nvrm_mesa_pipe_resource_reference(&raw mut xfer.staging_z, core::ptr::null_mut());
            }
            // SAFETY: dropping `staging_s` ref.
            unsafe {
                nvrm_mesa_pipe_resource_reference(&raw mut xfer.staging_s, core::ptr::null_mut());
            }
        }
        if !xfer.staging.is_null() {
            // SAFETY: `xfer.base.resource` is live.
            let target = unsafe { NvrmResource::from_pipe(xfer.base.resource) }
                .base
                .target();
            if target == PIPE_BUFFER {
                if (usage & PIPE_MAP_WRITE) != 0 {
                    buffer_unmap_staging(ctx, &xfer);
                }
            } else if (usage & PIPE_MAP_WRITE) != 0 {
                let pres = xfer.base.resource;
                let (img, va, fmt) = {
                    // SAFETY: `pres` is a live tiled `NvrmResource`.
                    let r = unsafe { NvrmResource::from_pipe(pres) };
                    (r.image, r.bo.va, r.base.format())
                };
                copy_image_upload_plane(
                    ctx,
                    &img,
                    va,
                    fmt,
                    pres,
                    xfer.base.level(),
                    &xfer.base.box_,
                    xfer.staging,
                    xfer.base.stride,
                    u64::try_from(xfer.base.layer_stride).unwrap_or(0),
                );
            }
            // SAFETY: dropping `staging` ref.
            unsafe {
                nvrm_mesa_pipe_resource_reference(&raw mut xfer.staging, core::ptr::null_mut());
            }
        }
        // SAFETY: dropping `xfer.base.resource` ref.
        unsafe {
            nvrm_mesa_pipe_resource_reference(&raw mut xfer.base.resource, core::ptr::null_mut());
        }
    });
}

/// Wires transfer callbacks onto `pipe_context`.
pub(crate) fn init_transfer_functions(pctx: &mut pipe_context) {
    pctx.buffer_map = Some(resource_map_cb);
    pctx.texture_map = Some(resource_map_cb);
    pctx.buffer_unmap = Some(resource_unmap_cb);
    pctx.texture_unmap = Some(resource_unmap_cb);
    pctx.transfer_flush_region = Some(u_default_transfer_flush_region);
    pctx.buffer_subdata = Some(u_default_buffer_subdata);
    pctx.texture_subdata = Some(u_default_texture_subdata);
}
