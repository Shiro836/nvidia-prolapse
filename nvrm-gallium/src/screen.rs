// SPDX-License-Identifier: MIT
//! Gallium `pipe_screen` implementation: RM device open, caps,
//! format support, fences, shader compile queue, and channel initialization.

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use nv_rm_abi::{
    NV_RM_ENGINE_3D, NV_RM_ENGINE_COMPUTE, NV_RM_ENGINE_COPY, NV_RM_VA_END, NV_RM_VA_START,
    NvRmContextId, NvRmDevice, NvRmInfo, NvRmToken, nv_rm_close, nv_rm_context_create,
    nv_rm_context_destroy, nv_rm_context_fence, nv_rm_open, nv_rm_wait,
};
use nvrm_logic::emit::{ChannelInitInfo, emit_3d_init, emit_zero_page_i2m};
use nvrm_logic::mthd::class;
use nvrm_logic::push::SlicePush;
use nvrm_logic::state::{
    Domain, MAX_IMAGES, MAX_RTS, MAX_SHARED_SIZE, MAX_SO, MAX_SSBOS, MAX_UBOS,
    SHADER_ARENA_MAX_SIZE_LOG2, is_rejected_96bit_texture_format,
};
use nvrm_sys::{
    DRM_BUS_PCI, MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_GEOMETRY,
    MESA_SHADER_VERTEX, NV_DEVICE_TYPE_DIS, PIPE_BIND_BLENDABLE, PIPE_BIND_CONSTANT_BUFFER,
    PIPE_BIND_DEPTH_STENCIL, PIPE_BIND_DISPLAY_TARGET, PIPE_BIND_INDEX_BUFFER,
    PIPE_BIND_RENDER_TARGET, PIPE_BIND_SAMPLER_VIEW, PIPE_BIND_SCANOUT, PIPE_BIND_SHADER_BUFFER,
    PIPE_BIND_SHADER_IMAGE, PIPE_BIND_SHARED, PIPE_BIND_VERTEX_BUFFER, PIPE_BUFFER,
    PIPE_ENDIAN_LITTLE, PIPE_FORMAT_NONE, PIPE_FORMAT_S8_UINT,
    PIPE_QUIRK_TEXTURE_BORDER_COLOR_SWIZZLE_NV50, PIPE_SHADER_IR_NIR, PIPE_TEXTURE_2D,
    PIPE_TEXTURE_2D_ARRAY, UTIL_QUEUE_INIT_RESIZE_IF_FULL,
    UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY, debug_get_bool_option, disk_cache, drmDevicePtr,
    drmFreeDevice, drmFreeVersion, drmGetDevice2, drmGetVersion, glsl_type_singleton_decref,
    glsl_type_singleton_init_or_ref, mesa_shader_stage, nak_compiler, nak_compiler_create,
    nak_compiler_destroy, nak_nir_options, nil_format_supports_blending,
    nil_format_supports_buffer, nil_format_supports_color_targets,
    nil_format_supports_depth_stencil, nil_format_supports_storage, nil_format_supports_texturing,
    nir_shader_compiler_options, nv_device_info, nvrm_mesa_dev_info_init_shared_mem_sizes,
    nvrm_mesa_nr_cpus, nvrm_mesa_pipe_reference, nvrm_mesa_util_queue_fence_is_signalled,
    nvrm_mesa_util_queue_is_initialized, os_dupfd_cloexec, pipe_context, pipe_fence_handle,
    pipe_format, pipe_reference, pipe_screen, pipe_screen_config, pipe_texture_target,
    u_default_get_timestamp, u_init_pipe_screen_caps, util_cache_granularity, util_queue,
    util_queue_adjust_num_threads, util_queue_destroy, util_queue_init,
};

use crate::bo::{
    Bo, BoCache, ShaderArena, VmaHeap, bo_alloc, bo_cache_fini, bo_free, ctx_id_valid,
    dev_ptr_valid, shader_arena_grow_locked, submit_wait, token_done,
};
use crate::context::context_create_cb;
use crate::diag::{Diag, close_fd, cstr_to_lossy, log_err, log_info, sync_wait_fd};
use crate::draw::NvrmShader;
use crate::format::get_va_format;
use crate::handle::init_handle_functions;
use crate::mme::build_all_mme_macros;
use crate::object::{BaseObject, from_base, from_base_mut, take_from_base};
use crate::resource::init_resource_functions;
use crate::shader_cache::ShaderCache;

/// Gallium fence backed either by a channel submission token or an imported Linux `sync_file`.
#[repr(C)]
pub(crate) struct NvrmFence {
    pub(crate) reference: pipe_reference,
    pub(crate) token: u64,
    pub(crate) fd: c_int,
}

/// `nvrm` Gallium screen (`#[repr(C)]` with `pipe_screen` at offset 0).
#[repr(C)]
pub(crate) struct NvrmScreen {
    pub(crate) base: pipe_screen,
    pub(crate) fd: c_int,
    pub(crate) rm: *mut NvRmDevice,
    pub(crate) rm_info: NvRmInfo,
    pub(crate) info: nv_device_info,
    pub(crate) nak: *mut nak_compiler,
    pub(crate) nir_options: nir_shader_compiler_options,
    pub(crate) channel: NvRmContextId,
    pub(crate) zero_page: Bo,
    pub(crate) bar_full: bool,
    pub(crate) debug_stats: bool,
    pub(crate) glsl_types_ref: bool,
    pub(crate) va_heap: Mutex<VmaHeap>,
    pub(crate) submit_lock: Mutex<()>,
    pub(crate) shader_arena: Mutex<ShaderArena>,
    pub(crate) bo_cache: Mutex<BoCache>,
    pub(crate) shader_cache: ShaderCache,
    pub(crate) compile_queue: util_queue,
    pub(crate) last_token: AtomicU64,
    pub(crate) shader_gen: AtomicU64,
    pub(crate) stat_submits: AtomicU64,
    pub(crate) stat_cpu_waits: AtomicU64,
}

// SAFETY: `NvrmScreen` is `#[repr(C)]` with `pipe_screen` at offset 0.
unsafe impl BaseObject for NvrmScreen {
    type Base = pipe_screen;
}

// SAFETY: mutable fields are synchronized via `Mutex` or atomics; Mesa calls screen ops
// thread-safely and `nv_rm_*` is thread-safe.
unsafe impl Send for NvrmScreen {}
// SAFETY: same synchronization invariant.
unsafe impl Sync for NvrmScreen {}

impl NvrmScreen {
    /// Recovers `&NvrmScreen` from a `pipe_screen` pointer.
    ///
    /// # Safety
    /// `pscreen` must point to a live `NvrmScreen`'s `base` field.
    #[inline]
    pub(crate) unsafe fn from_pipe<'a>(pscreen: *const pipe_screen) -> &'a Self {
        // SAFETY: caller guarantees `pscreen` is a live `NvrmScreen`.
        unsafe { from_base::<Self>(pscreen) }.expect("null pipe_screen")
    }

    /// Recovers `&mut NvrmScreen` from a `pipe_screen` pointer.
    ///
    /// # Safety
    /// `pscreen` must point to a live `NvrmScreen`'s `base` field with exclusive access.
    #[inline]
    pub(crate) unsafe fn from_pipe_mut<'a>(pscreen: *mut pipe_screen) -> &'a mut Self {
        // SAFETY: caller guarantees exclusive access to a live `NvrmScreen`.
        unsafe { from_base_mut::<Self>(pscreen) }.expect("null pipe_screen")
    }
}

fn copy_cstr_bytes(dst: &mut [c_char], src: &[u8]) {
    dst.fill(0);
    let max_copy = dst.len().saturating_sub(1);
    for (d, &b) in dst.iter_mut().take(max_copy).zip(src.iter()) {
        if b == 0 {
            break;
        }
        *d = b.cast_signed();
    }
}

fn init_device_info(ri: &NvRmInfo) -> nv_device_info {
    // SAFETY: plain C struct with zero default for optional fields.
    let mut info = unsafe { MaybeUninit::<nv_device_info>::zeroed().assume_init() };
    info.type_ = NV_DEVICE_TYPE_DIS;
    info.device_id = u16::try_from(ri.device_id).unwrap_or(0);
    info.chipset = u16::try_from(ri.chipset).unwrap_or(0);
    info.sm = u8::try_from(ri.sm).unwrap_or(0);
    info.pci.domain = u16::try_from(ri.pci_domain).unwrap_or(0);
    info.pci.bus = u8::try_from(ri.pci_bus).unwrap_or(0);
    info.pci.dev = u8::try_from(ri.pci_device).unwrap_or(0);
    info.pci.func = u8::try_from(ri.pci_function).unwrap_or(0);
    info.gpc_count = u8::try_from(ri.gpc_count).unwrap_or(0);
    info.tpc_count = u16::try_from(ri.tpc_count).unwrap_or(0);
    info.mp_per_tpc = u8::try_from(ri.mp_per_tpc).unwrap_or(0);
    info.max_warps_per_mp = u8::try_from(ri.max_warps_per_mp).unwrap_or(0);
    info.cls_copy = u16::try_from(ri.cls_copy).unwrap_or(0);
    info.cls_eng2d = u16::try_from(ri.cls_eng2d).unwrap_or(0);
    info.cls_eng3d = u16::try_from(ri.cls_eng3d).unwrap_or(0);
    info.cls_m2mf = u16::try_from(ri.cls_m2mf).unwrap_or(0);
    info.cls_compute = u16::try_from(ri.cls_compute).unwrap_or(0);
    info.vram_size_B = ri.vram_size;
    info.bar_size_B = ri.bar_size;

    let name_bytes: Vec<u8> = ri
        .name
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.cast_unsigned())
        .collect();
    copy_cstr_bytes(&mut info.device_name, &name_bytes);
    let chip_name = format!("NV{:03X}", ri.chipset);
    copy_cstr_bytes(&mut info.chipset_name, chip_name.as_bytes());

    // SAFETY: `info` is a valid initialized `nv_device_info`.
    unsafe { nvrm_mesa_dev_info_init_shared_mem_sizes(&raw mut info) };
    // SAFETY: pure CPU cache line size query.
    info.nc_atom_size_B = u16::try_from(unsafe { util_cache_granularity() }).unwrap_or(64);
    if ri.has_zcull_info != 0 {
        info.zcull_info = nvrm_sys::nv_zcull_device_info {
            width_align_pixels: ri.zcull.width_align_pixels,
            height_align_pixels: ri.zcull.height_align_pixels,
            pixel_squares_by_aliquots: ri.zcull.pixel_squares_by_aliquots,
            aliquot_total: ri.zcull.aliquot_total,
            zcull_region_byte_multiplier: ri.zcull.region_byte_multiplier,
            zcull_region_header_size: ri.zcull.region_header_size,
            zcull_subregion_header_size: ri.zcull.subregion_header_size,
            subregion_count: ri.zcull.subregion_count,
            subregion_width_align_pixels: ri.zcull.subregion_width_align_pixels,
            subregion_height_align_pixels: ri.zcull.subregion_height_align_pixels,
            ctxsw_size: ri.zcull_ctxsw_size,
            ctxsw_align: ri.zcull_ctxsw_align,
        };
        info.has_zcull_info = true;
    }
    info
}

fn init_channel(screen: &mut NvrmScreen) -> bool {
    let engines = NV_RM_ENGINE_3D | NV_RM_ENGINE_COMPUTE | NV_RM_ENGINE_COPY;
    let mut chan = NvRmContextId::default();
    // SAFETY: `screen.rm` is a live RM device.
    let status = unsafe { nv_rm_context_create(screen.rm, engines, &raw mut chan) };
    if status != 0 {
        log_err(format_args!(
            "nv_rm_context_create(3D|COMPUTE|COPY) failed: {status}"
        ));
        return false;
    }
    screen.channel = chan;

    let Some(zero_page) = bo_alloc(screen, 4096, Domain::Vram) else {
        return false;
    };
    screen.zero_page = zero_page;

    let Some(mut push_bo) = bo_alloc(screen, 64 * 1024, Domain::Gart) else {
        return false;
    };
    let shader_base = screen.shader_arena.lock().map_or(0, |a| a.base);
    let mme_vecs = build_all_mme_macros(&screen.info);
    let mme_slices: [&[u32]; 6] = core::array::from_fn(|i| mme_vecs[i].as_slice());

    let init_info = ChannelInitInfo {
        cls_eng3d: screen.info.cls_eng3d,
        cls_compute: screen.info.cls_compute,
        cls_copy: screen.info.cls_copy,
        max_warps_per_mp: screen.info.max_warps_per_mp,
        mp_per_tpc: screen.info.mp_per_tpc,
        shader_base,
        zero_page_va: screen.zero_page.va,
    };

    // SAFETY: `push_bo.map` is a valid 64 KiB page-aligned GART mapping (`16384` u32s).
    let buf = unsafe { core::slice::from_raw_parts_mut(push_bo.map.cast::<u32>(), 16 * 1024) };
    let mut push = SlicePush::new(buf);
    emit_zero_page_i2m(&mut push, screen.zero_page.va);
    emit_3d_init(&mut push, &init_info, mme_slices);
    let size_b = u32::try_from(push.len() * 4).unwrap_or(u32::MAX);

    let ok = submit_wait(screen, push_bo.va, size_b).is_some();
    bo_free(screen, &mut push_bo);
    if !ok {
        log_err(format_args!("3D state init submission failed"));
    }
    ok
}

fn init_shader_caps(screen: &mut NvrmScreen) {
    for stage in [
        MESA_SHADER_VERTEX,
        MESA_SHADER_GEOMETRY,
        MESA_SHADER_FRAGMENT,
        MESA_SHADER_COMPUTE,
    ] {
        let idx = usize::try_from(stage).unwrap_or(0);
        let caps = &mut screen.base.shader_caps[idx];
        caps.max_instructions = 16384;
        caps.max_alu_instructions = 16384;
        caps.max_tex_instructions = 16384;
        caps.max_tex_indirections = 16384;
        caps.max_control_flow_depth = 16384;
        caps.max_inputs = 32;
        caps.max_outputs = 32;
        caps.max_const_buffer0_size = 65536;
        caps.max_const_buffers = u32::try_from(MAX_UBOS).unwrap_or(16);
        caps.max_shader_buffers = u32::try_from(MAX_SSBOS).unwrap_or(32);
        caps.max_temps = 256;
        caps.cont_supported = true;
        caps.indirect_temp_addr = true;
        caps.indirect_const_addr = true;
        caps.integers = true;
        caps.max_texture_samplers = 16;
        caps.max_sampler_views = 16;
        caps.max_shader_images = u32::try_from(MAX_IMAGES).unwrap_or(32);
        caps.supported_irs = 1 << PIPE_SHADER_IR_NIR;
    }
}

fn init_screen_caps(screen: &mut NvrmScreen) {
    // SAFETY: `screen.base` is live and initialized with `get_screen_fd`.
    unsafe { u_init_pipe_screen_caps(&raw mut screen.base, 1) };
    let caps = &mut screen.base.caps;
    caps.npot_textures = true;
    caps.max_render_targets = u32::try_from(MAX_RTS).unwrap_or(8);
    caps.texture_border_color_quirk = PIPE_QUIRK_TEXTURE_BORDER_COLOR_SWIZZLE_NV50;
    caps.indep_blend_enable = true;
    caps.indep_blend_func = true;
    caps.mixed_framebuffer_sizes = true;
    caps.mixed_color_depth_bits = 1;
    caps.mixed_colorbuffer_formats = true;
    caps.vs_instanceid = true;
    caps.vertex_element_instance_divisor = true;
    caps.fragment_shader_texture_lod = true;
    caps.fragment_shader_derivatives = true;
    caps.texture_float_linear = true;
    caps.texture_half_float_linear = true;
    caps.primitive_restart = true;
    caps.primitive_restart_fixed_index = true;
    caps.max_texture_array_layers = 2048;
    caps.max_stream_output_buffers = u32::try_from(MAX_SO).unwrap_or(4);
    caps.max_stream_output_separate_components = 128;
    caps.max_stream_output_interleaved_components = 128;
    caps.stream_output_pause_resume = true;
    caps.stream_output_interleave_buffers = true;
    caps.occlusion_query = true;
    caps.conditional_render = true;
    caps.seamless_cube_map = true;
    caps.texture_swizzle = true;
    caps.texture_shadow_map = true;
    caps.dest_surface_srgb_control = true;
    caps.max_constant_buffer_size = 65536;
    caps.texture_multisample = true;
    caps.max_texture_2d_size = 16384;
    caps.max_texture_3d_levels = 12;
    caps.max_texture_cube_levels = 15;
    caps.blend_equation_separate = true;
    caps.clear_scissored = true;
    caps.fs_position_is_sysval = true;
    caps.fs_point_is_sysval = true;
    caps.fs_face_is_integer_sysval = true;
    caps.fs_coord_origin_upper_left = true;
    caps.fs_coord_pixel_center_half_integer = true;
    caps.image_store_formatted = true;
    caps.image_load_formatted = true;
    caps.nir_images_as_deref = false;
    caps.max_texture_gather_components = 4;
    caps.min_texture_gather_offset = -32;
    caps.max_texture_gather_offset = 31;
    caps.texture_gather_offsets = true;
    caps.cube_map_array = true;
    caps.polygon_mode_es = true;
    caps.framebuffer_no_attachment = true;
    caps.clip_halfz = true;
    caps.depth_clip_disable = true;
    caps.copy_between_compressed_and_plain_formats = true;
    caps.max_geometry_output_vertices = 1024;
    caps.max_geometry_total_output_components = 1024;
    caps.max_gs_invocations = 32;
    caps.glsl_feature_level = 130;
    caps.glsl_feature_level_compatibility = 120;
    caps.map_unsynchronized_thread_safe = true;
    caps.allow_mapped_buffers_during_execution = true;
    caps.essl_feature_level = 310;
    caps.constant_buffer_offset_alignment = 256;
    caps.min_map_buffer_alignment = 64;
    caps.max_vertex_attrib_stride = 2048;
    caps.max_varyings = 32;
    caps.endianness = PIPE_ENDIAN_LITTLE;
    caps.texture_transfer_modes = 0;
    caps.vendor_id = screen.rm_info.vendor_id;
    caps.device_id = screen.rm_info.device_id;
    caps.video_memory = u32::try_from(screen.rm_info.vram_size >> 20).unwrap_or(u32::MAX);
    caps.uma = false;
    caps.pci_group = screen.rm_info.pci_domain;
    caps.pci_bus = screen.rm_info.pci_bus;
    caps.pci_device = screen.rm_info.pci_device;
    caps.pci_function = screen.rm_info.pci_function;
    caps.min_line_width = 1.0;
    caps.min_line_width_aa = 1.0;
    caps.min_point_size = 1.0;
    caps.min_point_size_aa = 1.0;
    caps.point_size_granularity = 0.1;
    caps.line_width_granularity = 0.1;
    caps.max_line_width = 10.0;
    caps.max_line_width_aa = 10.0;
    caps.max_point_size = 2047.94;
    caps.max_point_size_aa = 2047.94;
    caps.max_texture_anisotropy = 16.0;
    caps.max_texture_lod_bias = 15.0;
    caps.native_fence_fd = true;
    caps.compute = true;
    caps.draw_indirect = true;
    caps.multi_draw_indirect = true;
    caps.shader_buffer_offset_alignment = 16;
    caps.max_shader_buffer_size = 1u32 << 30;
    init_compute_caps(screen);
}

fn init_compute_caps(screen: &mut NvrmScreen) {
    let cc = &mut screen.base.compute_caps;
    cc.address_bits = 64;
    cc.grid_dimension = 3;
    cc.max_grid_size[0] = 0x7fff_ffff;
    cc.max_grid_size[1] = 65535;
    cc.max_grid_size[2] = 65535;
    cc.max_block_size[0] = 1024;
    cc.max_block_size[1] = 1024;
    cc.max_block_size[2] = 64;
    cc.max_threads_per_block = 1024;
    cc.max_local_size = MAX_SHARED_SIZE;
    cc.max_variable_threads_per_block = 0;
    cc.subgroup_sizes = 32;
    cc.max_subgroups = 1024 / 32;
    cc.max_compute_units = u32::from(screen.info.tpc_count) * u32::from(screen.info.mp_per_tpc);
    cc.max_global_size = screen.rm_info.vram_size;
    cc.max_mem_alloc_size = screen.rm_info.vram_size;
}

fn destroy_screen_inner(mut screen: Box<NvrmScreen>) {
    // SAFETY: `compile_queue` is valid; destroy compile workers first before RM teardown.
    if unsafe { nvrm_mesa_util_queue_is_initialized(&raw mut screen.compile_queue) } {
        // SAFETY: initialized queue destroyed once on screen teardown.
        unsafe { util_queue_destroy(&raw mut screen.compile_queue) };
    }
    bo_cache_fini(&screen);
    screen.shader_cache.fini();
    if ctx_id_valid(screen.channel) && dev_ptr_valid(screen.rm) {
        // SAFETY: `screen.rm` and `screen.channel` are live.
        let _: i32 = unsafe { nv_rm_context_destroy(screen.rm, screen.channel) };
        screen.channel = NvRmContextId::default();
    }
    if dev_ptr_valid(screen.rm) {
        let mut zp = core::mem::take(&mut screen.zero_page);
        bo_free(&screen, &mut zp);

        let (base, committed, mems) = if let Ok(mut arena) = screen.shader_arena.lock() {
            arena.vma.finish();
            arena.pending.clear();
            let base = arena.base;
            let committed = arena.committed;
            let mems = core::mem::take(&mut arena.mems);
            (base, committed, mems)
        } else {
            (0, 0, Vec::new())
        };
        if base != 0 {
            for mut m in mems {
                bo_free(&screen, &mut m);
            }
            let max_size = 1u64 << SHADER_ARENA_MAX_SIZE_LOG2;
            if let Ok(mut heap) = screen.va_heap.lock() {
                heap.free(base + committed, max_size - committed);
            }
        }
    }
    if !screen.nak.is_null() {
        // SAFETY: `screen.nak` was created by `nak_compiler_create`.
        unsafe { nak_compiler_destroy(screen.nak) };
        screen.nak = core::ptr::null_mut();
    }
    if dev_ptr_valid(screen.rm) {
        // SAFETY: `screen.rm` was opened by `nv_rm_open`; drains deferred VA releases.
        unsafe { nv_rm_close(screen.rm) };
        screen.rm = core::ptr::null_mut();
    }
    if let Ok(mut heap) = screen.va_heap.lock() {
        heap.finish();
    }
    close_fd(screen.fd);
    if screen.glsl_types_ref {
        // SAFETY: matches `glsl_type_singleton_init_or_ref` at screen creation.
        unsafe { glsl_type_singleton_decref() };
        screen.glsl_types_ref = false;
    }
}

// ---- pipe_screen vtable callbacks -------------------------------------------

extern "C" fn screen_destroy_cb(pscreen: *mut pipe_screen) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_screen_destroy", || {
        // SAFETY: Mesa destroys the screen once; reclaim ownership.
        if let Some(screen) = unsafe { take_from_base::<NvrmScreen>(pscreen) } {
            destroy_screen_inner(screen);
        }
    });
}

extern "C" fn get_name_cb(pscreen: *mut pipe_screen) -> *const c_char {
    nv_ffi::guard::<Diag, _>(
        "nvrm_get_name",
        None,
        || c"NVIDIA".as_ptr(),
        || {
            // SAFETY: `pscreen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            screen.info.device_name.as_ptr()
        },
    )
}

extern "C" fn get_vendor_cb(_pscreen: *mut pipe_screen) -> *const c_char {
    c"nvidia-prolapse (nvrm)".as_ptr()
}

extern "C" fn get_device_vendor_cb(_pscreen: *mut pipe_screen) -> *const c_char {
    c"NVIDIA".as_ptr()
}

extern "C" fn get_screen_fd_cb(pscreen: *mut pipe_screen) -> c_int {
    nv_ffi::guard::<Diag, _>(
        "nvrm_get_screen_fd",
        None,
        || -1,
        || {
            // SAFETY: `pscreen` is live.
            unsafe { NvrmScreen::from_pipe(pscreen) }.fd
        },
    )
}

extern "C" fn is_format_supported_cb(
    pscreen: *mut pipe_screen,
    format: pipe_format,
    target: pipe_texture_target,
    sample_count: c_uint,
    storage_sample_count: c_uint,
    bindings: c_uint,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_is_format_supported",
        None,
        || false,
        || {
            // SAFETY: `pscreen` is live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            is_format_supported_impl(
                screen,
                format,
                target,
                sample_count,
                storage_sample_count,
                bindings,
            )
        },
    )
}

fn is_format_supported_impl(
    screen: &NvrmScreen,
    format: pipe_format,
    target: pipe_texture_target,
    sample_count: u32,
    storage_sample_count: u32,
    bindings: u32,
) -> bool {
    if sample_count > 1 || storage_sample_count > 1 {
        if storage_sample_count != 0 && sample_count != storage_sample_count.max(1) {
            return false;
        }
        if !sample_count.is_power_of_two() || sample_count > 8 {
            return false;
        }
        if target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_2D_ARRAY {
            return false;
        }
        let allowed = PIPE_BIND_RENDER_TARGET
            | PIPE_BIND_DEPTH_STENCIL
            | PIPE_BIND_SAMPLER_VIEW
            | PIPE_BIND_BLENDABLE
            | PIPE_BIND_DISPLAY_TARGET;
        if (bindings & !allowed) != 0 {
            return false;
        }
    }
    if format == PIPE_FORMAT_NONE {
        return (bindings & !PIPE_BIND_RENDER_TARGET) == 0 && target != PIPE_BUFFER;
    }
    if target == PIPE_BUFFER {
        if (bindings & PIPE_BIND_VERTEX_BUFFER) != 0 && get_va_format(format).is_none() {
            return false;
        }
        let plain = PIPE_BIND_VERTEX_BUFFER
            | PIPE_BIND_INDEX_BUFFER
            | PIPE_BIND_CONSTANT_BUFFER
            | PIPE_BIND_SHADER_BUFFER;
        // SAFETY: `screen.info` is valid.
        return (bindings & !plain) == 0
            || unsafe { nil_format_supports_buffer(&raw const screen.info, format) };
    }
    if is_rejected_96bit_texture_format(format) {
        return false;
    }
    let color_binds =
        PIPE_BIND_RENDER_TARGET | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED;
    if (bindings & color_binds) != 0 {
        // SAFETY: `screen.info` is valid.
        let ok = unsafe { nil_format_supports_color_targets(&raw const screen.info, format) };
        if !ok {
            return false;
        }
    }
    if (bindings & PIPE_BIND_BLENDABLE) != 0 {
        // SAFETY: `screen.info` is valid.
        let ok = unsafe { nil_format_supports_blending(&raw const screen.info, format) };
        if !ok {
            return false;
        }
    }
    if (bindings & PIPE_BIND_SAMPLER_VIEW) != 0 {
        // SAFETY: `screen.info` is valid.
        let ok = unsafe { nil_format_supports_texturing(&raw const screen.info, format) };
        if !ok {
            return false;
        }
    }
    if (bindings & PIPE_BIND_DEPTH_STENCIL) != 0 {
        // SAFETY: `screen.info` is valid.
        let ok = unsafe { nil_format_supports_depth_stencil(&raw const screen.info, format) };
        if !ok {
            return false;
        }
        if format == PIPE_FORMAT_S8_UINT && screen.info.cls_eng3d < class::PASCAL_B {
            return false;
        }
    }
    if (bindings & PIPE_BIND_SHADER_IMAGE) != 0 {
        if sample_count > 1 {
            return false;
        }
        // SAFETY: `screen.info` is valid.
        let ok = unsafe { nil_format_supports_storage(&raw const screen.info, format) };
        if !ok {
            return false;
        }
    }
    (bindings & PIPE_BIND_SHADER_BUFFER) == 0
}

extern "C" fn fence_reference_cb(
    _pscreen: *mut pipe_screen,
    ptr: *mut *mut pipe_fence_handle,
    fence: *mut pipe_fence_handle,
) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_fence_reference", || {
        if ptr.is_null() {
            return;
        }
        // SAFETY: `ptr` is a valid out-pointer to a fence slot.
        let old_handle = unsafe { *ptr };
        let old = old_handle.cast::<NvrmFence>();
        let new = fence.cast::<NvrmFence>();
        let old_ref = if old.is_null() {
            core::ptr::null_mut()
        } else {
            // SAFETY: `old` points to a live `NvrmFence`.
            unsafe { &raw mut (*old).reference }
        };
        let new_ref = if new.is_null() {
            core::ptr::null_mut()
        } else {
            // SAFETY: `new` points to a live `NvrmFence`.
            unsafe { &raw mut (*new).reference }
        };
        // SAFETY: atomic pipe_reference update.
        let drop_old = unsafe { nvrm_mesa_pipe_reference(old_ref, new_ref) };
        if drop_old {
            // SAFETY: reference count reached 0; reclaim `Box<NvrmFence>`.
            let boxed = unsafe { Box::from_raw(old) };
            close_fd(boxed.fd);
        }
        // SAFETY: updating caller's fence slot.
        unsafe { *ptr = fence };
    });
}

extern "C" fn fence_finish_cb(
    pscreen: *mut pipe_screen,
    _pctx: *mut pipe_context,
    fence: *mut pipe_fence_handle,
    timeout: u64,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_fence_finish",
        None,
        || false,
        || {
            if fence.is_null() {
                return true;
            }
            // SAFETY: `pscreen` and `fence` are live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `fence` points to a live `NvrmFence`.
            let f = unsafe { &*fence.cast::<NvrmFence>() };
            if f.fd >= 0 {
                return match sync_wait_fd(f.fd, timeout) {
                    Ok(done) => done,
                    Err(errno) => {
                        log_err(format_args!(
                            "fence wait on sync_file failed: errno {errno}"
                        ));
                        false
                    }
                };
            }
            if f.token == 0 {
                return true;
            }
            if screen.debug_stats && !token_done(screen, f.token) {
                screen.stat_cpu_waits.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: `screen.rm` and `screen.channel` are live.
            let status =
                unsafe { nv_rm_wait(screen.rm, screen.channel, NvRmToken::new(f.token), timeout) };
            if status < 0 {
                log_err(format_args!("fence wait failed: {status}"));
            }
            status == 0
        },
    )
}

extern "C" fn fence_get_fd_cb(pscreen: *mut pipe_screen, fence: *mut pipe_fence_handle) -> c_int {
    nv_ffi::guard::<Diag, _>(
        "nvrm_fence_get_fd",
        None,
        || -1,
        || {
            if fence.is_null() {
                return -1;
            }
            // SAFETY: `pscreen` and `fence` are live.
            let screen = unsafe { NvrmScreen::from_pipe(pscreen) };
            // SAFETY: `fence` points to a live `NvrmFence`.
            let f = unsafe { &*fence.cast::<NvrmFence>() };
            if f.fd >= 0 {
                // SAFETY: `f.fd` is an open sync_file descriptor.
                return unsafe { os_dupfd_cloexec(f.fd) };
            }
            if f.token == 0 {
                log_err(format_args!(
                    "fence_get_fd: fence has no submission (deferred flush?)"
                ));
                return -1;
            }
            let mut fd: c_int = -1;
            // SAFETY: `screen.rm` and `screen.channel` are live.
            let status = unsafe {
                nv_rm_context_fence(
                    screen.rm,
                    screen.channel,
                    NvRmToken::new(f.token),
                    screen.fd,
                    &raw mut fd,
                )
            };
            if status != 0 || fd < 0 {
                log_err(format_args!(
                    "fence_get_fd: nv_rm_context_fence(token {}) failed: {status}",
                    f.token
                ));
                return -1;
            }
            fd
        },
    )
}

extern "C" fn get_disk_shader_cache_cb(pscreen: *mut pipe_screen) -> *mut disk_cache {
    nv_ffi::guard::<Diag, _>(
        "nvrm_get_disk_shader_cache",
        None,
        core::ptr::null_mut,
        || {
            // SAFETY: `pscreen` is live.
            unsafe { NvrmScreen::from_pipe(pscreen) }.shader_cache.disk
        },
    )
}

extern "C" fn set_max_shader_compiler_threads_cb(pscreen: *mut pipe_screen, max_threads: c_uint) {
    nv_ffi::guard_or_abort::<Diag, _>("nvrm_set_max_shader_compiler_threads", || {
        // SAFETY: `pscreen` is live.
        let screen = unsafe { NvrmScreen::from_pipe_mut(pscreen) };
        // SAFETY: `compile_queue` is initialized and thread-safe.
        unsafe { util_queue_adjust_num_threads(&raw mut screen.compile_queue, max_threads, false) };
    });
}

extern "C" fn is_parallel_shader_compilation_finished_cb(
    _pscreen: *mut pipe_screen,
    shader: *mut c_void,
    _stage: mesa_shader_stage,
) -> bool {
    nv_ffi::guard::<Diag, _>(
        "nvrm_is_parallel_shader_compilation_finished",
        None,
        || false,
        || {
            if shader.is_null() {
                return true;
            }
            let sh = shader.cast::<NvrmShader>();
            // SAFETY: `sh` is a live `NvrmShader`.
            let fence_ptr = unsafe { &raw mut (*sh).ready };
            // SAFETY: `fence_ptr` points to an initialized `util_queue_fence`.
            unsafe { nvrm_mesa_util_queue_fence_is_signalled(fence_ptr) }
        },
    )
}

fn probe_nvidia_pci(fd: c_int) -> Option<(u16, u8, u8, u8)> {
    // SAFETY: `fd` is the DRM fd handed by Mesa loader.
    let version = unsafe { drmGetVersion(fd) };
    let drv_name = if version.is_null() {
        String::new()
    } else {
        // SAFETY: `version` is non-null from `drmGetVersion`.
        let name_ptr = unsafe { (*version).name };
        // SAFETY: `name_ptr` is a NUL-terminated string owned by `version`.
        unsafe { cstr_to_lossy(name_ptr) }
    };
    let native = drv_name == "nvidia-drm";
    if !version.is_null() {
        // SAFETY: `version` came from `drmGetVersion`.
        unsafe { drmFreeVersion(version) };
    }
    if !native {
        let shown = if drv_name.is_empty() {
            "(unknown)"
        } else {
            drv_name.as_str()
        };
        log_err(format_args!(
            "fd's kernel driver is '{shown}', not nvidia-drm: refusing"
        ));
        return None;
    }

    let mut drm: drmDevicePtr = core::ptr::null_mut();
    // SAFETY: `fd` is a live DRM fd; `drm` is an out-pointer.
    let rc = unsafe { drmGetDevice2(fd, 0, &raw mut drm) };
    // SAFETY: `drm` is non-null iff `rc == 0`.
    let is_pci = rc == 0
        && !drm.is_null()
        && unsafe { (*drm).bustype } == c_int::try_from(DRM_BUS_PCI).unwrap_or(0);
    if !is_pci {
        log_err(format_args!("drmGetDevice2 failed or not a PCI device"));
        if !drm.is_null() {
            // SAFETY: `drm` came from `drmGetDevice2`.
            unsafe { drmFreeDevice(&raw mut drm) };
        }
        return None;
    }
    // SAFETY: `drm` is live and `bustype == DRM_BUS_PCI`.
    let businfo = unsafe { (*drm).businfo };
    // SAFETY: `bustype == DRM_BUS_PCI` selects the `pci` union arm.
    let pci_ptr = unsafe { businfo.pci };
    // SAFETY: `pci_ptr` points to a valid `drmPciBusInfo` owned by `drm`.
    let pci = unsafe { *pci_ptr };
    // SAFETY: `drm` came from `drmGetDevice2`.
    unsafe { drmFreeDevice(&raw mut drm) };
    Some((pci.domain, pci.bus, pci.dev, pci.func))
}

fn init_screen_compiler_and_arena(screen: &mut NvrmScreen) -> bool {
    // SAFETY: `screen.info` is valid.
    screen.nak = unsafe { nak_compiler_create(&raw const screen.info) };
    if screen.nak.is_null() {
        log_err(format_args!(
            "nak_compiler_create failed for SM{}",
            screen.rm_info.sm
        ));
        return false;
    }
    // SAFETY: `screen.nak` is valid; returns pointer to NAK's static options struct.
    let opts_ptr = unsafe { nak_nir_options(screen.nak) };
    // SAFETY: `opts_ptr` is non-null for a valid NAK compiler.
    screen.nir_options = unsafe { *opts_ptr };
    screen.nir_options.lower_uniforms_to_ubo = true;
    screen.nir_options.lower_doubles_options = 0;

    let max_arena = 1u64 << SHADER_ARENA_MAX_SIZE_LOG2;
    let shader_base = screen
        .va_heap
        .lock()
        .map_or(0, |mut h| h.alloc(max_arena, 1u64 << 16));
    if shader_base == 0 {
        log_err(format_args!(
            "VA heap exhausted for the 4 GiB shader arena reservation"
        ));
        return false;
    }
    let arena_ok = if let Ok(mut arena) = screen.shader_arena.lock() {
        arena.base = shader_base;
        arena.vma.init(shader_base, 0);
        shader_arena_grow_locked(screen, &mut arena)
    } else {
        false
    };
    if !arena_ok || !init_channel(screen) {
        return false;
    }

    // SAFETY: refcounted global GLSL type singleton for async compile workers.
    unsafe { glsl_type_singleton_init_or_ref() };
    screen.glsl_types_ref = true;
    // SAFETY: pure CPU topology query.
    let cpus = unsafe { nvrm_mesa_nr_cpus() };
    let threads = if cpus >= 12 {
        cpus * 3 / 4
    } else if cpus >= 6 {
        cpus - 2
    } else if cpus >= 2 {
        cpus - 1
    } else {
        1
    };
    // SAFETY: `compile_queue` lives at a stable heap address inside `Box<NvrmScreen>`.
    let q_ok = unsafe {
        util_queue_init(
            &raw mut screen.compile_queue,
            c"nvrmsh".as_ptr(),
            64,
            threads,
            UTIL_QUEUE_INIT_RESIZE_IF_FULL | UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
            core::ptr::null_mut(),
        )
    };
    if !q_ok {
        log_err(format_args!(
            "could not create the shader compile queue ({threads} threads)"
        ));
    }
    q_ok
}

fn wire_screen_vtable(screen: &mut NvrmScreen) {
    let nir_opts_ptr: *const nir_shader_compiler_options = &raw const screen.nir_options;
    {
        let ps = &mut screen.base;
        ps.destroy = Some(screen_destroy_cb);
        ps.get_name = Some(get_name_cb);
        ps.get_vendor = Some(get_vendor_cb);
        ps.get_device_vendor = Some(get_device_vendor_cb);
        ps.get_screen_fd = Some(get_screen_fd_cb);
        ps.get_timestamp = Some(u_default_get_timestamp);
        ps.is_format_supported = Some(is_format_supported_cb);
        ps.nir_options.fill(nir_opts_ptr);
        ps.get_disk_shader_cache = Some(get_disk_shader_cache_cb);
        ps.set_max_shader_compiler_threads = Some(set_max_shader_compiler_threads_cb);
        ps.is_parallel_shader_compilation_finished =
            Some(is_parallel_shader_compilation_finished_cb);
        ps.context_create = Some(context_create_cb);
        ps.fence_reference = Some(fence_reference_cb);
        ps.fence_finish = Some(fence_finish_cb);
        ps.fence_get_fd = Some(fence_get_fd_cb);
        init_resource_functions(ps);
        init_handle_functions(ps);
    }
    init_shader_caps(screen);
    init_screen_caps(screen);

    let mut cache = core::mem::replace(&mut screen.shader_cache, ShaderCache::empty());
    cache.init(screen);
    screen.shader_cache = cache;
}

/// Implementation of `nvrm_screen_create(int fd, const struct pipe_screen_config *config)`.
pub(crate) fn screen_create_impl(
    fd: c_int,
    _config: *const pipe_screen_config,
) -> *mut pipe_screen {
    let Some((pci_domain, pci_bus, pci_dev, pci_func)) = probe_nvidia_pci(fd) else {
        return core::ptr::null_mut();
    };

    // SAFETY: zero-initializing plain C structs before populating all fields.
    let base = unsafe { MaybeUninit::<pipe_screen>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C struct.
    let info = unsafe { MaybeUninit::<nv_device_info>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C struct.
    let nir_options = unsafe { MaybeUninit::<nir_shader_compiler_options>::zeroed().assume_init() };
    // SAFETY: zero-initializing plain C struct.
    let compile_queue = unsafe { MaybeUninit::<util_queue>::zeroed().assume_init() };
    // SAFETY: `fd` is a live DRM fd.
    let dup_fd = unsafe { os_dupfd_cloexec(fd) };

    // SAFETY: zero-initializing plain C struct before `nv_rm_open` populates it.
    let rm_info = unsafe { MaybeUninit::<NvRmInfo>::zeroed().assume_init() };

    let mut screen = Box::new(NvrmScreen {
        base,
        fd: dup_fd,
        rm: core::ptr::null_mut(),
        rm_info,
        info,
        nak: core::ptr::null_mut(),
        nir_options,
        channel: NvRmContextId::default(),
        zero_page: Bo::default(),
        bar_full: false,
        debug_stats: false,
        glsl_types_ref: false,
        va_heap: Mutex::new(VmaHeap::empty()),
        submit_lock: Mutex::new(()),
        shader_arena: Mutex::new(ShaderArena::empty()),
        bo_cache: Mutex::new(BoCache::default()),
        shader_cache: ShaderCache::empty(),
        compile_queue,
        last_token: AtomicU64::new(0),
        shader_gen: AtomicU64::new(0),
        stat_submits: AtomicU64::new(0),
        stat_cpu_waits: AtomicU64::new(0),
    });
    // `util_vma_heap` holds an intrusive `list_head`, so initialize it in place on the heap.
    if let Ok(mut heap) = screen.va_heap.lock() {
        heap.init(NV_RM_VA_START, NV_RM_VA_END - NV_RM_VA_START);
    }

    // SAFETY: PCI BDF from `drmGetDevice2`; `rm` and `rm_info` are writable outputs.
    let status = unsafe {
        nv_rm_open(
            u32::from(pci_domain),
            u32::from(pci_bus),
            u32::from(pci_dev),
            u32::from(pci_func),
            &raw mut screen.rm,
            &raw mut screen.rm_info,
        )
    };
    if status != 0 {
        log_err(format_args!("nv_rm_open failed: {status}"));
        destroy_screen_inner(screen);
        return core::ptr::null_mut();
    }

    // SAFETY: static NUL-terminated option names.
    let force_small = unsafe { debug_get_bool_option(c"NVRM_FORCE_SMALL_BAR".as_ptr(), false) };
    // SAFETY: static NUL-terminated option name.
    screen.debug_stats = unsafe { debug_get_bool_option(c"NVRM_DEBUG_STATS".as_ptr(), false) };
    screen.bar_full = screen.rm_info.bar_size >= screen.rm_info.vram_size && !force_small;
    screen.info = init_device_info(&screen.rm_info);

    let cls3d = screen.info.cls_eng3d;
    if !(class::MAXWELL_A..=class::BLACKWELL_B).contains(&cls3d) {
        let name_buf: Vec<u8> = screen
            .rm_info
            .name
            .iter()
            .map(|c| c.cast_unsigned())
            .collect();
        let name = CStr::from_bytes_until_nul(&name_buf).map_or("", |c| c.to_str().unwrap_or(""));
        log_err(format_args!(
            "3D class 0x{cls3d:04x} ({name}, chipset 0x{:x}) is not supported: nvrm implements MAXWELL_A (0xb097) through BLACKWELL_B (0xce97)",
            screen.rm_info.chipset
        ));
        destroy_screen_inner(screen);
        return core::ptr::null_mut();
    }

    if !init_screen_compiler_and_arena(&mut screen) {
        destroy_screen_inner(screen);
        return core::ptr::null_mut();
    }
    wire_screen_vtable(&mut screen);

    let name_str = String::from_utf8_lossy(
        &screen
            .rm_info
            .name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c.cast_unsigned())
            .collect::<Vec<_>>(),
    )
    .into_owned();
    let bar_str = if screen.bar_full { "full" } else { "small" };
    log_info(format_args!(
        "{name_str} (chipset 0x{:x}, 3D class 0x{:04x}, SM{}) on channel {}, VRAM {} MiB, BAR1 {} MiB ({bar_str} BAR)",
        screen.rm_info.chipset,
        screen.rm_info.cls_eng3d,
        screen.rm_info.sm,
        screen.channel.get(),
        screen.rm_info.vram_size >> 20,
        screen.rm_info.bar_size >> 20,
    ));

    crate::object::into_base_ptr_box(screen)
}
