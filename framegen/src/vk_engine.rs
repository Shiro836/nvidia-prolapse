// SPDX-License-Identifier: MIT
//! Vulkan 1.1 compute engine driving vendored MIT `openfg` AMD `FidelityFX` Optical Flow 1.1.2,
//! static-UI masking, BSD-3-Clause Qualcomm SGSR 1 upscaling, and translucent HUD/toast overlay.
//!
//! Threading: owned by one `FgContext` behind a `Mutex`; no global device state is shared between
//! contexts. Pipelined across 4 command-buffer/fence/query slots with zero per-frame `vkDeviceWaitIdle`.

use std::{
    collections::HashMap,
    env,
    ffi::{CStr, c_char, c_void},
    os::fd::OwnedFd,
    ptr,
};

use framegen_logic::{
    config::{MAX_GEN_FRAMES, UpscaleMode},
    hud::{MAX_PILL_HEIGHT, MAX_PILL_WIDTH, PillBitmap},
    pacing::FfxPlan,
};
use framegen_sys::{self as vk, VkHandle as _, vk_null};
use nv_rm_core::conv::{const_u32_from_usize, u64_from_usize, usize_from_u32};
use zerocopy::IntoBytes as _;

use crate::{
    diag::fg_info,
    shaders,
    vk_helpers::{
        BufferRes, FENCE_TIMEOUT_NS, ImageRes, VkError, align_up, check_vk, cmd_compute_barrier,
        cmd_copy_or_blit, cmd_image_barrier, create_compute_pipeline, create_host_buffer,
        create_image_view, create_optimal_image, create_semaphore, export_sync_fd,
        import_dmabuf_image, import_output_dmabuf, import_sync_fd, read_mapped_u8, write_mapped,
    },
    vk_loader::{DeviceFns, InstanceFns, get_instance_proc_addr_fn},
};

/// Number of pipelined submission slots (eliminates per-frame `vkDeviceWaitIdle`).
const SUBMIT_RING: usize = 4;
/// Maximum cached input `dma-buf` imports before evicting the oldest entry.
const MAX_CACHED_INPUTS: usize = 32;
/// NVIDIA PCI vendor ID used to prefer NVIDIA GPUs without hardcoding `/dev/dri` paths.
const NVIDIA_VENDOR_ID: u32 = 0x10de;

/// Matches `openfg.cpp` `FfxCb` (32 bytes, std140).
#[repr(C)]
#[derive(Clone, Copy, zerocopy::IntoBytes, zerocopy::Immutable)]
struct FfxCb {
    input_luma_resolution: [i32; 2],
    pyramid_level: u32,
    pyramid_level_count: u32,
    frame_index: u32,
    backbuffer_transfer_function: u32,
    min_max_luminance: [f32; 2],
}

/// Matches `openfg.cpp` `FfxSpdCb` (32 bytes, std140).
#[repr(C)]
#[derive(Clone, Copy, zerocopy::IntoBytes, zerocopy::Immutable)]
struct FfxSpdCb {
    mips: u32,
    num_work_groups: u32,
    work_group_offset: [u32; 2],
    num_work_groups_pyramid: u32,
    pad: [u32; 3],
}

/// Matches `openfg/shaders/common.glsl` `PC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, zerocopy::IntoBytes, zerocopy::Immutable)]
struct OpenfgPushConstants {
    width: u32,
    height: u32,
    t: f32,
    flow_scale: f32,
    level: i32,
    radius: i32,
    flags: i32,
    pad0: i32,
    layer_a: u32,
    layer_b: u32,
    dst_layer: u32,
    pad2: u32,
}

/// Push constants for `sgsr1.comp` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, zerocopy::IntoBytes, zerocopy::Immutable)]
struct SgsrPushConstants {
    inv_w: f32,
    inv_h: f32,
    src_w: f32,
    src_h: f32,
    dst_w: u32,
    dst_h: u32,
    edge_sharpness: f32,
    pad: f32,
}

/// Push constants for `hud_overlay.comp` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, zerocopy::IntoBytes, zerocopy::Immutable)]
struct HudPushConstants {
    dst_x: i32,
    dst_y: i32,
    width: i32,
    height: i32,
    target_width: i32,
    target_height: i32,
}

/// Metadata for one imported dma-buf (input cache entry).
#[derive(Debug)]
struct CachedDmabuf {
    res: ImageRes,
    last_used_seq: u64,
}

/// One imported output ring dma-buf slot, tracking whether compute shaders can write to it
/// directly (`STORAGE_BIT`) or must stage through `WorkSet::out_stage` + copy/blit.
#[derive(Debug)]
struct OutputRingSlot {
    res: ImageRes,
    direct_storage: bool,
}

/// Static pipeline + layout set created once per `VkDevice`.
struct Pipelines {
    ffx_prepare: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_pyramid: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_search: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_filter: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_scale: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_scd_hist: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    ffx_scd_div: (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),

    openfg_dsl: vk::VkDescriptorSetLayout,
    openfg_pl: vk::VkPipelineLayout,
    openfg_color_half: vk::VkPipeline,
    openfg_cut_score: vk::VkPipeline,
    openfg_flow_dense: vk::VkPipeline,
    openfg_ui_mask: vk::VkPipeline,
    openfg_ui_mask_dilate: vk::VkPipeline,
    openfg_interpolate: vk::VkPipeline,

    sgsr_dsl: vk::VkDescriptorSetLayout,
    sgsr_pl: vk::VkPipelineLayout,
    sgsr_pipe: vk::VkPipeline,

    hud_dsl: vk::VkDescriptorSetLayout,
    hud_pl: vk::VkPipelineLayout,
    hud_pipe: vk::VkPipeline,
}

/// Resolution-dependent FFX Optical Flow, SGSR 1, and HUD staging resources.
struct WorkSet {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    plan: FfxPlan,
    cb_stride: u32,
    ffx_initialized: bool,
    history_valid: bool,
    prev_slot: usize,

    src_array: ImageRes,
    src_layer_views: [vk::VkImageView; 2],
    dst_array: ImageRes,
    dst_layer_views: [vk::VkImageView; 3],
    out_stage: Option<ImageRes>,

    luma_pyr: [[ImageRes; 7]; 2],
    flow_a: [ImageRes; 7],
    flow_b: [ImageRes; 7],
    flow_out: ImageRes,
    dense_flow: ImageRes,
    scd: ImageRes,
    scd_histogram: ImageRes,
    scd_prev_histogram: ImageRes,
    scd_temp: ImageRes,
    color_half: Option<ImageRes>,
    cut_score: ImageRes,
    ui_mask_raw: ImageRes,
    ui_mask_dilated: ImageRes,
    dummy_r8: ImageRes,
    dummy_rg16f: ImageRes,
    dummy_rgba8: ImageRes,
    ffx_cb: BufferRes,

    desc_pool: vk::VkDescriptorPool,
    prepare_sets: [vk::VkDescriptorSet; 2],
    pyramid_sets: [vk::VkDescriptorSet; 2],
    scd_hist_sets: [vk::VkDescriptorSet; 2],
    scd_div_set: vk::VkDescriptorSet,
    search_sets: [[vk::VkDescriptorSet; 7]; 2],
    filter_sets: [vk::VkDescriptorSet; 7],
    scale_sets: [[vk::VkDescriptorSet; 6]; 2],
    color_half_sets: [vk::VkDescriptorSet; 2],
    cut_score_set: vk::VkDescriptorSet,
    flow_dense_set: vk::VkDescriptorSet,
    ui_mask_set: vk::VkDescriptorSet,
    ui_mask_dilate_set: vk::VkDescriptorSet,
    interp_set: vk::VkDescriptorSet,
    sgsr_src_sets: Vec<[vk::VkDescriptorSet; 2]>,
    sgsr_dst_sets: Vec<[vk::VkDescriptorSet; 3]>,
    hud_sets: Vec<vk::VkDescriptorSet>,
}

/// One pipelined command-buffer + fence + semaphore + timestamp-query submission slot.
struct SubmitSlot {
    cmd: vk::VkCommandBuffer,
    fence: vk::VkFence,
    in_flight: bool,
    had_flow: bool,
    had_upscale: bool,
    wait_sem: vk::VkSemaphore,
    release_sems: [vk::VkSemaphore; MAX_GEN_FRAMES + 1],
    query_pool: vk::VkQueryPool,
    cut_readback: BufferRes,
}

/// Output produced by [`VkEngine::process_frame_local`].
#[derive(Debug)]
pub(crate) struct LocalProcessOutput {
    pub(crate) gen_count: u32,
    pub(crate) gen_slots: [u32; MAX_GEN_FRAMES],
    pub(crate) gen_fences: [Option<OwnedFd>; MAX_GEN_FRAMES],
    pub(crate) real_slot: u32,
    pub(crate) real_fence: Option<OwnedFd>,
    pub(crate) was_warmup: bool,
    pub(crate) flow_gpu_us: f32,
    pub(crate) upscale_gpu_us: f32,
    pub(crate) new_scene_cuts: u64,
}

/// Self-contained Vulkan 1.1 compute engine for frame generation, SGSR 1, and HUD overlay.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent Vulkan device feature flags and lazy initialization state"
)]
pub(crate) struct VkEngine {
    instance: vk::VkInstance,
    inst_fns: InstanceFns,
    device: vk::VkDevice,
    fns: DeviceFns,
    queue: vk::VkQueue,
    mem_props: vk::VkPhysicalDeviceMemoryProperties,
    min_ubo_align: u32,
    timestamp_period_ns: f32,
    has_drm_modifier: bool,
    has_sync_fd: bool,
    perf_half_res: bool,

    cmd_pool: vk::VkCommandPool,
    sampler: vk::VkSampler,
    pipelines: Pipelines,
    hud_tex: ImageRes,
    hud_staging: BufferRes,
    hud_tex_initialized: bool,
    hud_cur_w: u32,
    hud_cur_h: u32,

    submits: Vec<SubmitSlot>,
    submit_cursor: usize,
    output_ring: Vec<OutputRingSlot>,
    output_cursor: usize,
    input_cache: HashMap<u64, CachedDmabuf>,
    input_seq: u64,
    work: Option<WorkSet>,

    last_flow_gpu_us: f32,
    last_upscale_gpu_us: f32,
    pending_scene_cuts: u64,
}

impl std::fmt::Debug for VkEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkEngine")
            .field("output_slots", &self.output_ring.len())
            .field("cached_inputs", &self.input_cache.len())
            .field("has_sync_fd", &self.has_sync_fd)
            .finish_non_exhaustive()
    }
}

// SAFETY: `VkEngine` is owned by `FgContext` behind a `Mutex`; Vulkan device/queue handles
// are only accessed while holding that mutex, never concurrently from two threads.
unsafe impl Send for VkEngine {}

impl VkEngine {
    /// Lazily initialize Vulkan 1.1 compute device and compile all pipelines.
    pub(crate) fn new() -> Result<Self, VkError> {
        let gipa = get_instance_proc_addr_fn()?;
        let create_inst = InstanceFns::load_global(gipa)?.ok_or(VkError::NoDevice)?;

        let app_info = vk::VkApplicationInfo {
            sType: vk::VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"nv_framegen".as_ptr(),
            applicationVersion: 1,
            pEngineName: c"nv_framegen".as_ptr(),
            engineVersion: 1,
            apiVersion: vk::FRAMEGEN_SYS_VK_API_VERSION_1_1,
        };
        let ici = vk::VkInstanceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &raw const app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        let mut instance: vk::VkInstance = ptr::null_mut();
        check_vk(
            // SAFETY: `ici` is valid and `instance` is a valid out-pointer.
            unsafe { create_inst(&raw const ici, ptr::null(), &raw mut instance) },
            "vkCreateInstance",
        )?;
        let inst_fns = InstanceFns::load_instance(gipa, instance)?;

        match Self::init_with_instance(instance, inst_fns) {
            Ok(engine) => Ok(engine),
            Err(err) => {
                if let Some(destroy_inst) = inst_fns.destroy_instance {
                    // SAFETY: `instance` was created above and no device survived.
                    unsafe { destroy_inst(instance, ptr::null()) };
                }
                Err(err)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "sequential Vulkan physical-device, queue, extension, and pipeline bootstrap"
    )]
    fn init_with_instance(
        instance: vk::VkInstance,
        inst_fns: InstanceFns,
    ) -> Result<Self, VkError> {
        let enum_devs = inst_fns
            .enumerate_physical_devices
            .ok_or(VkError::NoDevice)?;
        let mut dev_count = 0u32;
        check_vk(
            // SAFETY: querying physical device count.
            unsafe { enum_devs(instance, &raw mut dev_count, ptr::null_mut()) },
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if dev_count == 0 {
            return Err(VkError::NoDevice);
        }
        let mut devs = vec![ptr::null_mut(); usize_from_u32(dev_count)];
        check_vk(
            // SAFETY: `devs` has length `dev_count`.
            unsafe { enum_devs(instance, &raw mut dev_count, devs.as_mut_ptr()) },
            "vkEnumeratePhysicalDevices",
        )?;

        let get_props = inst_fns
            .get_physical_device_properties
            .ok_or(VkError::NoDevice)?;
        let mut dev_props = Vec::with_capacity(devs.len());
        let mut dev_keys = Vec::with_capacity(devs.len());
        for &d in &devs {
            let mut props = zeroed_phys_props();
            // SAFETY: `d` is a valid physical device handle.
            unsafe { get_props(d, &raw mut props) };
            dev_keys.push((props.vendorID, props.deviceType));
            dev_props.push(props);
        }
        let chosen_idx = select_physical_device_index(&dev_keys).ok_or(VkError::NoDevice)?;
        let chosen_phys = devs[chosen_idx];
        let chosen_props = dev_props[chosen_idx];
        if chosen_phys.is_null() {
            return Err(VkError::NoDevice);
        }

        // Verify required Vulkan 1.0 extended storage image formats (used by FFX r8/rg16i/r32ui).
        let get_feats = inst_fns
            .get_physical_device_features
            .ok_or(VkError::NoDevice)?;
        let mut supported_feats = zeroed_phys_features();
        // SAFETY: `chosen_phys` is a valid physical device handle and `supported_feats` is an out-struct.
        unsafe { get_feats(chosen_phys, &raw mut supported_feats) };
        if supported_feats.shaderStorageImageExtendedFormats == vk::VK_FALSE {
            return Err(VkError::MissingFeature("shaderStorageImageExtendedFormats"));
        }
        let mut enabled_feats = zeroed_phys_features();
        enabled_feats.shaderStorageImageExtendedFormats = vk::VK_TRUE;

        // Verify Vulkan 1.1 compute subgroup quad + arithmetic operations required by FFX passes.
        if chosen_props.apiVersion >= vk::FRAMEGEN_SYS_VK_API_VERSION_1_1
            && let Some(get_props2) = inst_fns.get_physical_device_properties2
        {
            let mut subgroup_props = vk::VkPhysicalDeviceSubgroupProperties {
                sType: vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                pNext: ptr::null_mut(),
                subgroupSize: 0,
                supportedStages: 0,
                supportedOperations: 0,
                quadOperationsInAllStages: 0,
            };
            let mut props2 = vk::VkPhysicalDeviceProperties2 {
                sType: vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                pNext: ptr::from_mut(&mut subgroup_props).cast::<c_void>(),
                properties: zeroed_phys_props(),
            };
            // SAFETY: `chosen_phys` is valid and `props2` chains initialized `subgroup_props`.
            unsafe { get_props2(chosen_phys, &raw mut props2) };
            validate_subgroup_capabilities(
                subgroup_props.supportedStages,
                subgroup_props.supportedOperations,
            )?;
        }

        let min_ubo_align = u32::try_from(chosen_props.limits.minUniformBufferOffsetAlignment)
            .unwrap_or(256)
            .max(16);
        let timestamp_period_ns = if chosen_props.limits.timestampPeriod > 0.0 {
            chosen_props.limits.timestampPeriod
        } else {
            1.0
        };

        // Enumerate device extensions.
        let enum_exts = inst_fns
            .enumerate_device_extension_properties
            .ok_or(VkError::NoDevice)?;
        let mut ext_count = 0u32;
        // SAFETY: querying extension count on `chosen_phys`.
        let ext_cnt_res = unsafe {
            enum_exts(
                chosen_phys,
                ptr::null(),
                &raw mut ext_count,
                ptr::null_mut(),
            )
        };
        check_vk(ext_cnt_res, "vkEnumerateDeviceExtensionProperties(count)")?;
        let mut ext_props = vec![zeroed_ext_prop(); usize_from_u32(ext_count)];
        // SAFETY: `ext_props` has length `ext_count`.
        let ext_list_res = unsafe {
            enum_exts(
                chosen_phys,
                ptr::null(),
                &raw mut ext_count,
                ext_props.as_mut_ptr(),
            )
        };
        check_vk(ext_list_res, "vkEnumerateDeviceExtensionProperties")?;
        let has_ext = |target: &CStr| -> bool {
            ext_props.iter().any(|e| {
                // SAFETY: `extensionName` is a NUL-terminated fixed-size C char buffer from Vulkan.
                let name = unsafe { CStr::from_ptr(e.extensionName.as_ptr()) };
                name == target
            })
        };

        let has_dmabuf =
            has_ext(c"VK_KHR_external_memory_fd") && has_ext(c"VK_EXT_external_memory_dma_buf");
        let has_drm_modifier = has_ext(c"VK_EXT_image_drm_format_modifier");
        let has_sync_fd = has_ext(c"VK_KHR_external_semaphore_fd");

        let mut dev_exts: Vec<*const c_char> = Vec::new();
        if has_dmabuf {
            dev_exts.push(c"VK_KHR_external_memory_fd".as_ptr());
            dev_exts.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
        }
        if has_drm_modifier {
            dev_exts.push(c"VK_EXT_image_drm_format_modifier".as_ptr());
        }
        if has_sync_fd {
            dev_exts.push(c"VK_KHR_external_semaphore_fd".as_ptr());
        }

        // Find graphics + compute queue family (needed for vkCmdBlitImage + compute dispatches).
        let get_qfs = inst_fns
            .get_physical_device_queue_family_properties
            .ok_or(VkError::NoDevice)?;
        let mut qf_count = 0u32;
        // SAFETY: querying queue family count.
        unsafe { get_qfs(chosen_phys, &raw mut qf_count, ptr::null_mut()) };
        let mut qfs = vec![zeroed_qf_props(); usize_from_u32(qf_count)];
        // SAFETY: `qfs` has length `qf_count`.
        unsafe { get_qfs(chosen_phys, &raw mut qf_count, qfs.as_mut_ptr()) };

        let req_flags = vk::VK_QUEUE_GRAPHICS_BIT | vk::VK_QUEUE_COMPUTE_BIT;
        let qfam_idx = qfs
            .iter()
            .position(|q| (q.queueFlags & req_flags) == req_flags)
            .ok_or(VkError::NoDevice)?;
        let qfam = u32::try_from(qfam_idx).map_err(|_err| VkError::NoDevice)?;

        let prio = 1.0f32;
        let qci = vk::VkDeviceQueueCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfam,
            queueCount: 1,
            pQueuePriorities: &raw const prio,
        };
        let dci = vk::VkDeviceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: u32::try_from(dev_exts.len()).unwrap_or(0),
            ppEnabledExtensionNames: dev_exts.as_ptr(),
            pEnabledFeatures: &raw const enabled_feats,
        };
        let create_dev = inst_fns.create_device.ok_or(VkError::NoDevice)?;
        let mut device: vk::VkDevice = ptr::null_mut();
        check_vk(
            // SAFETY: `dci` and `dev_exts` live for this call.
            unsafe { create_dev(chosen_phys, &raw const dci, ptr::null(), &raw mut device) },
            "vkCreateDevice",
        )?;

        let fns = DeviceFns::load(inst_fns.get_device_proc_addr, device)?;

        let mut mem_props = zeroed_mem_props();
        if let Some(get_mp) = inst_fns.get_physical_device_memory_properties {
            // SAFETY: `chosen_phys` is valid and `mem_props` is a valid out-struct.
            unsafe { get_mp(chosen_phys, &raw mut mem_props) };
        }

        let mut queue: vk::VkQueue = ptr::null_mut();
        let get_q = fns.get_device_queue.ok_or(VkError::NoDevice)?;
        // SAFETY: queue family `qfam` index 0 was created with `device`.
        unsafe { get_q(device, qfam, 0, &raw mut queue) };

        let cpci = vk::VkCommandPoolCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: qfam,
        };
        let mut cmd_pool: vk::VkCommandPool = vk_null();
        let create_cp = fns.create_command_pool.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `cpci` is valid and `cmd_pool` is an out-pointer.
            unsafe { create_cp(device, &raw const cpci, ptr::null(), &raw mut cmd_pool) },
            "vkCreateCommandPool",
        )?;

        let sampler = create_linear_sampler(device, &fns)?;
        let pipelines = create_all_pipelines(device, &fns)?;

        let hud_tex = create_optimal_image(
            device,
            &fns,
            &mem_props,
            MAX_PILL_WIDTH,
            MAX_PILL_HEIGHT,
            1,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_USAGE_STORAGE_BIT
                | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | vk::VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let hud_buf_size = u64::from(MAX_PILL_WIDTH) * u64::from(MAX_PILL_HEIGHT) * 4;
        let hud_staging = create_host_buffer(
            device,
            &fns,
            &mem_props,
            hud_buf_size,
            vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        )?;

        let mut submits = Vec::with_capacity(SUBMIT_RING);
        for _ in 0..SUBMIT_RING {
            submits.push(create_submit_slot(
                device,
                &fns,
                &mem_props,
                cmd_pool,
                has_sync_fd,
            )?);
        }

        let perf_half_res = env::var("NV_FG_QUALITY").map_or(true, |v| v == "0" || v.is_empty());

        Ok(Self {
            instance,
            inst_fns,
            device,
            fns,
            queue,
            mem_props,
            min_ubo_align,
            timestamp_period_ns,
            has_drm_modifier,
            has_sync_fd,
            perf_half_res,
            cmd_pool,
            sampler,
            pipelines,
            hud_tex,
            hud_staging,
            hud_tex_initialized: false,
            hud_cur_w: 0,
            hud_cur_h: 0,
            submits,
            submit_cursor: 0,
            output_ring: Vec::new(),
            output_cursor: 0,
            input_cache: HashMap::new(),
            input_seq: 0,
            work: None,
            last_flow_gpu_us: 0.0,
            last_upscale_gpu_us: 0.0,
            pending_scene_cuts: 0,
        })
    }

    /// Wait for all in-flight GPU work to finish before tearing down or resizing resources.
    pub(crate) fn wait_idle(&mut self) {
        if let Some(f) = self.fns.device_wait_idle {
            // SAFETY: `self.device` is live and exclusively borrowed via `&mut self`.
            let _res: vk::VkResult = unsafe { f(self.device) };
        }
        let n = self.submits.len();
        for idx in 0..n {
            if self.submits[idx].in_flight {
                self.harvest_completed_slot(idx);
                if let Some(reset) = self.fns.reset_fences {
                    let fence = self.submits[idx].fence;
                    // SAFETY: device is idle, so `fence` is signaled and safe to reset.
                    let _r: vk::VkResult = unsafe { reset(self.device, 1, &raw const fence) };
                }
                self.submits[idx].in_flight = false;
            }
        }
    }

    fn harvest_completed_slot(&mut self, idx: usize) {
        let query_pool = self.submits[idx].query_pool;
        let had_flow = self.submits[idx].had_flow;
        let had_upscale = self.submits[idx].had_upscale;
        let period_us = f64::from(self.timestamp_period_ns) / 1000.0;
        let flags = vk::VK_QUERY_RESULT_64_BIT | vk::VK_QUERY_RESULT_WAIT_BIT;

        if let Some(get_q) = self.fns.get_query_pool_results {
            if had_flow {
                let mut ts = [0u64; 2];
                // SAFETY: fence completed and flow timestamps (0..2) were written.
                let qres = unsafe {
                    get_q(
                        self.device,
                        query_pool,
                        0,
                        2,
                        size_of_val(&ts),
                        ts.as_mut_ptr().cast::<c_void>(),
                        u64_from_usize(size_of::<u64>()),
                        flags,
                    )
                };
                if qres == vk::VK_SUCCESS && ts[1] > ts[0] {
                    #[expect(
                        clippy::as_conversions,
                        clippy::cast_precision_loss,
                        clippy::cast_possible_truncation,
                        reason = "GPU pass duration in ticks (< 2^40) -> f32 microseconds metric"
                    )]
                    let us = ((ts[1] - ts[0]) as f64 * period_us) as f32;
                    self.last_flow_gpu_us = us;
                }
            }
            if had_upscale {
                let mut ts = [0u64; 2];
                // SAFETY: fence completed and upscale timestamps (2..4) were written.
                let qres = unsafe {
                    get_q(
                        self.device,
                        query_pool,
                        2,
                        2,
                        size_of_val(&ts),
                        ts.as_mut_ptr().cast::<c_void>(),
                        u64_from_usize(size_of::<u64>()),
                        flags,
                    )
                };
                if qres == vk::VK_SUCCESS && ts[1] > ts[0] {
                    #[expect(
                        clippy::as_conversions,
                        clippy::cast_precision_loss,
                        clippy::cast_possible_truncation,
                        reason = "GPU pass duration in ticks (< 2^40) -> f32 microseconds metric"
                    )]
                    let us = ((ts[1] - ts[0]) as f64 * period_us) as f32;
                    self.last_upscale_gpu_us = us;
                }
            }
        }
        if had_flow {
            // SAFETY: GPU fence completed, offset 0 < 4-byte `cut_readback` buffer.
            let cut_byte = unsafe { read_mapped_u8(&self.submits[idx].cut_readback, 0) };
            if cut_byte > 20 {
                self.pending_scene_cuts = self.pending_scene_cuts.saturating_add(1);
            }
        }
    }

    /// Register the caller's output dma-buf ring (replaces any previous ring and resets history).
    pub(crate) fn register_output_ring(
        &mut self,
        slots: &[vk::nv_fg_dmabuf_t],
    ) -> Result<(), VkError> {
        if slots.is_empty() {
            return Err(VkError::NoOutputRing(0));
        }
        self.wait_idle();
        self.destroy_output_ring();
        self.destroy_work_set();

        let mut logged_fallback = false;
        for s in slots {
            let imported = import_output_dmabuf(
                self.device,
                &self.fns,
                &self.mem_props,
                self.has_drm_modifier,
                s.prime_fd,
                s.width,
                s.height,
                s.stride,
                s.offset,
                s.drm_format,
                s.modifier,
            )?;
            if let Some(err) = imported.fallback_err
                && !logged_fallback
            {
                fg_info!(
                    "output ring dma-buf rejected direct STORAGE_BIT import ({err}); using private OPTIMAL staging image"
                );
                logged_fallback = true;
            }
            self.output_ring.push(OutputRingSlot {
                res: imported.res,
                direct_storage: imported.direct_storage,
            });
        }
        self.output_cursor = 0;
        Ok(())
    }

    /// Evict a cached input dma-buf by `buffer_id`.
    pub(crate) fn evict_input(&mut self, buffer_id: u64) {
        if let Some(mut entry) = self.input_cache.remove(&buffer_id) {
            self.wait_idle();
            entry.res.destroy(self.device, &self.fns);
        }
    }

    /// Reset temporal FFX optical-flow and SCD history.
    pub(crate) fn reset_history(&mut self) {
        if let Some(work) = &mut self.work {
            work.ffx_initialized = false;
            work.history_valid = false;
        }
    }

    /// Output ring dimensions `(width, height)`, if registered.
    pub(crate) fn output_dimensions(&self) -> Option<(u32, u32)> {
        self.output_ring
            .first()
            .map(|slot| (slot.res.width, slot.res.height))
    }

    fn alloc_output_slot(&mut self) -> Result<u32, VkError> {
        let len = self.output_ring.len();
        if len == 0 {
            return Err(VkError::NoOutputRing(0));
        }
        let idx = self.output_cursor % len;
        self.output_cursor = self.output_cursor.wrapping_add(1);
        u32::try_from(idx).map_err(|_err| VkError::NoOutputRing(len))
    }

    fn get_or_import_input(
        &mut self,
        input: &vk::nv_fg_dmabuf_t,
    ) -> Result<(vk::VkImage, vk::VkFormat, u32, u32), VkError> {
        self.input_seq = self.input_seq.wrapping_add(1);
        if let Some(existing) = self.input_cache.get_mut(&input.buffer_id) {
            if existing.res.width == input.width && existing.res.height == input.height {
                existing.last_used_seq = self.input_seq;
                return Ok((
                    existing.res.image,
                    existing.res.format,
                    existing.res.width,
                    existing.res.height,
                ));
            }
            // Dimensions changed for the same buffer_id; replace cleanly.
            self.wait_idle();
            if let Some(mut old) = self.input_cache.remove(&input.buffer_id) {
                old.res.destroy(self.device, &self.fns);
            }
        }

        if self.input_cache.len() >= MAX_CACHED_INPUTS
            && let Some((&oldest_id, _)) = self
                .input_cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_seq)
        {
            self.wait_idle();
            if let Some(mut old) = self.input_cache.remove(&oldest_id) {
                old.res.destroy(self.device, &self.fns);
            }
        }

        let res = import_dmabuf_image(
            self.device,
            &self.fns,
            &self.mem_props,
            self.has_drm_modifier,
            input.prime_fd,
            input.width,
            input.height,
            input.stride,
            input.offset,
            input.drm_format,
            input.modifier,
            vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )?;
        let out = (res.image, res.format, res.width, res.height);
        self.input_cache.insert(
            input.buffer_id,
            CachedDmabuf {
                res,
                last_used_seq: self.input_seq,
            },
        );
        Ok(out)
    }

    fn ensure_work_set(&mut self, src_w: u32, src_h: u32) -> Result<(), VkError> {
        let (dst_w, dst_h) = self
            .output_dimensions()
            .ok_or(VkError::NoOutputRing(self.output_ring.len()))?;
        if let Some(w) = &self.work
            && w.src_w == src_w
            && w.src_h == src_h
            && w.dst_w == dst_w
            && w.dst_h == dst_h
        {
            return Ok(());
        }
        self.wait_idle();
        self.destroy_work_set();
        let ws = create_work_set(
            self.device,
            &self.fns,
            &self.mem_props,
            self.min_ubo_align,
            self.sampler,
            &self.pipelines,
            self.hud_tex.view,
            &self.output_ring,
            src_w,
            src_h,
            dst_w,
            dst_h,
            self.perf_half_res,
        )?;
        self.work = Some(ws);
        Ok(())
    }

    fn acquire_submit_slot(&mut self) -> Result<usize, VkError> {
        let idx = self.submit_cursor % self.submits.len();
        self.submit_cursor = self.submit_cursor.wrapping_add(1);
        if self.submits[idx].in_flight {
            let fence = self.submits[idx].fence;
            let wait = self.fns.wait_for_fences.ok_or(VkError::NoDevice)?;
            // SAFETY: `fence` is a valid in-flight fence on `self.device`.
            let wres = unsafe {
                wait(
                    self.device,
                    1,
                    &raw const fence,
                    vk::VK_TRUE,
                    FENCE_TIMEOUT_NS,
                )
            };
            if wres == vk::VK_TIMEOUT {
                return Err(VkError::FenceTimeout);
            }
            check_vk(wres, "vkWaitForFences")?;

            self.harvest_completed_slot(idx);

            let reset = self.fns.reset_fences.ok_or(VkError::NoDevice)?;
            check_vk(
                // SAFETY: `fence` is signaled and not in use.
                unsafe { reset(self.device, 1, &raw const fence) },
                "vkResetFences",
            )?;
            self.submits[idx].in_flight = false;
        }
        Ok(idx)
    }

    /// Process one frame locally using vendored FFX Optical Flow + SGSR 1 + HUD overlay.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "per-frame command buffer recording across HUD upload, FFX flow, SGSR 1, and SYNC_FD export"
    )]
    pub(crate) fn process_frame_local(
        &mut self,
        input: &vk::nv_fg_dmabuf_t,
        acquire_fence_fd: i32,
        generate: bool,
        gen_count: u32,
        interp_t: [f32; MAX_GEN_FRAMES],
        upscale: UpscaleMode,
        sharpness: f32,
        hud_visible: bool,
        hud_update: Option<&PillBitmap>,
    ) -> Result<LocalProcessOutput, VkError> {
        let (in_img, in_fmt, src_w, src_h) = self.get_or_import_input(input)?;
        self.ensure_work_set(src_w, src_h)?;

        let submit_idx = self.acquire_submit_slot()?;

        let need_interp = generate && gen_count > 0;
        let is_warmup = need_interp && self.work.as_ref().is_some_and(|w| !w.history_valid);
        let actual_gen_count = if need_interp && !is_warmup {
            gen_count.min(const_u32_from_usize(MAX_GEN_FRAMES))
        } else {
            0
        };

        let mut gen_slots = [0u32; MAX_GEN_FRAMES];
        for slot_out in gen_slots.iter_mut().take(usize_from_u32(actual_gen_count)) {
            *slot_out = self.alloc_output_slot()?;
        }
        let real_slot = self.alloc_output_slot()?;

        // Upload updated HUD pill bitmap into staging buffer if text changed.
        let mut upload_hud = false;
        if let Some(bmp) = hud_update {
            // SAFETY: `hud_staging` is persistently mapped, size >= MAX_PILL_WIDTH * MAX_PILL_HEIGHT * 4.
            unsafe { write_mapped(&self.hud_staging, 0, &bmp.rgba) };
            self.hud_cur_w = bmp.width;
            self.hud_cur_h = bmp.height;
            upload_hud = true;
        }
        let draw_hud = hud_visible && self.hud_cur_w > 0 && self.hud_cur_h > 0;

        let fns = self.fns;
        let cmd = self.submits[submit_idx].cmd;
        let query_pool = self.submits[submit_idx].query_pool;
        let cut_readback_buf = self.submits[submit_idx].cut_readback.buffer;

        if let Some(reset_cb) = fns.reset_command_buffer {
            // SAFETY: `cmd` fence completed in `acquire_submit_slot`.
            check_vk(unsafe { reset_cb(cmd, 0) }, "vkResetCommandBuffer")?;
        }
        let begin_info = vk::VkCommandBufferBeginInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        let begin_cb = fns.begin_command_buffer.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `cmd` is reset and ready to record.
            unsafe { begin_cb(cmd, &raw const begin_info) },
            "vkBeginCommandBuffer",
        )?;

        if let Some(reset_qp) = fns.cmd_reset_query_pool {
            // SAFETY: `query_pool` has 4 queries and is idle.
            unsafe { reset_qp(cmd, query_pool, 0, 4) };
        }

        // Upload HUD texture if needed.
        if upload_hud {
            let old_l = if self.hud_tex_initialized {
                vk::VK_IMAGE_LAYOUT_GENERAL
            } else {
                vk::VK_IMAGE_LAYOUT_UNDEFINED
            };
            cmd_image_barrier(
                &fns,
                cmd,
                self.hud_tex.image,
                old_l,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            let region = vk::VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: self.hud_cur_w,
                bufferImageHeight: self.hud_cur_h,
                imageSubresource: vk::VkImageSubresourceLayers {
                    aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                imageOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: vk::VkExtent3D {
                    width: self.hud_cur_w,
                    height: self.hud_cur_h,
                    depth: 1,
                },
            };
            if let Some(copy_b2i) = fns.cmd_copy_buffer_to_image {
                // SAFETY: `hud_staging` holds `hud_cur_w * hud_cur_h * 4` bytes.
                unsafe {
                    copy_b2i(
                        cmd,
                        self.hud_staging.buffer,
                        self.hud_tex.image,
                        vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1,
                        &raw const region,
                    );
                }
            }
            cmd_image_barrier(
                &fns,
                cmd,
                self.hud_tex.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            self.hud_tex_initialized = true;
        }

        let ws = self.work.as_mut().expect("ensure_work_set populated work");

        // Initialize internal FFX image layouts & clear SCD/flow images on first use or reset.
        if !ws.ffx_initialized {
            record_ffx_init(&fns, cmd, ws);
            ws.ffx_initialized = true;
        }

        // Copy/blit external input dma-buf into `src_array` layer `cur_slot`.
        let cur_slot = if ws.history_valid {
            1 - ws.prev_slot
        } else {
            0
        };
        let prev_slot = 1 - cur_slot;
        let cur_layer = u32::try_from(cur_slot).unwrap_or(0);
        let prev_layer = u32::try_from(prev_slot).unwrap_or(0);

        cmd_image_barrier(
            &fns,
            cmd,
            in_img,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            0,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            1,
        );
        cmd_image_barrier(
            &fns,
            cmd,
            ws.src_array.image,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_ACCESS_SHADER_READ_BIT,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            2,
        );
        cmd_copy_or_blit(
            &fns,
            cmd,
            in_img,
            in_fmt,
            src_w,
            src_h,
            0,
            ws.src_array.image,
            ws.src_array.format,
            src_w,
            src_h,
            cur_layer,
        );
        cmd_image_barrier(
            &fns,
            cmd,
            ws.src_array.image,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            2,
        );

        let mut ran_flow = false;
        if need_interp {
            if let Some(wts) = fns.cmd_write_timestamp {
                // SAFETY: `query_pool` has query 0 reset above.
                unsafe { wts(cmd, vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 0) };
            }

            // Compute current frame's luma pyramid ONLY (previous frame's pyramid is cached in `luma_pyr[prev_slot]`).
            record_prepare_and_pyramid(&fns, cmd, &self.pipelines, ws, cur_slot);

            // Update SCD histogram + divergence against previous frame's histogram.
            record_scd(&fns, cmd, &self.pipelines, ws, cur_slot, is_warmup);

            if !is_warmup {
                ran_flow = true;
                record_ffx_flow_and_interp(
                    &fns,
                    cmd,
                    &self.pipelines,
                    ws,
                    prev_layer,
                    cur_layer,
                    cur_slot,
                    actual_gen_count,
                    interp_t,
                    cut_readback_buf,
                );
            }

            if let Some(wts) = fns.cmd_write_timestamp {
                // SAFETY: `query_pool` has query 1 reset above.
                unsafe { wts(cmd, vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 1) };
            }
            ws.history_valid = true;
            ws.prev_slot = cur_slot;
        }

        // Emit generated frames + real frame through optional SGSR 1 + optional HUD -> output ring dma-bufs.
        let ran_upscale = upscale == UpscaleMode::Sgsr1;
        if ran_upscale && let Some(wts) = fns.cmd_write_timestamp {
            // SAFETY: `query_pool` has query 2 reset above.
            unsafe { wts(cmd, vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 2) };
        }

        for (i, &gen_slot) in gen_slots
            .iter()
            .take(usize_from_u32(actual_gen_count))
            .enumerate()
        {
            let dst_ring_idx = usize_from_u32(gen_slot);
            let dst_ring = &self.output_ring[dst_ring_idx];
            emit_to_output_slot(
                &fns,
                cmd,
                &self.pipelines,
                ws,
                ws.dst_array.image,
                u32::try_from(i).unwrap_or(0),
                ws.sgsr_dst_sets[dst_ring_idx][i],
                ws.hud_sets[dst_ring_idx],
                dst_ring,
                upscale,
                sharpness,
                draw_hud,
                self.hud_cur_w,
                self.hud_cur_h,
            );
        }

        let real_ring_idx = usize_from_u32(real_slot);
        let real_ring = &self.output_ring[real_ring_idx];
        emit_to_output_slot(
            &fns,
            cmd,
            &self.pipelines,
            ws,
            ws.src_array.image,
            cur_layer,
            ws.sgsr_src_sets[real_ring_idx][cur_slot],
            ws.hud_sets[real_ring_idx],
            real_ring,
            upscale,
            sharpness,
            draw_hud,
            self.hud_cur_w,
            self.hud_cur_h,
        );

        if ran_upscale && let Some(wts) = fns.cmd_write_timestamp {
            // SAFETY: `query_pool` has query 3 reset above.
            unsafe { wts(cmd, vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 3) };
        }

        let end_cb = fns.end_command_buffer.ok_or(VkError::NoDevice)?;
        // SAFETY: command buffer is recording and all commands are complete.
        check_vk(unsafe { end_cb(cmd) }, "vkEndCommandBuffer")?;

        // Submit with optional imported acquire SYNC_FD and exportable release SYNC_FDs.
        let slot = &mut self.submits[submit_idx];
        let mut wait_sems: [vk::VkSemaphore; 1] = [vk_null()];
        let wait_stages = [vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; 1];
        let mut wait_count = 0u32;
        if acquire_fence_fd >= 0
            && self.has_sync_fd
            && import_sync_fd(self.device, &fns, slot.wait_sem, acquire_fence_fd)?
        {
            wait_sems[0] = slot.wait_sem;
            wait_count = 1;
        }

        let total_outputs = usize_from_u32(actual_gen_count) + 1;
        let signal_count = if self.has_sync_fd {
            u32::try_from(total_outputs).unwrap_or(1)
        } else {
            0
        };
        let submit_info = vk::VkSubmitInfo {
            sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: wait_count,
            pWaitSemaphores: if wait_count > 0 {
                wait_sems.as_ptr()
            } else {
                ptr::null()
            },
            pWaitDstStageMask: if wait_count > 0 {
                wait_stages.as_ptr()
            } else {
                ptr::null()
            },
            commandBufferCount: 1,
            pCommandBuffers: &raw const cmd,
            signalSemaphoreCount: signal_count,
            pSignalSemaphores: if signal_count > 0 {
                slot.release_sems.as_ptr()
            } else {
                ptr::null()
            },
        };

        let submit_fn = fns.queue_submit.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `submit_info` and `slot.fence` are valid on `self.queue`.
            unsafe { submit_fn(self.queue, 1, &raw const submit_info, slot.fence) },
            "vkQueueSubmit",
        )?;
        slot.in_flight = true;
        slot.had_flow = ran_flow;
        slot.had_upscale = ran_upscale;

        let mut gen_fences: [Option<OwnedFd>; MAX_GEN_FRAMES] = [None, None, None];
        let mut real_fence = None;
        if self.has_sync_fd {
            for (i, out_fd) in gen_fences
                .iter_mut()
                .take(usize_from_u32(actual_gen_count))
                .enumerate()
            {
                *out_fd = export_sync_fd(self.device, &fns, slot.release_sems[i])?;
            }
            real_fence = export_sync_fd(
                self.device,
                &fns,
                slot.release_sems[usize_from_u32(actual_gen_count)],
            )?;
        } else {
            // Bounded wait fallback if driver lacks VK_KHR_external_semaphore_fd.
            let wait_f = fns.wait_for_fences.ok_or(VkError::NoDevice)?;
            check_vk(
                // SAFETY: `slot.fence` was just submitted.
                unsafe {
                    wait_f(
                        self.device,
                        1,
                        &raw const slot.fence,
                        vk::VK_TRUE,
                        FENCE_TIMEOUT_NS,
                    )
                },
                "vkWaitForFences(fallback)",
            )?;
            let reset_f = fns.reset_fences.ok_or(VkError::NoDevice)?;
            check_vk(
                // SAFETY: fence just completed.
                unsafe { reset_f(self.device, 1, &raw const slot.fence) },
                "vkResetFences(fallback)",
            )?;
            slot.in_flight = false;
        }

        let new_cuts = self.pending_scene_cuts;
        self.pending_scene_cuts = 0;

        Ok(LocalProcessOutput {
            gen_count: actual_gen_count,
            gen_slots,
            gen_fences,
            real_slot,
            real_fence,
            was_warmup: is_warmup,
            flow_gpu_us: self.last_flow_gpu_us,
            upscale_gpu_us: self.last_upscale_gpu_us,
            new_scene_cuts: new_cuts,
        })
    }

    /// Composite the active HUD/toast pill onto an existing output ring slot produced by
    /// `nvpresent-daemon`, waiting on `wait_fence` and exporting a replacement release `SYNC_FD`.
    #[expect(
        clippy::too_many_lines,
        reason = "records HUD staging upload, blit-to-stage, overlay compute, and blit-back in one command buffer"
    )]
    pub(crate) fn overlay_hud_on_slot(
        &mut self,
        slot_idx: u32,
        wait_fence_fd: i32,
        hud_update: Option<&PillBitmap>,
    ) -> Result<Option<OwnedFd>, VkError> {
        let ring_idx = usize_from_u32(slot_idx);
        if ring_idx >= self.output_ring.len() {
            return Err(VkError::NoOutputRing(self.output_ring.len()));
        }
        let (dst_w, dst_h) = (
            self.output_ring[ring_idx].res.width,
            self.output_ring[ring_idx].res.height,
        );
        self.ensure_work_set(dst_w, dst_h)?;
        let submit_idx = self.acquire_submit_slot()?;

        let mut upload_hud = false;
        if let Some(bmp) = hud_update {
            // SAFETY: `hud_staging` is persistently mapped with enough capacity for MAX_PILL.
            unsafe { write_mapped(&self.hud_staging, 0, &bmp.rgba) };
            self.hud_cur_w = bmp.width;
            self.hud_cur_h = bmp.height;
            upload_hud = true;
        }
        if self.hud_cur_w == 0 || self.hud_cur_h == 0 {
            return Ok(None);
        }

        let fns = self.fns;
        let cmd = self.submits[submit_idx].cmd;
        if let Some(reset_cb) = fns.reset_command_buffer {
            // SAFETY: command buffer fence completed.
            check_vk(unsafe { reset_cb(cmd, 0) }, "vkResetCommandBuffer(hud)")?;
        }
        let begin_info = vk::VkCommandBufferBeginInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        let begin_cb = fns.begin_command_buffer.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `cmd` is reset.
            unsafe { begin_cb(cmd, &raw const begin_info) },
            "vkBeginCommandBuffer(hud)",
        )?;

        if upload_hud {
            let old_l = if self.hud_tex_initialized {
                vk::VK_IMAGE_LAYOUT_GENERAL
            } else {
                vk::VK_IMAGE_LAYOUT_UNDEFINED
            };
            cmd_image_barrier(
                &fns,
                cmd,
                self.hud_tex.image,
                old_l,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            let region = vk::VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: self.hud_cur_w,
                bufferImageHeight: self.hud_cur_h,
                imageSubresource: vk::VkImageSubresourceLayers {
                    aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                imageOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: vk::VkExtent3D {
                    width: self.hud_cur_w,
                    height: self.hud_cur_h,
                    depth: 1,
                },
            };
            if let Some(copy_b2i) = fns.cmd_copy_buffer_to_image {
                // SAFETY: `hud_staging` holds valid bitmap bytes.
                unsafe {
                    copy_b2i(
                        cmd,
                        self.hud_staging.buffer,
                        self.hud_tex.image,
                        vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1,
                        &raw const region,
                    );
                }
            }
            cmd_image_barrier(
                &fns,
                cmd,
                self.hud_tex.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            self.hud_tex_initialized = true;
        }

        let ws = self.work.as_ref().expect("work set initialized");
        let ring = &self.output_ring[ring_idx];
        let direct =
            ring.direct_storage && ring.res.width == ws.dst_w && ring.res.height == ws.dst_h;

        if direct {
            // Direct zero-copy HUD overlay straight onto the imported output dma-buf.
            cmd_image_barrier(
                &fns,
                cmd,
                ring.res.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_MEMORY_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            record_hud_dispatch(
                &fns,
                cmd,
                &self.pipelines,
                ws.hud_sets[ring_idx],
                ws.dst_w,
                ws.dst_h,
                self.hud_cur_w,
                self.hud_cur_h,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                ring.res.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_MEMORY_READ_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                1,
            );
        } else {
            let out_stage = ws
                .out_stage
                .as_ref()
                .expect("out_stage allocated when any output ring slot lacks direct storage");
            // Blit ring slot -> out_stage, composite HUD, blit out_stage -> ring slot.
            cmd_image_barrier(
                &fns,
                cmd,
                ring.res.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_MEMORY_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_copy_or_blit(
                &fns,
                cmd,
                ring.res.image,
                ring.res.format,
                ring.res.width,
                ring.res.height,
                0,
                out_stage.image,
                out_stage.format,
                ws.dst_w,
                ws.dst_h,
                0,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            record_hud_dispatch(
                &fns,
                cmd,
                &self.pipelines,
                ws.hud_sets[ring_idx],
                ws.dst_w,
                ws.dst_h,
                self.hud_cur_w,
                self.hud_cur_h,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                ring.res.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_copy_or_blit(
                &fns,
                cmd,
                out_stage.image,
                out_stage.format,
                ws.dst_w,
                ws.dst_h,
                0,
                ring.res.image,
                ring.res.format,
                ring.res.width,
                ring.res.height,
                0,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            cmd_image_barrier(
                &fns,
                cmd,
                ring.res.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_MEMORY_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                1,
            );
        }

        let end_cb = fns.end_command_buffer.ok_or(VkError::NoDevice)?;
        // SAFETY: command buffer recording finished.
        check_vk(unsafe { end_cb(cmd) }, "vkEndCommandBuffer(hud)")?;

        let slot = &mut self.submits[submit_idx];
        let mut wait_sems: [vk::VkSemaphore; 1] = [vk_null()];
        let wait_stages = [vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; 1];
        let mut wait_count = 0u32;
        if wait_fence_fd >= 0
            && self.has_sync_fd
            && import_sync_fd(self.device, &fns, slot.wait_sem, wait_fence_fd)?
        {
            wait_sems[0] = slot.wait_sem;
            wait_count = 1;
        }
        let sig_count = u32::from(self.has_sync_fd);
        let submit_info = vk::VkSubmitInfo {
            sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: wait_count,
            pWaitSemaphores: if wait_count > 0 {
                wait_sems.as_ptr()
            } else {
                ptr::null()
            },
            pWaitDstStageMask: if wait_count > 0 {
                wait_stages.as_ptr()
            } else {
                ptr::null()
            },
            commandBufferCount: 1,
            pCommandBuffers: &raw const cmd,
            signalSemaphoreCount: sig_count,
            pSignalSemaphores: if sig_count > 0 {
                slot.release_sems.as_ptr()
            } else {
                ptr::null()
            },
        };
        let submit_fn = fns.queue_submit.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `submit_info` and `slot.fence` are valid.
            unsafe { submit_fn(self.queue, 1, &raw const submit_info, slot.fence) },
            "vkQueueSubmit(hud)",
        )?;
        slot.in_flight = true;
        slot.had_flow = false;
        slot.had_upscale = false;

        if self.has_sync_fd {
            export_sync_fd(self.device, &fns, slot.release_sems[0])
        } else {
            Ok(None)
        }
    }

    fn destroy_output_ring(&mut self) {
        for mut slot in self.output_ring.drain(..) {
            slot.res.destroy(self.device, &self.fns);
        }
    }

    fn destroy_work_set(&mut self) {
        if let Some(mut ws) = self.work.take() {
            destroy_work_set(self.device, &self.fns, &mut ws);
        }
    }
}

impl Drop for VkEngine {
    fn drop(&mut self) {
        self.wait_idle();
        self.destroy_work_set();
        self.destroy_output_ring();
        for (_, mut entry) in self.input_cache.drain() {
            entry.res.destroy(self.device, &self.fns);
        }
        for slot in &mut self.submits {
            slot.cut_readback.destroy(self.device, &self.fns);
            if let Some(f) = self.fns.destroy_query_pool {
                // SAFETY: `query_pool` belongs to `self.device`.
                unsafe { f(self.device, slot.query_pool, ptr::null()) };
            }
            if let Some(f) = self.fns.destroy_fence {
                // SAFETY: `fence` belongs to `self.device` and is idle.
                unsafe { f(self.device, slot.fence, ptr::null()) };
            }
            if let Some(f) = self.fns.destroy_semaphore {
                // SAFETY: `wait_sem` belongs to `self.device`.
                unsafe { f(self.device, slot.wait_sem, ptr::null()) };
                for sem in slot.release_sems {
                    // SAFETY: `sem` belongs to `self.device`.
                    unsafe { f(self.device, sem, ptr::null()) };
                }
            }
        }
        self.hud_tex.destroy(self.device, &self.fns);
        self.hud_staging.destroy(self.device, &self.fns);
        destroy_pipelines(self.device, &self.fns, &self.pipelines);
        if let Some(f) = self.fns.destroy_sampler {
            // SAFETY: `sampler` belongs to `self.device`.
            unsafe { f(self.device, self.sampler, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_command_pool {
            // SAFETY: `cmd_pool` belongs to `self.device`.
            unsafe { f(self.device, self.cmd_pool, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_device {
            // SAFETY: all child objects of `self.device` were destroyed above.
            unsafe { f(self.device, ptr::null()) };
        }
        if let Some(f) = self.inst_fns.destroy_instance {
            // SAFETY: `self.device` was destroyed above.
            unsafe { f(self.instance, ptr::null()) };
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "transitions and clears all internal FFX/openfg work images in a single init pass"
)]
fn record_ffx_init(fns: &DeviceFns, cmd: vk::VkCommandBuffer, ws: &WorkSet) {
    let to_general = |img: &ImageRes| {
        cmd_image_barrier(
            fns,
            cmd,
            img.image,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            0,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT | vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            img.layers,
        );
    };

    to_general(&ws.src_array);
    to_general(&ws.dst_array);
    if let Some(stage) = &ws.out_stage {
        to_general(stage);
    }
    for bank in &ws.luma_pyr {
        for img in bank {
            to_general(img);
        }
    }
    for img in &ws.flow_a {
        to_general(img);
    }
    for img in &ws.flow_b {
        to_general(img);
    }
    to_general(&ws.flow_out);
    to_general(&ws.dense_flow);
    to_general(&ws.scd);
    to_general(&ws.scd_histogram);
    to_general(&ws.scd_prev_histogram);
    to_general(&ws.scd_temp);
    if let Some(ch) = &ws.color_half {
        to_general(ch);
    }
    to_general(&ws.cut_score);
    to_general(&ws.ui_mask_raw);
    to_general(&ws.ui_mask_dilated);
    to_general(&ws.dummy_r8);
    to_general(&ws.dummy_rg16f);
    to_general(&ws.dummy_rgba8);

    let range = vk::VkImageSubresourceRange {
        aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
        baseMipLevel: 0,
        levelCount: 1,
        baseArrayLayer: 0,
        layerCount: 1,
    };
    let zero_u = vk::VkClearColorValue { uint32: [0; 4] };
    let zero_i = vk::VkClearColorValue { int32: [0; 4] };
    let uniform_f = vk::VkClearColorValue {
        float32: [1.0 / 256.0; 4],
    };
    if let Some(clear) = fns.cmd_clear_color_image {
        for img in [&ws.scd, &ws.scd_histogram, &ws.scd_temp] {
            // SAFETY: image is in GENERAL layout and valid.
            unsafe {
                clear(
                    cmd,
                    img.image,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    &raw const zero_u,
                    1,
                    &raw const range,
                );
            }
        }
        // SAFETY: `scd_prev_histogram` is `R32_SFLOAT` in GENERAL layout.
        unsafe {
            clear(
                cmd,
                ws.scd_prev_histogram.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                &raw const uniform_f,
                1,
                &raw const range,
            );
        }
        for img in ws
            .flow_a
            .iter()
            .chain(ws.flow_b.iter())
            .chain(core::iter::once(&ws.flow_out))
        {
            // SAFETY: flow image is `R16G16_SINT` in GENERAL layout.
            unsafe {
                clear(
                    cmd,
                    img.image,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    &raw const zero_i,
                    1,
                    &raw const range,
                );
            }
        }
    }

    let barrier = vk::VkMemoryBarrier {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: vk::VK_ACCESS_TRANSFER_WRITE_BIT,
        dstAccessMask: vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
    };
    if let Some(bar) = fns.cmd_pipeline_barrier {
        // SAFETY: `cmd` is recording and `barrier` is valid.
        unsafe {
            bar(
                cmd,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &raw const barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }
}

fn dispatch_ffx(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipe: vk::VkPipeline,
    layout: vk::VkPipelineLayout,
    set: vk::VkDescriptorSet,
    dyn_offsets: &[u32],
    groups: [u32; 3],
) {
    if let Some(bind_p) = fns.cmd_bind_pipeline {
        // SAFETY: `cmd` is recording and `pipe` is a valid compute pipeline.
        unsafe { bind_p(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, pipe) };
    }
    if let Some(bind_d) = fns.cmd_bind_descriptor_sets {
        let count = u32::try_from(dyn_offsets.len()).unwrap_or(0);
        // SAFETY: `layout`, `set`, and `dyn_offsets` are valid for `pipe`.
        unsafe {
            bind_d(
                cmd,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &raw const set,
                count,
                dyn_offsets.as_ptr(),
            );
        }
    }
    if let Some(disp) = fns.cmd_dispatch {
        // SAFETY: compute pipeline and descriptor set are bound.
        unsafe { disp(cmd, groups[0], groups[1], groups[2]) };
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct wrapper for openfg compute dispatch with push constants"
)]
fn dispatch_openfg(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipe: vk::VkPipeline,
    layout: vk::VkPipelineLayout,
    set: vk::VkDescriptorSet,
    extent_w: u32,
    extent_h: u32,
    pc: &OpenfgPushConstants,
) {
    if let Some(bind_p) = fns.cmd_bind_pipeline {
        // SAFETY: `pipe` is a valid compute pipeline.
        unsafe { bind_p(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, pipe) };
    }
    if let Some(bind_d) = fns.cmd_bind_descriptor_sets {
        // SAFETY: `set` matches `layout`.
        unsafe {
            bind_d(
                cmd,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &raw const set,
                0,
                ptr::null(),
            );
        }
    }
    if let Some(push) = fns.cmd_push_constants {
        let bytes = pc.as_bytes();
        // SAFETY: push constant range matches 48-byte `OpenfgPushConstants`.
        unsafe {
            push(
                cmd,
                layout,
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                u32::try_from(bytes.len()).unwrap_or(48),
                bytes.as_ptr().cast::<c_void>(),
            );
        }
    }
    if let Some(disp) = fns.cmd_dispatch {
        // SAFETY: local_size is 8x8.
        unsafe { disp(cmd, extent_w.div_ceil(8), extent_h.div_ceil(8), 1) };
    }
}

fn record_prepare_and_pyramid(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    ws: &WorkSet,
    slot: usize,
) {
    if ws.plan.half_color {
        let down = OpenfgPushConstants {
            width: ws.plan.ffx_extent.width,
            height: ws.plan.ffx_extent.height,
            ..Default::default()
        };
        dispatch_openfg(
            fns,
            cmd,
            pipes.openfg_color_half,
            pipes.openfg_pl,
            ws.color_half_sets[slot],
            ws.plan.ffx_extent.width,
            ws.plan.ffx_extent.height,
            &down,
        );
        cmd_compute_barrier(fns, cmd);
    }

    dispatch_ffx(
        fns,
        cmd,
        pipes.ffx_prepare.2,
        pipes.ffx_prepare.1,
        ws.prepare_sets[slot],
        &[0],
        ws.plan.prepare_groups,
    );
    cmd_compute_barrier(fns, cmd);

    dispatch_ffx(
        fns,
        cmd,
        pipes.ffx_pyramid.2,
        pipes.ffx_pyramid.1,
        ws.pyramid_sets[slot],
        &[0, 7 * ws.cb_stride],
        ws.plan.pyramid_groups,
    );
    cmd_compute_barrier(fns, cmd);
}

fn record_scd(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    ws: &WorkSet,
    cur_slot: usize,
    discard_verdict: bool,
) {
    dispatch_ffx(
        fns,
        cmd,
        pipes.ffx_scd_hist.2,
        pipes.ffx_scd_hist.1,
        ws.scd_hist_sets[cur_slot],
        &[0],
        ws.plan.scd_histogram_groups,
    );
    cmd_compute_barrier(fns, cmd);

    dispatch_ffx(
        fns,
        cmd,
        pipes.ffx_scd_div.2,
        pipes.ffx_scd_div.1,
        ws.scd_div_set,
        &[0],
        [9, 3, 1],
    );
    cmd_compute_barrier(fns, cmd);

    if discard_verdict {
        let range = vk::VkImageSubresourceRange {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        let zero = vk::VkClearColorValue { uint32: [0; 4] };
        if let Some(clear) = fns.cmd_clear_color_image {
            // SAFETY: `scd` is in GENERAL layout; clear initial history verdict while keeping histogram.
            unsafe {
                clear(
                    cmd,
                    ws.scd.image,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    &raw const zero,
                    1,
                    &raw const range,
                );
            }
        }
        let bar = vk::VkMemoryBarrier {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
        };
        if let Some(pbar) = fns.cmd_pipeline_barrier {
            // SAFETY: `cmd` is recording.
            unsafe {
                pbar(
                    cmd,
                    vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                    vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &raw const bar,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "records the FFX coarse-to-fine search/filter/scale + ui_mask + interpolate passes"
)]
fn record_ffx_flow_and_interp(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    ws: &WorkSet,
    prev_layer: u32,
    cur_layer: u32,
    cur_slot: usize,
    gen_count: u32,
    interp_t: [f32; MAX_GEN_FRAMES],
    cut_readback_buf: vk::VkBuffer,
) {
    // 1. Convert SCD history bits into R8 cut score & copy 1 byte to host-visible readback buffer.
    let cut_pc = OpenfgPushConstants {
        width: 1,
        height: 1,
        ..Default::default()
    };
    dispatch_openfg(
        fns,
        cmd,
        pipes.openfg_cut_score,
        pipes.openfg_pl,
        ws.cut_score_set,
        1,
        1,
        &cut_pc,
    );
    cmd_compute_barrier(fns, cmd);

    // Copy cut_score (1x1 R8) into host-visible readback buffer for accurate scene_cuts stats.
    cmd_image_barrier(
        fns,
        cmd,
        ws.cut_score.image,
        vk::VK_IMAGE_LAYOUT_GENERAL,
        vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        vk::VK_ACCESS_SHADER_WRITE_BIT,
        vk::VK_ACCESS_TRANSFER_READ_BIT,
        vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
        1,
    );
    let cut_region = vk::VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: vk::VkImageSubresourceLayers {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        imageOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
        imageExtent: vk::VkExtent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    if let Some(copy_i2b) = fns.cmd_copy_image_to_buffer {
        // SAFETY: `cut_readback_buf` is >= 4 bytes and idle for this submit slot.
        unsafe {
            copy_i2b(
                cmd,
                ws.cut_score.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                cut_readback_buf,
                1,
                &raw const cut_region,
            );
        }
    }
    cmd_image_barrier(
        fns,
        cmd,
        ws.cut_score.image,
        vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        vk::VK_IMAGE_LAYOUT_GENERAL,
        vk::VK_ACCESS_TRANSFER_READ_BIT,
        vk::VK_ACCESS_SHADER_READ_BIT,
        vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
        vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        1,
    );

    // 2. Coarse-to-fine FFX search -> filter -> scale pyramid.
    for k in (0..ws.plan.active_levels).rev() {
        let ku = usize_from_u32(k);
        let cb_off = k * ws.cb_stride;
        dispatch_ffx(
            fns,
            cmd,
            pipes.ffx_search.2,
            pipes.ffx_search.1,
            ws.search_sets[cur_slot][ku],
            &[cb_off],
            ws.plan.search_groups(k),
        );
        cmd_compute_barrier(fns, cmd);

        dispatch_ffx(
            fns,
            cmd,
            pipes.ffx_filter.2,
            pipes.ffx_filter.1,
            ws.filter_sets[ku],
            &[cb_off],
            ws.plan.filter_groups(k),
        );
        cmd_compute_barrier(fns, cmd);

        if k > 0 {
            dispatch_ffx(
                fns,
                cmd,
                pipes.ffx_scale.2,
                pipes.ffx_scale.1,
                ws.scale_sets[cur_slot][ku - 1],
                &[cb_off],
                ws.plan.scale_groups(k - 1),
            );
            cmd_compute_barrier(fns, cmd);
        }
    }

    // 3. Dense flow expansion (`ffx_flow_dense`).
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "flow_scale is 1 or 2, exact in f32"
    )]
    let flow_scale_f = ws.plan.flow_scale as f32;
    let dense_pc = OpenfgPushConstants {
        width: ws.src_w,
        height: ws.src_h,
        flow_scale: flow_scale_f,
        ..Default::default()
    };
    dispatch_openfg(
        fns,
        cmd,
        pipes.openfg_flow_dense,
        pipes.openfg_pl,
        ws.flow_dense_set,
        ws.src_w,
        ws.src_h,
        &dense_pc,
    );
    cmd_compute_barrier(fns, cmd);

    // 4. Static-UI mask & 3x3 dilation (`ui_mask` + `ui_mask_dilate`).
    let ui_pc = OpenfgPushConstants {
        width: ws.src_w,
        height: ws.src_h,
        layer_a: prev_layer,
        layer_b: cur_layer,
        ..Default::default()
    };
    dispatch_openfg(
        fns,
        cmd,
        pipes.openfg_ui_mask,
        pipes.openfg_pl,
        ws.ui_mask_set,
        ws.plan.ui_mask_extent.width,
        ws.plan.ui_mask_extent.height,
        &ui_pc,
    );
    cmd_compute_barrier(fns, cmd);
    dispatch_openfg(
        fns,
        cmd,
        pipes.openfg_ui_mask_dilate,
        pipes.openfg_pl,
        ws.ui_mask_dilate_set,
        ws.plan.ui_mask_extent.width,
        ws.plan.ui_mask_extent.height,
        &ui_pc,
    );
    cmd_compute_barrier(fns, cmd);

    // 5. Generate `gen_count` interpolated frames (`interpolate.comp`: video-safe cut + UI mask).
    for (i, &t_frac) in interp_t.iter().take(usize_from_u32(gen_count)).enumerate() {
        let interp_pc = OpenfgPushConstants {
            width: ws.src_w,
            height: ws.src_h,
            t: t_frac,
            flow_scale: 1.0,
            flags: 4096 | 262_144, // video-safe cut score + static UI mask
            layer_a: prev_layer,
            layer_b: cur_layer,
            dst_layer: u32::try_from(i).unwrap_or(0),
            ..Default::default()
        };
        dispatch_openfg(
            fns,
            cmd,
            pipes.openfg_interpolate,
            pipes.openfg_pl,
            ws.interp_set,
            ws.src_w,
            ws.src_h,
            &interp_pc,
        );
    }
    cmd_compute_barrier(fns, cmd);
}

#[expect(
    clippy::too_many_arguments,
    reason = "HUD compute dispatch target descriptor, extent, and pill rect"
)]
fn record_hud_dispatch(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    hud_set: vk::VkDescriptorSet,
    dst_w: u32,
    dst_h: u32,
    pill_w: u32,
    pill_h: u32,
) {
    let margin_x = 16i32;
    let margin_y = 44i32;
    let dst_width_i = i32::try_from(dst_w).unwrap_or(1);
    let dst_height_i = i32::try_from(dst_h).unwrap_or(1);
    let pill_width_i = i32::try_from(pill_w).unwrap_or(1);
    let pill_height_i = i32::try_from(pill_h).unwrap_or(1);
    let pc = HudPushConstants {
        dst_x: (dst_width_i - pill_width_i - margin_x).max(0),
        dst_y: margin_y.min((dst_height_i - pill_height_i).max(0)),
        width: pill_width_i,
        height: pill_height_i,
        target_width: dst_width_i,
        target_height: dst_height_i,
    };
    if let Some(bind_p) = fns.cmd_bind_pipeline {
        // SAFETY: `hud_pipe` is a valid compute pipeline.
        unsafe { bind_p(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, pipes.hud_pipe) };
    }
    if let Some(bind_d) = fns.cmd_bind_descriptor_sets {
        // SAFETY: `hud_set` matches `pipes.hud_pl`.
        unsafe {
            bind_d(
                cmd,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipes.hud_pl,
                0,
                1,
                &raw const hud_set,
                0,
                ptr::null(),
            );
        }
    }
    if let Some(push) = fns.cmd_push_constants {
        let bytes = pc.as_bytes();
        // SAFETY: 24-byte `HudPushConstants` matches pipeline layout.
        unsafe {
            push(
                cmd,
                pipes.hud_pl,
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                u32::try_from(bytes.len()).unwrap_or(24),
                bytes.as_ptr().cast::<c_void>(),
            );
        }
    }
    if let Some(disp) = fns.cmd_dispatch {
        // SAFETY: dispatches only over the pill rect (local_size 8x8).
        unsafe { disp(cmd, pill_w.div_ceil(8), pill_h.div_ceil(8), 1) };
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SGSR 1 compute dispatch binding and push constants"
)]
fn record_sgsr_dispatch(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    sgsr_set: vk::VkDescriptorSet,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    sharpness: f32,
) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "image dimensions <= 16384 fit cleanly in f32 mantissa"
    )]
    let (src_width_f, src_height_f) = (src_w as f32, src_h as f32);
    let sgsr_pc = SgsrPushConstants {
        inv_w: 1.0 / src_width_f,
        inv_h: 1.0 / src_height_f,
        src_w: src_width_f,
        src_h: src_height_f,
        dst_w,
        dst_h,
        edge_sharpness: sharpness,
        pad: 0.0,
    };
    if let Some(bind_p) = fns.cmd_bind_pipeline {
        // SAFETY: `sgsr_pipe` is valid.
        unsafe { bind_p(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, pipes.sgsr_pipe) };
    }
    if let Some(bind_d) = fns.cmd_bind_descriptor_sets {
        // SAFETY: `sgsr_set` matches `pipes.sgsr_pl`.
        unsafe {
            bind_d(
                cmd,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipes.sgsr_pl,
                0,
                1,
                &raw const sgsr_set,
                0,
                ptr::null(),
            );
        }
    }
    if let Some(push) = fns.cmd_push_constants {
        let bytes = sgsr_pc.as_bytes();
        // SAFETY: 32-byte `SgsrPushConstants`.
        unsafe {
            push(
                cmd,
                pipes.sgsr_pl,
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                u32::try_from(bytes.len()).unwrap_or(32),
                bytes.as_ptr().cast::<c_void>(),
            );
        }
    }
    if let Some(disp) = fns.cmd_dispatch {
        // SAFETY: local_size 8x8.
        unsafe { disp(cmd, dst_w.div_ceil(8), dst_h.div_ceil(8), 1) };
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "transfers one processed source/interpolated layer through optional SGSR 1 and HUD into an output dma-buf (zero-copy when direct_storage is active, private OPTIMAL staging otherwise)"
)]
fn emit_to_output_slot(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    pipes: &Pipelines,
    ws: &WorkSet,
    src_image: vk::VkImage,
    src_layer: u32,
    sgsr_set: vk::VkDescriptorSet,
    hud_set: vk::VkDescriptorSet,
    dst_ring: &OutputRingSlot,
    upscale: UpscaleMode,
    sharpness: f32,
    draw_hud: bool,
    pill_w: u32,
    pill_h: u32,
) {
    let use_compute_out = upscale == UpscaleMode::Sgsr1 || draw_hud;
    let direct = dst_ring.direct_storage
        && dst_ring.res.width == ws.dst_w
        && dst_ring.res.height == ws.dst_h;
    let layers = if src_image == ws.src_array.image {
        2
    } else {
        3
    };

    if use_compute_out && direct {
        // Fast zero-copy path: SGSR 1 and/or HUD write directly to the imported output dma-buf.
        if upscale == UpscaleMode::Sgsr1 {
            cmd_image_barrier(
                fns,
                cmd,
                dst_ring.res.image,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                0,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            record_sgsr_dispatch(
                fns, cmd, pipes, sgsr_set, ws.src_w, ws.src_h, ws.dst_w, ws.dst_h, sharpness,
            );
            if draw_hud {
                cmd_compute_barrier(fns, cmd);
                record_hud_dispatch(fns, cmd, pipes, hud_set, ws.dst_w, ws.dst_h, pill_w, pill_h);
            }
        } else {
            cmd_image_barrier(
                fns,
                cmd,
                src_image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                layers,
            );
            cmd_image_barrier(
                fns,
                cmd,
                dst_ring.res.image,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_copy_or_blit(
                fns,
                cmd,
                src_image,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                ws.src_w,
                ws.src_h,
                src_layer,
                dst_ring.res.image,
                dst_ring.res.format,
                dst_ring.res.width,
                dst_ring.res.height,
                0,
            );
            cmd_image_barrier(
                fns,
                cmd,
                src_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                layers,
            );
            cmd_image_barrier(
                fns,
                cmd,
                dst_ring.res.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
            record_hud_dispatch(fns, cmd, pipes, hud_set, ws.dst_w, ws.dst_h, pill_w, pill_h);
        }
        cmd_image_barrier(
            fns,
            cmd,
            dst_ring.res.image,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_SHADER_WRITE_BIT,
            vk::VK_ACCESS_MEMORY_READ_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            1,
        );
    } else if use_compute_out {
        // Staging fallback: compute writes into private OPTIMAL `out_stage`, then copies/blits
        // into the transfer-only imported dma-buf right before fence signal.
        let out_stage = ws
            .out_stage
            .as_ref()
            .expect("out_stage allocated when any output ring slot lacks direct storage");
        if upscale == UpscaleMode::Sgsr1 {
            record_sgsr_dispatch(
                fns, cmd, pipes, sgsr_set, ws.src_w, ws.src_h, ws.dst_w, ws.dst_h, sharpness,
            );
            cmd_compute_barrier(fns, cmd);
        } else {
            cmd_image_barrier(
                fns,
                cmd,
                src_image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                layers,
            );
            cmd_image_barrier(
                fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                1,
            );
            cmd_copy_or_blit(
                fns,
                cmd,
                src_image,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                ws.src_w,
                ws.src_h,
                src_layer,
                out_stage.image,
                out_stage.format,
                ws.dst_w,
                ws.dst_h,
                0,
            );
            cmd_image_barrier(
                fns,
                cmd,
                src_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                layers,
            );
            cmd_image_barrier(
                fns,
                cmd,
                out_stage.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                1,
            );
        }

        if draw_hud {
            record_hud_dispatch(fns, cmd, pipes, hud_set, ws.dst_w, ws.dst_h, pill_w, pill_h);
        }

        cmd_image_barrier(
            fns,
            cmd,
            out_stage.image,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            vk::VK_ACCESS_SHADER_WRITE_BIT,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            1,
        );
        cmd_image_barrier(
            fns,
            cmd,
            dst_ring.res.image,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            1,
        );
        cmd_copy_or_blit(
            fns,
            cmd,
            out_stage.image,
            out_stage.format,
            ws.dst_w,
            ws.dst_h,
            0,
            dst_ring.res.image,
            dst_ring.res.format,
            dst_ring.res.width,
            dst_ring.res.height,
            0,
        );
        cmd_image_barrier(
            fns,
            cmd,
            out_stage.image,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_ACCESS_SHADER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            1,
        );
        cmd_image_barrier(
            fns,
            cmd,
            dst_ring.res.image,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_ACCESS_MEMORY_READ_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            1,
        );
    } else {
        // Direct copy/blit from src_image (src_array or dst_array) to output ring dma-buf.
        cmd_image_barrier(
            fns,
            cmd,
            src_image,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            vk::VK_ACCESS_SHADER_WRITE_BIT,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            layers,
        );
        cmd_image_barrier(
            fns,
            cmd,
            dst_ring.res.image,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            1,
        );
        cmd_copy_or_blit(
            fns,
            cmd,
            src_image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            ws.src_w,
            ws.src_h,
            src_layer,
            dst_ring.res.image,
            dst_ring.res.format,
            dst_ring.res.width,
            dst_ring.res.height,
            0,
        );
        cmd_image_barrier(
            fns,
            cmd,
            src_image,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_ACCESS_SHADER_READ_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            layers,
        );
        cmd_image_barrier(
            fns,
            cmd,
            dst_ring.res.image,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_ACCESS_MEMORY_READ_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            1,
        );
    }
}

fn create_linear_sampler(dev: vk::VkDevice, fns: &DeviceFns) -> Result<vk::VkSampler, VkError> {
    let sci = vk::VkSamplerCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        magFilter: vk::VK_FILTER_LINEAR,
        minFilter: vk::VK_FILTER_LINEAR,
        mipmapMode: vk::VK_SAMPLER_MIPMAP_MODE_NEAREST,
        addressModeU: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeV: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeW: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        mipLodBias: 0.0,
        anisotropyEnable: vk::VK_FALSE,
        maxAnisotropy: 1.0,
        compareEnable: vk::VK_FALSE,
        compareOp: vk::VK_COMPARE_OP_NEVER,
        minLod: 0.0,
        maxLod: 0.0,
        borderColor: vk::VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        unnormalizedCoordinates: vk::VK_FALSE,
    };
    let mut sampler: vk::VkSampler = vk_null();
    let create = fns.create_sampler.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `sci` is fully initialized.
        unsafe { create(dev, &raw const sci, ptr::null(), &raw mut sampler) },
        "vkCreateSampler",
    )?;
    Ok(sampler)
}

fn make_dsl(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    bindings: &[(u32, vk::VkDescriptorType)],
) -> Result<vk::VkDescriptorSetLayout, VkError> {
    let vk_bindings: Vec<vk::VkDescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|&(b, ty)| vk::VkDescriptorSetLayoutBinding {
            binding: b,
            descriptorType: ty,
            descriptorCount: 1,
            stageFlags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: ptr::null(),
        })
        .collect();
    let dci = vk::VkDescriptorSetLayoutCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        bindingCount: u32::try_from(vk_bindings.len()).unwrap_or(0),
        pBindings: vk_bindings.as_ptr(),
    };
    let mut dsl: vk::VkDescriptorSetLayout = vk_null();
    let create = fns.create_descriptor_set_layout.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `dci` and `vk_bindings` live for this call.
        unsafe { create(dev, &raw const dci, ptr::null(), &raw mut dsl) },
        "vkCreateDescriptorSetLayout",
    )?;
    Ok(dsl)
}

fn make_pl(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    dsl: vk::VkDescriptorSetLayout,
    push_bytes: u32,
) -> Result<vk::VkPipelineLayout, VkError> {
    let pcr = vk::VkPushConstantRange {
        stageFlags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: push_bytes,
    };
    let plci = vk::VkPipelineLayoutCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &raw const dsl,
        pushConstantRangeCount: u32::from(push_bytes > 0),
        pPushConstantRanges: if push_bytes > 0 {
            &raw const pcr
        } else {
            ptr::null()
        },
    };
    let mut pl: vk::VkPipelineLayout = vk_null();
    let create = fns.create_pipeline_layout.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `plci` and `pcr` live for this call.
        unsafe { create(dev, &raw const plci, ptr::null(), &raw mut pl) },
        "vkCreatePipelineLayout",
    )?;
    Ok(pl)
}

fn make_ffx_pass(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    types: &[vk::VkDescriptorType],
    spv: &[u32],
) -> Result<
    (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    VkError,
> {
    let bindings: Vec<(u32, vk::VkDescriptorType)> = types
        .iter()
        .enumerate()
        .map(|(i, &ty)| (u32::try_from(i).unwrap_or(0), ty))
        .collect();
    let dsl = make_dsl(dev, fns, &bindings)?;
    let pl = make_pl(dev, fns, dsl, 0)?;
    let pipe = create_compute_pipeline(dev, fns, pl, spv)?;
    Ok((dsl, pl, pipe))
}

fn create_all_pipelines(dev: vk::VkDevice, fns: &DeviceFns) -> Result<Pipelines, VkError> {
    let s = vk::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    let u = vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    let b = vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

    let ffx_prepare = make_ffx_pass(dev, fns, &[s, u, b], shaders::FFX_PREPARE_LUMA)?;
    let ffx_pyramid = make_ffx_pass(
        dev,
        fns,
        &[u, u, u, u, u, u, u, b, b],
        shaders::FFX_LUMINANCE_PYRAMID,
    )?;
    let ffx_search = make_ffx_pass(dev, fns, &[s, s, u, u, b], shaders::FFX_SEARCH)?;
    let ffx_filter = make_ffx_pass(dev, fns, &[s, u, b], shaders::FFX_FILTER)?;
    let ffx_scale = make_ffx_pass(dev, fns, &[s, s, s, u, u, b], shaders::FFX_SCALE)?;
    let ffx_scd_hist = make_ffx_pass(dev, fns, &[s, u, b], shaders::FFX_SCD_HISTOGRAM)?;
    let ffx_scd_div = make_ffx_pass(dev, fns, &[u, u, u, u, b], shaders::FFX_SCD_DIVERGENCE)?;

    let openfg_dsl = make_dsl(
        dev,
        fns,
        &[
            (0, vk::VK_DESCRIPTOR_TYPE_SAMPLER),
            (1, s),
            (2, s),
            (3, s),
            (4, s),
            (5, s),
            (8, u),
            (9, u),
            (10, u),
            (11, u),
        ],
    )?;
    let openfg_pl = make_pl(
        dev,
        fns,
        openfg_dsl,
        const_u32_from_usize(size_of::<OpenfgPushConstants>()),
    )?;
    let openfg_color_half =
        create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_COLOR_HALF)?;
    let openfg_cut_score = create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_CUT_SCORE)?;
    let openfg_flow_dense =
        create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_FLOW_DENSE)?;
    let openfg_ui_mask = create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_UI_MASK)?;
    let openfg_ui_mask_dilate =
        create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_UI_MASK_DILATE)?;
    let openfg_interpolate =
        create_compute_pipeline(dev, fns, openfg_pl, shaders::OPENFG_INTERPOLATE)?;

    let sgsr_dsl = make_dsl(
        dev,
        fns,
        &[(0, vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), (1, u)],
    )?;
    let sgsr_pl = make_pl(
        dev,
        fns,
        sgsr_dsl,
        const_u32_from_usize(size_of::<SgsrPushConstants>()),
    )?;
    let sgsr_pipe = create_compute_pipeline(dev, fns, sgsr_pl, shaders::SGSR1)?;

    let hud_dsl = make_dsl(dev, fns, &[(0, u), (1, u)])?;
    let hud_pl = make_pl(
        dev,
        fns,
        hud_dsl,
        const_u32_from_usize(size_of::<HudPushConstants>()),
    )?;
    let hud_pipe = create_compute_pipeline(dev, fns, hud_pl, shaders::HUD_OVERLAY)?;

    Ok(Pipelines {
        ffx_prepare,
        ffx_pyramid,
        ffx_search,
        ffx_filter,
        ffx_scale,
        ffx_scd_hist,
        ffx_scd_div,
        openfg_dsl,
        openfg_pl,
        openfg_color_half,
        openfg_cut_score,
        openfg_flow_dense,
        openfg_ui_mask,
        openfg_ui_mask_dilate,
        openfg_interpolate,
        sgsr_dsl,
        sgsr_pl,
        sgsr_pipe,
        hud_dsl,
        hud_pl,
        hud_pipe,
    })
}

fn destroy_pipelines(dev: vk::VkDevice, fns: &DeviceFns, p: &Pipelines) {
    let kill_pipe = |pipe: vk::VkPipeline| {
        if !pipe.is_vk_null()
            && let Some(f) = fns.destroy_pipeline
        {
            // SAFETY: `pipe` belongs to `dev` and is idle.
            unsafe { f(dev, pipe, ptr::null()) };
        }
    };
    let kill_pl = |pl: vk::VkPipelineLayout| {
        if !pl.is_vk_null()
            && let Some(f) = fns.destroy_pipeline_layout
        {
            // SAFETY: `pl` belongs to `dev`.
            unsafe { f(dev, pl, ptr::null()) };
        }
    };
    let kill_dsl = |dsl: vk::VkDescriptorSetLayout| {
        if !dsl.is_vk_null()
            && let Some(f) = fns.destroy_descriptor_set_layout
        {
            // SAFETY: `dsl` belongs to `dev`.
            unsafe { f(dev, dsl, ptr::null()) };
        }
    };

    for (dsl, pl, pipe) in [
        p.ffx_prepare,
        p.ffx_pyramid,
        p.ffx_search,
        p.ffx_filter,
        p.ffx_scale,
        p.ffx_scd_hist,
        p.ffx_scd_div,
    ] {
        kill_pipe(pipe);
        kill_pl(pl);
        kill_dsl(dsl);
    }
    for pipe in [
        p.openfg_color_half,
        p.openfg_cut_score,
        p.openfg_flow_dense,
        p.openfg_ui_mask,
        p.openfg_ui_mask_dilate,
        p.openfg_interpolate,
    ] {
        kill_pipe(pipe);
    }
    kill_pl(p.openfg_pl);
    kill_dsl(p.openfg_dsl);

    kill_pipe(p.sgsr_pipe);
    kill_pl(p.sgsr_pl);
    kill_dsl(p.sgsr_dsl);

    kill_pipe(p.hud_pipe);
    kill_pl(p.hud_pl);
    kill_dsl(p.hud_dsl);
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "constructs all resolution-dependent FFX/SGSR1/HUD images and descriptor sets in one place"
)]
fn create_work_set(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    min_ubo_align: u32,
    sampler: vk::VkSampler,
    pipes: &Pipelines,
    hud_tex_view: vk::VkImageView,
    output_ring: &[OutputRingSlot],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    perf_half_res: bool,
) -> Result<WorkSet, VkError> {
    let plan = FfxPlan::compute(src_w, src_h, perf_half_res);
    let usage = vk::VK_IMAGE_USAGE_STORAGE_BIT
        | vk::VK_IMAGE_USAGE_SAMPLED_BIT
        | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    let src_array = create_optimal_image(
        dev,
        fns,
        mem_props,
        src_w,
        src_h,
        2,
        vk::VK_FORMAT_R8G8B8A8_UNORM,
        usage,
    )?;
    let src_layer_views = [
        create_image_view(
            dev,
            fns,
            src_array.image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_VIEW_TYPE_2D,
            0,
            1,
        )?,
        create_image_view(
            dev,
            fns,
            src_array.image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_VIEW_TYPE_2D,
            1,
            1,
        )?,
    ];
    let dst_array = create_optimal_image(
        dev,
        fns,
        mem_props,
        src_w,
        src_h,
        3,
        vk::VK_FORMAT_R8G8B8A8_UNORM,
        usage,
    )?;
    let dst_layer_views = [
        create_image_view(
            dev,
            fns,
            dst_array.image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_VIEW_TYPE_2D,
            0,
            1,
        )?,
        create_image_view(
            dev,
            fns,
            dst_array.image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_VIEW_TYPE_2D,
            1,
            1,
        )?,
        create_image_view(
            dev,
            fns,
            dst_array.image,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            vk::VK_IMAGE_VIEW_TYPE_2D,
            2,
            1,
        )?,
    ];
    let need_out_stage = output_ring
        .iter()
        .any(|s| !s.direct_storage || s.res.width != dst_w || s.res.height != dst_h);
    let out_stage = if need_out_stage {
        Some(create_optimal_image(
            dev,
            fns,
            mem_props,
            dst_w,
            dst_h,
            1,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            usage,
        )?)
    } else {
        None
    };

    let luma_bank = || -> Result<[ImageRes; 7], VkError> {
        let mut v = Vec::with_capacity(7);
        for level in 0..7 {
            let ext = plan.luma_extents[level];
            v.push(create_optimal_image(
                dev,
                fns,
                mem_props,
                ext.width,
                ext.height,
                1,
                vk::VK_FORMAT_R8_UINT,
                usage,
            )?);
        }
        Ok(v.try_into().expect("exactly 7 luma levels"))
    };
    let luma_pyr = [luma_bank()?, luma_bank()?];

    let flow_bank = || -> Result<[ImageRes; 7], VkError> {
        let mut v = Vec::with_capacity(7);
        for level in 0..7 {
            let ext = plan.flow_extents[level];
            v.push(create_optimal_image(
                dev,
                fns,
                mem_props,
                ext.width,
                ext.height,
                1,
                vk::VK_FORMAT_R16G16_SINT,
                usage,
            )?);
        }
        Ok(v.try_into().expect("exactly 7 flow levels"))
    };
    let flow_a = flow_bank()?;
    let flow_b = flow_bank()?;
    let flow_out = create_optimal_image(
        dev,
        fns,
        mem_props,
        plan.flow_extents[0].width,
        plan.flow_extents[0].height,
        1,
        vk::VK_FORMAT_R16G16_SINT,
        usage,
    )?;
    let dense_flow = create_optimal_image(
        dev,
        fns,
        mem_props,
        src_w,
        src_h,
        1,
        vk::VK_FORMAT_R16G16_SFLOAT,
        usage,
    )?;
    let scd = create_optimal_image(dev, fns, mem_props, 3, 1, 1, vk::VK_FORMAT_R32_UINT, usage)?;
    let scd_histogram = create_optimal_image(
        dev,
        fns,
        mem_props,
        256 * 9,
        1,
        1,
        vk::VK_FORMAT_R32_UINT,
        usage,
    )?;
    let scd_prev_histogram = create_optimal_image(
        dev,
        fns,
        mem_props,
        256 * 9,
        1,
        1,
        vk::VK_FORMAT_R32_SFLOAT,
        usage,
    )?;
    let scd_temp =
        create_optimal_image(dev, fns, mem_props, 3, 1, 1, vk::VK_FORMAT_R32_UINT, usage)?;
    let color_half = if plan.half_color {
        Some(create_optimal_image(
            dev,
            fns,
            mem_props,
            plan.ffx_extent.width,
            plan.ffx_extent.height,
            1,
            vk::VK_FORMAT_R8G8B8A8_UNORM,
            usage,
        )?)
    } else {
        None
    };
    let cut_score =
        create_optimal_image(dev, fns, mem_props, 1, 1, 1, vk::VK_FORMAT_R8_UNORM, usage)?;
    let ui_mask_raw = create_optimal_image(
        dev,
        fns,
        mem_props,
        plan.ui_mask_extent.width,
        plan.ui_mask_extent.height,
        1,
        vk::VK_FORMAT_R8_UNORM,
        usage,
    )?;
    let ui_mask_dilated = create_optimal_image(
        dev,
        fns,
        mem_props,
        plan.ui_mask_extent.width,
        plan.ui_mask_extent.height,
        1,
        vk::VK_FORMAT_R8_UNORM,
        usage,
    )?;
    let dummy_r8 =
        create_optimal_image(dev, fns, mem_props, 1, 1, 1, vk::VK_FORMAT_R8_UNORM, usage)?;
    let dummy_rg16f = create_optimal_image(
        dev,
        fns,
        mem_props,
        1,
        1,
        1,
        vk::VK_FORMAT_R16G16_SFLOAT,
        usage,
    )?;
    let dummy_rgba8 = create_optimal_image(
        dev,
        fns,
        mem_props,
        1,
        1,
        1,
        vk::VK_FORMAT_R8G8B8A8_UNORM,
        usage,
    )?;

    // Build dynamic uniform buffer with FfxCb[0..7] + FfxSpdCb at slot 7.
    let cb_stride = align_up(const_u32_from_usize(size_of::<FfxCb>()), min_ubo_align);
    let cb_size = u64::from(cb_stride) * 8;
    let ffx_cb = create_host_buffer(
        dev,
        fns,
        mem_props,
        cb_size,
        vk::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    )?;
    for level in 0u32..7 {
        let cb = FfxCb {
            input_luma_resolution: [
                i32::try_from(plan.ffx_extent.width).unwrap_or(1),
                i32::try_from(plan.ffx_extent.height).unwrap_or(1),
            ],
            pyramid_level: level,
            pyramid_level_count: plan.active_levels,
            frame_index: 10,
            backbuffer_transfer_function: 0,
            min_max_luminance: [1.0, 1.0],
        };
        // SAFETY: `level * cb_stride + 32 <= cb_size` in newly created host buffer.
        unsafe { write_mapped(&ffx_cb, usize_from_u32(level * cb_stride), cb.as_bytes()) };
    }
    let tiles_x = plan.pyramid_groups[0];
    let tiles_y = plan.pyramid_groups[1];
    let spd = FfxSpdCb {
        mips: 6,
        num_work_groups: tiles_x * tiles_y,
        work_group_offset: [0, 0],
        num_work_groups_pyramid: tiles_x * tiles_y,
        pad: [0; 3],
    };
    // SAFETY: `7 * cb_stride + 32 <= cb_size`.
    unsafe { write_mapped(&ffx_cb, usize_from_u32(7 * cb_stride), spd.as_bytes()) };

    // Allocate descriptor pool large enough for all static + per-output-ring sets.
    let ring_len_u32 = u32::try_from(output_ring.len()).unwrap_or(1);
    let pool_sizes = [
        vk::VkDescriptorPoolSize {
            type_: vk::VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount: 16,
        },
        vk::VkDescriptorPoolSize {
            type_: vk::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount: 160,
        },
        vk::VkDescriptorPoolSize {
            type_: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: 160 + ring_len_u32 * 7,
        },
        vk::VkDescriptorPoolSize {
            type_: vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            descriptorCount: 80,
        },
        vk::VkDescriptorPoolSize {
            type_: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 16 + ring_len_u32 * 5,
        },
    ];
    let dpci = vk::VkDescriptorPoolCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        maxSets: 64 + ring_len_u32 * 6,
        poolSizeCount: const_u32_from_usize(pool_sizes.len()),
        pPoolSizes: pool_sizes.as_ptr(),
    };
    let mut desc_pool: vk::VkDescriptorPool = vk_null();
    let create_dp = fns.create_descriptor_pool.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `dpci` and `pool_sizes` live for this call.
        unsafe { create_dp(dev, &raw const dpci, ptr::null(), &raw mut desc_pool) },
        "vkCreateDescriptorPool",
    )?;

    let alloc_set = |dsl: vk::VkDescriptorSetLayout| -> Result<vk::VkDescriptorSet, VkError> {
        let ai = vk::VkDescriptorSetAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: desc_pool,
            descriptorSetCount: 1,
            pSetLayouts: &raw const dsl,
        };
        let mut set: vk::VkDescriptorSet = vk_null();
        let alloc = fns.allocate_descriptor_sets.ok_or(VkError::NoDevice)?;
        check_vk(
            // SAFETY: `ai` references live `desc_pool` and `dsl`.
            unsafe { alloc(dev, &raw const ai, &raw mut set) },
            "vkAllocateDescriptorSets",
        )?;
        Ok(set)
    };

    // Helper for descriptor updates (each update commits immediately so local infos stay valid).
    let write_img = |set: vk::VkDescriptorSet,
                     binding: u32,
                     ty: vk::VkDescriptorType,
                     samp: vk::VkSampler,
                     view: vk::VkImageView| {
        let info = vk::VkDescriptorImageInfo {
            sampler: samp,
            imageView: view,
            imageLayout: vk::VK_IMAGE_LAYOUT_GENERAL,
        };
        let w = vk::VkWriteDescriptorSet {
            sType: vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: set,
            dstBinding: binding,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: ty,
            pImageInfo: &raw const info,
            pBufferInfo: ptr::null(),
            pTexelBufferView: ptr::null(),
        };
        if let Some(upd) = fns.update_descriptor_sets {
            // SAFETY: `info` and `w` live for the call.
            unsafe { upd(dev, 1, &raw const w, 0, ptr::null()) };
        }
    };
    let write_ubo = |set: vk::VkDescriptorSet, binding: u32| {
        let info = vk::VkDescriptorBufferInfo {
            buffer: ffx_cb.buffer,
            offset: 0,
            range: u64_from_usize(size_of::<FfxCb>()),
        };
        let w = vk::VkWriteDescriptorSet {
            sType: vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: set,
            dstBinding: binding,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: vk::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            pImageInfo: ptr::null(),
            pBufferInfo: &raw const info,
            pTexelBufferView: ptr::null(),
        };
        if let Some(upd) = fns.update_descriptor_sets {
            // SAFETY: `info` and `w` live for the call.
            unsafe { upd(dev, 1, &raw const w, 0, ptr::null()) };
        }
    };

    let s = vk::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    let u = vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

    let mut prepare_sets: [vk::VkDescriptorSet; 2] = [vk_null(); 2];
    let mut pyramid_sets: [vk::VkDescriptorSet; 2] = [vk_null(); 2];
    let mut scd_hist_sets: [vk::VkDescriptorSet; 2] = [vk_null(); 2];
    let mut color_half_sets: [vk::VkDescriptorSet; 2] = [vk_null(); 2];
    for slot in 0..2 {
        let ps = alloc_set(pipes.ffx_prepare.0)?;
        let prep_in = color_half
            .as_ref()
            .map_or(src_layer_views[slot], |c| c.view);
        write_img(ps, 0, s, vk_null(), prep_in);
        write_img(ps, 1, u, vk_null(), luma_pyr[slot][0].view);
        write_ubo(ps, 2);
        prepare_sets[slot] = ps;

        let py = alloc_set(pipes.ffx_pyramid.0)?;
        for (level, img) in luma_pyr[slot].iter().enumerate() {
            write_img(
                py,
                u32::try_from(level).unwrap_or(0),
                u,
                vk_null(),
                img.view,
            );
        }
        write_ubo(py, 7);
        write_ubo(py, 8);
        pyramid_sets[slot] = py;

        let sh = alloc_set(pipes.ffx_scd_hist.0)?;
        write_img(sh, 0, s, vk_null(), luma_pyr[slot][0].view);
        write_img(sh, 1, u, vk_null(), scd_histogram.view);
        write_ubo(sh, 2);
        scd_hist_sets[slot] = sh;

        let chs = alloc_set(pipes.openfg_dsl)?;
        write_openfg_set(
            &write_img,
            chs,
            sampler,
            [
                src_layer_views[slot],
                dummy_r8.view,
                dummy_r8.view,
                dummy_r8.view,
                src_array.view,
            ],
            [
                color_half.as_ref().map_or(dummy_rgba8.view, |c| c.view),
                dummy_r8.view,
                dummy_rg16f.view,
                dst_array.view,
            ],
        );
        color_half_sets[slot] = chs;
    }

    let scd_div_set = alloc_set(pipes.ffx_scd_div.0)?;
    write_img(scd_div_set, 0, u, vk_null(), scd_histogram.view);
    write_img(scd_div_set, 1, u, vk_null(), scd_prev_histogram.view);
    write_img(scd_div_set, 2, u, vk_null(), scd_temp.view);
    write_img(scd_div_set, 3, u, vk_null(), scd.view);
    write_ubo(scd_div_set, 4);

    let search_img = |level: usize| -> vk::VkImageView {
        if (level & 1) != 0 {
            flow_b[level].view
        } else {
            flow_a[level].view
        }
    };
    let filter_img = |level: usize| -> vk::VkImageView {
        if (level & 1) != 0 {
            flow_a[level].view
        } else {
            flow_b[level].view
        }
    };

    let mut search_sets: [[vk::VkDescriptorSet; 7]; 2] = [[vk_null(); 7]; 2];
    let mut filter_sets: [vk::VkDescriptorSet; 7] = [vk_null(); 7];
    let mut scale_sets: [[vk::VkDescriptorSet; 6]; 2] = [[vk_null(); 6]; 2];

    for level in 0..7 {
        let fs = alloc_set(pipes.ffx_filter.0)?;
        write_img(fs, 0, s, vk_null(), search_img(level));
        write_img(
            fs,
            1,
            u,
            vk_null(),
            if level == 0 {
                flow_out.view
            } else {
                filter_img(level)
            },
        );
        write_ubo(fs, 2);
        filter_sets[level] = fs;

        for cur_slot in 0..2 {
            let prev_slot = 1 - cur_slot;
            let ss = alloc_set(pipes.ffx_search.0)?;
            write_img(ss, 0, s, vk_null(), luma_pyr[cur_slot][level].view);
            write_img(ss, 1, s, vk_null(), luma_pyr[prev_slot][level].view);
            write_img(ss, 2, u, vk_null(), search_img(level));
            write_img(ss, 3, u, vk_null(), scd.view);
            write_ubo(ss, 4);
            search_sets[cur_slot][level] = ss;

            if level >= 1 {
                let sc = alloc_set(pipes.ffx_scale.0)?;
                write_img(sc, 0, s, vk_null(), luma_pyr[cur_slot][level].view);
                write_img(sc, 1, s, vk_null(), luma_pyr[prev_slot][level].view);
                write_img(sc, 2, s, vk_null(), filter_img(level));
                write_img(sc, 3, u, vk_null(), search_img(level - 1));
                write_img(sc, 4, u, vk_null(), scd.view);
                write_ubo(sc, 5);
                scale_sets[cur_slot][level - 1] = sc;
            }
        }
    }

    let cut_score_set = alloc_set(pipes.openfg_dsl)?;
    write_openfg_set(
        &write_img,
        cut_score_set,
        sampler,
        [
            scd.view,
            dummy_r8.view,
            dummy_r8.view,
            dummy_r8.view,
            src_array.view,
        ],
        [
            cut_score.view,
            dummy_r8.view,
            dummy_rg16f.view,
            dst_array.view,
        ],
    );

    let flow_dense_set = alloc_set(pipes.openfg_dsl)?;
    write_openfg_set(
        &write_img,
        flow_dense_set,
        sampler,
        [
            flow_out.view,
            dummy_r8.view,
            dummy_r8.view,
            dummy_r8.view,
            src_array.view,
        ],
        [
            dense_flow.view,
            dummy_r8.view,
            dummy_rg16f.view,
            dst_array.view,
        ],
    );

    let ui_mask_set = alloc_set(pipes.openfg_dsl)?;
    write_openfg_set(
        &write_img,
        ui_mask_set,
        sampler,
        [
            dummy_r8.view,
            dummy_r8.view,
            dummy_r8.view,
            dummy_r8.view,
            src_array.view,
        ],
        [
            ui_mask_raw.view,
            dummy_r8.view,
            dummy_rg16f.view,
            dst_array.view,
        ],
    );

    let ui_mask_dilate_set = alloc_set(pipes.openfg_dsl)?;
    write_openfg_set(
        &write_img,
        ui_mask_dilate_set,
        sampler,
        [
            ui_mask_raw.view,
            dummy_r8.view,
            dummy_r8.view,
            dummy_r8.view,
            src_array.view,
        ],
        [
            ui_mask_dilated.view,
            dummy_r8.view,
            dummy_rg16f.view,
            dst_array.view,
        ],
    );

    let interp_set = alloc_set(pipes.openfg_dsl)?;
    write_openfg_set(
        &write_img,
        interp_set,
        sampler,
        [
            ui_mask_dilated.view,
            cut_score.view,
            dense_flow.view,
            dummy_r8.view,
            src_array.view,
        ],
        [
            dummy_r8.view,
            dummy_r8.view,
            dummy_rg16f.view,
            dst_array.view,
        ],
    );

    let mut sgsr_src_sets = Vec::with_capacity(output_ring.len());
    let mut sgsr_dst_sets = Vec::with_capacity(output_ring.len());
    let mut hud_sets = Vec::with_capacity(output_ring.len());
    for slot in output_ring {
        let target_view =
            if slot.direct_storage && slot.res.width == dst_w && slot.res.height == dst_h {
                slot.res.view
            } else {
                out_stage
                    .as_ref()
                    .expect("out_stage created for non-direct output slot")
                    .view
            };

        let mut src_pair: [vk::VkDescriptorSet; 2] = [vk_null(); 2];
        for (i, out) in src_pair.iter_mut().enumerate() {
            let set = alloc_set(pipes.sgsr_dsl)?;
            write_img(
                set,
                0,
                vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                sampler,
                src_layer_views[i],
            );
            write_img(set, 1, u, vk_null(), target_view);
            *out = set;
        }
        sgsr_src_sets.push(src_pair);

        let mut dst_triple: [vk::VkDescriptorSet; 3] = [vk_null(); 3];
        for (i, out) in dst_triple.iter_mut().enumerate() {
            let set = alloc_set(pipes.sgsr_dsl)?;
            write_img(
                set,
                0,
                vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                sampler,
                dst_layer_views[i],
            );
            write_img(set, 1, u, vk_null(), target_view);
            *out = set;
        }
        sgsr_dst_sets.push(dst_triple);

        let hud_set = alloc_set(pipes.hud_dsl)?;
        write_img(hud_set, 0, u, vk_null(), hud_tex_view);
        write_img(hud_set, 1, u, vk_null(), target_view);
        hud_sets.push(hud_set);
    }

    Ok(WorkSet {
        src_w,
        src_h,
        dst_w,
        dst_h,
        plan,
        cb_stride,
        ffx_initialized: false,
        history_valid: false,
        prev_slot: 0,
        src_array,
        src_layer_views,
        dst_array,
        dst_layer_views,
        out_stage,
        luma_pyr,
        flow_a,
        flow_b,
        flow_out,
        dense_flow,
        scd,
        scd_histogram,
        scd_prev_histogram,
        scd_temp,
        color_half,
        cut_score,
        ui_mask_raw,
        ui_mask_dilated,
        dummy_r8,
        dummy_rg16f,
        dummy_rgba8,
        ffx_cb,
        desc_pool,
        prepare_sets,
        pyramid_sets,
        scd_hist_sets,
        scd_div_set,
        search_sets,
        filter_sets,
        scale_sets,
        color_half_sets,
        cut_score_set,
        flow_dense_set,
        ui_mask_set,
        ui_mask_dilate_set,
        interp_set,
        sgsr_src_sets,
        sgsr_dst_sets,
        hud_sets,
    })
}

fn write_openfg_set(
    write_img: &impl Fn(vk::VkDescriptorSet, u32, vk::VkDescriptorType, vk::VkSampler, vk::VkImageView),
    set: vk::VkDescriptorSet,
    lin_sampler: vk::VkSampler,
    tex_views: [vk::VkImageView; 5],
    storage: [vk::VkImageView; 4],
) {
    write_img(
        set,
        0,
        vk::VK_DESCRIPTOR_TYPE_SAMPLER,
        lin_sampler,
        vk_null(),
    );
    for (i, &view) in tex_views.iter().enumerate() {
        write_img(
            set,
            1 + u32::try_from(i).unwrap_or(0),
            vk::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            vk_null(),
            view,
        );
    }
    for (i, &view) in storage.iter().enumerate() {
        write_img(
            set,
            8 + u32::try_from(i).unwrap_or(0),
            vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            vk_null(),
            view,
        );
    }
}

fn destroy_work_set(dev: vk::VkDevice, fns: &DeviceFns, ws: &mut WorkSet) {
    if !ws.desc_pool.is_vk_null()
        && let Some(f) = fns.destroy_descriptor_pool
    {
        // SAFETY: `desc_pool` belongs to `dev` and is idle.
        unsafe { f(dev, ws.desc_pool, ptr::null()) };
        ws.desc_pool = vk_null();
    }
    for view in ws
        .src_layer_views
        .iter_mut()
        .chain(ws.dst_layer_views.iter_mut())
    {
        if !view.is_vk_null()
            && let Some(f) = fns.destroy_image_view
        {
            // SAFETY: view belongs to `dev`.
            unsafe { f(dev, *view, ptr::null()) };
            *view = vk_null();
        }
    }
    ws.src_array.destroy(dev, fns);
    ws.dst_array.destroy(dev, fns);
    if let Some(stage) = &mut ws.out_stage {
        stage.destroy(dev, fns);
    }
    for bank in &mut ws.luma_pyr {
        for img in bank {
            img.destroy(dev, fns);
        }
    }
    for img in &mut ws.flow_a {
        img.destroy(dev, fns);
    }
    for img in &mut ws.flow_b {
        img.destroy(dev, fns);
    }
    ws.flow_out.destroy(dev, fns);
    ws.dense_flow.destroy(dev, fns);
    ws.scd.destroy(dev, fns);
    ws.scd_histogram.destroy(dev, fns);
    ws.scd_prev_histogram.destroy(dev, fns);
    ws.scd_temp.destroy(dev, fns);
    if let Some(ch) = &mut ws.color_half {
        ch.destroy(dev, fns);
    }
    ws.cut_score.destroy(dev, fns);
    ws.ui_mask_raw.destroy(dev, fns);
    ws.ui_mask_dilated.destroy(dev, fns);
    ws.dummy_r8.destroy(dev, fns);
    ws.dummy_rg16f.destroy(dev, fns);
    ws.dummy_rgba8.destroy(dev, fns);
    ws.ffx_cb.destroy(dev, fns);
}

fn create_submit_slot(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    cmd_pool: vk::VkCommandPool,
    has_sync_fd: bool,
) -> Result<SubmitSlot, VkError> {
    let cbai = vk::VkCommandBufferAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: cmd_pool,
        level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cmd: vk::VkCommandBuffer = ptr::null_mut();
    let alloc_cb = fns.allocate_command_buffers.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `cbai` references live `cmd_pool`.
        unsafe { alloc_cb(dev, &raw const cbai, &raw mut cmd) },
        "vkAllocateCommandBuffers",
    )?;

    let fci = vk::VkFenceCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut fence: vk::VkFence = vk_null();
    let create_f = fns.create_fence.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `fci` is valid.
        unsafe { create_f(dev, &raw const fci, ptr::null(), &raw mut fence) },
        "vkCreateFence",
    )?;

    let wait_sem = create_semaphore(dev, fns, false)?;
    let release_sems = [
        create_semaphore(dev, fns, has_sync_fd)?,
        create_semaphore(dev, fns, has_sync_fd)?,
        create_semaphore(dev, fns, has_sync_fd)?,
        create_semaphore(dev, fns, has_sync_fd)?,
    ];

    let qpci = vk::VkQueryPoolCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queryType: vk::VK_QUERY_TYPE_TIMESTAMP,
        queryCount: 4,
        pipelineStatistics: 0,
    };
    let mut query_pool: vk::VkQueryPool = vk_null();
    let create_qp = fns.create_query_pool.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `qpci` is valid.
        unsafe { create_qp(dev, &raw const qpci, ptr::null(), &raw mut query_pool) },
        "vkCreateQueryPool",
    )?;

    let cut_readback =
        create_host_buffer(dev, fns, mem_props, 4, vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT)?;

    Ok(SubmitSlot {
        cmd,
        fence,
        in_flight: false,
        had_flow: false,
        had_upscale: false,
        wait_sem,
        release_sems,
        query_pool,
        cut_readback,
    })
}

fn physical_device_rank(vendor_id: u32, device_type: vk::VkPhysicalDeviceType) -> u8 {
    let is_nv = vendor_id == NVIDIA_VENDOR_ID;
    let is_discrete = device_type == vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    match (is_nv, is_discrete) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => 3,
    }
}

fn select_physical_device_index(candidates: &[(u32, vk::VkPhysicalDeviceType)]) -> Option<usize> {
    candidates
        .iter()
        .enumerate()
        .min_by_key(|&(_, &(vendor, dev_type))| physical_device_rank(vendor, dev_type))
        .map(|(idx, _)| idx)
}

fn validate_subgroup_capabilities(
    supported_stages: u32,
    supported_operations: u32,
) -> Result<(), VkError> {
    let has_compute = (supported_stages & vk::VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    let req_ops = vk::VK_SUBGROUP_FEATURE_QUAD_BIT | vk::VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    let has_ops = (supported_operations & req_ops) == req_ops;
    if has_compute && has_ops {
        Ok(())
    } else {
        Err(VkError::UnsupportedSubgroups {
            supported_stages,
            supported_operations,
        })
    }
}

fn zeroed_phys_props() -> vk::VkPhysicalDeviceProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid prior to driver write.
    unsafe { core::mem::zeroed() }
}

fn zeroed_phys_features() -> vk::VkPhysicalDeviceFeatures {
    // SAFETY: Vulkan C struct of `VkBool32` fields where all-zeroes is `VK_FALSE`.
    unsafe { core::mem::zeroed() }
}

fn zeroed_ext_prop() -> vk::VkExtensionProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid prior to driver write.
    unsafe { core::mem::zeroed() }
}

fn zeroed_qf_props() -> vk::VkQueueFamilyProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid prior to driver write.
    unsafe { core::mem::zeroed() }
}

fn zeroed_mem_props() -> vk::VkPhysicalDeviceMemoryProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid prior to driver write.
    unsafe { core::mem::zeroed() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_device_selection_prefers_discrete_nvidia_then_nvidia_then_discrete() {
        let intel_igpu = (0x8086, vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        let amd_dgpu = (0x1002, vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        let nv_virt = (NVIDIA_VENDOR_ID, vk::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
        let nv_dgpu = (NVIDIA_VENDOR_ID, vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);

        assert_eq!(select_physical_device_index(&[]), None);
        // Optimus: Intel iGPU + discrete NVIDIA -> discrete NVIDIA.
        assert_eq!(
            select_physical_device_index(&[intel_igpu, nv_dgpu]),
            Some(1)
        );
        // Virtual/integrated NVIDIA + discrete NVIDIA -> discrete NVIDIA.
        assert_eq!(select_physical_device_index(&[nv_virt, nv_dgpu]), Some(1));
        // Virtual NVIDIA vs AMD discrete -> NVIDIA wins.
        assert_eq!(select_physical_device_index(&[amd_dgpu, nv_virt]), Some(1));
        // No NVIDIA: Intel iGPU + AMD discrete -> discrete GPU wins.
        assert_eq!(
            select_physical_device_index(&[intel_igpu, amd_dgpu]),
            Some(1)
        );
        // Equal rank: preserves first device.
        assert_eq!(
            select_physical_device_index(&[
                intel_igpu,
                (0x1002, vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            ]),
            Some(0)
        );
    }

    #[test]
    fn subgroup_validation_requires_compute_stage_and_quad_arithmetic_ops() {
        let ok_ops = vk::VK_SUBGROUP_FEATURE_BASIC_BIT
            | vk::VK_SUBGROUP_FEATURE_QUAD_BIT
            | vk::VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        assert!(validate_subgroup_capabilities(vk::VK_SHADER_STAGE_COMPUTE_BIT, ok_ops).is_ok());

        // Missing compute stage.
        assert!(matches!(
            validate_subgroup_capabilities(vk::VK_SHADER_STAGE_FRAGMENT_BIT, ok_ops),
            Err(VkError::UnsupportedSubgroups { .. })
        ));
        // Missing quad op.
        assert!(matches!(
            validate_subgroup_capabilities(
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                vk::VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            ),
            Err(VkError::UnsupportedSubgroups { .. })
        ));
        // Missing arithmetic op.
        assert!(matches!(
            validate_subgroup_capabilities(
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                vk::VK_SUBGROUP_FEATURE_QUAD_BIT
            ),
            Err(VkError::UnsupportedSubgroups { .. })
        ));
    }
}
