// SPDX-License-Identifier: MIT
//! Windowless NVIDIA Smooth Motion engine driving `/usr/lib/libnvidia-present.so` over the
//! `vk_shim` virtual swapchain, with zero-copy `dma-buf` import and optional BSD-3-Clause SGSR 1
//! compute upscaling.

#![cfg(not(target_os = "android"))]

use std::{
    collections::HashMap,
    ffi::{CStr, c_void},
    os::fd::{AsRawFd as _, FromRawFd, IntoRawFd, OwnedFd},
    path::Path,
    ptr,
    time::{Duration, Instant},
};

use framegen_logic::{
    config::{BypassReason, FrameAction, UpscaleMode},
    ipc::{WireDmabufMeta, WireProcessReq},
};
use framegen_sys::{self as vk, VkHandle as _, vk_null};
use nv_framegen::{
    os::{OsError, SharedLib, dup_fd_cloexec, ptr_to_fn},
    shaders,
};
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};
use thiserror::Error;
use zerocopy::IntoBytes as _;

use crate::vk_shim::{
    self, OutputRingTarget, VK_LAYER_LINK_INFO, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO, VkLayerDeviceCreateInfo, VkLayerDeviceLink,
    VkLayerInstanceCreateInfo, VkLayerInstanceLink, shim_surface_handle,
};

const NVIDIA_VENDOR_ID: u32 = 0x10de;
const MAX_CACHED_INPUTS: usize = 32;
const PRESENT_CAPTURE_TIMEOUT: Duration = Duration::from_secs(2);
const FENCE_WAIT_NS: u64 = 2_000_000_000;

/// Errors returned by the Smooth Motion engine.
#[derive(Debug, Error)]
pub(crate) enum SmError {
    /// Failed to load `libGLX_nvidia.so.0` or `libnvidia-present.so`.
    #[error("OS/library error: {0}")]
    Os(#[from] OsError),
    /// Vulkan call returned an error code.
    #[error("{op} failed with VkResult({code})")]
    Vk {
        /// Vulkan operation name.
        op: &'static str,
        /// Raw `VkResult`.
        code: i32,
    },
    /// Required Vulkan function pointer missing.
    #[error("missing Vulkan symbol {0}")]
    MissingSym(&'static str),
    /// No NVIDIA GPU found or Smooth Motion unavailable.
    #[error("NVIDIA GPU or Smooth Motion unavailable")]
    Unavailable,
    /// Unsupported DRM pixel format.
    #[error("unsupported DRM format 0x{0:08x}")]
    UnsupportedFormat(u32),
    /// Output ring not registered.
    #[error("output ring not registered")]
    NoRing,
    /// Timed out waiting for `libnvidia-present.so` to present onto the shim swapchain.
    #[error("timed out waiting for Smooth Motion present")]
    PresentTimeout,
}

fn check_vk(res: vk::VkResult, op: &'static str) -> Result<(), SmError> {
    if res == vk::VK_SUCCESS || res == vk::VK_SUBOPTIMAL_KHR {
        Ok(())
    } else {
        Err(SmError::Vk { op, code: res })
    }
}

fn drm_to_vk_format(drm_format: u32) -> Result<vk::VkFormat, SmError> {
    match drm_format {
        vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888 | vk::FRAMEGEN_SYS_DRM_FORMAT_XBGR8888 => {
            Ok(vk::VK_FORMAT_R8G8B8A8_UNORM)
        }
        vk::FRAMEGEN_SYS_DRM_FORMAT_ARGB8888 | vk::FRAMEGEN_SYS_DRM_FORMAT_XRGB8888 => {
            Ok(vk::VK_FORMAT_B8G8R8A8_UNORM)
        }
        other => Err(SmError::UnsupportedFormat(other)),
    }
}

/// Check if `libnvidia-present.so` exists on disk without initializing Vulkan/CUDA.
pub(crate) fn probe_nvpresent_library_exists() -> bool {
    [
        "/usr/lib/libnvidia-present.so",
        "/usr/lib64/libnvidia-present.so",
        "/usr/lib/x86_64-linux-gnu/libnvidia-present.so",
    ]
    .iter()
    .any(|p| Path::new(p).exists())
}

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

struct DmabufImg {
    image: vk::VkImage,
    memory: vk::VkDeviceMemory,
    format: vk::VkFormat,
    width: u32,
    height: u32,
    last_seq: u64,
}

struct SgsrStage {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    in_img: vk::VkImage,
    in_mem: vk::VkDeviceMemory,
    in_view: vk::VkImageView,
    out_img: vk::VkImage,
    out_mem: vk::VkDeviceMemory,
    out_view: vk::VkImageView,
    desc_pool: vk::VkDescriptorPool,
    desc_set: vk::VkDescriptorSet,
}

/// Output of one `SmoothMotionEngine::process_frame` call.
pub(crate) struct SmFrameOut {
    pub(crate) action: u32,
    pub(crate) gen_count: u32,
    pub(crate) gen_slot: u32,
    pub(crate) gen_fence: Option<OwnedFd>,
    pub(crate) real_slot: u32,
    pub(crate) real_fence: Option<OwnedFd>,
    pub(crate) bypass_reason: u32,
    pub(crate) flow_gpu_us: f32,
    pub(crate) upscale_gpu_us: f32,
}

/// Device-level dispatch table resolved through `libnvidia-present.so` (`vk_nvpGetDeviceProcAddr`).
#[derive(Clone, Copy)]
struct NvpDeviceFns {
    destroy_device: vk::PFN_vkDestroyDevice,
    get_device_queue: vk::PFN_vkGetDeviceQueue,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    queue_submit: vk::PFN_vkQueueSubmit,
    create_swapchain: vk::PFN_vkCreateSwapchainKHR,
    destroy_swapchain: vk::PFN_vkDestroySwapchainKHR,
    get_swapchain_images: vk::PFN_vkGetSwapchainImagesKHR,
    acquire_next_image: vk::PFN_vkAcquireNextImageKHR,
    queue_present: vk::PFN_vkQueuePresentKHR,
    create_image: vk::PFN_vkCreateImage,
    destroy_image: vk::PFN_vkDestroyImage,
    create_image_view: vk::PFN_vkCreateImageView,
    destroy_image_view: vk::PFN_vkDestroyImageView,
    create_sampler: vk::PFN_vkCreateSampler,
    destroy_sampler: vk::PFN_vkDestroySampler,
    get_image_mem_req: vk::PFN_vkGetImageMemoryRequirements,
    allocate_memory: vk::PFN_vkAllocateMemory,
    free_memory: vk::PFN_vkFreeMemory,
    bind_image_memory: vk::PFN_vkBindImageMemory,
    get_mem_fd_props: vk::PFN_vkGetMemoryFdPropertiesKHR,
    create_cmd_pool: vk::PFN_vkCreateCommandPool,
    destroy_cmd_pool: vk::PFN_vkDestroyCommandPool,
    alloc_cmd_bufs: vk::PFN_vkAllocateCommandBuffers,
    reset_cmd_buf: vk::PFN_vkResetCommandBuffer,
    begin_cmd_buf: vk::PFN_vkBeginCommandBuffer,
    end_cmd_buf: vk::PFN_vkEndCommandBuffer,
    cmd_barrier: vk::PFN_vkCmdPipelineBarrier,
    cmd_copy: vk::PFN_vkCmdCopyImage,
    cmd_blit: vk::PFN_vkCmdBlitImage,
    cmd_bind_pipe: vk::PFN_vkCmdBindPipeline,
    cmd_bind_desc: vk::PFN_vkCmdBindDescriptorSets,
    cmd_push: vk::PFN_vkCmdPushConstants,
    cmd_dispatch: vk::PFN_vkCmdDispatch,
    create_fence: vk::PFN_vkCreateFence,
    destroy_fence: vk::PFN_vkDestroyFence,
    wait_fences: vk::PFN_vkWaitForFences,
    reset_fences: vk::PFN_vkResetFences,
    create_sem: vk::PFN_vkCreateSemaphore,
    destroy_sem: vk::PFN_vkDestroySemaphore,
    import_sem_fd: vk::PFN_vkImportSemaphoreFdKHR,
    create_shader: vk::PFN_vkCreateShaderModule,
    destroy_shader: vk::PFN_vkDestroyShaderModule,
    create_dsl: vk::PFN_vkCreateDescriptorSetLayout,
    destroy_dsl: vk::PFN_vkDestroyDescriptorSetLayout,
    create_dp: vk::PFN_vkCreateDescriptorPool,
    destroy_dp: vk::PFN_vkDestroyDescriptorPool,
    alloc_ds: vk::PFN_vkAllocateDescriptorSets,
    update_ds: vk::PFN_vkUpdateDescriptorSets,
    create_pl: vk::PFN_vkCreatePipelineLayout,
    destroy_pl: vk::PFN_vkDestroyPipelineLayout,
    create_compute_pipes: vk::PFN_vkCreateComputePipelines,
    destroy_pipe: vk::PFN_vkDestroyPipeline,
}

/// Complete windowless Smooth Motion Vulkan + `NvPresent` session.
pub(crate) struct SmoothMotionEngine {
    _icd_lib: SharedLib,
    _nvp_lib: SharedLib,
    instance: vk::VkInstance,
    destroy_instance: vk::PFN_vkDestroyInstance,
    device: vk::VkDevice,
    fns: NvpDeviceFns,
    mem_props: vk::VkPhysicalDeviceMemoryProperties,
    /// Queue 0 (app/nvp queue); never touched by shim callbacks (which own Queue 1).
    app_queue: vk::VkQueue,
    cmd_pool: vk::VkCommandPool,
    app_cmd: vk::VkCommandBuffer,
    app_fence: vk::VkFence,
    acq_sem: vk::VkSemaphore,
    render_done_sem: vk::VkSemaphore,
    ext_wait_sem: vk::VkSemaphore,

    sampler: vk::VkSampler,
    sgsr_dsl: vk::VkDescriptorSetLayout,
    sgsr_pl: vk::VkPipelineLayout,
    sgsr_pipe: vk::VkPipeline,
    sgsr_stage: Option<SgsrStage>,

    nvp_swapchain: vk::VkSwapchainKHR,
    proxy_images: Vec<vk::VkImage>,
    sc_w: u32,
    sc_h: u32,
    present_id: u64,

    output_ring: Vec<DmabufImg>,
    input_cache: HashMap<u64, DmabufImg>,
    input_seq: u64,
}

impl SmoothMotionEngine {
    /// Lazily initialize NVIDIA Vulkan ICD + `libnvidia-present.so` + shim layer.
    #[expect(
        clippy::too_many_lines,
        reason = "sequential NVIDIA ICD + libnvidia-present.so layer chain and Queue 0/1 setup"
    )]
    pub(crate) fn new() -> Result<Self, SmError> {
        let icd_lib = SharedLib::open("libGLX_nvidia.so.0")
            .or_else(|_| SharedLib::open("/usr/lib/libGLX_nvidia.so.0"))?;
        // SAFETY: `vk_icdGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
        let real_gipa: vk::PFN_vkGetInstanceProcAddr =
            match unsafe { icd_lib.sym_fn(c"vk_icdGetInstanceProcAddr") } {
                Ok(f) => f,
                // SAFETY: `vkGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
                Err(_) => unsafe { icd_lib.sym_fn(c"vkGetInstanceProcAddr")? },
            };
        vk_shim::init_real_gipa(real_gipa);

        let nvp_lib = SharedLib::open("libnvidia-present.so")
            .or_else(|_| SharedLib::open("/usr/lib/libnvidia-present.so"))
            .or_else(|_| SharedLib::open("/usr/lib64/libnvidia-present.so"))?;
        // SAFETY: `vk_nvpGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
        let nvp_inst_proc: vk::PFN_vkGetInstanceProcAddr =
            unsafe { nvp_lib.sym_fn(c"vk_nvpGetInstanceProcAddr")? };
        // SAFETY: `vk_nvpGetDeviceProcAddr` matches `PFN_vkGetDeviceProcAddr`.
        let nvp_dev_proc: vk::PFN_vkGetDeviceProcAddr =
            unsafe { nvp_lib.sym_fn(c"vk_nvpGetDeviceProcAddr")? };

        let inst_proc_fn = nvp_inst_proc.ok_or(SmError::MissingSym("vk_nvpGetInstanceProcAddr"))?;
        let dev_proc_fn = nvp_dev_proc.ok_or(SmError::MissingSym("vk_nvpGetDeviceProcAddr"))?;

        let load_inst =
            |inst: vk::VkInstance, name: &'static CStr| -> Result<*const c_void, SmError> {
                // SAFETY: `inst_proc_fn` is `vk_nvpGetInstanceProcAddr`.
                let f = unsafe { inst_proc_fn(inst, name.as_ptr()) }
                    .ok_or_else(|| SmError::MissingSym(name.to_str().unwrap_or("vkInstFn")))?;
                #[expect(
                    clippy::as_conversions,
                    reason = "PFN_vkVoidFunction -> *const c_void for ptr_to_fn"
                )]
                let p = f as *const c_void;
                Ok(p)
            };

        // 1. Create VkInstance through `libnvidia-present.so` with `VkLayerInstanceLink` -> our shim.
        let mut link_tail = VkLayerInstanceLink {
            p_next: ptr::null_mut(),
            pfn_next_gipa: Some(vk_shim::shim_vk_get_instance_proc_addr),
            pfn_next_gpdpa: ptr::null(),
        };
        let mut link_head = VkLayerInstanceLink {
            p_next: &raw mut link_tail,
            pfn_next_gipa: Some(vk_shim::shim_vk_get_instance_proc_addr),
            pfn_next_gpdpa: ptr::null(),
        };
        let layer_ici = VkLayerInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            function: VK_LAYER_LINK_INFO,
            p_layer_info: &raw mut link_head,
        };
        let app_info = vk::VkApplicationInfo {
            sType: vk::VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"nvpresent-daemon".as_ptr(),
            applicationVersion: 1,
            pEngineName: c"nvpresent-daemon".as_ptr(),
            engineVersion: 1,
            apiVersion: vk::FRAMEGEN_SYS_VK_API_VERSION_1_3,
        };
        let inst_exts = [c"VK_KHR_surface".as_ptr()];
        let ici = vk::VkInstanceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::from_ref(&layer_ici).cast::<c_void>(),
            flags: 0,
            pApplicationInfo: &raw const app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: const_u32_from_usize(inst_exts.len()),
            ppEnabledExtensionNames: inst_exts.as_ptr(),
        };
        // SAFETY: `vkCreateInstance` matches `PFN_vkCreateInstance`.
        let create_inst: vk::PFN_vkCreateInstance =
            unsafe { ptr_to_fn(load_inst(ptr::null_mut(), c"vkCreateInstance")?) };
        let mut instance: vk::VkInstance = ptr::null_mut();
        check_vk(
            // SAFETY: `ici` and its `VkLayerInstanceCreateInfo` live for this call.
            unsafe {
                create_inst.ok_or(SmError::Unavailable)?(
                    &raw const ici,
                    ptr::null(),
                    &raw mut instance,
                )
            },
            "nvp.vkCreateInstance",
        )?;

        // SAFETY: matches `PFN_vkDestroyInstance`.
        let destroy_instance: vk::PFN_vkDestroyInstance =
            unsafe { ptr_to_fn(load_inst(instance, c"vkDestroyInstance")?) };
        // SAFETY: matches `PFN_vkEnumeratePhysicalDevices`.
        let enum_phys: vk::PFN_vkEnumeratePhysicalDevices =
            unsafe { ptr_to_fn(load_inst(instance, c"vkEnumeratePhysicalDevices")?) };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceProperties`.
        let get_props: vk::PFN_vkGetPhysicalDeviceProperties =
            unsafe { ptr_to_fn(load_inst(instance, c"vkGetPhysicalDeviceProperties")?) };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceQueueFamilyProperties`.
        let get_qfs: vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties = unsafe {
            ptr_to_fn(load_inst(
                instance,
                c"vkGetPhysicalDeviceQueueFamilyProperties",
            )?)
        };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceMemoryProperties`.
        let get_mp: vk::PFN_vkGetPhysicalDeviceMemoryProperties =
            unsafe { ptr_to_fn(load_inst(instance, c"vkGetPhysicalDeviceMemoryProperties")?) };
        // SAFETY: matches `PFN_vkCreateDevice`.
        let create_dev: vk::PFN_vkCreateDevice =
            unsafe { ptr_to_fn(load_inst(instance, c"vkCreateDevice")?) };

        let mut phys_count = 0u32;
        check_vk(
            // SAFETY: querying physical device count.
            unsafe {
                enum_phys.ok_or(SmError::Unavailable)?(
                    instance,
                    &raw mut phys_count,
                    ptr::null_mut(),
                )
            },
            "vkEnumeratePhysicalDevices(count)",
        )?;
        let mut phys_list = vec![ptr::null_mut(); usize_from_u32(phys_count)];
        check_vk(
            // SAFETY: `phys_list` has length `phys_count`.
            unsafe {
                enum_phys.ok_or(SmError::Unavailable)?(
                    instance,
                    &raw mut phys_count,
                    phys_list.as_mut_ptr(),
                )
            },
            "vkEnumeratePhysicalDevices",
        )?;

        let mut chosen_phys = ptr::null_mut();
        let mut best_rank: Option<u8> = None;
        for &d in &phys_list {
            // SAFETY: `VkPhysicalDeviceProperties` is a plain C struct.
            let mut props: vk::VkPhysicalDeviceProperties = unsafe { core::mem::zeroed() };
            // SAFETY: `d` is valid.
            unsafe { get_props.ok_or(SmError::Unavailable)?(d, &raw mut props) };
            // SAFETY: `deviceName` is a NUL-terminated fixed-size C char buffer from Vulkan.
            let name = unsafe { CStr::from_ptr(props.deviceName.as_ptr()) }.to_string_lossy();
            if let Some(rank) = smooth_motion_gpu_rank(props.vendorID, props.deviceType, &name)
                && best_rank.is_none_or(|cur| rank < cur)
            {
                chosen_phys = d;
                best_rank = Some(rank);
            }
        }
        let phys = chosen_phys;
        if phys.is_null() {
            return Err(SmError::Unavailable);
        }

        let mut qf_count = 0u32;
        // SAFETY: querying queue family count.
        unsafe { get_qfs.ok_or(SmError::Unavailable)?(phys, &raw mut qf_count, ptr::null_mut()) };
        // SAFETY: `VkQueueFamilyProperties` is a plain C struct.
        let zero_qf: vk::VkQueueFamilyProperties = unsafe { core::mem::zeroed() };
        let mut qfs = vec![zero_qf; usize_from_u32(qf_count)];
        // SAFETY: `qfs` has length `qf_count`.
        unsafe { get_qfs.ok_or(SmError::Unavailable)?(phys, &raw mut qf_count, qfs.as_mut_ptr()) };

        let req_flags = vk::VK_QUEUE_GRAPHICS_BIT | vk::VK_QUEUE_COMPUTE_BIT;
        let qfam_idx = qfs
            .iter()
            .position(|q| (q.queueFlags & req_flags) == req_flags && q.queueCount >= 2)
            .ok_or(SmError::Unavailable)?;
        let gfx_qfam = u32::try_from(qfam_idx).map_err(|_err| SmError::Unavailable)?;

        // SAFETY: `VkPhysicalDeviceMemoryProperties` is a plain C struct.
        let mut mem_props: vk::VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
        // SAFETY: querying physical device memory properties.
        unsafe { get_mp.ok_or(SmError::Unavailable)?(phys, &raw mut mem_props) };
        vk_shim::set_phys_info(phys, gfx_qfam, &mem_props);

        // 2. Create VkDevice through `libnvidia-present.so` with `VkLayerDeviceLink` -> our shim.
        // Request 2 graphics queues: Queue 0 for app/nvp, Queue 1 exclusively for shim callbacks.
        let mut dev_link_last = VkLayerDeviceLink {
            p_next: ptr::null_mut(),
            pfn_next_gipa: Some(vk_shim::shim_vk_get_instance_proc_addr),
            pfn_next_gdpa: Some(vk_shim::shim_vk_get_device_proc_addr),
        };
        let mut dev_link_first = VkLayerDeviceLink {
            p_next: &raw mut dev_link_last,
            pfn_next_gipa: Some(vk_shim::shim_vk_get_instance_proc_addr),
            pfn_next_gdpa: Some(vk_shim::shim_vk_get_device_proc_addr),
        };
        let mut feat_vk12 = vk::VkPhysicalDeviceVulkan12Features {
            sType: vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            pNext: ptr::null_mut(),
            // SAFETY: remaining feature booleans default to 0 (VK_FALSE).
            ..unsafe { core::mem::zeroed() }
        };
        feat_vk12.timelineSemaphore = vk::VK_TRUE;
        feat_vk12.bufferDeviceAddress = vk::VK_TRUE;

        let mut feat_pid = vk::VkPhysicalDevicePresentIdFeaturesKHR {
            sType: vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
            pNext: ptr::from_mut(&mut feat_vk12).cast::<c_void>(),
            presentId: vk::VK_TRUE,
        };
        let feat_pwait = vk::VkPhysicalDevicePresentWaitFeaturesKHR {
            sType: vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
            pNext: ptr::from_mut(&mut feat_pid).cast::<c_void>(),
            presentWait: vk::VK_TRUE,
        };
        let dev_layer_ci = VkLayerDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
            p_next: ptr::from_ref(&feat_pwait).cast::<c_void>(),
            function: VK_LAYER_LINK_INFO,
            p_layer_info: &raw mut dev_link_first,
        };
        let prios = [1.0f32, 1.0f32];
        let qci = vk::VkDeviceQueueCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: gfx_qfam,
            queueCount: 2,
            pQueuePriorities: prios.as_ptr(),
        };
        let dev_exts = [
            c"VK_KHR_swapchain".as_ptr(),
            c"VK_KHR_external_memory_fd".as_ptr(),
            c"VK_EXT_external_memory_dma_buf".as_ptr(),
            c"VK_EXT_image_drm_format_modifier".as_ptr(),
            c"VK_KHR_external_semaphore_fd".as_ptr(),
            c"VK_KHR_present_id".as_ptr(),
            c"VK_KHR_present_wait".as_ptr(),
            c"VK_KHR_timeline_semaphore".as_ptr(),
            c"VK_KHR_buffer_device_address".as_ptr(),
        ];
        let dci = vk::VkDeviceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::from_ref(&dev_layer_ci).cast::<c_void>(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: const_u32_from_usize(dev_exts.len()),
            ppEnabledExtensionNames: dev_exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device: vk::VkDevice = ptr::null_mut();
        check_vk(
            // SAFETY: `dci` and its chained layer/feature structs live for this call.
            unsafe {
                create_dev.ok_or(SmError::Unavailable)?(
                    phys,
                    &raw const dci,
                    ptr::null(),
                    &raw mut device,
                )
            },
            "nvp.vkCreateDevice",
        )?;

        let load_dev = |sym: &'static CStr| -> Result<*const c_void, SmError> {
            // SAFETY: `dev_proc_fn` is `vk_nvpGetDeviceProcAddr`.
            let f = unsafe { dev_proc_fn(device, sym.as_ptr()) }
                .ok_or_else(|| SmError::MissingSym(sym.to_str().unwrap_or("vkDevFn")))?;
            #[expect(
                clippy::as_conversions,
                reason = "PFN_vkVoidFunction -> *const c_void for ptr_to_fn"
            )]
            let p = f as *const c_void;
            Ok(p)
        };
        macro_rules! ld {
            ($sym:literal) => {{
                // SAFETY: symbol literal matches the target `vk::PFN_vk*` field type.
                unsafe { ptr_to_fn(load_dev($sym)?) }
            }};
        }
        macro_rules! ld_opt {
            ($sym:literal) => {{
                // SAFETY: `dev_proc_fn` returns None if unsupported; matches `PFN` when Some.
                match unsafe { dev_proc_fn(device, $sym.as_ptr()) } {
                    Some(f) => {
                        #[expect(
                            clippy::as_conversions,
                            reason = "PFN_vkVoidFunction -> *const c_void for ptr_to_fn"
                        )]
                        let p = f as *const c_void;
                        // SAFETY: symbol literal matches the target `vk::PFN_vk*` field type.
                        unsafe { ptr_to_fn(p) }
                    }
                    None => None,
                }
            }};
        }

        let fns = NvpDeviceFns {
            destroy_device: ld!(c"vkDestroyDevice"),
            get_device_queue: ld!(c"vkGetDeviceQueue"),
            device_wait_idle: ld!(c"vkDeviceWaitIdle"),
            queue_submit: ld!(c"vkQueueSubmit"),
            create_swapchain: ld!(c"vkCreateSwapchainKHR"),
            destroy_swapchain: ld!(c"vkDestroySwapchainKHR"),
            get_swapchain_images: ld!(c"vkGetSwapchainImagesKHR"),
            acquire_next_image: ld!(c"vkAcquireNextImageKHR"),
            queue_present: ld!(c"vkQueuePresentKHR"),
            create_image: ld!(c"vkCreateImage"),
            destroy_image: ld!(c"vkDestroyImage"),
            create_image_view: ld!(c"vkCreateImageView"),
            destroy_image_view: ld!(c"vkDestroyImageView"),
            create_sampler: ld!(c"vkCreateSampler"),
            destroy_sampler: ld!(c"vkDestroySampler"),
            get_image_mem_req: ld!(c"vkGetImageMemoryRequirements"),
            allocate_memory: ld!(c"vkAllocateMemory"),
            free_memory: ld!(c"vkFreeMemory"),
            bind_image_memory: ld!(c"vkBindImageMemory"),
            get_mem_fd_props: ld_opt!(c"vkGetMemoryFdPropertiesKHR"),
            create_cmd_pool: ld!(c"vkCreateCommandPool"),
            destroy_cmd_pool: ld!(c"vkDestroyCommandPool"),
            alloc_cmd_bufs: ld!(c"vkAllocateCommandBuffers"),
            reset_cmd_buf: ld!(c"vkResetCommandBuffer"),
            begin_cmd_buf: ld!(c"vkBeginCommandBuffer"),
            end_cmd_buf: ld!(c"vkEndCommandBuffer"),
            cmd_barrier: ld!(c"vkCmdPipelineBarrier"),
            cmd_copy: ld!(c"vkCmdCopyImage"),
            cmd_blit: ld!(c"vkCmdBlitImage"),
            cmd_bind_pipe: ld!(c"vkCmdBindPipeline"),
            cmd_bind_desc: ld!(c"vkCmdBindDescriptorSets"),
            cmd_push: ld!(c"vkCmdPushConstants"),
            cmd_dispatch: ld!(c"vkCmdDispatch"),
            create_fence: ld!(c"vkCreateFence"),
            destroy_fence: ld!(c"vkDestroyFence"),
            wait_fences: ld!(c"vkWaitForFences"),
            reset_fences: ld!(c"vkResetFences"),
            create_sem: ld!(c"vkCreateSemaphore"),
            destroy_sem: ld!(c"vkDestroySemaphore"),
            import_sem_fd: ld_opt!(c"vkImportSemaphoreFdKHR"),
            create_shader: ld!(c"vkCreateShaderModule"),
            destroy_shader: ld!(c"vkDestroyShaderModule"),
            create_dsl: ld!(c"vkCreateDescriptorSetLayout"),
            destroy_dsl: ld!(c"vkDestroyDescriptorSetLayout"),
            create_dp: ld!(c"vkCreateDescriptorPool"),
            destroy_dp: ld!(c"vkDestroyDescriptorPool"),
            alloc_ds: ld!(c"vkAllocateDescriptorSets"),
            update_ds: ld!(c"vkUpdateDescriptorSets"),
            create_pl: ld!(c"vkCreatePipelineLayout"),
            destroy_pl: ld!(c"vkDestroyPipelineLayout"),
            create_compute_pipes: ld!(c"vkCreateComputePipelines"),
            destroy_pipe: ld!(c"vkDestroyPipeline"),
        };

        let mut app_queue: vk::VkQueue = ptr::null_mut();
        // SAFETY: Queue 0 on `gfx_qfam` is the app/nvp queue (Queue 1 is dedicated to `vk_shim`).
        unsafe {
            fns.get_device_queue.ok_or(SmError::Unavailable)?(
                device,
                gfx_qfam,
                0,
                &raw mut app_queue,
            );
        }

        let cpci = vk::VkCommandPoolCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: gfx_qfam,
        };
        let mut cmd_pool: vk::VkCommandPool = vk_null();
        check_vk(
            // SAFETY: `cpci` is valid.
            unsafe {
                fns.create_cmd_pool.ok_or(SmError::Unavailable)?(
                    device,
                    &raw const cpci,
                    ptr::null(),
                    &raw mut cmd_pool,
                )
            },
            "vkCreateCommandPool",
        )?;

        let cbai = vk::VkCommandBufferAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: cmd_pool,
            level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut app_cmd: vk::VkCommandBuffer = ptr::null_mut();
        check_vk(
            // SAFETY: `cbai` is valid.
            unsafe {
                fns.alloc_cmd_bufs.ok_or(SmError::Unavailable)?(
                    device,
                    &raw const cbai,
                    &raw mut app_cmd,
                )
            },
            "vkAllocateCommandBuffers",
        )?;

        let fci = vk::VkFenceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut app_fence: vk::VkFence = vk_null();
        check_vk(
            // SAFETY: `fci` is valid.
            unsafe {
                fns.create_fence.ok_or(SmError::Unavailable)?(
                    device,
                    &raw const fci,
                    ptr::null(),
                    &raw mut app_fence,
                )
            },
            "vkCreateFence",
        )?;

        let sci = vk::VkSemaphoreCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let make_sem = || -> Result<vk::VkSemaphore, SmError> {
            let mut s: vk::VkSemaphore = vk_null();
            check_vk(
                // SAFETY: `sci` is valid.
                unsafe {
                    fns.create_sem.ok_or(SmError::Unavailable)?(
                        device,
                        &raw const sci,
                        ptr::null(),
                        &raw mut s,
                    )
                },
                "vkCreateSemaphore",
            )?;
            Ok(s)
        };
        let acq_sem = make_sem()?;
        let render_done_sem = make_sem()?;
        let ext_wait_sem = make_sem()?;

        let (sampler, sgsr_dsl, sgsr_pl, sgsr_pipe) = create_sgsr_pipeline(device, &fns)?;

        Ok(Self {
            _icd_lib: icd_lib,
            _nvp_lib: nvp_lib,
            instance,
            destroy_instance,
            device,
            fns,
            mem_props,
            app_queue,
            cmd_pool,
            app_cmd,
            app_fence,
            acq_sem,
            render_done_sem,
            ext_wait_sem,
            sampler,
            sgsr_dsl,
            sgsr_pl,
            sgsr_pipe,
            sgsr_stage: None,
            nvp_swapchain: vk_null(),
            proxy_images: Vec::new(),
            sc_w: 0,
            sc_h: 0,
            present_id: 0,
            output_ring: Vec::new(),
            input_cache: HashMap::new(),
            input_seq: 0,
        })
    }

    /// Wait for Queue 0 idle.
    fn wait_idle(&self) {
        if let Some(f) = self.fns.device_wait_idle {
            // SAFETY: `self.device` is live.
            let _res: vk::VkResult = unsafe { f(self.device) };
        }
    }

    /// Import the client's output dma-buf ring and create/recreate the Smooth Motion swapchain.
    pub(crate) fn register_ring(
        &mut self,
        metas: &[WireDmabufMeta],
        fds: &[OwnedFd],
    ) -> Result<(), SmError> {
        if metas.is_empty() || metas.len() != fds.len() {
            return Err(SmError::NoRing);
        }
        self.wait_idle();
        self.destroy_swapchain();
        self.destroy_output_ring();
        self.destroy_sgsr_stage();

        let usage = vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        let mut targets = Vec::with_capacity(metas.len());
        for (meta, fd) in metas.iter().zip(fds.iter()) {
            let img = import_dmabuf(
                self.device,
                &self.fns,
                &self.mem_props,
                meta,
                fd.as_raw_fd(),
                usage,
            )?;
            targets.push(OutputRingTarget {
                image: img.image,
                format: img.format,
                width: img.width,
                height: img.height,
            });
            self.output_ring.push(img);
        }

        let (dst_w, dst_h) = (metas[0].width, metas[0].height);
        vk_shim::set_output_ring_targets(targets);
        self.create_nvp_swapchain(dst_w, dst_h)?;
        Ok(())
    }

    fn create_nvp_swapchain(&mut self, width: u32, height: u32) -> Result<(), SmError> {
        vk_shim::set_surface_extent(width, height);
        vk_shim::drain_captured();

        // CRITICAL Invariant #3: VK_PRESENT_MODE_MAILBOX_KHR skips FIFO HW Flip Metering throttling.
        let sci = vk::VkSwapchainCreateInfoKHR {
            sType: vk::VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            pNext: ptr::null(),
            flags: 0,
            surface: shim_surface_handle(),
            minImageCount: 3,
            imageFormat: vk::VK_FORMAT_R8G8B8A8_UNORM,
            imageColorSpace: vk::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            imageExtent: vk::VkExtent2D { width, height },
            imageArrayLayers: 1,
            imageUsage: vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | vk::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | vk::VK_IMAGE_USAGE_STORAGE_BIT,
            imageSharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            preTransform: vk::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            compositeAlpha: vk::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            presentMode: vk::VK_PRESENT_MODE_MAILBOX_KHR,
            clipped: vk::VK_TRUE,
            oldSwapchain: vk_null(),
        };
        let mut sc: vk::VkSwapchainKHR = vk_null();
        check_vk(
            // SAFETY: creating swapchain through `libnvidia-present.so` backed by `vk_shim`.
            unsafe {
                self.fns.create_swapchain.ok_or(SmError::Unavailable)?(
                    self.device,
                    &raw const sci,
                    ptr::null(),
                    &raw mut sc,
                )
            },
            "nvp.vkCreateSwapchainKHR",
        )?;

        let mut count = 0u32;
        check_vk(
            // SAFETY: querying `nvp` proxy swapchain image count.
            unsafe {
                self.fns.get_swapchain_images.ok_or(SmError::Unavailable)?(
                    self.device,
                    sc,
                    &raw mut count,
                    ptr::null_mut(),
                )
            },
            "nvp.vkGetSwapchainImagesKHR(count)",
        )?;
        let mut imgs: Vec<vk::VkImage> = vec![vk_null(); usize_from_u32(count)];
        check_vk(
            // SAFETY: `imgs` has length `count`.
            unsafe {
                self.fns.get_swapchain_images.ok_or(SmError::Unavailable)?(
                    self.device,
                    sc,
                    &raw mut count,
                    imgs.as_mut_ptr(),
                )
            },
            "nvp.vkGetSwapchainImagesKHR",
        )?;

        self.nvp_swapchain = sc;
        self.proxy_images = imgs;
        self.sc_w = width;
        self.sc_h = height;
        Ok(())
    }

    fn destroy_swapchain(&mut self) {
        if !self.nvp_swapchain.is_vk_null() {
            if let Some(f) = self.fns.destroy_swapchain {
                // SAFETY: `nvp_swapchain` was created on `self.device` and is idle.
                unsafe { f(self.device, self.nvp_swapchain, ptr::null()) };
            }
            self.nvp_swapchain = vk_null();
            self.proxy_images.clear();
        }
        vk_shim::drain_captured();
    }

    /// Evict a cached input dma-buf by `buffer_id`.
    pub(crate) fn evict_input(&mut self, buffer_id: u64) {
        if let Some(img) = self.input_cache.remove(&buffer_id) {
            self.wait_idle();
            destroy_dmabuf_img(self.device, &self.fns, &img);
        }
    }

    /// Reset temporal Smooth Motion history by recreating the `nvp` swapchain cleanly.
    pub(crate) fn reset_history(&mut self) -> Result<(), SmError> {
        if self.sc_w > 0 && self.sc_h > 0 && !self.output_ring.is_empty() {
            let (w, h) = (self.sc_w, self.sc_h);
            self.wait_idle();
            self.destroy_swapchain();
            self.create_nvp_swapchain(w, h)?;
        }
        Ok(())
    }

    /// Clear client-bound input/output caches on client disconnect (keeps Vulkan device alive or ready for clean reconnect).
    pub(crate) fn reset_client_state(&mut self) {
        self.wait_idle();
        self.destroy_swapchain();
        vk_shim::set_output_ring_targets(Vec::new());
        self.destroy_output_ring();
        self.destroy_sgsr_stage();
        for (_, img) in self.input_cache.drain() {
            destroy_dmabuf_img(self.device, &self.fns, &img);
        }
    }

    /// Run one frame through Smooth Motion (+ optional BSD SGSR 1 upscaling).
    #[expect(
        clippy::too_many_lines,
        reason = "acquires nvp proxy image, runs optional SGSR 1, presents to nvp, and captures 1 or 2 shim outputs"
    )]
    pub(crate) fn process_frame(
        &mut self,
        req: &WireProcessReq,
        input_fd: Option<OwnedFd>,
        acquire_fence: Option<OwnedFd>,
    ) -> Result<SmFrameOut, SmError> {
        if self.nvp_swapchain.is_vk_null() || self.output_ring.is_empty() {
            return Err(SmError::NoRing);
        }

        let t0 = Instant::now();
        let (in_img, in_fmt, src_w, src_h) = self.get_or_import_input(&req.input, input_fd)?;

        let upscale = UpscaleMode::try_from(req.upscale).unwrap_or(UpscaleMode::Off);
        let sharpness = f32::from_bits(req.sharpness_bits);
        if upscale == UpscaleMode::Sgsr1 {
            self.ensure_sgsr_stage(src_w, src_h, self.sc_w, self.sc_h)?;
        }

        // 1. Acquire next `nvp` proxy image.
        let mut app_idx = 0u32;
        check_vk(
            // SAFETY: acquiring next proxy image from `libnvidia-present.so`.
            unsafe {
                self.fns.acquire_next_image.ok_or(SmError::Unavailable)?(
                    self.device,
                    self.nvp_swapchain,
                    FENCE_WAIT_NS,
                    self.acq_sem,
                    vk_null(),
                    &raw mut app_idx,
                )
            },
            "nvp.vkAcquireNextImageKHR",
        )?;
        let proxy_img = *self
            .proxy_images
            .get(usize_from_u32(app_idx))
            .ok_or(SmError::Unavailable)?;

        // 2. Record Queue-0 copy/SGSR1 into `proxy_img` and transition to PRESENT_SRC_KHR.
        let cmd = self.app_cmd;
        check_vk(
            // SAFETY: previous `app_fence` completed below.
            unsafe { self.fns.reset_cmd_buf.ok_or(SmError::Unavailable)?(cmd, 0) },
            "vkResetCommandBuffer",
        )?;
        let bi = vk::VkCommandBufferBeginInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        check_vk(
            // SAFETY: `cmd` is reset.
            unsafe { self.fns.begin_cmd_buf.ok_or(SmError::Unavailable)?(cmd, &raw const bi) },
            "vkBeginCommandBuffer",
        )?;

        record_barrier(
            &self.fns,
            cmd,
            in_img,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            0,
            vk::VK_ACCESS_TRANSFER_READ_BIT,
            vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
        );

        if upscale == UpscaleMode::Sgsr1
            && let Some(st) = &self.sgsr_stage
        {
            record_barrier(
                &self.fns,
                cmd,
                st.in_img,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );
            record_copy_or_blit(
                &self.fns,
                cmd,
                in_img,
                in_fmt,
                src_w,
                src_h,
                st.in_img,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                st.src_w,
                st.src_h,
            );
            record_barrier(
                &self.fns,
                cmd,
                st.in_img,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_SHADER_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            );
            record_barrier(
                &self.fns,
                cmd,
                st.out_img,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                0,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            );

            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "image dimensions <= 16384 fit cleanly in f32"
            )]
            let (src_width_f, src_height_f) = (st.src_w as f32, st.src_h as f32);
            let pc = SgsrPushConstants {
                inv_w: 1.0 / src_width_f,
                inv_h: 1.0 / src_height_f,
                src_w: src_width_f,
                src_h: src_height_f,
                dst_w: st.dst_w,
                dst_h: st.dst_h,
                edge_sharpness: sharpness,
                pad: 0.0,
            };
            if let Some(bp) = self.fns.cmd_bind_pipe {
                // SAFETY: `sgsr_pipe` is valid.
                unsafe { bp(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, self.sgsr_pipe) };
            }
            if let Some(bd) = self.fns.cmd_bind_desc {
                // SAFETY: `st.desc_set` matches `sgsr_pl`.
                unsafe {
                    bd(
                        cmd,
                        vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.sgsr_pl,
                        0,
                        1,
                        &raw const st.desc_set,
                        0,
                        ptr::null(),
                    );
                }
            }
            if let Some(push) = self.fns.cmd_push {
                let bytes = pc.as_bytes();
                // SAFETY: 32-byte `SgsrPushConstants`.
                unsafe {
                    push(
                        cmd,
                        self.sgsr_pl,
                        vk::VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        u32::try_from(bytes.len()).unwrap_or(32),
                        bytes.as_ptr().cast::<c_void>(),
                    );
                }
            }
            if let Some(disp) = self.fns.cmd_dispatch {
                // SAFETY: local_size 8x8.
                unsafe { disp(cmd, st.dst_w.div_ceil(8), st.dst_h.div_ceil(8), 1) };
            }

            record_barrier(
                &self.fns,
                cmd,
                st.out_img,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_SHADER_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );
            record_barrier(
                &self.fns,
                cmd,
                proxy_img,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );
            record_copy_or_blit(
                &self.fns,
                cmd,
                st.out_img,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                st.dst_w,
                st.dst_h,
                proxy_img,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                self.sc_w,
                self.sc_h,
            );
        } else {
            record_barrier(
                &self.fns,
                cmd,
                proxy_img,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );
            record_copy_or_blit(
                &self.fns,
                cmd,
                in_img,
                in_fmt,
                src_w,
                src_h,
                proxy_img,
                vk::VK_FORMAT_R8G8B8A8_UNORM,
                self.sc_w,
                self.sc_h,
            );
        }

        record_barrier(
            &self.fns,
            cmd,
            proxy_img,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            vk::VK_ACCESS_TRANSFER_WRITE_BIT,
            vk::VK_ACCESS_MEMORY_READ_BIT,
            vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        );
        check_vk(
            // SAFETY: finished recording `cmd`.
            unsafe { self.fns.end_cmd_buf.ok_or(SmError::Unavailable)?(cmd) },
            "vkEndCommandBuffer",
        )?;

        let mut wait_sems = [self.acq_sem, vk_null()];
        let wait_stages = [
            vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        ];
        let mut wait_count = 1u32;
        if let Some(acq_fd) = acquire_fence
            && let Some(imp) = self.fns.import_sem_fd
        {
            let raw = acq_fd.into_raw_fd();
            let info = vk::VkImportSemaphoreFdInfoKHR {
                sType: vk::VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                pNext: ptr::null(),
                semaphore: self.ext_wait_sem,
                flags: vk::VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                handleType: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                fd: raw,
            };
            // SAFETY: Vulkan takes ownership of `raw` iff VK_SUCCESS.
            if unsafe { imp(self.device, &raw const info) } == vk::VK_SUCCESS {
                wait_sems[1] = self.ext_wait_sem;
                wait_count = 2;
            } else {
                // SAFETY: import failed, reclaim fd.
                let _closed = unsafe { OwnedFd::from_raw_fd(raw) };
            }
        }

        let si = vk::VkSubmitInfo {
            sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: wait_count,
            pWaitSemaphores: wait_sems.as_ptr(),
            pWaitDstStageMask: wait_stages.as_ptr(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const cmd,
            signalSemaphoreCount: 1,
            pSignalSemaphores: &raw const self.render_done_sem,
        };
        check_vk(
            // SAFETY: submitting on Queue 0 (app/nvp queue).
            unsafe {
                self.fns.queue_submit.ok_or(SmError::Unavailable)?(
                    self.app_queue,
                    1,
                    &raw const si,
                    self.app_fence,
                )
            },
            "vkQueueSubmit(app)",
        )?;

        // 3. Submit to `nvp.vkQueuePresentKHR` with monotonic `VkPresentIdKHR`.
        self.present_id = self.present_id.wrapping_add(1);
        let pid_val = self.present_id;
        let pid_info = vk::VkPresentIdKHR {
            sType: vk::VK_STRUCTURE_TYPE_PRESENT_ID_KHR,
            pNext: ptr::null(),
            swapchainCount: 1,
            pPresentIds: &raw const pid_val,
        };
        let present_info = vk::VkPresentInfoKHR {
            sType: vk::VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            pNext: ptr::from_ref(&pid_info).cast::<c_void>(),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &raw const self.render_done_sem,
            swapchainCount: 1,
            pSwapchains: &raw const self.nvp_swapchain,
            pImageIndices: &raw const app_idx,
            pResults: ptr::null_mut(),
        };
        check_vk(
            // SAFETY: presenting proxy image to `libnvidia-present.so` on Queue 0.
            unsafe {
                self.fns.queue_present.ok_or(SmError::Unavailable)?(
                    self.app_queue,
                    &raw const present_info,
                )
            },
            "nvp.vkQueuePresentKHR",
        )?;

        // Wait for our Queue-0 submission fence before reusing `app_cmd`.
        check_vk(
            // SAFETY: `app_fence` was just submitted.
            unsafe {
                self.fns.wait_fences.ok_or(SmError::Unavailable)?(
                    self.device,
                    1,
                    &raw const self.app_fence,
                    vk::VK_TRUE,
                    FENCE_WAIT_NS,
                )
            },
            "vkWaitForFences(app)",
        )?;
        check_vk(
            // SAFETY: `app_fence` just completed.
            unsafe {
                self.fns.reset_fences.ok_or(SmError::Unavailable)?(
                    self.device,
                    1,
                    &raw const self.app_fence,
                )
            },
            "vkResetFences(app)",
        )?;

        // 4. Capture 1 (warmup/single) or 2 (Smooth Motion: I_{n-1/2}, F_n) shim presents.
        let first =
            vk_shim::pop_captured(PRESENT_CAPTURE_TIMEOUT).ok_or(SmError::PresentTimeout)?;
        let elapsed_us = t0.elapsed().as_secs_f32() * 1_000_000.0;

        if first.present_id == pid_val || (first.present_id == 0 && first.batch_count == 1) {
            return Ok(SmFrameOut {
                action: FrameAction::ProcessedOnly.as_raw(),
                gen_count: 0,
                gen_slot: 0,
                gen_fence: None,
                real_slot: first.ring_slot,
                real_fence: first.sync_fd,
                bypass_reason: BypassReason::Warmup.as_raw(),
                flow_gpu_us: elapsed_us,
                upscale_gpu_us: 0.0,
            });
        }

        // First frame was the generated neural midpoint I_{n-1/2}; capture the matching real frame F_n.
        let second =
            vk_shim::pop_captured(PRESENT_CAPTURE_TIMEOUT).ok_or(SmError::PresentTimeout)?;
        let total_us = t0.elapsed().as_secs_f32() * 1_000_000.0;

        Ok(SmFrameOut {
            action: FrameAction::Interpolated.as_raw(),
            gen_count: 1,
            gen_slot: first.ring_slot,
            gen_fence: first.sync_fd,
            real_slot: second.ring_slot,
            real_fence: second.sync_fd,
            bypass_reason: BypassReason::None.as_raw(),
            flow_gpu_us: total_us,
            upscale_gpu_us: 0.0,
        })
    }

    fn get_or_import_input(
        &mut self,
        meta: &WireDmabufMeta,
        fd: Option<OwnedFd>,
    ) -> Result<(vk::VkImage, vk::VkFormat, u32, u32), SmError> {
        self.input_seq = self.input_seq.wrapping_add(1);
        if let Some(existing) = self.input_cache.get_mut(&meta.buffer_id) {
            if existing.width == meta.width && existing.height == meta.height && fd.is_none() {
                existing.last_seq = self.input_seq;
                return Ok((
                    existing.image,
                    existing.format,
                    existing.width,
                    existing.height,
                ));
            }
            self.wait_idle();
            if let Some(old) = self.input_cache.remove(&meta.buffer_id) {
                destroy_dmabuf_img(self.device, &self.fns, &old);
            }
        }
        let Some(owned_fd) = fd else {
            return Err(SmError::NoRing);
        };
        if self.input_cache.len() >= MAX_CACHED_INPUTS
            && let Some((&oldest, _)) = self.input_cache.iter().min_by_key(|(_, v)| v.last_seq)
        {
            self.wait_idle();
            if let Some(old) = self.input_cache.remove(&oldest) {
                destroy_dmabuf_img(self.device, &self.fns, &old);
            }
        }
        let mut img = import_dmabuf(
            self.device,
            &self.fns,
            &self.mem_props,
            meta,
            owned_fd.as_raw_fd(),
            vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )?;
        img.last_seq = self.input_seq;
        let out = (img.image, img.format, img.width, img.height);
        self.input_cache.insert(meta.buffer_id, img);
        Ok(out)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "allocates SGSR 1 input/output optimal images and descriptor set"
    )]
    fn ensure_sgsr_stage(
        &mut self,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<(), SmError> {
        if let Some(st) = &self.sgsr_stage
            && st.src_w == src_w
            && st.src_h == src_h
            && st.dst_w == dst_w
            && st.dst_h == dst_h
        {
            return Ok(());
        }
        self.wait_idle();
        self.destroy_sgsr_stage();

        let (in_img, in_mem, in_view) = create_opt_img(
            self.device,
            &self.fns,
            &self.mem_props,
            src_w,
            src_h,
            vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT | vk::VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let (out_img, out_mem, out_view) = create_opt_img(
            self.device,
            &self.fns,
            &self.mem_props,
            dst_w,
            dst_h,
            vk::VK_IMAGE_USAGE_STORAGE_BIT | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )?;

        let pool_sizes = [
            vk::VkDescriptorPoolSize {
                type_: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
            },
            vk::VkDescriptorPoolSize {
                type_: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptorCount: 1,
            },
        ];
        let dpci = vk::VkDescriptorPoolCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: 1,
            poolSizeCount: const_u32_from_usize(pool_sizes.len()),
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool: vk::VkDescriptorPool = vk_null();
        check_vk(
            // SAFETY: `dpci` is valid.
            unsafe {
                self.fns.create_dp.ok_or(SmError::Unavailable)?(
                    self.device,
                    &raw const dpci,
                    ptr::null(),
                    &raw mut desc_pool,
                )
            },
            "vkCreateDescriptorPool(sgsr)",
        )?;
        let dsai = vk::VkDescriptorSetAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: desc_pool,
            descriptorSetCount: 1,
            pSetLayouts: &raw const self.sgsr_dsl,
        };
        let mut desc_set: vk::VkDescriptorSet = vk_null();
        check_vk(
            // SAFETY: `dsai` is valid.
            unsafe {
                self.fns.alloc_ds.ok_or(SmError::Unavailable)?(
                    self.device,
                    &raw const dsai,
                    &raw mut desc_set,
                )
            },
            "vkAllocateDescriptorSets(sgsr)",
        )?;

        let img_in_info = vk::VkDescriptorImageInfo {
            sampler: self.sampler,
            imageView: in_view,
            imageLayout: vk::VK_IMAGE_LAYOUT_GENERAL,
        };
        let img_out_info = vk::VkDescriptorImageInfo {
            sampler: vk_null(),
            imageView: out_view,
            imageLayout: vk::VK_IMAGE_LAYOUT_GENERAL,
        };
        let writes = [
            vk::VkWriteDescriptorSet {
                sType: vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: desc_set,
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                pImageInfo: &raw const img_in_info,
                pBufferInfo: ptr::null(),
                pTexelBufferView: ptr::null(),
            },
            vk::VkWriteDescriptorSet {
                sType: vk::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: desc_set,
                dstBinding: 1,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                pImageInfo: &raw const img_out_info,
                pBufferInfo: ptr::null(),
                pTexelBufferView: ptr::null(),
            },
        ];
        if let Some(upd) = self.fns.update_ds {
            // SAFETY: `writes` and image infos live for this call.
            unsafe { upd(self.device, 2, writes.as_ptr(), 0, ptr::null()) };
        }

        self.sgsr_stage = Some(SgsrStage {
            src_w,
            src_h,
            dst_w,
            dst_h,
            in_img,
            in_mem,
            in_view,
            out_img,
            out_mem,
            out_view,
            desc_pool,
            desc_set,
        });
        Ok(())
    }

    fn destroy_sgsr_stage(&mut self) {
        if let Some(st) = self.sgsr_stage.take() {
            if let Some(f) = self.fns.destroy_dp {
                // SAFETY: `desc_pool` belongs to `self.device`.
                unsafe { f(self.device, st.desc_pool, ptr::null()) };
            }
            if let Some(f) = self.fns.destroy_image_view {
                // SAFETY: views belong to `self.device`.
                unsafe { f(self.device, st.in_view, ptr::null()) };
                // SAFETY: views belong to `self.device`.
                unsafe { f(self.device, st.out_view, ptr::null()) };
            }
            if let Some(f) = self.fns.destroy_image {
                // SAFETY: images belong to `self.device`.
                unsafe { f(self.device, st.in_img, ptr::null()) };
                // SAFETY: images belong to `self.device`.
                unsafe { f(self.device, st.out_img, ptr::null()) };
            }
            if let Some(f) = self.fns.free_memory {
                // SAFETY: memory belongs to `self.device`.
                unsafe { f(self.device, st.in_mem, ptr::null()) };
                // SAFETY: memory belongs to `self.device`.
                unsafe { f(self.device, st.out_mem, ptr::null()) };
            }
        }
    }

    fn destroy_output_ring(&mut self) {
        for img in self.output_ring.drain(..) {
            destroy_dmabuf_img(self.device, &self.fns, &img);
        }
    }
}

impl Drop for SmoothMotionEngine {
    fn drop(&mut self) {
        self.reset_client_state();
        if let Some(f) = self.fns.destroy_pipe {
            // SAFETY: `sgsr_pipe` belongs to `self.device`.
            unsafe { f(self.device, self.sgsr_pipe, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_pl {
            // SAFETY: `sgsr_pl` belongs to `self.device`.
            unsafe { f(self.device, self.sgsr_pl, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_dsl {
            // SAFETY: `sgsr_dsl` belongs to `self.device`.
            unsafe { f(self.device, self.sgsr_dsl, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_sampler {
            // SAFETY: `sampler` belongs to `self.device`.
            unsafe { f(self.device, self.sampler, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_sem {
            for s in [self.acq_sem, self.render_done_sem, self.ext_wait_sem] {
                // SAFETY: semaphore belongs to `self.device`.
                unsafe { f(self.device, s, ptr::null()) };
            }
        }
        if let Some(f) = self.fns.destroy_fence {
            // SAFETY: `app_fence` belongs to `self.device`.
            unsafe { f(self.device, self.app_fence, ptr::null()) };
        }
        if let Some(f) = self.fns.destroy_cmd_pool {
            // SAFETY: `cmd_pool` belongs to `self.device`.
            unsafe { f(self.device, self.cmd_pool, ptr::null()) };
        }
        vk_shim::clear_device_state();
        if let Some(f) = self.fns.destroy_device {
            // SAFETY: all device child objects were destroyed above.
            unsafe { f(self.device, ptr::null()) };
        }
        if let Some(f) = self.destroy_instance {
            // SAFETY: device was destroyed above.
            unsafe { f(self.instance, ptr::null()) };
        }
    }
}

fn find_mem_type(
    mp: &vk::VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    props: u32,
) -> Result<u32, SmError> {
    let count = usize_from_u32(mp.memoryTypeCount).min(mp.memoryTypes.len());
    for (idx, mt) in mp.memoryTypes.iter().take(count).enumerate() {
        let i = u32::try_from(idx).unwrap_or(0);
        if (type_bits & (1u32 << i)) != 0 && (mt.propertyFlags & props) == props {
            return Ok(i);
        }
    }
    Err(SmError::Unavailable)
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential Vulkan external dma-buf image creation and dedicated memory import"
)]
fn import_dmabuf(
    dev: vk::VkDevice,
    fns: &NvpDeviceFns,
    mp: &vk::VkPhysicalDeviceMemoryProperties,
    meta: &WireDmabufMeta,
    prime_fd: i32,
    usage: u32,
) -> Result<DmabufImg, SmError> {
    let format = drm_to_vk_format(meta.drm_format)?;
    let dup = dup_fd_cloexec(prime_fd)?;
    let use_mod = meta.modifier != vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_INVALID;
    let plane = vk::VkSubresourceLayout {
        offset: u64::from(meta.offset),
        size: 0,
        rowPitch: u64::from(meta.stride),
        arrayPitch: 0,
        depthPitch: 0,
    };
    let ext_mem = vk::VkExternalMemoryImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        handleTypes: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mod_info = vk::VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: ptr::from_ref(&ext_mem).cast::<c_void>(),
        drmFormatModifier: meta.modifier,
        drmFormatModifierPlaneCount: 1,
        pPlaneLayouts: &raw const plane,
    };
    let (tiling, p_next) = if use_mod {
        (
            vk::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            ptr::from_ref(&mod_info).cast::<c_void>(),
        )
    } else {
        (
            vk::VK_IMAGE_TILING_OPTIMAL,
            ptr::from_ref(&ext_mem).cast::<c_void>(),
        )
    };
    let ici = vk::VkImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: p_next,
        flags: 0,
        imageType: vk::VK_IMAGE_TYPE_2D,
        format,
        extent: vk::VkExtent3D {
            width: meta.width,
            height: meta.height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: vk::VK_SAMPLE_COUNT_1_BIT,
        tiling,
        usage,
        sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut image: vk::VkImage = vk_null();
    check_vk(
        // SAFETY: `ici` and chained structs live for this call.
        unsafe {
            fns.create_image.ok_or(SmError::Unavailable)?(
                dev,
                &raw const ici,
                ptr::null(),
                &raw mut image,
            )
        },
        "vkCreateImage(dmabuf)",
    )?;
    let mut req = vk::VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `image` is valid.
    unsafe { fns.get_image_mem_req.ok_or(SmError::Unavailable)?(dev, image, &raw mut req) };

    let mut type_bits = req.memoryTypeBits;
    if let Some(get_fd_props) = fns.get_mem_fd_props {
        let mut fd_props = vk::VkMemoryFdPropertiesKHR {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            memoryTypeBits: 0,
        };
        // SAFETY: `dup` is a valid dma-buf fd.
        if unsafe {
            get_fd_props(
                dev,
                vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                dup.as_raw_fd(),
                &raw mut fd_props,
            )
        } == vk::VK_SUCCESS
            && (type_bits & fd_props.memoryTypeBits) != 0
        {
            type_bits &= fd_props.memoryTypeBits;
        }
    }
    let mem_idx = find_mem_type(mp, type_bits, vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        .or_else(|_| find_mem_type(mp, type_bits, 0))?;

    let raw_fd = dup.into_raw_fd();
    let ded = vk::VkMemoryDedicatedAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: ptr::null(),
        image,
        buffer: vk_null(),
    };
    let imp = vk::VkImportMemoryFdInfoKHR {
        sType: vk::VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        pNext: ptr::from_ref(&ded).cast::<c_void>(),
        handleType: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        fd: raw_fd,
    };
    let mai = vk::VkMemoryAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::from_ref(&imp).cast::<c_void>(),
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };
    let mut memory: vk::VkDeviceMemory = vk_null();
    // SAFETY: Vulkan consumes `raw_fd` iff `vkAllocateMemory` returns VK_SUCCESS.
    let res = unsafe {
        fns.allocate_memory.ok_or(SmError::Unavailable)?(
            dev,
            &raw const mai,
            ptr::null(),
            &raw mut memory,
        )
    };
    if res != vk::VK_SUCCESS {
        // SAFETY: failed import leaves `raw_fd` owned by us.
        let _closed = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        if let Some(f) = fns.destroy_image {
            // SAFETY: cleanup image on failure.
            unsafe { f(dev, image, ptr::null()) };
        }
        return Err(SmError::Vk {
            op: "vkAllocateMemory(dmabuf)",
            code: res,
        });
    }
    check_vk(
        // SAFETY: binding imported memory to `image`.
        unsafe { fns.bind_image_memory.ok_or(SmError::Unavailable)?(dev, image, memory, 0) },
        "vkBindImageMemory(dmabuf)",
    )?;
    Ok(DmabufImg {
        image,
        memory,
        format,
        width: meta.width,
        height: meta.height,
        last_seq: 0,
    })
}

fn destroy_dmabuf_img(dev: vk::VkDevice, fns: &NvpDeviceFns, img: &DmabufImg) {
    if let Some(f) = fns.destroy_image {
        // SAFETY: image belongs to `dev` and is idle.
        unsafe { f(dev, img.image, ptr::null()) };
    }
    if let Some(f) = fns.free_memory {
        // SAFETY: memory belongs to `dev`.
        unsafe { f(dev, img.memory, ptr::null()) };
    }
}

fn create_opt_img(
    dev: vk::VkDevice,
    fns: &NvpDeviceFns,
    mp: &vk::VkPhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    usage: u32,
) -> Result<(vk::VkImage, vk::VkDeviceMemory, vk::VkImageView), SmError> {
    let ici = vk::VkImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: vk::VK_IMAGE_TYPE_2D,
        format: vk::VK_FORMAT_R8G8B8A8_UNORM,
        extent: vk::VkExtent3D {
            width,
            height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: vk::VK_SAMPLE_COUNT_1_BIT,
        tiling: vk::VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut image: vk::VkImage = vk_null();
    check_vk(
        // SAFETY: `ici` is valid.
        unsafe {
            fns.create_image.ok_or(SmError::Unavailable)?(
                dev,
                &raw const ici,
                ptr::null(),
                &raw mut image,
            )
        },
        "vkCreateImage(opt)",
    )?;
    let mut req = vk::VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `image` is valid.
    unsafe { fns.get_image_mem_req.ok_or(SmError::Unavailable)?(dev, image, &raw mut req) };
    let mem_idx = find_mem_type(
        mp,
        req.memoryTypeBits,
        vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let mai = vk::VkMemoryAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };
    let mut mem: vk::VkDeviceMemory = vk_null();
    check_vk(
        // SAFETY: `mai` is valid.
        unsafe {
            fns.allocate_memory.ok_or(SmError::Unavailable)?(
                dev,
                &raw const mai,
                ptr::null(),
                &raw mut mem,
            )
        },
        "vkAllocateMemory(opt)",
    )?;
    check_vk(
        // SAFETY: `image` and `mem` are compatible.
        unsafe { fns.bind_image_memory.ok_or(SmError::Unavailable)?(dev, image, mem, 0) },
        "vkBindImageMemory(opt)",
    )?;
    let vci = vk::VkImageViewCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        image,
        viewType: vk::VK_IMAGE_VIEW_TYPE_2D,
        format: vk::VK_FORMAT_R8G8B8A8_UNORM,
        components: vk::VkComponentMapping {
            r: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            g: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            b: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            a: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        subresourceRange: vk::VkImageSubresourceRange {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    let mut view: vk::VkImageView = vk_null();
    check_vk(
        // SAFETY: `vci` references live `image`.
        unsafe {
            fns.create_image_view.ok_or(SmError::Unavailable)?(
                dev,
                &raw const vci,
                ptr::null(),
                &raw mut view,
            )
        },
        "vkCreateImageView(opt)",
    )?;
    Ok((image, mem, view))
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential Vulkan sampler, descriptor layout, pipeline layout, and SGSR 1 compute pipeline setup"
)]
fn create_sgsr_pipeline(
    dev: vk::VkDevice,
    fns: &NvpDeviceFns,
) -> Result<
    (
        vk::VkSampler,
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    SmError,
> {
    let samp_ci = vk::VkSamplerCreateInfo {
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
    check_vk(
        // SAFETY: `samp_ci` is valid.
        unsafe {
            fns.create_sampler.ok_or(SmError::Unavailable)?(
                dev,
                &raw const samp_ci,
                ptr::null(),
                &raw mut sampler,
            )
        },
        "vkCreateSampler",
    )?;

    let bindings = [
        vk::VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 1,
            stageFlags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: ptr::null(),
        },
        vk::VkDescriptorSetLayoutBinding {
            binding: 1,
            descriptorType: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: 1,
            stageFlags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: ptr::null(),
        },
    ];
    let dslci = vk::VkDescriptorSetLayoutCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        bindingCount: 2,
        pBindings: bindings.as_ptr(),
    };
    let mut dsl: vk::VkDescriptorSetLayout = vk_null();
    check_vk(
        // SAFETY: `dslci` and `bindings` live for this call.
        unsafe {
            fns.create_dsl.ok_or(SmError::Unavailable)?(
                dev,
                &raw const dslci,
                ptr::null(),
                &raw mut dsl,
            )
        },
        "vkCreateDescriptorSetLayout(sgsr)",
    )?;

    let pcr = vk::VkPushConstantRange {
        stageFlags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: const_u32_from_usize(size_of::<SgsrPushConstants>()),
    };
    let plci = vk::VkPipelineLayoutCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &raw const dsl,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &raw const pcr,
    };
    let mut pl: vk::VkPipelineLayout = vk_null();
    check_vk(
        // SAFETY: `plci` is valid.
        unsafe {
            fns.create_pl.ok_or(SmError::Unavailable)?(
                dev,
                &raw const plci,
                ptr::null(),
                &raw mut pl,
            )
        },
        "vkCreatePipelineLayout(sgsr)",
    )?;

    let smci = vk::VkShaderModuleCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        codeSize: size_of_val(shaders::SGSR1),
        pCode: shaders::SGSR1.as_ptr(),
    };
    let mut module: vk::VkShaderModule = vk_null();
    check_vk(
        // SAFETY: `shaders::SGSR1` is aligned valid Vulkan 1.1 SPIR-V.
        unsafe {
            fns.create_shader.ok_or(SmError::Unavailable)?(
                dev,
                &raw const smci,
                ptr::null(),
                &raw mut module,
            )
        },
        "vkCreateShaderModule(sgsr)",
    )?;

    let pipe_ci = vk::VkComputePipelineCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stage: vk::VkPipelineShaderStageCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        layout: pl,
        basePipelineHandle: vk_null(),
        basePipelineIndex: -1,
    };
    let mut pipe: vk::VkPipeline = vk_null();
    // SAFETY: `pipe_ci` references live `module` and `pl`.
    let res = unsafe {
        fns.create_compute_pipes.ok_or(SmError::Unavailable)?(
            dev,
            vk_null(),
            1,
            &raw const pipe_ci,
            ptr::null(),
            &raw mut pipe,
        )
    };
    if let Some(dsm) = fns.destroy_shader {
        // SAFETY: `module` is no longer needed after pipeline creation.
        unsafe { dsm(dev, module, ptr::null()) };
    }
    check_vk(res, "vkCreateComputePipelines(sgsr)")?;
    Ok((sampler, dsl, pl, pipe))
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct wrapper for VkImageMemoryBarrier on Queue 0"
)]
fn record_barrier(
    fns: &NvpDeviceFns,
    cmd: vk::VkCommandBuffer,
    image: vk::VkImage,
    old_layout: vk::VkImageLayout,
    new_layout: vk::VkImageLayout,
    src_access: u32,
    dst_access: u32,
    src_stage: u32,
    dst_stage: u32,
) {
    let barrier = vk::VkImageMemoryBarrier {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: vk::VkImageSubresourceRange {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    if let Some(f) = fns.cmd_barrier {
        // SAFETY: `cmd` is recording.
        unsafe {
            f(
                cmd,
                src_stage,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const barrier,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "source and destination image, format, and extent"
)]
fn record_copy_or_blit(
    fns: &NvpDeviceFns,
    cmd: vk::VkCommandBuffer,
    src: vk::VkImage,
    src_fmt: vk::VkFormat,
    src_w: u32,
    src_h: u32,
    dst: vk::VkImage,
    dst_fmt: vk::VkFormat,
    dst_w: u32,
    dst_h: u32,
) {
    if src_fmt == dst_fmt && src_w == dst_w && src_h == dst_h {
        let region = vk::VkImageCopy {
            srcSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            srcOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            dstOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: vk::VkExtent3D {
                width: src_w,
                height: src_h,
                depth: 1,
            },
        };
        if let Some(f) = fns.cmd_copy {
            // SAFETY: images are in transfer layouts.
            unsafe {
                f(
                    cmd,
                    src,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                );
            }
        }
    } else {
        let region = vk::VkImageBlit {
            srcSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            srcOffsets: [
                vk::VkOffset3D { x: 0, y: 0, z: 0 },
                vk::VkOffset3D {
                    x: i32::try_from(src_w).unwrap_or(1),
                    y: i32::try_from(src_h).unwrap_or(1),
                    z: 1,
                },
            ],
            dstSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            dstOffsets: [
                vk::VkOffset3D { x: 0, y: 0, z: 0 },
                vk::VkOffset3D {
                    x: i32::try_from(dst_w).unwrap_or(1),
                    y: i32::try_from(dst_h).unwrap_or(1),
                    z: 1,
                },
            ],
        };
        if let Some(f) = fns.cmd_blit {
            // SAFETY: images are in transfer layouts.
            unsafe {
                f(
                    cmd,
                    src,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                    vk::VK_FILTER_LINEAR,
                );
            }
        }
    }
}

/// Case-insensitive ASCII substring search without allocating.
fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// Returns `true` when an NVIDIA `deviceName` identifies an Ada Lovelace or Blackwell GPU.
fn is_ada_or_blackwell_name(name: &str) -> bool {
    const TOKENS: [&str; 7] = [
        "RTX 40",
        "RTX 50",
        "RTX PRO",
        "Ada",
        "Blackwell",
        "L40",
        "L4",
    ];
    TOKENS.iter().any(|tok| contains_ascii_ci(name, tok))
}

/// Preference rank for Smooth Motion physical-device selection (lower is better; `None` = non-NVIDIA).
///
/// Order: discrete Ada/Blackwell NVIDIA -> any Ada/Blackwell NVIDIA -> discrete NVIDIA -> any NVIDIA.
fn smooth_motion_gpu_rank(
    vendor_id: u32,
    device_type: vk::VkPhysicalDeviceType,
    device_name: &str,
) -> Option<u8> {
    if vendor_id != NVIDIA_VENDOR_ID {
        return None;
    }
    let is_sm_gen = is_ada_or_blackwell_name(device_name);
    let is_discrete = device_type == vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    Some(match (is_sm_gen, is_discrete) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => 3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick(devs: &[(u32, vk::VkPhysicalDeviceType, &str)]) -> Option<usize> {
        devs.iter()
            .enumerate()
            .filter_map(|(i, &(v, t, n))| smooth_motion_gpu_rank(v, t, n).map(|r| (i, r)))
            .min_by_key(|&(_, r)| r)
            .map(|(i, _)| i)
    }

    #[test]
    fn prefers_ada_and_blackwell_nvidia_gpus_in_multi_gpu_systems() {
        let dgpu = vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        let igpu = vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        let vgpu = vk::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;

        // RTX 3060 + RTX 4090 -> picks RTX 4090.
        assert_eq!(
            pick(&[
                (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 3060"),
                (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 4090"),
            ]),
            Some(1)
        );
        // Intel iGPU + RTX 3080 + RTX 5090 -> picks RTX 5090.
        assert_eq!(
            pick(&[
                (0x8086, igpu, "Intel(R) UHD Graphics"),
                (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 3080"),
                (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 5090"),
            ]),
            Some(2)
        );
        // Case-insensitive workstation/datacenter Ada & Blackwell tokens.
        for name in [
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "NVIDIA RTX 4000 ada Generation",
            "NVIDIA L40S",
            "NVIDIA l4",
            "NVIDIA blackwell GPU",
        ] {
            assert!(
                is_ada_or_blackwell_name(name),
                "expected Ada/Blackwell match for {name}"
            );
            assert_eq!(
                pick(&[
                    (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 3090"),
                    (NVIDIA_VENDOR_ID, dgpu, name),
                ]),
                Some(1)
            );
        }
        // Non-Ada/Blackwell NVIDIA GPUs do not false-match.
        for older in [
            "NVIDIA GeForce GTX 1080 Ti",
            "NVIDIA GeForce RTX 2080 Ti",
            "NVIDIA GeForce RTX 3060 Ti",
            "NVIDIA RTX A4000",
            "Tesla T4",
        ] {
            assert!(
                !is_ada_or_blackwell_name(older),
                "unexpected Ada/Blackwell match for {older}"
            );
        }
        // Falls back to discrete NVIDIA over virtual/integrated NVIDIA.
        assert_eq!(
            pick(&[
                (NVIDIA_VENDOR_ID, vgpu, "NVIDIA Virtual GPU"),
                (NVIDIA_VENDOR_ID, dgpu, "NVIDIA GeForce RTX 3060"),
            ]),
            Some(1)
        );
        // Falls back to any NVIDIA when no discrete NVIDIA is present.
        assert_eq!(
            pick(&[
                (0x1002, dgpu, "AMD Radeon RX 7900 XTX"),
                (NVIDIA_VENDOR_ID, igpu, "NVIDIA Tegra"),
            ]),
            Some(1)
        );
        // Non-NVIDIA systems return None.
        assert_eq!(
            pick(&[(0x8086, igpu, "Intel"), (0x1002, dgpu, "AMD")]),
            None
        );
    }
}
