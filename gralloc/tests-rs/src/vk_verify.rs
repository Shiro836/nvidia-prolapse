// SPDX-License-Identifier: MIT
//! Independent Vulkan verifier device loaded through the system Vulkan loader
//! (`libvulkan.so.1` on GNU, `libvulkan.so` on Android) for `alloc-test` and `lock-test`.

use std::ffi::{CStr, c_char, c_void};
use std::mem::zeroed;
use std::os::fd::RawFd;
use std::ptr;
use std::slice;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::cbuf_to_string;
use vk_probes::vk::{VkPfn, device_pfn, instance_pfn, resolve_gdpa, vk_null};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkBindImageMemory, PFN_vkCmdBeginRenderPass,
    PFN_vkCmdClearAttachments, PFN_vkCmdClearColorImage, PFN_vkCmdCopyBufferToImage,
    PFN_vkCmdCopyImageToBuffer, PFN_vkCmdEndRenderPass, PFN_vkCmdPipelineBarrier,
    PFN_vkCreateBuffer, PFN_vkCreateCommandPool, PFN_vkCreateDevice, PFN_vkCreateFence,
    PFN_vkCreateFramebuffer, PFN_vkCreateImage, PFN_vkCreateImageView, PFN_vkCreateInstance,
    PFN_vkCreateRenderPass, PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDevice,
    PFN_vkDestroyFence, PFN_vkDestroyFramebuffer, PFN_vkDestroyImage, PFN_vkDestroyImageView,
    PFN_vkDestroyInstance, PFN_vkDestroyRenderPass, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceQueue, PFN_vkGetImageMemoryRequirements, PFN_vkGetInstanceProcAddr,
    PFN_vkGetMemoryFdPropertiesKHR, PFN_vkGetPhysicalDeviceMemoryProperties,
    PFN_vkGetPhysicalDeviceProperties2, PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    PFN_vkMapMemory, PFN_vkQueueSubmit, PFN_vkResetCommandBuffer, PFN_vkResetFences,
    PFN_vkWaitForFences, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ATTACHMENT_LOAD_OP_LOAD,
    VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DRIVER_ID_MESA_NVK, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT,
    VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
    VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_SUBPASS_CONTENTS_INLINE, VK_SUCCESS, VK_TEST_SYS_VK_API_VERSION_1_1,
    VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL, VK_WHOLE_SIZE, VkApplicationInfo,
    VkAttachmentDescription, VkAttachmentReference, VkBuffer, VkBufferCreateInfo,
    VkBufferImageCopy, VkClearAttachment, VkClearColorValue, VkClearRect, VkClearValue,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool,
    VkCommandPoolCreateInfo, VkComponentMapping, VkDevice, VkDeviceCreateInfo, VkDeviceMemory,
    VkDeviceQueueCreateInfo, VkDeviceSize, VkDriverId, VkExtent2D, VkExtent3D,
    VkExternalMemoryImageCreateInfo, VkFence, VkFenceCreateInfo, VkFormat, VkFramebuffer,
    VkFramebufferCreateInfo, VkImage, VkImageCreateInfo,
    VkImageDrmFormatModifierExplicitCreateInfoEXT, VkImageLayout, VkImageMemoryBarrier,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkImportMemoryFdInfoKHR, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateInfo,
    VkMemoryDedicatedAllocateInfo, VkMemoryFdPropertiesKHR, VkMemoryPropertyFlags,
    VkMemoryRequirements, VkOffset2D, VkOffset3D, VkPhysicalDevice,
    VkPhysicalDeviceDriverProperties, VkPhysicalDeviceDrmPropertiesEXT,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties2, VkPipelineStageFlags, VkQueue,
    VkQueueFamilyProperties, VkRect2D, VkRenderPass, VkRenderPassBeginInfo, VkRenderPassCreateInfo,
    VkResult, VkSubmitInfo, VkSubpassDescription, VkSubresourceLayout,
};

use crate::patterns::{Colour, Rect};
use crate::sys_info::{dev_major, dev_minor, fatal};

const LOADER_SONAME: &str = if cfg!(target_os = "android") {
    "libvulkan.so"
} else {
    "libvulkan.so.1"
};

fn vk_check(what: &str, r: VkResult) {
    if r != VK_SUCCESS {
        fatal(format_args!("{what} = {r}"));
    }
}

/// Host-visible Vulkan staging buffer owned by [`VkVerifier`].
#[derive(Debug)]
pub struct HostBuf {
    /// Underlying Vulkan buffer handle.
    pub buf: VkBuffer,
    /// Bound device memory handle.
    pub mem: VkDeviceMemory,
    /// Persistent CPU mapping pointer.
    pub ptr: *mut u8,
    /// Buffer byte size.
    pub size: usize,
}

impl HostBuf {
    /// Immutable byte view over the mapped buffer.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is persistently mapped for `self.size` bytes while `HostBuf` lives.
        unsafe { slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Mutable byte view over the mapped buffer.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is persistently mapped for `self.size` bytes and exclusively borrowed.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.size) }
    }
}

/// Imported dma-buf Vulkan image, memory, and optional colour-attachment view.
#[derive(Debug)]
pub struct ImportedImage {
    /// Imported `VkImage`.
    pub img: VkImage,
    /// Imported `VkDeviceMemory`.
    pub mem: VkDeviceMemory,
    /// Optional `VkImageView` (created when `as_attachment` is `true`).
    pub view: VkImageView,
    /// `memoryTypeBits` reported by `vkGetMemoryFdPropertiesKHR`.
    pub mem_type_bits: u32,
}

/// Descriptor for importing a single-plane dma-buf into [`VkVerifier`].
#[derive(Debug, Clone, Copy)]
pub struct DmabufDesc {
    /// Open dma-buf file descriptor (duplicated internally; caller retains ownership).
    pub fd: RawFd,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Vulkan image format.
    pub format: VkFormat,
    /// Plane-0 row stride in bytes.
    pub stride: u32,
    /// DRM format modifier.
    pub modifier: u64,
    /// Create with `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` and a matching `VkImageView`.
    pub as_attachment: bool,
}

/// Device-level Vulkan function table used by [`VkVerifier`].
struct VkDevFns {
    destroy_device: <PFN_vkDestroyDevice as VkPfn>::Fn,
    get_queue: <PFN_vkGetDeviceQueue as VkPfn>::Fn,
    get_fd_props: <PFN_vkGetMemoryFdPropertiesKHR as VkPfn>::Fn,
    create_cmd_pool: <PFN_vkCreateCommandPool as VkPfn>::Fn,
    destroy_cmd_pool: <PFN_vkDestroyCommandPool as VkPfn>::Fn,
    alloc_cmd_bufs: <PFN_vkAllocateCommandBuffers as VkPfn>::Fn,
    create_fence: <PFN_vkCreateFence as VkPfn>::Fn,
    destroy_fence: <PFN_vkDestroyFence as VkPfn>::Fn,
    reset_fences: <PFN_vkResetFences as VkPfn>::Fn,
    wait_fences: <PFN_vkWaitForFences as VkPfn>::Fn,
    reset_cb: <PFN_vkResetCommandBuffer as VkPfn>::Fn,
    begin_cb: <PFN_vkBeginCommandBuffer as VkPfn>::Fn,
    end_cb: <PFN_vkEndCommandBuffer as VkPfn>::Fn,
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    create_buf: <PFN_vkCreateBuffer as VkPfn>::Fn,
    destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    get_buf_req: <PFN_vkGetBufferMemoryRequirements as VkPfn>::Fn,
    alloc_mem: <PFN_vkAllocateMemory as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    bind_buf: <PFN_vkBindBufferMemory as VkPfn>::Fn,
    map_mem: <PFN_vkMapMemory as VkPfn>::Fn,
    create_img: <PFN_vkCreateImage as VkPfn>::Fn,
    destroy_img: <PFN_vkDestroyImage as VkPfn>::Fn,
    get_img_req: <PFN_vkGetImageMemoryRequirements as VkPfn>::Fn,
    bind_img: <PFN_vkBindImageMemory as VkPfn>::Fn,
    create_view: <PFN_vkCreateImageView as VkPfn>::Fn,
    destroy_view: <PFN_vkDestroyImageView as VkPfn>::Fn,
    create_rp: <PFN_vkCreateRenderPass as VkPfn>::Fn,
    destroy_rp: <PFN_vkDestroyRenderPass as VkPfn>::Fn,
    create_fb: <PFN_vkCreateFramebuffer as VkPfn>::Fn,
    destroy_fb: <PFN_vkDestroyFramebuffer as VkPfn>::Fn,
    cmd_barrier: <PFN_vkCmdPipelineBarrier as VkPfn>::Fn,
    cmd_clear_color: <PFN_vkCmdClearColorImage as VkPfn>::Fn,
    cmd_copy_buf_to_img: <PFN_vkCmdCopyBufferToImage as VkPfn>::Fn,
    cmd_copy_img_to_buf: <PFN_vkCmdCopyImageToBuffer as VkPfn>::Fn,
    cmd_begin_rp: <PFN_vkCmdBeginRenderPass as VkPfn>::Fn,
    cmd_clear_attach: <PFN_vkCmdClearAttachments as VkPfn>::Fn,
    cmd_end_rp: <PFN_vkCmdEndRenderPass as VkPfn>::Fn,
}

impl VkDevFns {
    unsafe fn load(
        gdpa: <vk_test_sys::PFN_vkGetDeviceProcAddr as VkPfn>::Fn,
        dev: VkDevice,
    ) -> Self {
        macro_rules! load {
            ($ty:ty, $name:expr) => {{
                // SAFETY: caller guarantees `dev` is a live `VkDevice` and `$ty` matches `$name`.
                unsafe { device_pfn::<$ty>(gdpa, dev, $name) }
                    .unwrap_or_else(|e| fatal(format_args!("{e}")))
            }};
        }
        Self {
            destroy_device: load!(PFN_vkDestroyDevice, c"vkDestroyDevice"),
            get_queue: load!(PFN_vkGetDeviceQueue, c"vkGetDeviceQueue"),
            get_fd_props: load!(
                PFN_vkGetMemoryFdPropertiesKHR,
                c"vkGetMemoryFdPropertiesKHR"
            ),
            create_cmd_pool: load!(PFN_vkCreateCommandPool, c"vkCreateCommandPool"),
            destroy_cmd_pool: load!(PFN_vkDestroyCommandPool, c"vkDestroyCommandPool"),
            alloc_cmd_bufs: load!(PFN_vkAllocateCommandBuffers, c"vkAllocateCommandBuffers"),
            create_fence: load!(PFN_vkCreateFence, c"vkCreateFence"),
            destroy_fence: load!(PFN_vkDestroyFence, c"vkDestroyFence"),
            reset_fences: load!(PFN_vkResetFences, c"vkResetFences"),
            wait_fences: load!(PFN_vkWaitForFences, c"vkWaitForFences"),
            reset_cb: load!(PFN_vkResetCommandBuffer, c"vkResetCommandBuffer"),
            begin_cb: load!(PFN_vkBeginCommandBuffer, c"vkBeginCommandBuffer"),
            end_cb: load!(PFN_vkEndCommandBuffer, c"vkEndCommandBuffer"),
            queue_submit: load!(PFN_vkQueueSubmit, c"vkQueueSubmit"),
            create_buf: load!(PFN_vkCreateBuffer, c"vkCreateBuffer"),
            destroy_buf: load!(PFN_vkDestroyBuffer, c"vkDestroyBuffer"),
            get_buf_req: load!(
                PFN_vkGetBufferMemoryRequirements,
                c"vkGetBufferMemoryRequirements"
            ),
            alloc_mem: load!(PFN_vkAllocateMemory, c"vkAllocateMemory"),
            free_mem: load!(PFN_vkFreeMemory, c"vkFreeMemory"),
            bind_buf: load!(PFN_vkBindBufferMemory, c"vkBindBufferMemory"),
            map_mem: load!(PFN_vkMapMemory, c"vkMapMemory"),
            create_img: load!(PFN_vkCreateImage, c"vkCreateImage"),
            destroy_img: load!(PFN_vkDestroyImage, c"vkDestroyImage"),
            get_img_req: load!(
                PFN_vkGetImageMemoryRequirements,
                c"vkGetImageMemoryRequirements"
            ),
            bind_img: load!(PFN_vkBindImageMemory, c"vkBindImageMemory"),
            create_view: load!(PFN_vkCreateImageView, c"vkCreateImageView"),
            destroy_view: load!(PFN_vkDestroyImageView, c"vkDestroyImageView"),
            create_rp: load!(PFN_vkCreateRenderPass, c"vkCreateRenderPass"),
            destroy_rp: load!(PFN_vkDestroyRenderPass, c"vkDestroyRenderPass"),
            create_fb: load!(PFN_vkCreateFramebuffer, c"vkCreateFramebuffer"),
            destroy_fb: load!(PFN_vkDestroyFramebuffer, c"vkDestroyFramebuffer"),
            cmd_barrier: load!(PFN_vkCmdPipelineBarrier, c"vkCmdPipelineBarrier"),
            cmd_clear_color: load!(PFN_vkCmdClearColorImage, c"vkCmdClearColorImage"),
            cmd_copy_buf_to_img: load!(PFN_vkCmdCopyBufferToImage, c"vkCmdCopyBufferToImage"),
            cmd_copy_img_to_buf: load!(PFN_vkCmdCopyImageToBuffer, c"vkCmdCopyImageToBuffer"),
            cmd_begin_rp: load!(PFN_vkCmdBeginRenderPass, c"vkCmdBeginRenderPass"),
            cmd_clear_attach: load!(PFN_vkCmdClearAttachments, c"vkCmdClearAttachments"),
            cmd_end_rp: load!(PFN_vkCmdEndRenderPass, c"vkCmdEndRenderPass"),
        }
    }
}

/// Independent verifying Vulkan device opened through the system Vulkan loader.
#[expect(
    missing_debug_implementations,
    reason = "holds raw Vulkan handles and function tables"
)]
pub struct VkVerifier {
    _lib: DynLib,
    inst: VkInstance,
    destroy_instance: <PFN_vkDestroyInstance as VkPfn>::Fn,
    dev: VkDevice,
    queue: VkQueue,
    qf: u32,
    pool: VkCommandPool,
    cb: VkCommandBuffer,
    fence: VkFence,
    mem_props: VkPhysicalDeviceMemoryProperties,
    /// Selected physical device name.
    pub name: String,
    /// Selected physical device vendor ID.
    pub vendor_id: u32,
    /// Selected physical device `VkDriverId`.
    pub driver_id: VkDriverId,
    fns: VkDevFns,
}

struct SelectedPd {
    pd: VkPhysicalDevice,
    name: String,
    vendor_id: u32,
    driver_id: VkDriverId,
    mem_props: VkPhysicalDeviceMemoryProperties,
    qf: u32,
}

unsafe fn select_matching_pd(
    gipa: <PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    inst: VkInstance,
    want_rdev: u64,
) -> SelectedPd {
    // SAFETY: `inst` is a live Vulkan 1.1 instance.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(format_args!("{e}")));
    // SAFETY: `inst` is a live Vulkan 1.1 instance.
    let get_p2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties2",
        )
    }
    .unwrap_or_else(|e| fatal(format_args!("{e}")));
    // SAFETY: `inst` is a live Vulkan 1.1 instance.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| fatal(format_args!("{e}")));
    // SAFETY: `inst` is a live Vulkan 1.1 instance.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| fatal(format_args!("{e}")));

    let mut count = 16_u32;
    let mut pds = [vk_null::<VkPhysicalDevice>(); 16];
    // SAFETY: `pds` holds 16 slots.
    vk_check("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut count, pds.as_mut_ptr())
    });

    let want_maj = i64::from(dev_major(want_rdev));
    let want_min = i64::from(dev_minor(want_rdev));
    for pd in pds.into_iter().take(usize_from_u32(count)) {
        let mut driver: VkPhysicalDeviceDriverProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        let mut drm: VkPhysicalDeviceDrmPropertiesEXT = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        drm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
        drm.pNext = (&raw mut driver).cast::<c_void>();
        let mut p2: VkPhysicalDeviceProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = (&raw mut drm).cast::<c_void>();
        // SAFETY: `pd` and chained structs are valid.
        unsafe { get_p2(pd, &raw mut p2) };
        if p2.properties.vendorID != 0x10de {
            continue;
        }
        if drm.hasRender != 0 && (drm.renderMajor != want_maj || drm.renderMinor != want_min) {
            continue;
        }
        let mut mem_props: VkPhysicalDeviceMemoryProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `pd` is valid.
        unsafe { get_mp(pd, &raw mut mem_props) };

        let mut qn = 16_u32;
        let mut qfp = [VkQueueFamilyProperties {
            queueFlags: 0,
            queueCount: 0,
            timestampValidBits: 0,
            minImageTransferGranularity: VkExtent3D {
                width: 0,
                height: 0,
                depth: 0,
            },
        }; 16];
        // SAFETY: `qfp` holds 16 entries.
        unsafe { get_qf(pd, &raw mut qn, qfp.as_mut_ptr()) };
        let qf = qfp
            .iter()
            .take(usize_from_u32(qn))
            .position(|q| (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
            .and_then(|i| u32::try_from(i).ok())
            .unwrap_or_else(|| fatal(format_args!("no graphics queue family on verifier GPU")));
        return SelectedPd {
            pd,
            name: cbuf_to_string(&p2.properties.deviceName),
            vendor_id: p2.properties.vendorID,
            driver_id: driver.driverID,
            mem_props,
            qf,
        };
    }
    fatal(format_args!(
        "loader has no NVIDIA device for the render node"
    ));
}

unsafe fn create_verifier_device(
    create_device: <PFN_vkCreateDevice as VkPfn>::Fn,
    dev_proc: <vk_test_sys::PFN_vkGetDeviceProcAddr as VkPfn>::Fn,
    sel: &SelectedPd,
) -> (
    VkDevice,
    VkQueue,
    VkCommandPool,
    VkCommandBuffer,
    VkFence,
    VkDevFns,
) {
    let prio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: sel.qf,
        queueCount: 1,
        pQueuePriorities: &raw const prio,
    };
    let exts: [*const c_char; 4] = [
        c"VK_KHR_external_memory_fd".as_ptr(),
        c"VK_EXT_external_memory_dma_buf".as_ptr(),
        c"VK_EXT_image_drm_format_modifier".as_ptr(),
        c"VK_KHR_image_format_list".as_ptr(),
    ];
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 4,
        ppEnabledExtensionNames: exts.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    let mut dev: VkDevice = vk_null();
    // SAFETY: `sel.pd` and `dci` are valid.
    vk_check("vkCreateDevice", unsafe {
        create_device(sel.pd, &raw const dci, ptr::null(), &raw mut dev)
    });
    // SAFETY: `dev` is live.
    let fns = unsafe { VkDevFns::load(dev_proc, dev) };
    let mut queue: VkQueue = vk_null();
    // SAFETY: `dev` has queue 0 in `sel.qf`.
    unsafe { (fns.get_queue)(dev, sel.qf, 0, &raw mut queue) };

    let pci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: sel.qf,
    };
    let mut pool: VkCommandPool = vk_null();
    // SAFETY: `dev` and `pci` are valid.
    vk_check("vkCreateCommandPool", unsafe {
        (fns.create_cmd_pool)(dev, &raw const pci, ptr::null(), &raw mut pool)
    });
    let cai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cb: VkCommandBuffer = vk_null();
    // SAFETY: `dev` and `cai` are valid.
    vk_check("vkAllocateCommandBuffers", unsafe {
        (fns.alloc_cmd_bufs)(dev, &raw const cai, &raw mut cb)
    });
    let fci = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut fence: VkFence = vk_null();
    // SAFETY: `dev` and `fci` are valid.
    vk_check("vkCreateFence", unsafe {
        (fns.create_fence)(dev, &raw const fci, ptr::null(), &raw mut fence)
    });
    (dev, queue, pool, cb, fence, fns)
}

impl VkVerifier {
    /// Opens the system Vulkan loader, selects the NVIDIA GPU matching `want_rdev`, and creates a
    /// graphics device with dma-buf + DRM-modifier extensions.
    pub fn open(app_name: &CStr, want_rdev: u64) -> Self {
        let lib = DynLib::open(LOADER_SONAME).unwrap_or_else(|e| fatal(format_args!("{e}")));
        // SAFETY: `vkGetInstanceProcAddr` matches its Vulkan core signature.
        let gipa: <PFN_vkGetInstanceProcAddr as VkPfn>::Fn =
            unsafe { lib.dlsym_fn(c"vkGetInstanceProcAddr") }
                .unwrap_or_else(|| fatal(format_args!("missing vkGetInstanceProcAddr")));
        // SAFETY: global command lookup with null instance.
        let create_inst =
            unsafe { instance_pfn::<PFN_vkCreateInstance>(gipa, vk_null(), c"vkCreateInstance") }
                .unwrap_or_else(|e| fatal(format_args!("{e}")));

        let app = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: 0,
            pEngineName: ptr::null(),
            engineVersion: 0,
            apiVersion: VK_TEST_SYS_VK_API_VERSION_1_1,
        };
        let ici = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &raw const app,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        let mut inst: VkInstance = vk_null();
        // SAFETY: `ici` and `inst` are valid.
        vk_check("vkCreateInstance", unsafe {
            create_inst(&raw const ici, ptr::null(), &raw mut inst)
        });
        // SAFETY: `inst` is live.
        let destroy_instance =
            unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
                .unwrap_or_else(|e| fatal(format_args!("{e}")));
        // SAFETY: `inst` is live.
        let create_device =
            unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
                .unwrap_or_else(|e| fatal(format_args!("{e}")));
        // SAFETY: `inst` is live.
        let dev_proc =
            unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(format_args!("{e}")));

        // SAFETY: `gipa` and `inst` are live.
        let sel = unsafe { select_matching_pd(gipa, inst, want_rdev) };
        // SAFETY: `create_device`, `dev_proc`, and `sel` are valid.
        let (dev, queue, pool, cb, fence, fns) =
            unsafe { create_verifier_device(create_device, dev_proc, &sel) };

        Self {
            _lib: lib,
            inst,
            destroy_instance,
            dev,
            queue,
            qf: sel.qf,
            pool,
            cb,
            fence,
            mem_props: sel.mem_props,
            name: sel.name,
            vendor_id: sel.vendor_id,
            driver_id: sel.driver_id,
            fns,
        }
    }

    /// Returns `true` when the verifying device is NVIDIA Mesa NVK.
    pub const fn is_nvk(&self) -> bool {
        self.vendor_id == 0x10de && self.driver_id == VK_DRIVER_ID_MESA_NVK
    }

    /// Finds a memory type matching `type_bits`, requiring `want`, and excluding `avoid`.
    pub fn find_mem_type(
        &self,
        type_bits: u32,
        want: VkMemoryPropertyFlags,
        avoid: VkMemoryPropertyFlags,
    ) -> Option<u32> {
        for i in 0..self.mem_props.memoryTypeCount {
            let flags = self.mem_props.memoryTypes[usize_from_u32(i)].propertyFlags;
            if (type_bits & (1_u32 << i)) != 0 && (flags & want) == want && (flags & avoid) == 0 {
                return Some(i);
            }
        }
        None
    }

    /// Creates a persistently mapped host-visible buffer, returning `None` if no matching memory
    /// type exists.
    pub fn create_host_buf(
        &self,
        size: usize,
        want: VkMemoryPropertyFlags,
        avoid: VkMemoryPropertyFlags,
    ) -> Option<HostBuf> {
        let dev_size = VkDeviceSize::try_from(size).unwrap_or(u64::MAX);
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: dev_size,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: VkBuffer = vk_null();
        // SAFETY: `self.dev` and `bci` are valid.
        vk_check("vkCreateBuffer", unsafe {
            (self.fns.create_buf)(self.dev, &raw const bci, ptr::null(), &raw mut buf)
        });
        let mut req: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `buf` is valid.
        unsafe { (self.fns.get_buf_req)(self.dev, buf, &raw mut req) };
        let Some(mt) = self.find_mem_type(req.memoryTypeBits, want, avoid) else {
            // SAFETY: clean up buffer on missing memory type.
            unsafe { (self.fns.destroy_buf)(self.dev, buf, ptr::null()) };
            return None;
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mt,
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `mai` are valid.
        vk_check("vkAllocateMemory", unsafe {
            (self.fns.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `buf` and `mem` are live.
        vk_check("vkBindBufferMemory", unsafe {
            (self.fns.bind_buf)(self.dev, buf, mem, 0)
        });
        let mut ptr_raw: *mut c_void = ptr::null_mut();
        // SAFETY: `mem` is host-visible.
        vk_check("vkMapMemory", unsafe {
            (self.fns.map_mem)(self.dev, mem, 0, VK_WHOLE_SIZE, 0, &raw mut ptr_raw)
        });
        Some(HostBuf {
            buf,
            mem,
            ptr: ptr_raw.cast::<u8>(),
            size,
        })
    }

    /// Destroys a [`HostBuf`] created on `self`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consumes HostBuf handle so callers cannot reuse freed Vulkan resources"
    )]
    pub fn destroy_host_buf(&self, hb: HostBuf) {
        // SAFETY: `hb.buf` belongs to `self.dev`.
        unsafe { (self.fns.destroy_buf)(self.dev, hb.buf, ptr::null()) };
        // SAFETY: `hb.mem` belongs to `self.dev`.
        unsafe { (self.fns.free_mem)(self.dev, hb.mem, ptr::null()) };
    }

    fn create_dmabuf_image(&self, desc: DmabufDesc) -> Option<VkImage> {
        let plane = VkSubresourceLayout {
            offset: 0,
            size: 0,
            rowPitch: u64::from(desc.stride),
            arrayPitch: 0,
            depthPitch: 0,
        };
        let drm_ci = VkImageDrmFormatModifierExplicitCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            pNext: ptr::null(),
            drmFormatModifier: desc.modifier,
            drmFormatModifierPlaneCount: 1,
            pPlaneLayouts: &raw const plane,
        };
        let ext_ci = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: (&raw const drm_ci).cast::<c_void>(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if desc.as_attachment {
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        let ici = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: (&raw const ext_ci).cast::<c_void>(),
            flags: 0,
            imageType: VK_IMAGE_TYPE_2D,
            format: desc.format,
            extent: VkExtent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut img: VkImage = vk_null();
        // SAFETY: `self.dev` and `ici` are valid.
        let r =
            unsafe { (self.fns.create_img)(self.dev, &raw const ici, ptr::null(), &raw mut img) };
        (r == VK_SUCCESS).then_some(img)
    }

    fn create_color_view(&self, img: VkImage, format: VkFormat) -> Option<VkImageView> {
        let vci = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            image: img,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format,
            components: VkComponentMapping {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            },
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        let mut view: VkImageView = vk_null();
        // SAFETY: `img` is bound and valid.
        let r =
            unsafe { (self.fns.create_view)(self.dev, &raw const vci, ptr::null(), &raw mut view) };
        (r == VK_SUCCESS).then_some(view)
    }

    /// Imports a single-plane dma-buf described by `desc` as a `VkImage`.
    pub fn import_dmabuf(&self, desc: DmabufDesc) -> Option<ImportedImage> {
        let img = self.create_dmabuf_image(desc)?;
        let mut req: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `img` is valid.
        unsafe { (self.fns.get_img_req)(self.dev, img, &raw mut req) };

        let mut fdp = VkMemoryFdPropertiesKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            memoryTypeBits: 0,
        };
        // SAFETY: `desc.fd` is a valid dma-buf descriptor.
        if unsafe {
            (self.fns.get_fd_props)(
                self.dev,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                desc.fd,
                &raw mut fdp,
            )
        } != VK_SUCCESS
        {
            // SAFETY: clean up `img` on failure.
            unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
            return None;
        }
        let Some(mt) = self.find_mem_type(req.memoryTypeBits & fdp.memoryTypeBits, 0, 0) else {
            // SAFETY: clean up `img` on failure.
            unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
            return None;
        };

        // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` duplicates `desc.fd` for Vulkan import ownership transfer.
        let dup_fd = unsafe { libc::fcntl(desc.fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            // SAFETY: clean up `img` on failure.
            unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
            return None;
        }
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::null(),
            image: img,
            buffer: vk_null(),
        };
        let imp = VkImportMemoryFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            pNext: (&raw const ded).cast::<c_void>(),
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            fd: dup_fd,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const imp).cast::<c_void>(),
            allocationSize: req.size,
            memoryTypeIndex: mt,
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `mai` are valid; on success Vulkan takes ownership of `dup_fd`.
        if unsafe { (self.fns.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem) }
            != VK_SUCCESS
        {
            // SAFETY: `alloc_mem` failed, so caller still owns `dup_fd`.
            unsafe { libc::close(dup_fd) };
            // SAFETY: clean up `img` on failure.
            unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
            return None;
        }
        // SAFETY: `img` and `mem` are live.
        if unsafe { (self.fns.bind_img)(self.dev, img, mem, 0) } != VK_SUCCESS {
            // SAFETY: clean up `mem`.
            unsafe { (self.fns.free_mem)(self.dev, mem, ptr::null()) };
            // SAFETY: clean up `img`.
            unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
            return None;
        }

        let view = if desc.as_attachment {
            let Some(v) = self.create_color_view(img, desc.format) else {
                // SAFETY: clean up `mem`.
                unsafe { (self.fns.free_mem)(self.dev, mem, ptr::null()) };
                // SAFETY: clean up `img`.
                unsafe { (self.fns.destroy_img)(self.dev, img, ptr::null()) };
                return None;
            };
            v
        } else {
            vk_null()
        };
        Some(ImportedImage {
            img,
            mem,
            view,
            mem_type_bits: fdp.memoryTypeBits,
        })
    }

    /// Destroys an [`ImportedImage`] created on `self`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consumes ImportedImage handle so callers cannot reuse destroyed Vulkan objects"
    )]
    pub fn unimport(&self, im: ImportedImage) {
        if im.view != vk_null() {
            // SAFETY: `im.view` belongs to `self.dev`.
            unsafe { (self.fns.destroy_view)(self.dev, im.view, ptr::null()) };
        }
        // SAFETY: `im.img` belongs to `self.dev`.
        unsafe { (self.fns.destroy_img)(self.dev, im.img, ptr::null()) };
        // SAFETY: `im.mem` belongs to `self.dev`.
        unsafe { (self.fns.free_mem)(self.dev, im.mem, ptr::null()) };
    }

    fn begin_cmd(&self) {
        // SAFETY: `self.cb` is idle.
        vk_check("vkResetCommandBuffer", unsafe {
            (self.fns.reset_cb)(self.cb, 0)
        });
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `self.cb` is reset.
        vk_check("vkBeginCommandBuffer", unsafe {
            (self.fns.begin_cb)(self.cb, &raw const bi)
        });
    }

    fn submit_wait(&self) {
        // SAFETY: `self.cb` is recording.
        vk_check("vkEndCommandBuffer", unsafe { (self.fns.end_cb)(self.cb) });
        // SAFETY: `self.fence` is idle.
        vk_check("vkResetFences", unsafe {
            (self.fns.reset_fences)(self.dev, 1, &raw const self.fence)
        });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const self.cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `self.queue`, `si`, and `self.fence` are valid.
        vk_check("vkQueueSubmit", unsafe {
            (self.fns.queue_submit)(self.queue, 1, &raw const si, self.fence)
        });
        // SAFETY: wait for GPU completion.
        vk_check("vkWaitForFences", unsafe {
            (self.fns.wait_fences)(self.dev, 1, &raw const self.fence, 1, u64::MAX)
        });
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors VkImageMemoryBarrier transition parameters directly"
    )]
    fn img_barrier(
        &self,
        img: VkImage,
        old_layout: VkImageLayout,
        new_layout: VkImageLayout,
        src_qf: u32,
        dst_qf: u32,
        src_access: u32,
        dst_access: u32,
        src_stage: VkPipelineStageFlags,
        dst_stage: VkPipelineStageFlags,
    ) {
        let bar = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: src_access,
            dstAccessMask: dst_access,
            oldLayout: old_layout,
            newLayout: new_layout,
            srcQueueFamilyIndex: src_qf,
            dstQueueFamilyIndex: dst_qf,
            image: img,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        // SAFETY: `self.cb` is recording and `img` is live.
        unsafe {
            (self.fns.cmd_barrier)(
                self.cb,
                src_stage,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const bar,
            );
        }
    }

    /// Reads an external dma-buf image `im` (`w x h`) into `dst`.
    pub fn gpu_read(&self, im: &ImportedImage, width: u32, height: u32, dst: &HostBuf) {
        let img = im.img;
        self.begin_cmd();
        self.img_barrier(
            img,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            self.qf,
            0,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
        );
        let region = VkBufferImageCopy {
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
                width,
                height,
                depth: 1,
            },
        };
        // SAFETY: `self.cb` is recording; `img` and `dst.buf` are valid.
        unsafe {
            (self.fns.cmd_copy_img_to_buf)(
                self.cb,
                img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst.buf,
                1,
                &raw const region,
            );
        }
        self.img_barrier(
            img,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            self.qf,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            VK_ACCESS_TRANSFER_READ_BIT,
            0,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        );
        self.submit_wait();
    }

    /// Writes `im` (`w x h`) via either `vkCmdClearColorImage` (when `clear` is `Some`) or
    /// `vkCmdCopyBufferToImage` from `src`.
    pub fn gpu_write(
        &self,
        im: &ImportedImage,
        width: u32,
        height: u32,
        clear: Option<[f32; 4]>,
        src: Option<&HostBuf>,
    ) {
        let img = im.img;
        self.begin_cmd();
        self.img_barrier(
            img,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            self.qf,
            0,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
        );
        if let Some(rgba) = clear {
            let color = VkClearColorValue { float32: rgba };
            let range = VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            // SAFETY: `self.cb` is recording and `img` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                (self.fns.cmd_clear_color)(
                    self.cb,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    &raw const color,
                    1,
                    &raw const range,
                );
            }
        } else if let Some(hb) = src {
            let region = VkBufferImageCopy {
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
                    width,
                    height,
                    depth: 1,
                },
            };
            // SAFETY: `self.cb` is recording; `hb.buf` and `img` are valid.
            unsafe {
                (self.fns.cmd_copy_buf_to_img)(
                    self.cb,
                    hb.buf,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                );
            }
        }
        self.img_barrier(
            img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            self.qf,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            0,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        );
        self.submit_wait();
    }

    fn create_load_store_rp_and_fb(
        &self,
        view: VkImageView,
        format: VkFormat,
        width: u32,
        height: u32,
    ) -> (VkRenderPass, VkFramebuffer) {
        let att = VkAttachmentDescription {
            flags: 0,
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_LOAD,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_LOAD,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_STORE,
            initialLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        let aref = VkAttachmentReference {
            attachment: 0,
            layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        let sub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &raw const aref,
            pResolveAttachments: ptr::null(),
            pDepthStencilAttachment: ptr::null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: ptr::null(),
        };
        let rpci = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            attachmentCount: 1,
            pAttachments: &raw const att,
            subpassCount: 1,
            pSubpasses: &raw const sub,
            dependencyCount: 0,
            pDependencies: ptr::null(),
        };
        let mut rp: VkRenderPass = vk_null();
        // SAFETY: `self.dev` and `rpci` are valid.
        vk_check("vkCreateRenderPass", unsafe {
            (self.fns.create_rp)(self.dev, &raw const rpci, ptr::null(), &raw mut rp)
        });
        let fci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            renderPass: rp,
            attachmentCount: 1,
            pAttachments: &raw const view,
            width,
            height,
            layers: 1,
        };
        let mut fb: VkFramebuffer = vk_null();
        // SAFETY: `rp` and `view` are valid.
        vk_check("vkCreateFramebuffer", unsafe {
            (self.fns.create_fb)(self.dev, &raw const fci, ptr::null(), &raw mut fb)
        });
        (rp, fb)
    }

    /// Renders a solid colour rectangle `rect` into `im` via a Vulkan render pass and
    /// `vkCmdClearAttachments`, preserving pixels outside `rect`.
    pub fn render_rect(
        &self,
        im: &ImportedImage,
        format: VkFormat,
        width: u32,
        height: u32,
        rect: Rect,
        colour: Colour,
    ) {
        let (rp, fb) = self.create_load_store_rp_and_fb(im.view, format, width, height);

        self.begin_cmd();
        self.img_barrier(
            im.img,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            self.qf,
            0,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        );
        let rbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: ptr::null(),
            renderPass: rp,
            framebuffer: fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width, height },
            },
            clearValueCount: 0,
            pClearValues: ptr::null(),
        };
        // SAFETY: `self.cb`, `rp`, and `fb` are valid.
        unsafe { (self.fns.cmd_begin_rp)(self.cb, &raw const rbi, VK_SUBPASS_CONTENTS_INLINE) };
        if !rect.is_empty() {
            let ca = VkClearAttachment {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                colorAttachment: 0,
                clearValue: VkClearValue {
                    color: VkClearColorValue {
                        float32: colour.rgba_f32(),
                    },
                },
            };
            let cr = VkClearRect {
                rect: VkRect2D {
                    offset: VkOffset2D {
                        x: i32::try_from(rect.x0).unwrap_or(0),
                        y: i32::try_from(rect.y0).unwrap_or(0),
                    },
                    extent: VkExtent2D {
                        width: rect.x1 - rect.x0,
                        height: rect.y1 - rect.y0,
                    },
                },
                baseArrayLayer: 0,
                layerCount: 1,
            };
            // SAFETY: inside an active render pass with colour attachment 0.
            unsafe { (self.fns.cmd_clear_attach)(self.cb, 1, &raw const ca, 1, &raw const cr) };
        }
        // SAFETY: matches `cmd_begin_rp`.
        unsafe { (self.fns.cmd_end_rp)(self.cb) };
        self.img_barrier(
            im.img,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            self.qf,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            0,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        );
        self.submit_wait();

        // SAFETY: `fb` is idle after `submit_wait`.
        unsafe { (self.fns.destroy_fb)(self.dev, fb, ptr::null()) };
        // SAFETY: `rp` is idle after `submit_wait`.
        unsafe { (self.fns.destroy_rp)(self.dev, rp, ptr::null()) };
    }
}

impl Drop for VkVerifier {
    fn drop(&mut self) {
        // SAFETY: `self.fence` belongs to `self.dev`.
        unsafe { (self.fns.destroy_fence)(self.dev, self.fence, ptr::null()) };
        // SAFETY: `self.pool` belongs to `self.dev`.
        unsafe { (self.fns.destroy_cmd_pool)(self.dev, self.pool, ptr::null()) };
        // SAFETY: `self.dev` belongs to `self.inst`.
        unsafe { (self.fns.destroy_device)(self.dev, ptr::null()) };
        // SAFETY: `self.inst` is live.
        unsafe { (self.destroy_instance)(self.inst, ptr::null()) };
    }
}
