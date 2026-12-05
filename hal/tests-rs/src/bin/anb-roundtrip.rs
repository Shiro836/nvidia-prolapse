// SPDX-License-Identifier: MIT
//! Host/Android test of `vulkan.nvidia.so`'s `VK_ANDROID_native_buffer` path on the real GPU.
//!
//! Usage:
//! `anb-roundtrip [HAL.so] [--api 1.0|1.1] [--linear] [--allow-synchronous-submit] [--bounded]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::ptr;

use hal_tests::checks::{Checks, fatal, must_vkr, vkr};
use hal_tests::hal::{HalSession, has_dispatch_magic};
use nv_rm_core::conv::usize_from_u32;
use vk_probes::io_util::{
    cbuf_eq, cbuf_to_string, out, outln, vk_version_major, vk_version_minor, vk_version_patch,
};
use vk_probes::sys::{
    FdSnapshot, close_fd, count_fds_matching, disable_mesa_shader_cache, fd_size, fd_target,
    now_ms, open_fd_count, poll_in, query_sync_file_info,
};
use vk_probes::vk::{
    MappedMem, VkHandle, VkPfn, device_pfn, find_memory_type, instance_pfn, resolve_gdpa,
    select_nvidia_pd, vk_null,
};
use vk_test_sys::{
    CROS_GRALLOC_MAGIC, DRV_MAX_FDS, PFN_vkAcquireImageANDROID, PFN_vkAllocateCommandBuffers,
    PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer, PFN_vkBindBufferMemory, PFN_vkBindImageMemory,
    PFN_vkBindImageMemory2, PFN_vkCmdClearColorImage, PFN_vkCmdCopyBufferToImage,
    PFN_vkCmdCopyImageToBuffer, PFN_vkCmdFillBuffer, PFN_vkCmdPipelineBarrier, PFN_vkCreateBuffer,
    PFN_vkCreateCommandPool, PFN_vkCreateDevice, PFN_vkCreateFence, PFN_vkCreateImage,
    PFN_vkCreateSemaphore, PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDevice,
    PFN_vkDestroyFence, PFN_vkDestroyImage, PFN_vkDestroyInstance, PFN_vkDestroySemaphore,
    PFN_vkEndCommandBuffer, PFN_vkEnumerateDeviceExtensionProperties,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceQueue, PFN_vkGetFenceFdKHR, PFN_vkGetFenceStatus,
    PFN_vkGetImageDrmFormatModifierPropertiesEXT, PFN_vkGetImageMemoryRequirements2,
    PFN_vkGetImageSubresourceLayout, PFN_vkGetMemoryFdKHR,
    PFN_vkGetPhysicalDeviceFormatProperties2, PFN_vkGetPhysicalDeviceImageFormatProperties2,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceProperties2, PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    PFN_vkGetSwapchainGrallocUsage2ANDROID, PFN_vkGetSwapchainGrallocUsageANDROID, PFN_vkMapMemory,
    PFN_vkQueueSignalReleaseImageANDROID, PFN_vkQueueSubmit, PFN_vkQueueWaitIdle,
    PFN_vkResetCommandBuffer, PFN_vkResetFences, PFN_vkWaitForFences, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DRIVER_ID_MESA_NVK,
    VK_DRIVER_ID_NVIDIA_PROPRIETARY, VK_ERROR_EXTENSION_NOT_PRESENT, VK_ERROR_FORMAT_NOT_SUPPORTED,
    VK_ERROR_INVALID_EXTERNAL_HANDLE, VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
    VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    VK_FALSE, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_INCOMPLETE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NOT_READY, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
    VK_QUEUE_GRAPHICS_BIT, VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
    VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
    VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
    VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
    VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS, VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID,
    VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL, VK_TEST_SYS_DRM_FORMAT_ABGR8888,
    VK_TEST_SYS_DRM_FORMAT_ARGB8888, VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
    VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC, VK_TEST_SYS_NATIVE_HANDLE_T_SIZE,
    VK_TEST_SYS_VK_API_VERSION_1_0, VK_TEST_SYS_VK_API_VERSION_1_1, VK_TEST_SYS_VK_API_VERSION_1_2,
    VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TEST_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
    VK_TEST_SYS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID,
    VK_TEST_SYS_VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID, VK_TRUE, VK_WHOLE_SIZE,
    VkApplicationInfo, VkBindImageMemoryInfo, VkBindImageMemorySwapchainInfoKHR, VkBuffer,
    VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier, VkBufferUsageFlags,
    VkClearColorValue, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkDevice, VkDeviceCreateInfo, VkDeviceMemory,
    VkDeviceQueueCreateInfo, VkDeviceQueueGlobalPriorityCreateInfoKHR, VkDeviceSize,
    VkDrmFormatModifierPropertiesEXT, VkDrmFormatModifierPropertiesListEXT,
    VkExportFenceCreateInfo, VkExportMemoryAllocateInfo, VkExtensionProperties, VkExtent3D,
    VkExternalImageFormatProperties, VkExternalMemoryImageCreateInfo, VkFence, VkFenceCreateInfo,
    VkFenceGetFdInfoKHR, VkFormatProperties2, VkImage, VkImageCreateInfo,
    VkImageDrmFormatModifierListCreateInfoEXT, VkImageDrmFormatModifierPropertiesEXT,
    VkImageFormatProperties2, VkImageLayout, VkImageMemoryBarrier, VkImageMemoryRequirementsInfo2,
    VkImageSubresource, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImageSwapchainCreateInfoKHR, VkImageUsageFlags, VkInstance, VkInstanceCreateInfo,
    VkMemoryAllocateInfo, VkMemoryDedicatedAllocateInfo, VkMemoryDedicatedRequirements,
    VkMemoryGetFdInfoKHR, VkMemoryPropertyFlags, VkMemoryRequirements, VkMemoryRequirements2,
    VkNativeBufferANDROID, VkNativeBufferUsage2ANDROID, VkOffset3D, VkPhysicalDevice,
    VkPhysicalDeviceDriverProperties, VkPhysicalDeviceExternalImageFormatInfo,
    VkPhysicalDeviceIDProperties, VkPhysicalDeviceImageDrmFormatModifierInfoEXT,
    VkPhysicalDeviceImageFormatInfo2, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDevicePresentationPropertiesANDROID, VkPhysicalDeviceProperties2,
    VkPipelineStageFlags, VkQueue, VkQueueFamilyProperties, VkSemaphore, VkSemaphoreCreateInfo,
    VkSubmitInfo, VkSubresourceLayout, VkSwapchainImageCreateInfoANDROID, VkSwapchainKHR,
    cros_gralloc_handle, native_handle_t,
};

const W: u32 = 256;
const H: u32 = 256;
const IMG_BYTES: usize = 256 * 256 * 4;
static RNG: VkImageSubresourceRange = VkImageSubresourceRange {
    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
    baseMipLevel: 0,
    levelCount: 1,
    baseArrayLayer: 0,
    layerCount: 1,
};

struct HostBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    mapped: MappedMem,
}

#[repr(C, align(8))]
struct AlignedHandle(cros_gralloc_handle);

impl AlignedHandle {
    fn as_native(&self) -> *const native_handle_t {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "AlignedHandle enforces 8-byte alignment for the leading native_handle_t"
        )]
        (&raw const self.0).cast::<native_handle_t>()
    }
}

struct AnbDev {
    dev: VkDevice,
    queue: VkQueue,
    pool: VkCommandPool,
    cmd: VkCommandBuffer,
    memprops: VkPhysicalDeviceMemoryProperties,
    create_image: <PFN_vkCreateImage as VkPfn>::Fn,
    destroy_image: <PFN_vkDestroyImage as VkPfn>::Fn,
    alloc_mem: <PFN_vkAllocateMemory as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    bind_img: <PFN_vkBindImageMemory as VkPfn>::Fn,
    bind_img2: <PFN_vkBindImageMemory2 as VkPfn>::Fn,
    get_img_req2: <PFN_vkGetImageMemoryRequirements2 as VkPfn>::Fn,
    get_mem_fd: <PFN_vkGetMemoryFdKHR as VkPfn>::Fn,
    get_img_mod: <PFN_vkGetImageDrmFormatModifierPropertiesEXT as VkPfn>::Fn,
    get_img_layout: <PFN_vkGetImageSubresourceLayout as VkPfn>::Fn,
    create_buf: <PFN_vkCreateBuffer as VkPfn>::Fn,
    destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    get_buf_req: <PFN_vkGetBufferMemoryRequirements as VkPfn>::Fn,
    bind_buf: <PFN_vkBindBufferMemory as VkPfn>::Fn,
    map_mem: <PFN_vkMapMemory as VkPfn>::Fn,
    destroy_pool: <PFN_vkDestroyCommandPool as VkPfn>::Fn,
    alloc_cb: <PFN_vkAllocateCommandBuffers as VkPfn>::Fn,
    begin_cb: <PFN_vkBeginCommandBuffer as VkPfn>::Fn,
    end_cb: <PFN_vkEndCommandBuffer as VkPfn>::Fn,
    reset_cb: <PFN_vkResetCommandBuffer as VkPfn>::Fn,
    cmd_barrier: <PFN_vkCmdPipelineBarrier as VkPfn>::Fn,
    cmd_clear: <PFN_vkCmdClearColorImage as VkPfn>::Fn,
    cmd_copy_i2b: <PFN_vkCmdCopyImageToBuffer as VkPfn>::Fn,
    cmd_copy_b2i: <PFN_vkCmdCopyBufferToImage as VkPfn>::Fn,
    cmd_fill: <PFN_vkCmdFillBuffer as VkPfn>::Fn,
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    queue_wait_idle: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    create_fence: <PFN_vkCreateFence as VkPfn>::Fn,
    destroy_fence: <PFN_vkDestroyFence as VkPfn>::Fn,
    wait_fences: <PFN_vkWaitForFences as VkPfn>::Fn,
    reset_fences: <PFN_vkResetFences as VkPfn>::Fn,
    get_fence_status: <PFN_vkGetFenceStatus as VkPfn>::Fn,
    get_fence_fd: <PFN_vkGetFenceFdKHR as VkPfn>::Fn,
    create_sem: <PFN_vkCreateSemaphore as VkPfn>::Fn,
    destroy_sem: <PFN_vkDestroySemaphore as VkPfn>::Fn,
    destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
    get_gralloc_usage: <PFN_vkGetSwapchainGrallocUsageANDROID as VkPfn>::Fn,
    get_gralloc_usage2: <PFN_vkGetSwapchainGrallocUsage2ANDROID as VkPfn>::Fn,
    acquire_image: <PFN_vkAcquireImageANDROID as VkPfn>::Fn,
    signal_release: <PFN_vkQueueSignalReleaseImageANDROID as VkPfn>::Fn,
}

impl AnbDev {
    fn mem_type(&self, bits: u32, want: VkMemoryPropertyFlags) -> u32 {
        find_memory_type(&self.memprops, bits, want, 0).unwrap_or_else(|| {
            fatal(format!(
                "no memory type in 0x{bits:x} with flags 0x{want:x}"
            ))
        })
    }

    fn begin(&self) {
        // SAFETY: `self.cmd` is idle.
        must_vkr("ResetCommandBuffer", unsafe {
            (self.reset_cb)(self.cmd, 0)
        });
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `self.cmd` and `bi` are valid.
        must_vkr("BeginCommandBuffer", unsafe {
            (self.begin_cb)(self.cmd, &raw const bi)
        });
    }

    fn barrier_cmd(
        &self,
        cb: VkCommandBuffer,
        img: VkImage,
        from: VkImageLayout,
        to: VkImageLayout,
    ) {
        let b = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_MEMORY_WRITE_BIT,
            dstAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            oldLayout: from,
            newLayout: to,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: img,
            subresourceRange: RNG,
        };
        // SAFETY: `cb` is recording and `b` is valid.
        unsafe {
            (self.cmd_barrier)(
                cb,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const b,
            );
        }
    }

    fn barrier(&self, img: VkImage, from: VkImageLayout, to: VkImageLayout) {
        self.barrier_cmd(self.cmd, img, from, to);
    }

    fn submit_wait(&self, what: &str, waits: &[VkSemaphore], sigs: &[VkSemaphore], with_cmd: bool) {
        // SAFETY: `self.cmd` is recording.
        must_vkr("EndCommandBuffer", unsafe { (self.end_cb)(self.cmd) });
        let st = [VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; 4];
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: u32::try_from(waits.len()).unwrap_or(0),
            pWaitSemaphores: if waits.is_empty() {
                ptr::null()
            } else {
                waits.as_ptr()
            },
            pWaitDstStageMask: st.as_ptr(),
            commandBufferCount: u32::from(with_cmd),
            pCommandBuffers: &raw const self.cmd,
            signalSemaphoreCount: u32::try_from(sigs.len()).unwrap_or(0),
            pSignalSemaphores: if sigs.is_empty() {
                ptr::null()
            } else {
                sigs.as_ptr()
            },
        };
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut f: VkFence = vk_null();
        // SAFETY: `self.dev` and `fci` are valid.
        must_vkr("CreateFence", unsafe {
            (self.create_fence)(self.dev, &raw const fci, ptr::null(), &raw mut f)
        });
        outln(format_args!("  {what}:"));
        // SAFETY: `self.queue`, `si`, and `f` are valid.
        must_vkr("QueueSubmit", unsafe {
            (self.queue_submit)(self.queue, 1, &raw const si, f)
        });
        // SAFETY: bounded 10 s wait.
        must_vkr("WaitForFences", unsafe {
            (self.wait_fences)(self.dev, 1, &raw const f, VK_TRUE, 10_000_000_000)
        });
        // SAFETY: `f` is signalled and idle.
        unsafe { (self.destroy_fence)(self.dev, f, ptr::null()) };
    }

    fn hostbuf(&self, size: VkDeviceSize, usage: VkBufferUsageFlags) -> HostBuf {
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: VkBuffer = vk_null();
        // SAFETY: `self.dev` and `bci` are valid.
        must_vkr("CreateBuffer", unsafe {
            (self.create_buf)(self.dev, &raw const bci, ptr::null(), &raw mut buf)
        });
        let mut mr: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `buf` is valid.
        unsafe { (self.get_buf_req)(self.dev, buf, &raw mut mr) };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: self.mem_type(
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ),
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `mai` are valid.
        must_vkr("AllocateMemory", unsafe {
            (self.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `buf` and `mem` are valid.
        must_vkr("BindBufferMemory", unsafe {
            (self.bind_buf)(self.dev, buf, mem, 0)
        });
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `mem` is host-visible.
        must_vkr("MapMemory", unsafe {
            (self.map_mem)(self.dev, mem, 0, VK_WHOLE_SIZE, 0, &raw mut raw)
        });
        let len = usize::try_from(size).unwrap_or_else(|_| fatal("size overflow"));
        // SAFETY: `vkMapMemory` succeeded for at least `len` bytes.
        let mapped = unsafe { MappedMem::new(raw, len) }.unwrap_or_else(|e| fatal(e));
        HostBuf { buf, mem, mapped }
    }
}

fn v11_name(api10: bool, core: &'static CStr, khr: &'static CStr) -> &'static CStr {
    if api10 { khr } else { core }
}

fn make_handle(
    dmabuf_fd: i32,
    lay: &VkSubresourceLayout,
    modifier: u64,
    dsize: u64,
) -> cros_gralloc_handle {
    let mut gh: cros_gralloc_handle = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    gh.base.version = VK_TEST_SYS_NATIVE_HANDLE_T_SIZE.cast_signed();
    gh.base.numFds = 1;
    gh.base.numInts = VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL.cast_signed() - 1;
    gh.fds = [-1; usize_from_u32(DRV_MAX_FDS)];
    gh.fds[0] = dmabuf_fd;
    gh.strides[0] = u32::try_from(lay.rowPitch).unwrap_or(0);
    gh.offsets[0] = u32::try_from(lay.offset).unwrap_or(0);
    gh.sizes[0] = u32::try_from(lay.size).unwrap_or(0);
    gh.width = W;
    gh.height = H;
    gh.format = VK_TEST_SYS_DRM_FORMAT_ABGR8888;
    gh.format_modifier = modifier;
    gh.magic = CROS_GRALLOC_MAGIC;
    gh.pixel_stride = u32::try_from(lay.rowPitch / 4).unwrap_or(0);
    gh.droid_format = 1;
    gh.usage = 0x900;
    gh.num_planes = 1;
    gh.total_size = dsize;
    gh
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential ANB contract test covering image B, swapchain-bound C, release, acquire, and teardown"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(e);
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let halpath = args
        .first()
        .cloned()
        .unwrap_or_else(|| String::from("out/host/vulkan.nvidia.so"));
    let mut api10 = false;
    let mut linear = false;
    let mut allow_sync_submit = false;
    let mut bounded = false;
    let mut arg_idx = 1;
    while arg_idx < args.len() {
        match args[arg_idx].as_str() {
            "--api" if arg_idx + 1 < args.len() => {
                arg_idx += 1;
                api10 = args[arg_idx] == "1.0";
            }
            "--linear" => linear = true,
            "--allow-synchronous-submit" => allow_sync_submit = true,
            "--bounded" => bounded = true,
            _ => {}
        }
        arg_idx += 1;
    }

    outln(format_args!(
        "anb-roundtrip: HAL {halpath}, instance apiVersion {}, modifiers {}",
        if api10 { "1.0" } else { "1.1" },
        if linear {
            "LINEAR only"
        } else {
            "all the device offers"
        }
    ));

    let mut checks = Checks::new();
    let hal = match HalSession::open(&halpath, false) {
        Ok(h) => {
            checks.check(true, format_args!("open(\"vk0\") -> 0"));
            h
        }
        Err(e) => {
            checks.check(false, format_args!("open(\"vk0\") -> {e}"));
            std::process::exit(2);
        }
    };
    let gipa = hal.gipa().unwrap_or_else(|e| fatal(e));
    let create_inst = hal.create_instance().unwrap_or_else(|e| fatal(e));
    let enum_iext = hal.enum_instance_exts().unwrap_or_else(|e| fatal(e));

    checks.check(
        hal.try_open_id(c"vk1") != 0,
        format_args!("open(\"vk1\") is refused"),
    );
    // SAFETY: `gipa(NULL, "vkCreateInstance")` returns the global `CreateInstance` function pointer.
    let gipa_ci = unsafe { gipa(vk_null(), c"vkCreateInstance".as_ptr()) };
    checks.check(
        vk_probes::vk::vk_fn_addr(gipa_ci) == {
            #[expect(
                clippy::as_conversions,
                reason = "comparing function pointer addresses per Android hwvulkan contract"
            )]
            {
                create_inst as *const c_void
            }
        },
        format_args!("GIPA(NULL, vkCreateInstance) == hwvulkan_device_t.CreateInstance"),
    );
    // SAFETY: non-global query with NULL instance must return NULL.
    let gipa_non_global = unsafe { gipa(vk_null(), c"vkEnumeratePhysicalDevices".as_ptr()) };
    checks.check(
        gipa_non_global.is_none(),
        format_args!("GIPA(NULL, non-global) == NULL"),
    );

    // Instance extensions
    let mut inst_ext_n = 0_u32;
    // SAFETY: count query.
    must_vkr("EnumerateInstanceExtensionProperties", unsafe {
        enum_iext(ptr::null(), &raw mut inst_ext_n, ptr::null_mut())
    });
    let mut ie: Vec<VkExtensionProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(inst_ext_n)
    ];
    // SAFETY: `ie` has `inst_ext_n` entries.
    must_vkr("EnumerateInstanceExtensionProperties", unsafe {
        enum_iext(ptr::null(), &raw mut inst_ext_n, ie.as_mut_ptr())
    });
    let mut hidden_found = false;
    let mut has_pdp2 = false;
    out(format_args!("  instance extensions exposed: {inst_ext_n}:"));
    for ext in &ie {
        let name = cbuf_to_string(&ext.extensionName);
        out(format_args!(" {name}"));
        if matches!(
            name.as_str(),
            "VK_KHR_surface"
                | "VK_KHR_xcb_surface"
                | "VK_KHR_wayland_surface"
                | "VK_KHR_display"
                | "VK_EXT_acquire_drm_display"
                | "VK_EXT_swapchain_colorspace"
        ) {
            hidden_found = true;
        }
        if name == "VK_KHR_get_physical_device_properties2" {
            has_pdp2 = true;
        }
    }
    outln(format_args!(""));
    checks.check(
        !hidden_found && has_pdp2,
        format_args!("WSI instance extensions hidden, VK_KHR_get_physical_device_properties2 kept"),
    );
    {
        let mut two = 2_u32;
        let mut p2: [VkExtensionProperties; 2] = [
            // SAFETY: plain C struct.
            unsafe { zeroed() };
            2
        ];
        // SAFETY: short array test.
        let r = unsafe { enum_iext(ptr::null(), &raw mut two, p2.as_mut_ptr()) };
        checks.check(
            r == VK_INCOMPLETE && two == 2,
            format_args!("short instance-extension array -> VK_INCOMPLETE"),
        );
    }

    // Instance creation + hidden WSI refusal
    let ai = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"anb-roundtrip".as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: if api10 {
            VK_TEST_SYS_VK_API_VERSION_1_0
        } else {
            VK_TEST_SYS_VK_API_VERSION_1_1
        },
    };
    let iexts = [c"VK_KHR_get_physical_device_properties2".as_ptr()];
    let ici = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &raw const ai,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: u32::from(api10),
        ppEnabledExtensionNames: iexts.as_ptr(),
    };
    {
        let bad = [c"VK_KHR_xcb_surface".as_ptr()];
        let b = VkInstanceCreateInfo {
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: bad.as_ptr(),
            ..ici
        };
        let mut x: VkInstance = vk_null();
        // SAFETY: negative check with hidden WSI extension.
        let r = vkr("CreateInstance(VK_KHR_xcb_surface)", unsafe {
            create_inst(&raw const b, ptr::null(), &raw mut x)
        });
        checks.check(
            r == VK_ERROR_EXTENSION_NOT_PRESENT,
            format_args!(
                "vkCreateInstance with a hidden WSI extension -> VK_ERROR_EXTENSION_NOT_PRESENT"
            ),
        );
    }
    let mut inst: VkInstance = vk_null();
    // SAFETY: `ici` and `inst` are valid.
    must_vkr("CreateInstance", unsafe {
        create_inst(&raw const ici, ptr::null(), &raw mut inst)
    });
    // SAFETY: `inst` is a live dispatchable handle.
    checks.check(
        unsafe { has_dispatch_magic(inst) },
        format_args!("VkInstance dispatch word == 0x{VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC:x}"),
    );

    // SAFETY: instance entry points.
    let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkEnumeratePhysicalDevices`.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceProperties`.
    let get_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceProperties2[KHR]`.
    let get_props2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties2>(
            gipa,
            inst,
            v11_name(
                api10,
                c"vkGetPhysicalDeviceProperties2",
                c"vkGetPhysicalDeviceProperties2KHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceFormatProperties2[KHR]`.
    let get_fmt_props2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFormatProperties2>(
            gipa,
            inst,
            v11_name(
                api10,
                c"vkGetPhysicalDeviceFormatProperties2",
                c"vkGetPhysicalDeviceFormatProperties2KHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceImageFormatProperties2[KHR]`.
    let get_img_fmt_props2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            gipa,
            inst,
            v11_name(
                api10,
                c"vkGetPhysicalDeviceImageFormatProperties2",
                c"vkGetPhysicalDeviceImageFormatProperties2KHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceQueueFamilyProperties`.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceMemoryProperties`.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkEnumerateDeviceExtensionProperties`.
    let enum_dev_ext = unsafe {
        instance_pfn::<PFN_vkEnumerateDeviceExtensionProperties>(
            gipa,
            inst,
            c"vkEnumerateDeviceExtensionProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkCreateDevice`.
    let create_dev = unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
        .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkDestroyInstance`.
    let destroy_inst =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
            .unwrap_or_else(|e| fatal(e));

    let mut npd = 0_u32;
    // SAFETY: count query.
    must_vkr("EnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, ptr::null_mut())
    });
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(npd)];
    // SAFETY: `pds` has `npd` slots.
    must_vkr("EnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, pds.as_mut_ptr())
    });
    // SAFETY: `pds` belong to `inst`.
    let (pd, props) = unsafe { select_nvidia_pd(&pds, get_props) }
        .unwrap_or_else(|| fatal("no NVIDIA (0x10de) physical device"));
    outln(format_args!(
        "  device: {} api {}.{}.{}",
        cbuf_to_string(&props.deviceName),
        vk_version_major(props.apiVersion),
        vk_version_minor(props.apiVersion),
        vk_version_patch(props.apiVersion),
    ));

    let mut memprops: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `pd` and `memprops` are valid.
    unsafe { get_mp(pd, &raw mut memprops) };

    let mut acquire_wait_fence = false;
    let mut acquire_wait_semaphore = false;
    if props.apiVersion >= VK_TEST_SYS_VK_API_VERSION_1_2 {
        let mut drv: VkPhysicalDeviceDriverProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        let mut p2: VkPhysicalDeviceProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = (&raw mut drv).cast::<c_void>();
        // SAFETY: `pd` and `p2` are valid.
        unsafe { get_props2(pd, &raw mut p2) };
        let branch = props.driverVersion >> 22;
        if drv.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY {
            acquire_wait_fence = branch < 565;
            acquire_wait_semaphore = branch == 580;
        }
    }
    if acquire_wait_fence || acquire_wait_semaphore {
        outln(format_args!(
            "  NVIDIA driver branch {}: vkAcquireImageANDROID waits for the native fence when given a {}",
            props.driverVersion >> 22,
            if acquire_wait_fence {
                "fence"
            } else {
                "semaphore"
            }
        ));
    }

    // VkPhysicalDevicePresentationPropertiesANDROID
    {
        let mut idp: VkPhysicalDeviceIDProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        let mut pp = VkPhysicalDevicePresentationPropertiesANDROID {
            sType: VK_TEST_SYS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID,
            pNext: (&raw mut idp).cast::<c_void>(),
            sharedImage: 7,
        };
        let mut p2: VkPhysicalDeviceProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = (&raw mut pp).cast::<c_void>();
        // SAFETY: `pd` and `p2` are valid.
        unsafe { get_props2(pd, &raw mut p2) };
        let uuid_set = idp.deviceUUID.iter().any(|&b| b != 0);
        let chain_ok = p2.pNext == (&raw mut pp).cast::<c_void>()
            && pp.pNext == (&raw mut idp).cast::<c_void>();
        checks.check(
            pp.sharedImage == VK_FALSE
                && chain_ok
                && uuid_set
                && cbuf_to_string(&p2.properties.deviceName) == cbuf_to_string(&props.deviceName),
            format_args!(
                "PresentationPropertiesANDROID: sharedImage={}, chain restored, structs after it still filled",
                pp.sharedImage
            ),
        );
    }

    // Device extensions
    let mut dn = 0_u32;
    // SAFETY: count query.
    must_vkr("EnumerateDeviceExtensionProperties", unsafe {
        enum_dev_ext(pd, ptr::null(), &raw mut dn, ptr::null_mut())
    });
    let mut de: Vec<VkExtensionProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(dn)
    ];
    // SAFETY: `de` has `dn` slots.
    must_vkr("EnumerateDeviceExtensionProperties", unsafe {
        enum_dev_ext(pd, ptr::null(), &raw mut dn, de.as_mut_ptr())
    });
    let mut anb_spec: i32 = -1;
    let mut swapchain = false;
    let mut dmabuf_count = 0_u32;
    let mut lowlat2 = false;
    let mut prio_ext = false;
    let mut drvprops = vk_version_minor(props.apiVersion) >= 2;
    for ext in &de {
        if cbuf_eq(&ext.extensionName, "VK_ANDROID_native_buffer") {
            anb_spec = ext.specVersion.cast_signed();
        }
        if cbuf_eq(&ext.extensionName, "VK_KHR_swapchain")
            || cbuf_eq(&ext.extensionName, "VK_KHR_present_wait")
            || cbuf_eq(&ext.extensionName, "VK_EXT_swapchain_maintenance1")
        {
            swapchain = true;
        }
        if cbuf_eq(&ext.extensionName, "VK_NV_low_latency2") {
            lowlat2 = true;
        }
        if cbuf_eq(&ext.extensionName, "VK_EXT_global_priority")
            || cbuf_eq(&ext.extensionName, "VK_KHR_global_priority")
            || cbuf_eq(&ext.extensionName, "VK_EXT_global_priority_query")
        {
            prio_ext = true;
        }
        if cbuf_eq(&ext.extensionName, "VK_EXT_external_memory_dma_buf")
            || cbuf_eq(&ext.extensionName, "VK_EXT_image_drm_format_modifier")
            || cbuf_eq(&ext.extensionName, "VK_KHR_external_fence_fd")
            || cbuf_eq(&ext.extensionName, "VK_KHR_external_semaphore_fd")
            || cbuf_eq(&ext.extensionName, "VK_EXT_queue_family_foreign")
            || cbuf_eq(&ext.extensionName, "VK_KHR_external_memory_fd")
        {
            dmabuf_count += 1;
        }
        if cbuf_eq(&ext.extensionName, "VK_KHR_driver_properties") {
            drvprops = true;
        }
    }
    outln(format_args!("  device extensions exposed: {dn}"));
    checks.check(
        anb_spec == 8 && !swapchain && !lowlat2 && !prio_ext && dmabuf_count == 6,
        format_args!(
            "device: VK_ANDROID_native_buffer spec {anb_spec}, swapchain/present and global-priority extensions hidden, 6 external-handle extensions kept"
        ),
    );

    let accept_signalled_minus1 = {
        let mut dp: VkPhysicalDeviceDriverProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        dp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        if drvprops {
            let mut p2: VkPhysicalDeviceProperties2 = {
                // SAFETY: plain C struct.
                unsafe { zeroed() }
            };
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = (&raw mut dp).cast::<c_void>();
            // SAFETY: `pd` and `p2` are valid.
            unsafe { get_props2(pd, &raw mut p2) };
        }
        let acc = drvprops && dp.driverID == VK_DRIVER_ID_MESA_NVK;
        outln(format_args!(
            "  driver: id {} '{}' ({}): an already-signalled release may be fd -1: {}",
            dp.driverID,
            cbuf_to_string(&dp.driverName),
            if drvprops {
                "VkPhysicalDeviceDriverProperties"
            } else {
                "no driver properties"
            },
            if acc { "yes (Mesa NVK)" } else { "no (strict)" }
        ));
        acc
    };

    // Queue family + device creation
    let mut nq = 0_u32;
    // SAFETY: count query.
    unsafe { get_qf(pd, &raw mut nq, ptr::null_mut()) };
    let mut qf: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(nq)
    ];
    // SAFETY: `qf` holds `nq` slots.
    unsafe { get_qf(pd, &raw mut nq, qf.as_mut_ptr()) };
    let qfi = qf
        .iter()
        .enumerate()
        .find(|(_, q)| (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .and_then(|(idx, _)| u32::try_from(idx).ok())
        .unwrap_or_else(|| fatal("no graphics queue family"));

    let qprio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: qfi,
        queueCount: 1,
        pQueuePriorities: &raw const qprio,
    };
    let dexts = [
        c"VK_ANDROID_native_buffer".as_ptr(),
        c"VK_KHR_external_memory_fd".as_ptr(),
        c"VK_EXT_external_memory_dma_buf".as_ptr(),
        c"VK_EXT_image_drm_format_modifier".as_ptr(),
        c"VK_KHR_external_fence_fd".as_ptr(),
        c"VK_KHR_external_semaphore_fd".as_ptr(),
        c"VK_KHR_get_memory_requirements2".as_ptr(),
        c"VK_KHR_dedicated_allocation".as_ptr(),
        c"VK_KHR_bind_memory2".as_ptr(),
        c"VK_KHR_external_memory".as_ptr(),
        c"VK_KHR_external_fence".as_ptr(),
        c"VK_KHR_external_semaphore".as_ptr(),
        c"VK_KHR_image_format_list".as_ptr(),
        c"VK_KHR_maintenance1".as_ptr(),
        c"VK_KHR_sampler_ycbcr_conversion".as_ptr(),
    ];
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: if api10 { 15 } else { 6 },
        ppEnabledExtensionNames: dexts.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    {
        let bad = [c"VK_KHR_swapchain".as_ptr()];
        let b = VkDeviceCreateInfo {
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: bad.as_ptr(),
            ..dci
        };
        let mut x: VkDevice = vk_null();
        // SAFETY: hidden extension refusal check.
        let r = vkr("CreateDevice(VK_KHR_swapchain)", unsafe {
            create_dev(pd, &raw const b, ptr::null(), &raw mut x)
        });
        checks.check(
            r == VK_ERROR_EXTENSION_NOT_PRESENT,
            format_args!("vkCreateDevice with VK_KHR_swapchain -> VK_ERROR_EXTENSION_NOT_PRESENT"),
        );

        let gp = VkDeviceQueueGlobalPriorityCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
            pNext: ptr::null(),
            globalPriority: VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
        };
        let q = VkDeviceQueueCreateInfo {
            pNext: (&raw const gp).cast::<c_void>(),
            ..qci
        };
        let b2 = VkDeviceCreateInfo {
            pQueueCreateInfos: &raw const q,
            ..dci
        };
        // SAFETY: hidden global-priority struct refusal check.
        let r2 = vkr("CreateDevice(GlobalPriority HIGH)", unsafe {
            create_dev(pd, &raw const b2, ptr::null(), &raw mut x)
        });
        checks.check(
            r2 == VK_ERROR_EXTENSION_NOT_PRESENT,
            format_args!(
                "vkCreateDevice with VkDeviceQueueGlobalPriorityCreateInfoKHR(HIGH) -> VK_ERROR_EXTENSION_NOT_PRESENT"
            ),
        );

        let gpx = [c"VK_KHR_global_priority".as_ptr()];
        let b3 = VkDeviceCreateInfo {
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: gpx.as_ptr(),
            ..dci
        };
        // SAFETY: hidden global-priority extension refusal check.
        let r3 = vkr("CreateDevice(VK_KHR_global_priority)", unsafe {
            create_dev(pd, &raw const b3, ptr::null(), &raw mut x)
        });
        checks.check(
            r3 == VK_ERROR_EXTENSION_NOT_PRESENT,
            format_args!(
                "vkCreateDevice enabling VK_KHR_global_priority -> VK_ERROR_EXTENSION_NOT_PRESENT"
            ),
        );
    }

    let mut raw_dev: VkDevice = vk_null();
    // SAFETY: `pd` and `dci` are valid.
    must_vkr("CreateDevice", unsafe {
        create_dev(pd, &raw const dci, ptr::null(), &raw mut raw_dev)
    });
    // SAFETY: `raw_dev` is a live dispatchable handle.
    checks.check(
        unsafe { has_dispatch_magic(raw_dev) },
        format_args!("VkDevice dispatch word == 0x{VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC:x}"),
    );

    macro_rules! ld {
        ($ty:ty, $name:expr) => {{
            // SAFETY: `$ty` matches `$name`'s Vulkan device function signature.
            unsafe { device_pfn::<$ty>(dev_proc, raw_dev, $name) }.unwrap_or_else(|e| fatal(e))
        }};
    }
    let get_queue = ld!(PFN_vkGetDeviceQueue, c"vkGetDeviceQueue");
    let create_pool = ld!(PFN_vkCreateCommandPool, c"vkCreateCommandPool");
    let alloc_cb = ld!(PFN_vkAllocateCommandBuffers, c"vkAllocateCommandBuffers");

    // SAFETY: instance-level function lookup via GDPA must return NULL.
    let bad_gdpa = unsafe { dev_proc(raw_dev, c"vkCreateDevice".as_ptr()) };
    checks.check(
        bad_gdpa.is_none(),
        format_args!("GDPA(device, vkCreateDevice) == NULL (instance-level)"),
    );

    let mut queue: VkQueue = vk_null();
    let mut q2: VkQueue = vk_null();
    // SAFETY: `raw_dev` and `qfi` are valid.
    unsafe { get_queue(raw_dev, qfi, 0, &raw mut queue) };
    // SAFETY: fetch same queue again to verify identity.
    unsafe { get_queue(raw_dev, qfi, 0, &raw mut q2) };
    // SAFETY: `queue` is a live dispatchable handle.
    checks.check(
        queue == q2 && unsafe { has_dispatch_magic(queue) },
        format_args!("VkQueue dispatch word == magic"),
    );

    let cpci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: qfi,
    };
    let mut pool: VkCommandPool = vk_null();
    // SAFETY: `raw_dev` and `cpci` are valid.
    must_vkr("CreateCommandPool", unsafe {
        create_pool(raw_dev, &raw const cpci, ptr::null(), &raw mut pool)
    });
    let cbai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cmd: VkCommandBuffer = vk_null();
    // SAFETY: `raw_dev` and `cbai` are valid.
    must_vkr("AllocateCommandBuffers", unsafe {
        alloc_cb(raw_dev, &raw const cbai, &raw mut cmd)
    });

    let d = AnbDev {
        dev: raw_dev,
        queue,
        pool,
        cmd,
        memprops,
        create_image: ld!(PFN_vkCreateImage, c"vkCreateImage"),
        destroy_image: ld!(PFN_vkDestroyImage, c"vkDestroyImage"),
        alloc_mem: ld!(PFN_vkAllocateMemory, c"vkAllocateMemory"),
        free_mem: ld!(PFN_vkFreeMemory, c"vkFreeMemory"),
        bind_img: ld!(PFN_vkBindImageMemory, c"vkBindImageMemory"),
        bind_img2: ld!(
            PFN_vkBindImageMemory2,
            v11_name(api10, c"vkBindImageMemory2", c"vkBindImageMemory2KHR")
        ),
        get_img_req2: ld!(
            PFN_vkGetImageMemoryRequirements2,
            v11_name(
                api10,
                c"vkGetImageMemoryRequirements2",
                c"vkGetImageMemoryRequirements2KHR"
            )
        ),
        get_mem_fd: ld!(PFN_vkGetMemoryFdKHR, c"vkGetMemoryFdKHR"),
        get_img_mod: ld!(
            PFN_vkGetImageDrmFormatModifierPropertiesEXT,
            c"vkGetImageDrmFormatModifierPropertiesEXT"
        ),
        get_img_layout: ld!(
            PFN_vkGetImageSubresourceLayout,
            c"vkGetImageSubresourceLayout"
        ),
        create_buf: ld!(PFN_vkCreateBuffer, c"vkCreateBuffer"),
        destroy_buf: ld!(PFN_vkDestroyBuffer, c"vkDestroyBuffer"),
        get_buf_req: ld!(
            PFN_vkGetBufferMemoryRequirements,
            c"vkGetBufferMemoryRequirements"
        ),
        bind_buf: ld!(PFN_vkBindBufferMemory, c"vkBindBufferMemory"),
        map_mem: ld!(PFN_vkMapMemory, c"vkMapMemory"),
        destroy_pool: ld!(PFN_vkDestroyCommandPool, c"vkDestroyCommandPool"),
        alloc_cb,
        begin_cb: ld!(PFN_vkBeginCommandBuffer, c"vkBeginCommandBuffer"),
        end_cb: ld!(PFN_vkEndCommandBuffer, c"vkEndCommandBuffer"),
        reset_cb: ld!(PFN_vkResetCommandBuffer, c"vkResetCommandBuffer"),
        cmd_barrier: ld!(PFN_vkCmdPipelineBarrier, c"vkCmdPipelineBarrier"),
        cmd_clear: ld!(PFN_vkCmdClearColorImage, c"vkCmdClearColorImage"),
        cmd_copy_i2b: ld!(PFN_vkCmdCopyImageToBuffer, c"vkCmdCopyImageToBuffer"),
        cmd_copy_b2i: ld!(PFN_vkCmdCopyBufferToImage, c"vkCmdCopyBufferToImage"),
        cmd_fill: ld!(PFN_vkCmdFillBuffer, c"vkCmdFillBuffer"),
        queue_submit: ld!(PFN_vkQueueSubmit, c"vkQueueSubmit"),
        queue_wait_idle: ld!(PFN_vkQueueWaitIdle, c"vkQueueWaitIdle"),
        create_fence: ld!(PFN_vkCreateFence, c"vkCreateFence"),
        destroy_fence: ld!(PFN_vkDestroyFence, c"vkDestroyFence"),
        wait_fences: ld!(PFN_vkWaitForFences, c"vkWaitForFences"),
        reset_fences: ld!(PFN_vkResetFences, c"vkResetFences"),
        get_fence_status: ld!(PFN_vkGetFenceStatus, c"vkGetFenceStatus"),
        get_fence_fd: ld!(PFN_vkGetFenceFdKHR, c"vkGetFenceFdKHR"),
        create_sem: ld!(PFN_vkCreateSemaphore, c"vkCreateSemaphore"),
        destroy_sem: ld!(PFN_vkDestroySemaphore, c"vkDestroySemaphore"),
        destroy_dev: ld!(PFN_vkDestroyDevice, c"vkDestroyDevice"),
        get_gralloc_usage: ld!(
            PFN_vkGetSwapchainGrallocUsageANDROID,
            c"vkGetSwapchainGrallocUsageANDROID"
        ),
        get_gralloc_usage2: ld!(
            PFN_vkGetSwapchainGrallocUsage2ANDROID,
            c"vkGetSwapchainGrallocUsage2ANDROID"
        ),
        acquire_image: ld!(PFN_vkAcquireImageANDROID, c"vkAcquireImageANDROID"),
        signal_release: ld!(
            PFN_vkQueueSignalReleaseImageANDROID,
            c"vkQueueSignalReleaseImageANDROID"
        ),
    };

    // Drain device-creation work so subsequent deferred frees are deterministic.
    d.begin();
    d.submit_wait("device creation's GPU work", &[], &[], true);
    // SAFETY: `d.cmd` is a live dispatchable handle.
    checks.check(
        unsafe { has_dispatch_magic(d.cmd) },
        format_args!("VkCommandBuffer dispatch word == magic"),
    );

    // Gralloc usage
    let usage: VkImageUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | VK_IMAGE_USAGE_SAMPLED_BIT;
    let mut cons = 0_u64;
    let mut prod = 0_u64;
    // SAFETY: valid gralloc usage2 query.
    let _r = vkr("GetSwapchainGrallocUsage2ANDROID", unsafe {
        (d.get_gralloc_usage2)(
            d.dev,
            VK_FORMAT_R8G8B8A8_UNORM,
            usage,
            0,
            &raw mut cons,
            &raw mut prod,
        )
    });
    checks.check(
        prod == (1_u64 << 9) && cons == ((1_u64 << 8) | (1_u64 << 11)),
        format_args!(
            "GrallocUsage2: producer 0x{prod:x} (GPU_RENDER_TARGET), consumer 0x{cons:x} (GPU_TEXTURE|HWCOMPOSER)"
        ),
    );
    let mut g0 = 0_i32;
    // SAFETY: valid gralloc usage query.
    let _r = vkr("GetSwapchainGrallocUsageANDROID", unsafe {
        (d.get_gralloc_usage)(d.dev, VK_FORMAT_R8G8B8A8_UNORM, usage, &raw mut g0)
    });
    checks.check(
        g0 == (0x100 | 0x200 | 0x800),
        format_args!("GrallocUsage (gralloc0): 0x{g0:x} (HW_TEXTURE|HW_RENDER|HW_COMPOSER)"),
    );
    // SAFETY: depth-stencil usage refusal.
    let r_ds = vkr("GetSwapchainGrallocUsage2ANDROID(depth-stencil)", unsafe {
        (d.get_gralloc_usage2)(
            d.dev,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            0,
            &raw mut cons,
            &raw mut prod,
        )
    });
    checks.check(
        r_ds == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!("GrallocUsage2 with depth-stencil usage -> VK_ERROR_FORMAT_NOT_SUPPORTED"),
    );
    // SAFETY: SHARED_BIT refusal.
    let r_sh = vkr("GetSwapchainGrallocUsage2ANDROID(SHARED_BIT)", unsafe {
        (d.get_gralloc_usage2)(
            d.dev,
            VK_FORMAT_R8G8B8A8_UNORM,
            usage,
            VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID,
            &raw mut cons,
            &raw mut prod,
        )
    });
    checks.check(
        r_sh == VK_ERROR_FORMAT_NOT_SUPPORTED,
        format_args!("GrallocUsage2 with SHARED_BIT -> VK_ERROR_FORMAT_NOT_SUPPORTED"),
    );

    // Image A: exportable DRM-modifier image
    let mut ml = VkDrmFormatModifierPropertiesListEXT {
        sType: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
        pNext: ptr::null_mut(),
        drmFormatModifierCount: 0,
        pDrmFormatModifierProperties: ptr::null_mut(),
    };
    let mut fp: VkFormatProperties2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    fp.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    fp.pNext = (&raw mut ml).cast::<c_void>();
    // SAFETY: modifier count query.
    unsafe { get_fmt_props2(pd, VK_FORMAT_R8G8B8A8_UNORM, &raw mut fp) };
    let mut mp: Vec<VkDrmFormatModifierPropertiesEXT> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(ml.drmFormatModifierCount)
    ];
    ml.pDrmFormatModifierProperties = mp.as_mut_ptr();
    // SAFETY: fill modifier list.
    unsafe { get_fmt_props2(pd, VK_FORMAT_R8G8B8A8_UNORM, &raw mut fp) };
    let mut mods = Vec::new();
    for m in &mp {
        if linear && m.drmFormatModifier != VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR {
            continue;
        }
        let mi = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            pNext: ptr::null(),
            drmFormatModifier: m.drmFormatModifier,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let ei = VkPhysicalDeviceExternalImageFormatInfo {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            pNext: (&raw const mi).cast::<c_void>(),
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let ifi = VkPhysicalDeviceImageFormatInfo2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            pNext: (&raw const ei).cast::<c_void>(),
            format: VK_FORMAT_R8G8B8A8_UNORM,
            type_: VK_IMAGE_TYPE_2D,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage,
            flags: 0,
        };
        let mut ep: VkExternalImageFormatProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        ep.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        let mut ifp: VkImageFormatProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        ifp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        ifp.pNext = (&raw mut ep).cast::<c_void>();
        // SAFETY: query exportability of modifier.
        let rc = unsafe { get_img_fmt_props2(pd, &raw const ifi, &raw mut ifp) };
        if rc == VK_SUCCESS
            && (ep.externalMemoryProperties.externalMemoryFeatures
                & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)
                != 0
        {
            mods.push(m.drmFormatModifier);
        }
    }
    outln(format_args!(
        "  R8G8B8A8_UNORM: {} modifiers reported, {} usable for export with usage 0x{usage:x}",
        ml.drmFormatModifierCount,
        mods.len()
    ));
    if mods.is_empty() {
        fatal("no modifier");
    }

    let mlci = VkImageDrmFormatModifierListCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        pNext: ptr::null(),
        drmFormatModifierCount: u32::try_from(mods.len()).unwrap_or(0),
        pDrmFormatModifiers: mods.as_ptr(),
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const mlci).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let aci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: W,
            height: H,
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
        initialLayout: VK_IMAGE_LAYOUT_PREINITIALIZED,
    };
    let mut img_a: VkImage = vk_null();
    // SAFETY: `d.dev` and `aci` are valid.
    must_vkr("CreateImage(imgA)", unsafe {
        (d.create_image)(d.dev, &raw const aci, ptr::null(), &raw mut img_a)
    });
    let mut dr = VkMemoryDedicatedRequirements {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        pNext: ptr::null_mut(),
        prefersDedicatedAllocation: 0,
        requiresDedicatedAllocation: 0,
    };
    let mut mr2: VkMemoryRequirements2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    mr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    mr2.pNext = (&raw mut dr).cast::<c_void>();
    let mri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: ptr::null(),
        image: img_a,
    };
    // SAFETY: `img_a` is valid.
    unsafe { (d.get_img_req2)(d.dev, &raw const mri, &raw mut mr2) };
    let dai = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: ptr::null(),
        image: img_a,
        buffer: vk_null(),
    };
    let exi = VkExportMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const dai).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let amai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const exi).cast::<c_void>(),
        allocationSize: mr2.memoryRequirements.size,
        memoryTypeIndex: d.mem_type(
            mr2.memoryRequirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ),
    };
    let mut mem_a: VkDeviceMemory = vk_null();
    // SAFETY: `d.dev` and `amai` are valid.
    must_vkr("AllocateMemory(memA)", unsafe {
        (d.alloc_mem)(d.dev, &raw const amai, ptr::null(), &raw mut mem_a)
    });
    // SAFETY: `img_a` and `mem_a` are valid.
    must_vkr("BindImageMemory(imgA)", unsafe {
        (d.bind_img)(d.dev, img_a, mem_a, 0)
    });

    let mut imp = VkImageDrmFormatModifierPropertiesEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
        pNext: ptr::null_mut(),
        drmFormatModifier: 0,
    };
    // SAFETY: `img_a` uses DRM modifier tiling.
    must_vkr("GetImageDrmFormatModifierPropertiesEXT", unsafe {
        (d.get_img_mod)(d.dev, img_a, &raw mut imp)
    });
    let sub = VkImageSubresource {
        aspectMask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
        mipLevel: 0,
        arrayLayer: 0,
    };
    let mut lay: VkSubresourceLayout = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `img_a` and `sub` are valid.
    unsafe { (d.get_img_layout)(d.dev, img_a, &raw const sub, &raw mut lay) };
    let gfi = VkMemoryGetFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        pNext: ptr::null(),
        memory: mem_a,
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut dmabuf_fd = -1_i32;
    // SAFETY: `mem_a` is dma-buf exportable.
    must_vkr("GetMemoryFdKHR", unsafe {
        (d.get_mem_fd)(d.dev, &raw const gfi, &raw mut dmabuf_fd)
    });
    let tgt = fd_target(dmabuf_fd);
    let dsize = fd_size(dmabuf_fd);
    outln(format_args!(
        "  image A: modifier 0x{:016x}, plane0 offset {} rowPitch {} size {}; dma-buf fd {dmabuf_fd} -> {tgt}, {dsize} bytes; memreqs {} (dedicated required {})",
        imp.drmFormatModifier,
        lay.offset,
        lay.rowPitch,
        lay.size,
        mr2.memoryRequirements.size,
        dr.requiresDedicatedAllocation
    ));
    checks.check(
        tgt.starts_with("/dmabuf:"),
        format_args!("exported fd is a dma-buf"),
    );

    let mut gh = AlignedHandle(make_handle(dmabuf_fd, &lay, imp.drmFormatModifier, dsize));
    let sci = VkSwapchainImageCreateInfoANDROID {
        sType: VK_TEST_SYS_VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID,
        pNext: ptr::null(),
        usage: 0,
    };
    let nb = VkNativeBufferANDROID {
        sType: VK_TEST_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
        pNext: (&raw const sci).cast::<c_void>(),
        handle: gh.as_native(),
        stride: i32::try_from(lay.rowPitch / 4).unwrap_or(0),
        format: 1,
        usage: g0,
        usage2: VkNativeBufferUsage2ANDROID {
            consumer: cons,
            producer: prod,
        },
    };
    let bci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const nb).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: W,
            height: H,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    {
        let mut x: VkImage = vk_null();
        gh.0.magic = 0x1234_5678;
        // SAFETY: negative check with bad magic.
        let r = vkr("CreateImage(bad magic)", unsafe {
            (d.create_image)(d.dev, &raw const bci, ptr::null(), &raw mut x)
        });
        checks.check(
            r == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!("bad magic -> VK_ERROR_INVALID_EXTERNAL_HANDLE"),
        );
        gh.0.magic = CROS_GRALLOC_MAGIC;
        gh.0.base.numFds = 0;
        // SAFETY: negative check with numFds 0.
        let r2 = vkr("CreateImage(numFds 0)", unsafe {
            (d.create_image)(d.dev, &raw const bci, ptr::null(), &raw mut x)
        });
        checks.check(
            r2 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!("numFds 0 -> VK_ERROR_INVALID_EXTERNAL_HANDLE"),
        );
        gh.0.base.numFds = 1;
        gh.0.format = VK_TEST_SYS_DRM_FORMAT_ARGB8888;
        // SAFETY: negative check with mismatched format.
        let r3 = vkr("CreateImage(ARGB8888 mismatch)", unsafe {
            (d.create_image)(d.dev, &raw const bci, ptr::null(), &raw mut x)
        });
        checks.check(
            r3 == VK_ERROR_FORMAT_NOT_SUPPORTED,
            format_args!("RGBA VkFormat on an ARGB8888 buffer -> VK_ERROR_FORMAT_NOT_SUPPORTED"),
        );
        gh.0.format = VK_TEST_SYS_DRM_FORMAT_ABGR8888;
    }

    let dmabufs_before_import = count_fds_matching("/dmabuf:");
    let mut img_b: VkImage = vk_null();
    // SAFETY: valid ANB import.
    let rb_res = vkr("CreateImage(imgB ANB)", unsafe {
        (d.create_image)(d.dev, &raw const bci, ptr::null(), &raw mut img_b)
    });
    checks.check(
        rb_res == VK_SUCCESS,
        format_args!("ANB import (vkCreateImage + VkNativeBufferANDROID)"),
    );
    if checks.failures() != 0 {
        outln(format_args!("FATAL: import failed"));
        std::process::exit(1);
    }

    {
        let ici2 = VkImageCreateInfo {
            usage: bci.usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
            ..bci
        };
        let mut x: VkImage = vk_null();
        // SAFETY: second ANB import with INPUT_ATTACHMENT usage.
        let r = vkr("CreateImage(ANB + INPUT_ATTACHMENT)", unsafe {
            (d.create_image)(d.dev, &raw const ici2, ptr::null(), &raw mut x)
        });
        checks.check(
            r == VK_SUCCESS,
            format_args!("second ANB import of the same buffer with INPUT_ATTACHMENT usage"),
        );
        if r == VK_SUCCESS {
            // SAFETY: `x` was just created.
            unsafe { (d.destroy_image)(d.dev, x, ptr::null()) };
        }
    }

    // Pixels: clear B, read through A
    let rb = d.hostbuf(
        u64::from(W) * u64::from(H) * 4,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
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
            width: W,
            height: H,
            depth: 1,
        },
    };
    let cc = VkClearColorValue {
        float32: [0.2, 0.4, 0.6, 1.0],
    };
    rb.mapped.fill_u8(0);
    d.begin();
    d.barrier(
        img_b,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    // SAFETY: `d.cmd` is recording.
    unsafe {
        (d.cmd_clear)(
            d.cmd,
            img_b,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &raw const cc,
            1,
            &raw const RNG,
        );
    }
    d.barrier(
        img_b,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    d.submit_wait(
        "clear image B (ANB import) to {0.2,0.4,0.6,1.0}",
        &[],
        &[],
        true,
    );
    d.begin();
    d.barrier(
        img_a,
        VK_IMAGE_LAYOUT_PREINITIALIZED,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    // SAFETY: read back through `img_a`.
    unsafe {
        (d.cmd_copy_i2b)(
            d.cmd,
            img_a,
            VK_IMAGE_LAYOUT_GENERAL,
            rb.buf,
            1,
            &raw const region,
        );
    }
    d.submit_wait(
        "copy image A (original export, same memory) to a host buffer",
        &[],
        &[],
        true,
    );
    let mut rb_bytes = vec![0_u8; IMG_BYTES];
    rb.mapped.read_bytes(0, &mut rb_bytes);
    let good = rb_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [51, 102, 153, 255])
        .count();
    checks.check(
        good == usize_from_u32(W * H),
        format_args!(
            "clear via B, read via A: {good}/{} texels == {{51,102,153,255}} (first {{{},{},{},{}}})",
            W * H,
            rb_bytes[0],
            rb_bytes[1],
            rb_bytes[2],
            rb_bytes[3]
        ),
    );

    // Per-texel pattern into B, read through A
    let up = d.hostbuf(
        u64::from(W) * u64::from(H) * 4,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    );
    let mut up_bytes = vec![0_u8; IMG_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = usize_from_u32(4 * (y * W + x));
            up_bytes[off] = x.to_le_bytes()[0];
            up_bytes[off + 1] = y.to_le_bytes()[0];
            up_bytes[off + 2] = (x ^ (y * 7)).to_le_bytes()[0];
            up_bytes[off + 3] = (x + 3 * y).to_le_bytes()[0];
        }
    }
    up.mapped.write_bytes(0, &up_bytes);
    rb.mapped.fill_u8(0);
    d.begin();
    d.barrier(
        img_b,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    // SAFETY: upload pattern to `img_b`.
    unsafe {
        (d.cmd_copy_b2i)(
            d.cmd,
            up.buf,
            img_b,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const region,
        );
    }
    d.barrier(
        img_b,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    let semci = VkSemaphoreCreateInfo {
        sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut rendered: VkSemaphore = vk_null();
    // SAFETY: `d.dev` and `semci` are valid.
    must_vkr("CreateSemaphore(rendered)", unsafe {
        (d.create_sem)(d.dev, &raw const semci, ptr::null(), &raw mut rendered)
    });
    d.submit_wait(
        "upload a per-texel pattern into image B (signals a semaphore)",
        &[],
        &[rendered],
        true,
    );
    d.begin();
    d.barrier(img_a, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    // SAFETY: copy `img_a` to host buffer.
    unsafe {
        (d.cmd_copy_i2b)(
            d.cmd,
            img_a,
            VK_IMAGE_LAYOUT_GENERAL,
            rb.buf,
            1,
            &raw const region,
        );
    }
    d.submit_wait("copy image A to a host buffer", &[], &[], true);
    rb.mapped.read_bytes(0, &mut rb_bytes);
    checks.check(
        rb_bytes == up_bytes,
        format_args!(
            "pattern written via B reads back identically via A ({W} x {H} texels, modifier 0x{:016x})",
            imp.drmFormatModifier
        ),
    );

    // Swapchain-bound image C
    run_swapchain_image_c(
        &d,
        &mut checks,
        &gh,
        &lay,
        g0,
        cons,
        prod,
        usage,
        img_a,
        imp.drmFormatModifier,
        &rb,
        &up,
        &region,
    );

    // vkQueueSignalReleaseImageANDROID + busy work + vkAcquireImageANDROID
    let big = run_sync_checks(
        &d,
        &mut checks,
        img_b,
        rendered,
        cbai,
        semci,
        SyncOpts {
            accept_signalled_minus1,
            allow_sync_submit,
            bounded,
            acquire_wait: (acquire_wait_fence, acquire_wait_semaphore),
        },
    );

    // Bind with VkNativeBufferANDROID on plain ICD image: refusal
    {
        let bi = VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: (&raw const nb).cast::<c_void>(),
            image: big.0,
            memory: big.1,
            memoryOffset: 0,
        };
        // SAFETY: negative check on plain ICD image.
        let r = vkr("BindImageMemory2(plain + ANB)", unsafe {
            (d.bind_img2)(d.dev, 1, &raw const bi)
        });
        checks.check(
            r == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "vkBindImageMemory2 + VkNativeBufferANDROID on a plain ICD image -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            ),
        );
    }

    // Teardown
    let dmabufs_imported = count_fds_matching("/dmabuf:");
    // SAFETY: `img_b` is idle.
    unsafe { (d.destroy_image)(d.dev, img_b, ptr::null()) };
    let dmabufs_after = count_fds_matching("/dmabuf:");
    checks.check(
        dmabufs_after == dmabufs_before_import,
        format_args!(
            "dma-buf fds: {dmabufs_before_import} before the ANB import, {dmabufs_imported} while imported, {dmabufs_after} after vkDestroyImage"
        ),
    );
    // SAFETY: orderly teardown of remaining device objects.
    unsafe { (d.destroy_image)(d.dev, img_a, ptr::null()) };
    // SAFETY: `img_a` destroyed.
    unsafe { (d.free_mem)(d.dev, mem_a, ptr::null()) };
    close_fd(dmabuf_fd);
    // SAFETY: `big.0` idle.
    unsafe { (d.destroy_image)(d.dev, big.0, ptr::null()) };
    // SAFETY: `big.1` unused.
    unsafe { (d.free_mem)(d.dev, big.1, ptr::null()) };
    // SAFETY: `rb.buf` idle.
    unsafe { (d.destroy_buf)(d.dev, rb.buf, ptr::null()) };
    // SAFETY: `rb.mem` unused.
    unsafe { (d.free_mem)(d.dev, rb.mem, ptr::null()) };
    // SAFETY: `up.buf` idle.
    unsafe { (d.destroy_buf)(d.dev, up.buf, ptr::null()) };
    // SAFETY: `up.mem` unused.
    unsafe { (d.free_mem)(d.dev, up.mem, ptr::null()) };
    // SAFETY: `rendered` idle.
    unsafe { (d.destroy_sem)(d.dev, rendered, ptr::null()) };
    // SAFETY: `d.pool` idle.
    unsafe { (d.destroy_pool)(d.dev, d.pool, ptr::null()) };
    let snap = FdSnapshot::capture();
    // SAFETY: all child device objects destroyed.
    unsafe { (d.destroy_dev)(d.dev, ptr::null()) };
    snap.diff("vkDestroyDevice");
    // SAFETY: device destroyed.
    unsafe { destroy_inst(inst, ptr::null()) };
    checks.check(hal.close() == 0, format_args!("hw_device_t.close"));

    outln(format_args!(
        "anb-roundtrip: {} failure(s) -> {}",
        checks.failures(),
        if checks.failures() != 0 { "FAIL" } else { "OK" }
    ));
    std::process::exit(checks.exit_code());
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "swapchain-bound image C deferred-bind and pixel verification sequence"
)]
fn run_swapchain_image_c(
    d: &AnbDev,
    checks: &mut Checks,
    gh: &AlignedHandle,
    lay: &VkSubresourceLayout,
    g0: i32,
    cons: u64,
    prod: u64,
    usage: VkImageUsageFlags,
    img_a: VkImage,
    modifier: u64,
    rb: &HostBuf,
    up: &HostBuf,
    region: &VkBufferImageCopy,
) {
    outln(format_args!("  -- swapchain-bound image C --"));
    let fake_sc = VkSwapchainKHR::from_u64(0x5c);
    let dmabufs_before_c = count_fds_matching("/dmabuf:");
    let fds_before_c = open_fd_count().unwrap_or(0);
    let isci = VkImageSwapchainCreateInfoKHR {
        sType: VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR,
        pNext: ptr::null(),
        swapchain: fake_sc,
    };
    let cci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const isci).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: W,
            height: H,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };

    let mut c0: VkImage = vk_null();
    // SAFETY: unbound swapchain image created and destroyed without binding.
    let cr0 = vkr("CreateImage(c0 unbound)", unsafe {
        (d.create_image)(d.dev, &raw const cci, ptr::null(), &raw mut c0)
    });
    checks.check(
        cr0 == VK_SUCCESS && !c0.is_vk_null(),
        format_args!(
            "vkCreateImage + VkImageSwapchainCreateInfoKHR{{swapchain 0x5C}} (never bound, destroyed unbound) -> 0x{:x}",
            c0.to_u64()
        ),
    );
    // SAFETY: `c0` was just created.
    unsafe { (d.destroy_image)(d.dev, c0, ptr::null()) };

    let mut img_c: VkImage = vk_null();
    // SAFETY: deferred swapchain image C.
    let cr = vkr("CreateImage(imgC)", unsafe {
        (d.create_image)(d.dev, &raw const cci, ptr::null(), &raw mut img_c)
    });
    checks.check(
        cr == VK_SUCCESS && !img_c.is_vk_null(),
        format_args!(
            "vkCreateImage + VkImageSwapchainCreateInfoKHR{{swapchain 0x5C}} -> image C 0x{:x}",
            img_c.to_u64()
        ),
    );
    let mut cmr: VkMemoryRequirements2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    cmr.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    let cmri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: ptr::null(),
        image: img_c,
    };
    // SAFETY: query before bind.
    unsafe { (d.get_img_req2)(d.dev, &raw const cmri, &raw mut cmr) };
    checks.check(
        cmr.memoryRequirements.size > 0 && cmr.memoryRequirements.memoryTypeBits != 0,
        format_args!(
            "vkGetImageMemoryRequirements2(C) before the bind: {} B, alignment {}, types 0x{:x}",
            cmr.memoryRequirements.size,
            cmr.memoryRequirements.alignment,
            cmr.memoryRequirements.memoryTypeBits
        ),
    );

    let bsi = VkBindImageMemorySwapchainInfoKHR {
        sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR,
        pNext: ptr::null(),
        swapchain: fake_sc,
        imageIndex: 0,
    };
    let nbb = VkNativeBufferANDROID {
        sType: VK_TEST_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
        pNext: (&raw const bsi).cast::<c_void>(),
        handle: gh.as_native(),
        stride: i32::try_from(lay.rowPitch / 4).unwrap_or(0),
        format: 1,
        usage: g0,
        usage2: VkNativeBufferUsage2ANDROID {
            consumer: cons,
            producer: prod,
        },
    };

    let mut bad = VkBindImageMemoryInfo {
        sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        pNext: (&raw const nbb).cast::<c_void>(),
        image: img_c,
        memory: rb.mem,
        memoryOffset: 0,
    };
    // SAFETY: negative bind with non-null memory.
    let r1 = vkr("BindImageMemory2(C, mem != NULL)", unsafe {
        (d.bind_img2)(d.dev, 1, &raw const bad)
    });
    checks.check(
        r1 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!(
            "bind C with VkBindImageMemorySwapchainInfoKHR + VkNativeBufferANDROID but memory != NULL -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        ),
    );
    bad.pNext = (&raw const bsi).cast::<c_void>();
    bad.memory = vk_null();
    // SAFETY: negative bind without VkNativeBufferANDROID.
    let r2 = vkr("BindImageMemory2(C, no ANB)", unsafe {
        (d.bind_img2)(d.dev, 1, &raw const bad)
    });
    checks.check(
        r2 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!(
            "bind C with VkBindImageMemorySwapchainInfoKHR but no VkNativeBufferANDROID -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        ),
    );
    // SAFETY: negative vkBindImageMemory on swapchain image.
    let r3 = vkr("BindImageMemory(C, memory)", unsafe {
        (d.bind_img)(d.dev, img_c, rb.mem, 0)
    });
    checks.check(
        r3 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!("vkBindImageMemory(C, memory) -> VK_ERROR_INVALID_EXTERNAL_HANDLE"),
    );

    // Bind C alongside an ordinary image E in one vkBindImageMemory2 call
    let eci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: 64,
            height: 64,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut img_e: VkImage = vk_null();
    // SAFETY: ordinary image E.
    must_vkr("CreateImage(imgE)", unsafe {
        (d.create_image)(d.dev, &raw const eci, ptr::null(), &raw mut img_e)
    });
    let mut emr: VkMemoryRequirements2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    emr.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    let emri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: ptr::null(),
        image: img_e,
    };
    // SAFETY: query E's requirements.
    unsafe { (d.get_img_req2)(d.dev, &raw const emri, &raw mut emr) };
    let alloc_e = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: emr.memoryRequirements.size,
        memoryTypeIndex: d.mem_type(
            emr.memoryRequirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ),
    };
    let mut mem_e: VkDeviceMemory = vk_null();
    // SAFETY: allocate memory for E.
    must_vkr("AllocateMemory(memE)", unsafe {
        (d.alloc_mem)(d.dev, &raw const alloc_e, ptr::null(), &raw mut mem_e)
    });
    let binds = [
        VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: (&raw const nbb).cast::<c_void>(),
            image: img_c,
            memory: vk_null(),
            memoryOffset: 0,
        },
        VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: ptr::null(),
            image: img_e,
            memory: mem_e,
            memoryOffset: 0,
        },
    ];
    // SAFETY: split bind of C (ANB) and E (ordinary).
    let br = vkr("BindImageMemory2(C + E)", unsafe {
        (d.bind_img2)(d.dev, 2, binds.as_ptr())
    });
    checks.check(
        br == VK_SUCCESS,
        format_args!(
            "vkBindImageMemory2{{C: memory NULL, VkNativeBufferANDROID -> VkBindImageMemorySwapchainInfoKHR{{0x5C, 0}}; E: ordinary memory}}"
        ),
    );
    if br != VK_SUCCESS {
        outln(format_args!("FATAL: swapchain bind failed"));
        std::process::exit(1);
    }
    let dmabufs_c = count_fds_matching("/dmabuf:");
    let fds_c = open_fd_count().unwrap_or(0);
    // SAFETY: second bind of C must fail.
    let rebind = vkr("BindImageMemory2(C second)", unsafe {
        (d.bind_img2)(d.dev, 1, binds.as_ptr())
    });
    checks.check(
        rebind == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!("second swapchain bind of C -> VK_ERROR_INVALID_EXTERNAL_HANDLE"),
    );
    let mut req_c2: VkMemoryRequirements2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    req_c2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    // SAFETY: query C after bind.
    unsafe { (d.get_img_req2)(d.dev, &raw const cmri, &raw mut req_c2) };
    checks.check(
        req_c2.memoryRequirements.size > 0,
        format_args!(
            "vkGetImageMemoryRequirements2(C) after the bind (real image): {} B",
            req_c2.memoryRequirements.size
        ),
    );

    // Clear C, read via A
    let cc2 = VkClearColorValue {
        float32: [0.8, 0.6, 0.4, 0.2],
    };
    rb.mapped.fill_u8(0);
    d.begin();
    d.barrier(
        img_c,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    // SAFETY: clear C.
    unsafe {
        (d.cmd_clear)(
            d.cmd,
            img_c,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &raw const cc2,
            1,
            &raw const RNG,
        );
    }
    d.barrier(
        img_c,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    d.submit_wait(
        "clear image C (swapchain-bound) to {0.8,0.6,0.4,0.2}",
        &[],
        &[],
        true,
    );
    d.begin();
    d.barrier(img_a, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    // SAFETY: copy A to host buffer.
    unsafe {
        (d.cmd_copy_i2b)(
            d.cmd,
            img_a,
            VK_IMAGE_LAYOUT_GENERAL,
            rb.buf,
            1,
            &raw const *region,
        );
    }
    d.submit_wait("copy image A to a host buffer", &[], &[], true);
    let mut rb_bytes = vec![0_u8; IMG_BYTES];
    rb.mapped.read_bytes(0, &mut rb_bytes);
    let cgood = rb_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| **px == [204, 153, 102, 51])
        .count();
    checks.check(
        cgood == usize_from_u32(W * H),
        format_args!(
            "clear via C, read via A: {cgood}/{} texels == {{204,153,102,51}} (first {{{},{},{},{}}})",
            W * H,
            rb_bytes[0],
            rb_bytes[1],
            rb_bytes[2],
            rb_bytes[3]
        ),
    );

    // Second per-texel pattern via C, read via A
    let mut up_bytes = vec![0_u8; IMG_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = usize_from_u32(4 * (y * W + x));
            up_bytes[off] = (255 - x).to_le_bytes()[0];
            up_bytes[off + 1] = (x * 3 + y).to_le_bytes()[0];
            up_bytes[off + 2] = (y ^ 0x5c).to_le_bytes()[0];
            up_bytes[off + 3] = (x * y).to_le_bytes()[0];
        }
    }
    up.mapped.write_bytes(0, &up_bytes);
    rb.mapped.fill_u8(0);
    d.begin();
    d.barrier(
        img_c,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    // SAFETY: upload second pattern via C.
    unsafe {
        (d.cmd_copy_b2i)(
            d.cmd,
            up.buf,
            img_c,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const *region,
        );
    }
    d.barrier(
        img_c,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    d.submit_wait(
        "upload a second per-texel pattern into image C",
        &[],
        &[],
        true,
    );
    d.begin();
    d.barrier(img_a, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    // SAFETY: copy A to host buffer.
    unsafe {
        (d.cmd_copy_i2b)(
            d.cmd,
            img_a,
            VK_IMAGE_LAYOUT_GENERAL,
            rb.buf,
            1,
            &raw const *region,
        );
    }
    d.submit_wait("copy image A to a host buffer", &[], &[], true);
    rb.mapped.read_bytes(0, &mut rb_bytes);
    checks.check(
        rb_bytes == up_bytes,
        format_args!(
            "pattern written via C reads back identically via A ({W} x {H} texels, modifier 0x{modifier:016x})"
        ),
    );

    // SAFETY: destroy C, E, and mem_e.
    unsafe { (d.destroy_image)(d.dev, img_c, ptr::null()) };
    // SAFETY: `img_e` is idle.
    unsafe { (d.destroy_image)(d.dev, img_e, ptr::null()) };
    // SAFETY: `mem_e` is unused.
    unsafe { (d.free_mem)(d.dev, mem_e, ptr::null()) };
    let dmabufs_after_c = count_fds_matching("/dmabuf:");
    let fds_after_c = open_fd_count().unwrap_or(0);
    checks.check(
        dmabufs_after_c == dmabufs_before_c && fds_after_c == fds_before_c,
        format_args!(
            "fds around C: dma-buf {dmabufs_before_c} before, {dmabufs_c} while bound, {dmabufs_after_c} after vkDestroyImage(C); all fds {fds_before_c} / {fds_c} / {fds_after_c}"
        ),
    );
}

#[derive(Clone, Copy)]
struct SyncOpts {
    accept_signalled_minus1: bool,
    allow_sync_submit: bool,
    bounded: bool,
    acquire_wait: (bool, bool),
}

#[expect(
    clippy::too_many_lines,
    reason = "release/acquire sync_fd ordering, export-fence reuse, and fd-ownership checks"
)]
fn run_sync_checks(
    d: &AnbDev,
    checks: &mut Checks,
    img_b: VkImage,
    rendered: VkSemaphore,
    cbai: VkCommandBufferAllocateInfo,
    semci: VkSemaphoreCreateInfo,
    opts: SyncOpts,
) -> (VkImage, VkDeviceMemory) {
    let SyncOpts {
        accept_signalled_minus1,
        allow_sync_submit,
        bounded,
        acquire_wait: (acquire_wait_fence, acquire_wait_semaphore),
    } = opts;
    // 1. Release with 1 already-signalled wait semaphore on idle queue
    let mut rfd = -2_i32;
    // SAFETY: `rendered` was signalled on an idle queue.
    let rr = vkr("QueueSignalReleaseImageANDROID(idle)", unsafe {
        (d.signal_release)(d.queue, 1, &raw const rendered, img_b, &raw mut rfd)
    });
    checks.check(
        rr == VK_SUCCESS && (rfd >= 0 || (accept_signalled_minus1 && rfd == -1)),
        format_args!(
            "QueueSignalReleaseImageANDROID(1 already-signalled wait semaphore, idle queue) returned fd {rfd}{}",
            if rfd == -1 {
                " (= already signalled; accepted for Mesa NVK only)"
            } else {
                ""
            }
        ),
    );
    if rfd >= 0 {
        let sfi_res = query_sync_file_info(rfd);
        let tgt = fd_target(rfd);
        let (pr, rev) = poll_in(rfd, 5000);
        let (sr, name, status, nfences) = match sfi_res {
            Ok(info) => (0, cbuf_to_string(&info.name), info.status, info.num_fences),
            Err(e) => (-e, String::new(), -1, 0),
        };
        checks.check(
            sr == 0 && pr == 1 && (rev & libc::POLLIN) != 0,
            format_args!(
                "release fd -> {tgt}, SYNC_IOC_FILE_INFO={sr} name='{name}' status={status} num_fences={nfences}; poll(5 s) = {pr} revents 0x{rev:x}"
            ),
        );
        close_fd(rfd);
    }

    // 2. Calibrate busy GPU work (~150 ms of 128 MiB clears) or honour NV_TEST_BUSY_CLEARS
    let bigci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R16G16B16A16_SFLOAT,
        extent: VkExtent3D {
            width: 4096,
            height: 4096,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut big: VkImage = vk_null();
    // SAFETY: `d.dev` and `bigci` are valid.
    must_vkr("CreateImage(big)", unsafe {
        (d.create_image)(d.dev, &raw const bigci, ptr::null(), &raw mut big)
    });
    let mut bmr: VkMemoryRequirements2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    bmr.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    let bmri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: ptr::null(),
        image: big,
    };
    // SAFETY: query `big`'s memory requirements.
    unsafe { (d.get_img_req2)(d.dev, &raw const bmri, &raw mut bmr) };
    let alloc_big = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: bmr.memoryRequirements.size,
        memoryTypeIndex: d.mem_type(
            bmr.memoryRequirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ),
    };
    let mut bigmem: VkDeviceMemory = vk_null();
    // SAFETY: allocate device-local memory for `big`.
    must_vkr("AllocateMemory(bigmem)", unsafe {
        (d.alloc_mem)(d.dev, &raw const alloc_big, ptr::null(), &raw mut bigmem)
    });
    let bbind = VkBindImageMemoryInfo {
        sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        pNext: ptr::null(),
        image: big,
        memory: bigmem,
        memoryOffset: 0,
    };
    // SAFETY: bind `big`.
    must_vkr("BindImageMemory2(big)", unsafe {
        (d.bind_img2)(d.dev, 1, &raw const bbind)
    });

    let calib_clears = 8_u32;
    d.begin();
    d.barrier(
        big,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    for idx in 0..calib_clears {
        let frac = f32::from(u16::try_from(idx).unwrap_or(0)) / 8.0_f32;
        let c = VkClearColorValue {
            float32: [0.0, frac, 0.0, 1.0],
        };
        // SAFETY: recording calibration clears.
        unsafe {
            (d.cmd_clear)(
                d.cmd,
                big,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &raw const c,
                1,
                &raw const RNG,
            );
        }
        d.barrier(
            big,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
    }
    let calib_t0 = now_ms();
    d.submit_wait("busy-work calibration", &[], &[], true);
    let per_clear = (now_ms() - calib_t0) / f64::from(calib_clears);
    let mut busy_clears: u32 = if per_clear > 0.0 {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped positive clear count in 8..=400"
        )]
        let raw = ((150.0 / per_clear) as i64).clamp(8, 400) as u32;
        raw.saturating_add(1).min(400)
    } else {
        400
    };
    outln(format_args!(
        "    calibration: {per_clear:.3} ms per 128 MiB clear -> {busy_clears} clears"
    ));
    if let Ok(fixed) = env::var("NV_TEST_BUSY_CLEARS") {
        let Ok(n) = fixed.parse::<u32>() else {
            fatal(format!(
                "NV_TEST_BUSY_CLEARS={fixed}: expected an integer in 8..400"
            ));
        };
        if !(8..=400).contains(&n) {
            fatal(format!(
                "NV_TEST_BUSY_CLEARS={fixed}: expected an integer in 8..400"
            ));
        }
        busy_clears = n;
        outln(format_args!(
            "    NV_TEST_BUSY_CLEARS: {busy_clears} clears"
        ));
    }

    let completion = d.hostbuf(4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    let completion_value = 0x71c0_5eed_u32;
    let mut busy: VkCommandBuffer = vk_null();
    // SAFETY: allocate busy command buffer.
    must_vkr("AllocateCommandBuffers(busy)", unsafe {
        (d.alloc_cb)(d.dev, &raw const cbai, &raw mut busy)
    });
    {
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: 0,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: record reusable busy command buffer.
        must_vkr("BeginCommandBuffer(busy)", unsafe {
            (d.begin_cb)(busy, &raw const bi)
        });
        d.barrier_cmd(
            busy,
            big,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        let denom = f32::from(u16::try_from(busy_clears).unwrap_or(400));
        for idx in 0..busy_clears {
            let frac = f32::from(u16::try_from(idx).unwrap_or(0)) / denom;
            let c = VkClearColorValue {
                float32: [frac, 0.0, 0.0, 1.0],
            };
            // SAFETY: recording clear on `busy`.
            unsafe {
                (d.cmd_clear)(
                    busy,
                    big,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    &raw const c,
                    1,
                    &raw const RNG,
                );
            }
            d.barrier_cmd(
                busy,
                big,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            );
        }
        // SAFETY: write GPU completion marker.
        unsafe { (d.cmd_fill)(busy, completion.buf, 0, 4, completion_value) };
        let cb_bar = VkBufferMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            buffer: completion.buf,
            offset: 0,
            size: 4,
        };
        // SAFETY: make marker host-visible.
        unsafe {
            (d.cmd_barrier)(
                busy,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &raw const cb_bar,
                0,
                ptr::null(),
            );
        }
        // SAFETY: end `busy`.
        must_vkr("EndCommandBuffer(busy)", unsafe { (d.end_cb)(busy) });
    }

    // 3. Release behind busy GPU work (1 semaphore)
    {
        let mut busy_done: VkSemaphore = vk_null();
        // SAFETY: create semaphore.
        must_vkr("CreateSemaphore(busy_done)", unsafe {
            (d.create_sem)(d.dev, &raw const semci, ptr::null(), &raw mut busy_done)
        });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const busy,
            signalSemaphoreCount: 1,
            pSignalSemaphores: &raw const busy_done,
        };
        let t0 = now_ms();
        completion.mapped.write_u32(0, 0);
        // SAFETY: submit `busy`.
        must_vkr("QueueSubmit(busy)", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, vk_null())
        });
        let submitted = now_ms();
        let mut pfd2 = -2_i32;
        // SAFETY: release waiting on `busy_done`.
        let _r = vkr("QueueSignalReleaseImageANDROID(busy)", unsafe {
            (d.signal_release)(d.queue, 1, &raw const busy_done, img_b, &raw mut pfd2)
        });
        let (early, _) = poll_in(pfd2, 0);
        let t1 = now_ms();
        let (later, rev) = poll_in(pfd2, 10000);
        let t2 = now_ms();
        let marker = completion.mapped.read_u32(0);
        checks.check(
            pfd2 >= 0
                && (early == 0 || (allow_sync_submit && early == 1))
                && later == 1
                && (rev & libc::POLLIN) != 0
                && marker == completion_value,
            format_args!(
                "release behind busy GPU work ({busy_clears} clears): fd {pfd2}, submit {:.2} ms, first poll {early} at {:.2} ms, final poll {later} at {:.2} ms, GPU marker 0x{marker:x} ({})",
                submitted - t0,
                t1 - t0,
                t2 - t0,
                if allow_sync_submit {
                    "synchronous submit permitted"
                } else {
                    "pending required"
                }
            ),
        );
        close_fd(pfd2);
        // SAFETY: wait idle.
        must_vkr("QueueWaitIdle", unsafe { (d.queue_wait_idle)(d.queue) });
        // SAFETY: `busy_done` is idle.
        unsafe { (d.destroy_sem)(d.dev, busy_done, ptr::null()) };
    }

    // 4. Release with 0 semaphores behind busy queue work
    {
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const busy,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let t0 = now_ms();
        completion.mapped.write_u32(0, 0);
        // SAFETY: submit `busy`.
        must_vkr("QueueSubmit(busy 0-sem)", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, vk_null())
        });
        let mut pfd3 = -2_i32;
        // SAFETY: release with 0 wait semaphores behind busy queue.
        let _r = vkr("QueueSignalReleaseImageANDROID(0-sem busy)", unsafe {
            (d.signal_release)(d.queue, 0, ptr::null(), img_b, &raw mut pfd3)
        });
        let marker_at_release = completion.mapped.read_u32(0);
        let (early, _) = if pfd3 >= 0 { poll_in(pfd3, 0) } else { (-1, 0) };
        let t1 = now_ms();
        let (later, rev) = if pfd3 >= 0 {
            poll_in(pfd3, 10000)
        } else {
            (-1, 0)
        };
        let t2 = now_ms();
        let marker = completion.mapped.read_u32(0);
        checks.check(
            pfd3 >= 0
                && (early == 0 || (allow_sync_submit && early == 1))
                && later == 1
                && (rev & libc::POLLIN) != 0
                && marker == completion_value,
            format_args!(
                "release with 0 semaphores behind busy queue work ({busy_clears} clears): fd {pfd3}, first poll {early} at {:.2} ms (GPU marker then 0x{marker_at_release:x}), final poll {later} at {:.2} ms, GPU marker 0x{marker:x} ({})",
                t1 - t0,
                t2 - t0,
                if allow_sync_submit {
                    "synchronous submit permitted"
                } else {
                    "pending required"
                }
            ),
        );
        close_fd(pfd3);
        // SAFETY: wait idle.
        must_vkr("QueueWaitIdle", unsafe { (d.queue_wait_idle)(d.queue) });
    }

    // 5. Export-fence reuse invariant
    {
        let efci = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const efci).cast::<c_void>(),
            flags: 0,
        };
        let mut ef: VkFence = vk_null();
        // SAFETY: create exportable fence.
        must_vkr("CreateFence(ef)", unsafe {
            (d.create_fence)(d.dev, &raw const fci, ptr::null(), &raw mut ef)
        });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const busy,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: submit `busy` signalling `ef`.
        must_vkr("QueueSubmit(ef)", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, ef)
        });
        let fgi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: ef,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut efd = -1_i32;
        // SAFETY: export sync_fd from pending fence.
        must_vkr("GetFenceFdKHR(ef)", unsafe {
            (d.get_fence_fd)(d.dev, &raw const fgi, &raw mut efd)
        });
        // SAFETY: fence status immediately after export.
        let s0 = unsafe { (d.get_fence_status)(d.dev, ef) };
        let (pl, _) = poll_in(efd, 10000);
        // SAFETY: wait idle.
        must_vkr("QueueWaitIdle", unsafe { (d.queue_wait_idle)(d.queue) });
        // SAFETY: fence status after work completes.
        let s1 = unsafe { (d.get_fence_status)(d.dev, ef) };
        checks.check(
            s0 == VK_NOT_READY && pl == 1 && s1 == VK_NOT_READY,
            format_args!(
                "SYNC_FD fence export while pending: fence status {s0} right after export, sync_fd signalled (poll={pl}), fence status after the work completed {s1} (export detached the signal: immediate reuse is safe)"
            ),
        );
        close_fd(efd);
        // SAFETY: `ef` is idle.
        unsafe { (d.destroy_fence)(d.dev, ef, ptr::null()) };
    }

    // 6. Pool reuse & fd accounting: 2 x 100 (or 4) idle releases
    {
        let iters = if bounded { 4 } else { 100 };
        let mut ok = true;
        let mut fdc = [0_usize; 3];
        let mut minus1 = 0_u32;
        fdc[0] = open_fd_count().unwrap_or(0);
        for run in 0..2_usize {
            let snap = FdSnapshot::capture();
            for iter in 0..iters {
                let mut f = -2_i32;
                // SAFETY: 0-semaphore idle release.
                let r = unsafe { (d.signal_release)(d.queue, 0, ptr::null(), img_b, &raw mut f) };
                if r == VK_SUCCESS && f == -1 && accept_signalled_minus1 {
                    minus1 += 1;
                    continue;
                }
                if r != VK_SUCCESS || f < 0 || poll_in(f, 5000).0 != 1 {
                    ok = false;
                    outln(format_args!("  iteration {iter}: {r} fd {f}"));
                }
                close_fd(f);
            }
            snap.diff(if run != 0 {
                "release run 2"
            } else {
                "release run 1"
            });
            fdc[run + 1] = open_fd_count().unwrap_or(0);
        }
        checks.check(
            ok && fdc[2] == fdc[1],
            format_args!(
                "2 x {iters} QueueSignalReleaseImageANDROID(0 semaphores, idle queue): every fd signalled ({minus1} of them -1 = already signalled{}); fd count {} -> {} (run 1) -> {} (run 2)",
                if accept_signalled_minus1 {
                    ", Mesa NVK"
                } else {
                    ", none accepted"
                },
                fdc[0],
                fdc[1],
                fdc[2]
            ),
        );
    }

    // 7. vkAcquireImageANDROID
    let fci = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut af: VkFence = vk_null();
    // SAFETY: create acquire fence.
    must_vkr("CreateFence(af)", unsafe {
        (d.create_fence)(d.dev, &raw const fci, ptr::null(), &raw mut af)
    });
    let mut as_sem: VkSemaphore = vk_null();
    // SAFETY: create acquire semaphore.
    must_vkr("CreateSemaphore(as)", unsafe {
        (d.create_sem)(d.dev, &raw const semci, ptr::null(), &raw mut as_sem)
    });
    // SAFETY: acquire with fd -1.
    let ra_m1 = vkr("AcquireImageANDROID(-1)", unsafe {
        (d.acquire_image)(d.dev, img_b, -1, as_sem, af)
    });
    checks.check(
        ra_m1 == VK_SUCCESS,
        format_args!("AcquireImageANDROID(fd -1, semaphore, fence)"),
    );
    // SAFETY: wait on fence signalled by fd -1 acquire.
    let wf_m1 = vkr("WaitForFences(af)", unsafe {
        (d.wait_fences)(d.dev, 1, &raw const af, VK_TRUE, 5_000_000_000)
    });
    checks.check(
        wf_m1 == VK_SUCCESS,
        format_args!("fence from fd -1 is signalled"),
    );
    d.begin();
    d.submit_wait(
        "empty submit waiting on the semaphore acquired from fd -1",
        &[as_sem],
        &[],
        false,
    );
    // SAFETY: reset `af`.
    must_vkr("ResetFences(af)", unsafe {
        (d.reset_fences)(d.dev, 1, &raw const af)
    });

    // Real pending sync_fd acquire
    {
        let efci = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let xfci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const efci).cast::<c_void>(),
            flags: 0,
        };
        let mut xf: VkFence = vk_null();
        // SAFETY: create export fence.
        must_vkr("CreateFence(xf)", unsafe {
            (d.create_fence)(d.dev, &raw const xfci, ptr::null(), &raw mut xf)
        });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const busy,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let t0 = now_ms();
        completion.mapped.write_u32(0, 0);
        // SAFETY: submit `busy` signalling `xf`.
        must_vkr("QueueSubmit(busy -> xf)", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, xf)
        });
        let submitted = now_ms();
        let fgi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: xf,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut sfd = -1_i32;
        // SAFETY: export pending sync_fd.
        must_vkr("GetFenceFdKHR(xf)", unsafe {
            (d.get_fence_fd)(d.dev, &raw const fgi, &raw mut sfd)
        });
        let sfi_res = query_sync_file_info(sfd);
        let si_ok = sfi_res.is_ok();
        let (name, status) = match sfi_res {
            Ok(info) => (cbuf_to_string(&info.name), info.status),
            Err(_) => (String::new(), -1),
        };
        outln(format_args!(
            "  real sync_fd {sfd}: sync_file '{name}' status {status} (pending GPU work)"
        ));
        // SAFETY: `acquire_image` consumes `sfd`.
        let ar = vkr("AcquireImageANDROID(real sync_fd)", unsafe {
            (d.acquire_image)(d.dev, img_b, sfd, as_sem, af)
        });
        checks.check(
            ar == VK_SUCCESS && si_ok,
            format_args!("AcquireImageANDROID(real pending sync_fd, semaphore, fence)"),
        );
        // SAFETY: query fence status immediately after acquire.
        let early = unsafe { (d.get_fence_status)(d.dev, af) };
        let t1 = now_ms();
        let early_marker = completion.mapped.read_u32(0);
        // SAFETY: wait for acquire fence.
        let wr = vkr("WaitForFences(af real)", unsafe {
            (d.wait_fences)(d.dev, 1, &raw const af, VK_TRUE, 10_000_000_000)
        });
        let t2 = now_ms();
        let marker = completion.mapped.read_u32(0);
        if acquire_wait_fence || acquire_wait_semaphore {
            checks.check(
                wr == VK_SUCCESS
                    && early == VK_SUCCESS
                    && early_marker == completion_value
                    && marker == completion_value,
                format_args!(
                    "acquire fence: submit {:.2} ms, status {early} at {:.2} ms (acquire waited for the native fence), signalled at {:.2} ms, GPU marker 0x{early_marker:x} at return",
                    submitted - t0,
                    t1 - t0,
                    t2 - t0
                ),
            );
        } else {
            checks.check(
                wr == VK_SUCCESS
                    && (early == VK_NOT_READY || (allow_sync_submit && early == VK_SUCCESS))
                    && marker == completion_value,
                format_args!(
                    "acquire fence: submit {:.2} ms, status {early} at {:.2} ms, signalled at {:.2} ms, GPU marker 0x{marker:x} ({})",
                    submitted - t0,
                    t1 - t0,
                    t2 - t0,
                    if allow_sync_submit {
                        "synchronous submit permitted"
                    } else {
                        "pending required"
                    }
                ),
            );
        }
        d.begin();
        d.submit_wait(
            "empty submit waiting on the semaphore acquired from the sync_fd",
            &[as_sem],
            &[],
            false,
        );
        // SAFETY: reset `af`.
        must_vkr("ResetFences(af)", unsafe {
            (d.reset_fences)(d.dev, 1, &raw const af)
        });
        // SAFETY: destroy `xf`.
        unsafe { (d.destroy_fence)(d.dev, xf, ptr::null()) };
    }

    // Acquire from pending sync_fd, then release waiting on that semaphore
    {
        let efci = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let xfci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const efci).cast::<c_void>(),
            flags: 0,
        };
        let mut xf: VkFence = vk_null();
        // SAFETY: create export fence.
        must_vkr("CreateFence(xf2)", unsafe {
            (d.create_fence)(d.dev, &raw const xfci, ptr::null(), &raw mut xf)
        });
        let mut as2: VkSemaphore = vk_null();
        // SAFETY: create semaphore.
        must_vkr("CreateSemaphore(as2)", unsafe {
            (d.create_sem)(d.dev, &raw const semci, ptr::null(), &raw mut as2)
        });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const busy,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let t0 = now_ms();
        completion.mapped.write_u32(0, 0);
        // SAFETY: submit `busy`.
        must_vkr("QueueSubmit(busy -> xf2)", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, xf)
        });
        let fgi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: xf,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut sfd = -1_i32;
        // SAFETY: export sync_fd.
        must_vkr("GetFenceFdKHR(xf2)", unsafe {
            (d.get_fence_fd)(d.dev, &raw const fgi, &raw mut sfd)
        });
        let src_pending = sfd >= 0 && poll_in(sfd, 0).0 == 0;
        // SAFETY: `acquire_image` consumes `sfd`.
        let ar = vkr("AcquireImageANDROID(pending -> as2)", unsafe {
            (d.acquire_image)(d.dev, img_b, sfd, as2, vk_null())
        });
        let mut pfd4 = -2_i32;
        // SAFETY: release waiting on `as2`.
        let rr4 = vkr("QueueSignalReleaseImageANDROID(as2)", unsafe {
            (d.signal_release)(d.queue, 1, &raw const as2, img_b, &raw mut pfd4)
        });
        let (early, _) = if pfd4 >= 0 { poll_in(pfd4, 0) } else { (-1, 0) };
        let t1 = now_ms();
        let (later, rev) = if pfd4 >= 0 {
            poll_in(pfd4, 10000)
        } else {
            (-1, 0)
        };
        let t2 = now_ms();
        let marker = completion.mapped.read_u32(0);
        let note = if allow_sync_submit {
            "synchronous submit permitted"
        } else if acquire_wait_semaphore {
            "acquire waited for the native fence"
        } else {
            "pending required"
        };
        checks.check(
            ar == VK_SUCCESS
                && rr4 == VK_SUCCESS
                && sfd >= 0
                && pfd4 >= 0
                && (early == 0 || ((allow_sync_submit || acquire_wait_semaphore) && early == 1))
                && later == 1
                && (rev & libc::POLLIN) != 0
                && marker == completion_value
                && (src_pending || allow_sync_submit),
            format_args!(
                "release waiting on a semaphore acquired from a pending sync_fd (source fd {sfd} pending {}): release fd {pfd4}, first poll {early} at {:.2} ms, final poll {later} at {:.2} ms, GPU marker 0x{marker:x} ({note})",
                u8::from(src_pending),
                t1 - t0,
                t2 - t0
            ),
        );
        close_fd(pfd4);
        // SAFETY: wait idle.
        must_vkr("QueueWaitIdle", unsafe { (d.queue_wait_idle)(d.queue) });
        // SAFETY: teardown local sync objects.
        unsafe { (d.destroy_sem)(d.dev, as2, ptr::null()) };
        // SAFETY: `xf` is idle.
        unsafe { (d.destroy_fence)(d.dev, xf, ptr::null()) };
    }

    // fd ownership: 2 x 50 (or 4) acquire cycles
    {
        let iters = if bounded { 4 } else { 50 };
        let efci = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let xfci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const efci).cast::<c_void>(),
            flags: 0,
        };
        let mut xf: VkFence = vk_null();
        // SAFETY: create export fence.
        must_vkr("CreateFence(xf3)", unsafe {
            (d.create_fence)(d.dev, &raw const xfci, ptr::null(), &raw mut xf)
        });
        let mut ok = true;
        let mut fdc = [0_usize; 3];
        fdc[0] = open_fd_count().unwrap_or(0);
        for run in 0..2_usize {
            let snap = FdSnapshot::capture();
            for _ in 0..iters {
                let si = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 0,
                    pWaitSemaphores: ptr::null(),
                    pWaitDstStageMask: ptr::null(),
                    commandBufferCount: 0,
                    pCommandBuffers: ptr::null(),
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };
                let fgi = VkFenceGetFdInfoKHR {
                    sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
                    pNext: ptr::null(),
                    fence: xf,
                    handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
                };
                let mut f1 = -1_i32;
                let mut f2 = -1_i32;
                // SAFETY: submit empty and export fd `f1`.
                if unsafe { (d.queue_submit)(d.queue, 1, &raw const si, xf) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: export `f1`.
                if unsafe { (d.get_fence_fd)(d.dev, &raw const fgi, &raw mut f1) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: submit empty and export fd `f2`.
                if unsafe { (d.queue_submit)(d.queue, 1, &raw const si, xf) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: export `f2`.
                if unsafe { (d.get_fence_fd)(d.dev, &raw const fgi, &raw mut f2) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: acquire dup path (`as_sem` + `af`).
                if unsafe { (d.acquire_image)(d.dev, img_b, f1, as_sem, af) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: wait on `af`.
                if unsafe { (d.wait_fences)(d.dev, 1, &raw const af, VK_TRUE, 5_000_000_000) }
                    != VK_SUCCESS
                {
                    ok = false;
                }
                // SAFETY: reset `af`.
                let _rf = unsafe { (d.reset_fences)(d.dev, 1, &raw const af) };
                let wait_st: VkPipelineStageFlags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                let w = VkSubmitInfo {
                    sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    pNext: ptr::null(),
                    waitSemaphoreCount: 1,
                    pWaitSemaphores: &raw const as_sem,
                    pWaitDstStageMask: &raw const wait_st,
                    commandBufferCount: 0,
                    pCommandBuffers: ptr::null(),
                    signalSemaphoreCount: 0,
                    pSignalSemaphores: ptr::null(),
                };
                // SAFETY: consume `as_sem`.
                if unsafe { (d.queue_submit)(d.queue, 1, &raw const w, vk_null()) } != VK_SUCCESS {
                    ok = false;
                }
                // SAFETY: acquire close path (no semaphore or fence).
                if unsafe { (d.acquire_image)(d.dev, img_b, f2, vk_null(), vk_null()) }
                    != VK_SUCCESS
                {
                    ok = false;
                }
            }
            // SAFETY: drain queue before sampling fds.
            must_vkr("QueueWaitIdle", unsafe { (d.queue_wait_idle)(d.queue) });
            snap.diff(if run != 0 {
                "acquire run 2"
            } else {
                "acquire run 1"
            });
            fdc[run + 1] = open_fd_count().unwrap_or(0);
        }
        checks.check(
            ok && fdc[2] == fdc[1],
            format_args!(
                "2 x ({iters} AcquireImageANDROID(sem+fence) + {iters} (no objects)): fd count {} -> {} (run 1) -> {} (run 2)",
                fdc[0], fdc[1], fdc[2]
            ),
        );
        // SAFETY: destroy `xf`.
        unsafe { (d.destroy_fence)(d.dev, xf, ptr::null()) };
    }

    // Teardown local objects allocated in this function (returning `big` + `bigmem` for the plain-bind refusal check)
    // SAFETY: `completion.buf` idle.
    unsafe { (d.destroy_buf)(d.dev, completion.buf, ptr::null()) };
    // SAFETY: `completion.mem` unused.
    unsafe { (d.free_mem)(d.dev, completion.mem, ptr::null()) };
    // SAFETY: `as_sem` idle.
    unsafe { (d.destroy_sem)(d.dev, as_sem, ptr::null()) };
    // SAFETY: `af` idle.
    unsafe { (d.destroy_fence)(d.dev, af, ptr::null()) };
    (big, bigmem)
}
