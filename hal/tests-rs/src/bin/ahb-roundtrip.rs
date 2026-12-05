// SPDX-License-Identifier: MIT
//! Host test of `vulkan.nvidia.so`'s `VK_ANDROID_external_memory_android_hardware_buffer` on the
//! real GPU, exercising ANGLE's and Skia/HWUI's AHB import/export sequences.
//!
//! Exports `nvhal_test_ahb_fns` dynamically (`-C link-arg=-rdynamic` on host) so the HAL finds
//! the fake `AHardwareBuffer` table via `dlsym(RTLD_DEFAULT)`. Uses a `Mutex`-protected context
//! snapshot copied out before calling Vulkan entry points so re-entrant HAL callbacks never
//! deadlock and no `static mut` exists.

use std::env;
use std::ffi::{CStr, c_int, c_void};
use std::mem::zeroed;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use hal_tests::checks::{Checks, fatal, must_vkr, vkr};
use hal_tests::hal::HalSession;
use nv_rm_core::conv::{u64_from_usize, usize_from_u32};
use vk_probes::io_util::{cbuf_to_string, outln};
use vk_probes::sys::{
    close_fd, count_fds_matching, disable_mesa_shader_cache, fd_size, open_fd_count,
};
use vk_probes::vk::{
    MappedMem, VkHandle, VkPfn, device_pfn, find_memory_type, instance_pfn, resolve_gdpa,
    select_nvidia_pd, try_device_pfn, vk_null,
};
use vk_test_sys::{
    AHARDWAREBUFFER_FORMAT_BLOB, AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM,
    AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM,
    AHARDWAREBUFFER_USAGE_CPU_READ_MASK, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
    AHARDWAREBUFFER_USAGE_CPU_WRITE_MASK, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
    AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER, AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER,
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AHardwareBuffer, AHardwareBuffer_Desc,
    AHardwareBuffer_UsageFlags, CROS_GRALLOC_MAGIC, NVHAL_AHB_FORMAT_B8G8R8A8_UNORM,
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkBindImageMemory, PFN_vkBindImageMemory2, PFN_vkCmdBlitImage,
    PFN_vkCmdClearColorImage, PFN_vkCmdCopyBuffer, PFN_vkCmdCopyBufferToImage, PFN_vkCmdCopyImage,
    PFN_vkCmdCopyImageToBuffer, PFN_vkCmdCopyImageToBuffer2, PFN_vkCmdFillBuffer,
    PFN_vkCmdPipelineBarrier, PFN_vkCmdPipelineBarrier2, PFN_vkCmdSetEvent, PFN_vkCmdWaitEvents,
    PFN_vkCreateBuffer, PFN_vkCreateCommandPool, PFN_vkCreateDevice, PFN_vkCreateEvent,
    PFN_vkCreateFence, PFN_vkCreateImage, PFN_vkCreateImageView, PFN_vkCreatePrivateDataSlot,
    PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDevice, PFN_vkDestroyEvent,
    PFN_vkDestroyFence, PFN_vkDestroyImage, PFN_vkDestroyImageView, PFN_vkDestroyInstance,
    PFN_vkDestroyPrivateDataSlot, PFN_vkEndCommandBuffer, PFN_vkEnumerateDeviceExtensionProperties,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceQueue, PFN_vkGetImageDrmFormatModifierPropertiesEXT,
    PFN_vkGetImageMemoryRequirements, PFN_vkGetImageMemoryRequirements2,
    PFN_vkGetImageSubresourceLayout, PFN_vkGetMemoryAndroidHardwareBufferANDROID,
    PFN_vkGetMemoryFdKHR, PFN_vkGetPhysicalDeviceExternalBufferProperties,
    PFN_vkGetPhysicalDeviceFormatProperties2, PFN_vkGetPhysicalDeviceImageFormatProperties2,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkGetPrivateData, PFN_vkMapMemory,
    PFN_vkQueueSubmit, PFN_vkQueueWaitIdle, PFN_vkResetCommandBuffer, PFN_vkSetPrivateData,
    PFN_vkWaitForFences, VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
    VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_ERROR_FORMAT_NOT_SUPPORTED, VK_ERROR_INVALID_EXTERNAL_HANDLE, VK_ERROR_UNKNOWN,
    VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT, VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,
    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, VK_FILTER_NEAREST, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT,
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT, VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT,
    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT, VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT,
    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
    VK_FORMAT_FEATURE_TRANSFER_DST_BIT, VK_FORMAT_FEATURE_TRANSFER_SRC_BIT,
    VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_UNDEFINED, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
    VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PREINITIALIZED,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TILING_LINEAR,
    VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_OBJECT_TYPE_IMAGE,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
    VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES, VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
    VK_STRUCTURE_TYPE_MEMORY_GET_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
    VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
    VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS,
    VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL, VK_TEST_SYS_DRM_FORMAT_ABGR8888,
    VK_TEST_SYS_DRM_FORMAT_ARGB8888, VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
    VK_TEST_SYS_DRM_FORMAT_NV12, VK_TEST_SYS_DRM_FORMAT_R8, VK_TEST_SYS_DRM_FORMAT_RGB565,
    VK_TEST_SYS_DRM_FORMAT_XBGR8888, VK_TEST_SYS_NATIVE_HANDLE_T_SIZE,
    VK_TEST_SYS_VK_API_VERSION_1_0, VK_TEST_SYS_VK_API_VERSION_1_3,
    VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL, VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
    VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TRUE, VK_WHOLE_SIZE,
    VkAndroidHardwareBufferFormatProperties2ANDROID,
    VkAndroidHardwareBufferFormatPropertiesANDROID, VkAndroidHardwareBufferPropertiesANDROID,
    VkAndroidHardwareBufferUsageANDROID, VkApplicationInfo, VkBindImageMemoryInfo, VkBuffer,
    VkBufferCopy, VkBufferCreateInfo, VkBufferImageCopy, VkBufferImageCopy2, VkBufferMemoryBarrier,
    VkClearColorValue, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkCopyImageToBufferInfo2, VkDependencyInfo, VkDevice,
    VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize,
    VkDrmFormatModifierProperties2EXT, VkDrmFormatModifierPropertiesList2EXT, VkEvent,
    VkEventCreateInfo, VkExportMemoryAllocateInfo, VkExtensionProperties, VkExtent3D,
    VkExternalBufferProperties, VkExternalFormatANDROID, VkExternalImageFormatProperties,
    VkExternalMemoryBufferCreateInfo, VkExternalMemoryImageCreateInfo, VkFence, VkFenceCreateInfo,
    VkFormat, VkFormatProperties2, VkImage, VkImageBlit, VkImageCopy, VkImageCreateInfo,
    VkImageDrmFormatModifierListCreateInfoEXT, VkImageDrmFormatModifierPropertiesEXT,
    VkImageFormatListCreateInfo, VkImageFormatProperties2, VkImageLayout, VkImageMemoryBarrier,
    VkImageMemoryBarrier2, VkImageMemoryRequirementsInfo2, VkImageSubresource,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkImportAndroidHardwareBufferInfoANDROID, VkInstance, VkInstanceCreateInfo,
    VkMemoryAllocateInfo, VkMemoryDedicatedAllocateInfo, VkMemoryDedicatedRequirements,
    VkMemoryGetAndroidHardwareBufferInfoANDROID, VkMemoryGetFdInfoKHR, VkMemoryPropertyFlags,
    VkMemoryRequirements, VkMemoryRequirements2, VkOffset3D, VkPhysicalDevice,
    VkPhysicalDeviceExternalBufferInfo, VkPhysicalDeviceExternalImageFormatInfo,
    VkPhysicalDeviceImageFormatInfo2, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDevicePrivateDataFeatures, VkPhysicalDeviceSynchronization2Features,
    VkPrivateDataSlot, VkPrivateDataSlotCreateInfo, VkQueue, VkQueueFamilyProperties, VkResult,
    VkSubmitInfo, VkSubresourceLayout, cros_gralloc_handle, native_handle_t, nvhal_ahb_fns,
};

const W: u32 = 256;
const H: u32 = 256;
const FAKE_MAGIC: u32 = 0xfa4e_b0ff;
const ANGLE_VIEWS: [VkFormat; 2] = [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB];

const fn ahb_usage_u64(v: AHardwareBuffer_UsageFlags) -> u64 {
    #[cfg(target_os = "android")]
    {
        v
    }
    #[cfg(not(target_os = "android"))]
    {
        let b = v.to_le_bytes();
        u64::from_le_bytes([b[0], b[1], b[2], b[3], 0, 0, 0, 0])
    }
}

const GPU_USAGE: u64 = ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE)
    | ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER);
const CPU_USAGE: u64 = ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE)
    | ahb_usage_u64(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN)
    | ahb_usage_u64(AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN);
const CPU_MASK: u64 = ahb_usage_u64(AHARDWAREBUFFER_USAGE_CPU_READ_MASK)
    | ahb_usage_u64(AHARDWAREBUFFER_USAGE_CPU_WRITE_MASK);

#[derive(Clone, Copy)]
struct FakeCtx {
    pd: VkPhysicalDevice,
    dev: VkDevice,
    memprops: VkPhysicalDeviceMemoryProperties,
    get_fmt_props2: <PFN_vkGetPhysicalDeviceFormatProperties2 as VkPfn>::Fn,
    create_image: <PFN_vkCreateImage as VkPfn>::Fn,
    destroy_image: <PFN_vkDestroyImage as VkPfn>::Fn,
    create_buffer: <PFN_vkCreateBuffer as VkPfn>::Fn,
    destroy_buffer: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    get_buf_reqs: <PFN_vkGetBufferMemoryRequirements as VkPfn>::Fn,
    get_img_reqs: <PFN_vkGetImageMemoryRequirements as VkPfn>::Fn,
    alloc_mem: <PFN_vkAllocateMemory as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    bind_buf: <PFN_vkBindBufferMemory as VkPfn>::Fn,
    bind_img: <PFN_vkBindImageMemory as VkPfn>::Fn,
    get_mem_fd: <PFN_vkGetMemoryFdKHR as VkPfn>::Fn,
    get_mod_props: <PFN_vkGetImageDrmFormatModifierPropertiesEXT as VkPfn>::Fn,
    get_subres_layout: <PFN_vkGetImageSubresourceLayout as VkPfn>::Fn,
}

// SAFETY: `FakeCtx` holds plain Vulkan handles and function pointers used only on the single test
// thread; wrapping in `Mutex<Option<FakeCtx>>` avoids `static mut`.
unsafe impl Send for FakeCtx {}

static CTX: Mutex<Option<FakeCtx>> = Mutex::new(None);
static FAKE_LIVE: AtomicI32 = AtomicI32::new(0);
static QUIET: AtomicBool = AtomicBool::new(false);

fn get_ctx() -> FakeCtx {
    let guard = CTX
        .lock()
        .unwrap_or_else(|e| fatal(format!("CTX lock poisoned: {e}")));
    (*guard).unwrap_or_else(|| fatal("fake AHB callback invoked before Vulkan device setup"))
}

#[repr(C)]
struct FakeAhb {
    magic: u32,
    refs: i32,
    desc: AHardwareBuffer_Desc,
    h: cros_gralloc_handle,
    img: VkImage,
    buf: VkBuffer,
    mem: VkDeviceMemory,
    modifier: u64,
}

unsafe fn fake_ref<'a>(b: *const AHardwareBuffer) -> &'a FakeAhb {
    let f = b.cast::<FakeAhb>();
    // SAFETY: caller passes a pointer allocated by `fake_allocate` (checked via magic).
    let Some(r) = (unsafe { f.as_ref() }) else {
        fatal(format!("not a fake AHB {b:p}"));
    };
    if r.magic != FAKE_MAGIC {
        fatal(format!("not a fake AHB {b:p}"));
    }
    r
}

unsafe fn fake_mut<'a>(b: *mut AHardwareBuffer) -> &'a mut FakeAhb {
    let f = b.cast::<FakeAhb>();
    // SAFETY: caller passes a live mutable pointer allocated by `fake_allocate`.
    let Some(r) = (unsafe { f.as_mut() }) else {
        fatal(format!("not a fake AHB {b:p}"));
    };
    if r.magic != FAKE_MAGIC {
        fatal(format!("not a fake AHB {b:p}"));
    }
    r
}

fn mem_type_in(
    mp: &VkPhysicalDeviceMemoryProperties,
    bits: u32,
    want: VkMemoryPropertyFlags,
) -> u32 {
    find_memory_type(mp, bits, want, 0)
        .unwrap_or_else(|| fatal(format!("no memory type in {bits:#x} with flags {want:#x}")))
}

fn angle_mem_type(mp: &VkPhysicalDeviceMemoryProperties, bits: u32) -> u32 {
    find_memory_type(mp, bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
        .or_else(|| find_memory_type(mp, bits, 0, 0))
        .unwrap_or(u32::MAX)
}

fn ahb_vk(fmt: u32) -> (VkFormat, u32) {
    if fmt == AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM {
        (VK_FORMAT_R8G8B8A8_UNORM, VK_TEST_SYS_DRM_FORMAT_ABGR8888)
    } else if fmt == AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM {
        (VK_FORMAT_R8G8B8A8_UNORM, VK_TEST_SYS_DRM_FORMAT_XBGR8888)
    } else if fmt == AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM {
        (VK_FORMAT_R5G6B5_UNORM_PACK16, VK_TEST_SYS_DRM_FORMAT_RGB565)
    } else if fmt == NVHAL_AHB_FORMAT_B8G8R8A8_UNORM {
        (VK_FORMAT_B8G8R8A8_UNORM, VK_TEST_SYS_DRM_FORMAT_ARGB8888)
    } else {
        (VK_FORMAT_UNDEFINED, 0)
    }
}

unsafe extern "C" fn fake_describe(b: *const AHardwareBuffer, d: *mut AHardwareBuffer_Desc) {
    // SAFETY: `b` was created by `fake_allocate` and `d` is writable per `AHardwareBuffer_describe`.
    let desc = unsafe { fake_ref(b) }.desc;
    // SAFETY: `d` is a valid writable `AHardwareBuffer_Desc`.
    unsafe {
        d.write(desc);
    }
}

unsafe extern "C" fn fake_handle(b: *const AHardwareBuffer) -> *const native_handle_t {
    const { assert!(std::mem::offset_of!(FakeAhb, h).is_multiple_of(align_of::<native_handle_t>())) };
    let f = b.cast::<FakeAhb>();
    // SAFETY: validate magic before returning `&f.h.base`.
    let _checked = unsafe { fake_ref(b) };
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "cros_gralloc_handle is packed, but FakeAhb places `h` at an 8-byte aligned offset verified above"
    )]
    // SAFETY: `h` is the embedded `cros_gralloc_handle` starting with `base: native_handle_t`.
    unsafe {
        (&raw const (*f).h).cast::<native_handle_t>()
    }
}

unsafe extern "C" fn fake_acquire(b: *mut AHardwareBuffer) {
    // SAFETY: `b` is a live `FakeAhb` on the single test thread.
    let f = unsafe { fake_mut(b) };
    f.refs += 1;
}

unsafe extern "C" fn fake_release(b: *mut AHardwareBuffer) {
    let drop_now = {
        // SAFETY: `b` is a live `FakeAhb` on the single test thread.
        let f = unsafe { fake_mut(b) };
        f.refs -= 1;
        f.refs <= 0
    };
    if !drop_now {
        return;
    }
    let ctx = get_ctx();
    // SAFETY: refcount reached zero; retake Box ownership and destroy backing Vulkan resources.
    let mut boxed = unsafe { Box::from_raw(b.cast::<FakeAhb>()) };
    if !boxed.img.is_vk_null() {
        // SAFETY: `ctx.dev` and `boxed.img` are valid.
        unsafe { (ctx.destroy_image)(ctx.dev, boxed.img, ptr::null()) };
    }
    if !boxed.buf.is_vk_null() {
        // SAFETY: `ctx.dev` and `boxed.buf` are valid.
        unsafe { (ctx.destroy_buffer)(ctx.dev, boxed.buf, ptr::null()) };
    }
    if !boxed.mem.is_vk_null() {
        // SAFETY: `ctx.dev` and `boxed.mem` are valid.
        unsafe { (ctx.free_mem)(ctx.dev, boxed.mem, ptr::null()) };
    }
    let fd0 = { boxed.h.fds[0] };
    close_fd(fd0);
    boxed.magic = 0;
    drop(boxed);
    FAKE_LIVE.fetch_sub(1, Ordering::Relaxed);
}

#[expect(
    clippy::too_many_lines,
    reason = "fake AHardwareBuffer allocator mirroring gralloc's BLOB and DRM-modifier VkImage paths"
)]
unsafe extern "C" fn fake_allocate(
    desc_ptr: *const AHardwareBuffer_Desc,
    out: *mut *mut AHardwareBuffer,
) -> c_int {
    if desc_ptr.is_null() || out.is_null() {
        return -1;
    }
    // SAFETY: `desc_ptr` is a valid `AHardwareBuffer_Desc`.
    let desc = unsafe { *desc_ptr };
    let ctx = get_ctx();
    let mut f = Box::new(FakeAhb {
        magic: FAKE_MAGIC,
        refs: 1,
        desc,
        // SAFETY: `cros_gralloc_handle` is a plain C struct valid when zeroed.
        h: unsafe { zeroed() },
        img: vk_null(),
        buf: vk_null(),
        mem: vk_null(),
        modifier: 0,
    });
    f.h.fds = [-1; 5];
    let cpu = (desc.usage & CPU_MASK) != 0;
    let size: VkDeviceSize;

    if desc.format == AHARDWAREBUFFER_FORMAT_BLOB {
        let eb = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&raw const eb).cast::<c_void>(),
            flags: 0,
            size: u64::from(desc.width),
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        // SAFETY: valid device and create info.
        if unsafe { (ctx.create_buffer)(ctx.dev, &raw const bci, ptr::null(), &raw mut f.buf) }
            != VK_SUCCESS
        {
            return -1;
        }
        // SAFETY: `VkMemoryRequirements` is plain C data.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `f.buf` is valid.
        unsafe { (ctx.get_buf_reqs)(ctx.dev, f.buf, &raw mut mr) };
        let ex = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ex).cast::<c_void>(),
            allocationSize: mr.size,
            memoryTypeIndex: mem_type_in(
                &ctx.memprops,
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
        };
        // SAFETY: valid allocate info.
        if unsafe { (ctx.alloc_mem)(ctx.dev, &raw const mai, ptr::null(), &raw mut f.mem) }
            != VK_SUCCESS
        {
            return -1;
        }
        // SAFETY: `f.buf` and `f.mem` are valid.
        let _bind = unsafe { (ctx.bind_buf)(ctx.dev, f.buf, f.mem, 0) };
        size = mr.size;
        f.h.format = VK_TEST_SYS_DRM_FORMAT_R8;
        f.h.strides[0] = desc.width;
        f.modifier = VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR;
    } else {
        let (vf, fourcc) = ahb_vk(desc.format);
        if vf == VK_FORMAT_UNDEFINED {
            return -1;
        }
        let mut ml = VkDrmFormatModifierPropertiesList2EXT {
            sType: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
            pNext: ptr::null_mut(),
            drmFormatModifierCount: 0,
            pDrmFormatModifierProperties: ptr::null_mut(),
        };
        let mut fp = VkFormatProperties2 {
            sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            pNext: (&raw mut ml).cast::<c_void>(),
            // SAFETY: plain C struct.
            formatProperties: unsafe { zeroed() },
        };
        // SAFETY: query modifier count.
        unsafe { (ctx.get_fmt_props2)(ctx.pd, vf, &raw mut fp) };
        // SAFETY: plain C structs.
        let mut mp = [unsafe { zeroed::<VkDrmFormatModifierProperties2EXT>() }; 64];
        ml.drmFormatModifierCount = ml.drmFormatModifierCount.min(64);
        ml.pDrmFormatModifierProperties = mp.as_mut_ptr();
        // SAFETY: populate modifier properties.
        unsafe { (ctx.get_fmt_props2)(ctx.pd, vf, &raw mut fp) };
        let need = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
            | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
            | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT
            | if cpu {
                0
            } else {
                VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT
            };
        let mut mods = [0_u64; 64];
        let mut n = 0_usize;
        let mut color = true;
        let mut storage = true;
        let count = usize_from_u32(ml.drmFormatModifierCount.min(64));
        for prop in &mp[..count] {
            let lin = prop.drmFormatModifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR;
            if lin != cpu
                || prop.drmFormatModifierPlaneCount != 1
                || (prop.drmFormatModifierTilingFeatures & need) != need
            {
                continue;
            }
            color &= (prop.drmFormatModifierTilingFeatures
                & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)
                != 0;
            storage &=
                (prop.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) != 0;
            mods[n] = prop.drmFormatModifier;
            n += 1;
        }
        if n == 0 {
            return -1;
        }
        let srgb = if vf == VK_FORMAT_R8G8B8A8_UNORM {
            VK_FORMAT_R8G8B8A8_SRGB
        } else if vf == VK_FORMAT_B8G8R8A8_UNORM {
            VK_FORMAT_B8G8R8A8_SRGB
        } else {
            VK_FORMAT_UNDEFINED
        };
        let views = [vf, srgb];
        let fl = VkImageFormatListCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            pNext: ptr::null(),
            viewFormatCount: 2,
            pViewFormats: views.as_ptr(),
        };
        let mli = VkImageDrmFormatModifierListCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
            pNext: if srgb == VK_FORMAT_UNDEFINED {
                ptr::null()
            } else {
                (&raw const fl).cast::<c_void>()
            },
            drmFormatModifierCount: u32::try_from(n).unwrap_or(0),
            pDrmFormatModifiers: mods.as_ptr(),
        };
        let emi = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: (&raw const mli).cast::<c_void>(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let usage = VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | if color {
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            } else {
                0
            }
            | if storage {
                VK_IMAGE_USAGE_STORAGE_BIT
            } else {
                0
            };
        let ci = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: (&raw const emi).cast::<c_void>(),
            flags: if srgb == VK_FORMAT_UNDEFINED {
                0
            } else {
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
            },
            imageType: VK_IMAGE_TYPE_2D,
            format: vf,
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
            // PREINITIALIZED: first transition of the original preserves bytes written via the HAL image.
            initialLayout: VK_IMAGE_LAYOUT_PREINITIALIZED,
        };
        // SAFETY: valid device and create info.
        if unsafe { (ctx.create_image)(ctx.dev, &raw const ci, ptr::null(), &raw mut f.img) }
            != VK_SUCCESS
        {
            return -1;
        }
        // SAFETY: plain C struct.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `f.img` is valid.
        unsafe { (ctx.get_img_reqs)(ctx.dev, f.img, &raw mut mr) };
        let mtype = if cpu {
            find_memory_type(
                &ctx.memprops,
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
            )
            .unwrap_or_else(|| {
                mem_type_in(
                    &ctx.memprops,
                    mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )
            })
        } else {
            mem_type_in(
                &ctx.memprops,
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )
        };
        let ex = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const ex).cast::<c_void>(),
            image: f.img,
            buffer: vk_null(),
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ded).cast::<c_void>(),
            allocationSize: mr.size,
            memoryTypeIndex: mtype,
        };
        // SAFETY: valid allocate info.
        if unsafe { (ctx.alloc_mem)(ctx.dev, &raw const mai, ptr::null(), &raw mut f.mem) }
            != VK_SUCCESS
        {
            return -1;
        }
        // SAFETY: `f.img` and `f.mem` are valid.
        let _bind = unsafe { (ctx.bind_img)(ctx.dev, f.img, f.mem, 0) };
        let mut mp1 = VkImageDrmFormatModifierPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
            pNext: ptr::null_mut(),
            drmFormatModifier: 0,
        };
        // SAFETY: `f.img` is a DRM modifier image.
        let _mp_rc = unsafe { (ctx.get_mod_props)(ctx.dev, f.img, &raw mut mp1) };
        let sub = VkImageSubresource {
            aspectMask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
            mipLevel: 0,
            arrayLayer: 0,
        };
        // SAFETY: plain C struct.
        let mut lay: VkSubresourceLayout = unsafe { zeroed() };
        // SAFETY: `f.img` is bound and valid.
        unsafe { (ctx.get_subres_layout)(ctx.dev, f.img, &raw const sub, &raw mut lay) };
        f.modifier = mp1.drmFormatModifier;
        f.h.format = fourcc;
        let row_pitch = u32::try_from(lay.rowPitch).unwrap_or(0);
        let offset = u32::try_from(lay.offset).unwrap_or(0);
        let plane_size = u32::try_from(lay.size).unwrap_or(0);
        f.h.strides[0] = row_pitch;
        f.h.offsets[0] = offset;
        f.h.sizes[0] = plane_size;
        let bpp = if vf == VK_FORMAT_R5G6B5_UNORM_PACK16 {
            2
        } else {
            4
        };
        f.h.pixel_stride = row_pitch / bpp;
        f.desc.stride = f.h.pixel_stride;
        size = mr.size;
        if !QUIET.load(Ordering::Relaxed) {
            let kind = if cpu { "CPU" } else { "GPU" };
            let modifier = f.modifier;
            outln(format_args!(
                "    fake gralloc: {}x{} AHB format {:#x} usage {:#x} -> {kind} modifier {modifier:#018x}, stride {row_pitch} B, offset {offset}, {} B, memory type {mtype}",
                desc.width, desc.height, desc.format, desc.usage, mr.size
            ));
        }
    }

    let mut fd = -1_i32;
    let gfi = VkMemoryGetFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        pNext: ptr::null(),
        memory: f.mem,
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    // SAFETY: `f.mem` is exportable dma-buf memory.
    if unsafe { (ctx.get_mem_fd)(ctx.dev, &raw const gfi, &raw mut fd) } != VK_SUCCESS {
        return -1;
    }
    f.h.base.version = VK_TEST_SYS_NATIVE_HANDLE_T_SIZE.cast_signed();
    f.h.base.numFds = 1;
    f.h.base.numInts = (VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL - 1).cast_signed();
    f.h.fds[0] = fd;
    f.h.width = desc.width;
    f.h.height = desc.height;
    f.h.format_modifier = f.modifier;
    f.h.magic = CROS_GRALLOC_MAGIC;
    f.h.droid_format = desc.format.cast_signed();
    let usage_lo = u32::from_le_bytes({
        let b = desc.usage.to_le_bytes();
        [b[0], b[1], b[2], b[3]]
    });
    f.h.usage = usage_lo.cast_signed();
    f.h.num_planes = 1;
    f.h.total_size = size;
    FAKE_LIVE.fetch_add(1, Ordering::Relaxed);
    let raw = Box::into_raw(f).cast::<AHardwareBuffer>();
    // SAFETY: `out` is a valid writable output pointer.
    unsafe {
        out.write(raw);
    }
    0
}

/// Exported fake `AHardwareBuffer` table discovered by the host HAL via `dlsym(RTLD_DEFAULT)`.
#[unsafe(no_mangle)]
pub static nvhal_test_ahb_fns: nvhal_ahb_fns = nvhal_ahb_fns {
    describe: Some(fake_describe),
    get_native_handle: Some(fake_handle),
    acquire: Some(fake_acquire),
    release: Some(fake_release),
    allocate: Some(fake_allocate),
};

struct DevFns {
    dev: VkDevice,
    qfi: u32,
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
    get_img_reqs: <PFN_vkGetImageMemoryRequirements as VkPfn>::Fn,
    get_img_reqs2: <PFN_vkGetImageMemoryRequirements2 as VkPfn>::Fn,
    create_buf: <PFN_vkCreateBuffer as VkPfn>::Fn,
    destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    get_buf_reqs: <PFN_vkGetBufferMemoryRequirements as VkPfn>::Fn,
    bind_buf: <PFN_vkBindBufferMemory as VkPfn>::Fn,
    map_mem: <PFN_vkMapMemory as VkPfn>::Fn,
    destroy_pool: <PFN_vkDestroyCommandPool as VkPfn>::Fn,
    begin_cmd: <PFN_vkBeginCommandBuffer as VkPfn>::Fn,
    end_cmd: <PFN_vkEndCommandBuffer as VkPfn>::Fn,
    reset_cmd: <PFN_vkResetCommandBuffer as VkPfn>::Fn,
    cmd_barrier: <PFN_vkCmdPipelineBarrier as VkPfn>::Fn,
    cmd_clear: <PFN_vkCmdClearColorImage as VkPfn>::Fn,
    cmd_copy_i2b: <PFN_vkCmdCopyImageToBuffer as VkPfn>::Fn,
    cmd_copy_b2i: <PFN_vkCmdCopyBufferToImage as VkPfn>::Fn,
    cmd_fill: <PFN_vkCmdFillBuffer as VkPfn>::Fn,
    cmd_copy_buf: <PFN_vkCmdCopyBuffer as VkPfn>::Fn,
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    _queue_wait: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    create_fence: <PFN_vkCreateFence as VkPfn>::Fn,
    destroy_fence: <PFN_vkDestroyFence as VkPfn>::Fn,
    wait_fences: <PFN_vkWaitForFences as VkPfn>::Fn,
    destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
    create_view: <PFN_vkCreateImageView as VkPfn>::Fn,
    destroy_view: <PFN_vkDestroyImageView as VkPfn>::Fn,
    get_ahb_props: <PFN_vkGetAndroidHardwareBufferPropertiesANDROID as VkPfn>::Fn,
    get_mem_ahb: <PFN_vkGetMemoryAndroidHardwareBufferANDROID as VkPfn>::Fn,
    cmd_copy_img: <PFN_vkCmdCopyImage as VkPfn>::Fn,
    cmd_blit_img: <PFN_vkCmdBlitImage as VkPfn>::Fn,
    cmd_set_event: <PFN_vkCmdSetEvent as VkPfn>::Fn,
    cmd_wait_events: <PFN_vkCmdWaitEvents as VkPfn>::Fn,
    create_event: <PFN_vkCreateEvent as VkPfn>::Fn,
    destroy_event: <PFN_vkDestroyEvent as VkPfn>::Fn,
    cmd_barrier2: Option<<PFN_vkCmdPipelineBarrier2 as VkPfn>::Fn>,
    cmd_copy_i2b2: Option<<PFN_vkCmdCopyImageToBuffer2 as VkPfn>::Fn>,
    create_pds: Option<<PFN_vkCreatePrivateDataSlot as VkPfn>::Fn>,
    destroy_pds: Option<<PFN_vkDestroyPrivateDataSlot as VkPfn>::Fn>,
    set_pd: Option<<PFN_vkSetPrivateData as VkPfn>::Fn>,
    get_pd: Option<<PFN_vkGetPrivateData as VkPfn>::Fn>,
}

struct HostBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    map: MappedMem,
}

impl DevFns {
    fn begin(&self) {
        // SAFETY: `self.cmd` was allocated from a resettable command pool.
        must_vkr("vkResetCommandBuffer", unsafe {
            (self.reset_cmd)(self.cmd, 0)
        });
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `self.cmd` is reset and `bi` is valid.
        must_vkr("vkBeginCommandBuffer", unsafe {
            (self.begin_cmd)(self.cmd, &raw const bi)
        });
    }

    fn barrier_q(
        &self,
        img: VkImage,
        from: VkImageLayout,
        to: VkImageLayout,
        srcq: u32,
        dstq: u32,
    ) {
        let b = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_MEMORY_WRITE_BIT,
            dstAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            oldLayout: from,
            newLayout: to,
            srcQueueFamilyIndex: srcq,
            dstQueueFamilyIndex: dstq,
            image: img,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        // SAFETY: `self.cmd` is recording and `b` is valid.
        unsafe {
            (self.cmd_barrier)(
                self.cmd,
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
        self.barrier_q(
            img,
            from,
            to,
            VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
        );
    }

    fn submit_wait(&self, what: &str) {
        // SAFETY: `self.cmd` is recording.
        must_vkr("vkEndCommandBuffer", unsafe { (self.end_cmd)(self.cmd) });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const self.cmd,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut f: VkFence = vk_null();
        // SAFETY: `self.dev` is valid.
        must_vkr("vkCreateFence", unsafe {
            (self.create_fence)(self.dev, &raw const fci, ptr::null(), &raw mut f)
        });
        outln(format_args!("  {what}:"));
        // SAFETY: `self.queue`, `si`, and `f` are valid.
        must_vkr("vkQueueSubmit", unsafe {
            (self.queue_submit)(self.queue, 1, &raw const si, f)
        });
        // SAFETY: wait on submitted fence `f`.
        must_vkr("vkWaitForFences", unsafe {
            (self.wait_fences)(self.dev, 1, &raw const f, VK_TRUE, 10_000_000_000)
        });
        // SAFETY: fence `f` has signalled.
        unsafe { (self.destroy_fence)(self.dev, f, ptr::null()) };
    }

    fn hostbuf(&self, size: usize) -> HostBuf {
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: u64_from_usize(size),
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: VkBuffer = vk_null();
        // SAFETY: `self.dev` and `bci` are valid.
        must_vkr("vkCreateBuffer", unsafe {
            (self.create_buf)(self.dev, &raw const bci, ptr::null(), &raw mut buf)
        });
        // SAFETY: plain C struct.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `buf` is valid.
        unsafe { (self.get_buf_reqs)(self.dev, buf, &raw mut mr) };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: mem_type_in(
                &self.memprops,
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ),
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        must_vkr("vkAllocateMemory", unsafe {
            (self.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `buf` and `mem` are valid.
        must_vkr("vkBindBufferMemory", unsafe {
            (self.bind_buf)(self.dev, buf, mem, 0)
        });
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `mem` is host-visible and valid.
        must_vkr("vkMapMemory", unsafe {
            (self.map_mem)(self.dev, mem, 0, VK_WHOLE_SIZE, 0, &raw mut raw)
        });
        // SAFETY: `raw` points to at least `size` mapped host-coherent bytes.
        let map = unsafe { MappedMem::new(raw, size) }.unwrap_or_else(|e| fatal(e));
        HostBuf { buf, mem, map }
    }

    fn hostbuf_free(&self, h: &HostBuf) {
        // SAFETY: `h.buf` and `h.mem` belong to `self.dev`.
        unsafe { (self.destroy_buf)(self.dev, h.buf, ptr::null()) };
        // SAFETY: `h.mem` is no longer bound.
        unsafe { (self.free_mem)(self.dev, h.mem, ptr::null()) };
    }

    fn angle_image(&self, ahb_usage: u64) -> (VkResult, VkImage) {
        let xf = VkExternalFormatANDROID {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
            pNext: ptr::null_mut(),
            externalFormat: 0,
        };
        let emi = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: (&raw const xf).cast::<c_void>(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let fl = VkImageFormatListCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            pNext: (&raw const emi).cast::<c_void>(),
            viewFormatCount: 2,
            pViewFormats: ANGLE_VIEWS.as_ptr(),
        };
        let mut usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (ahb_usage & ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE)) != 0 {
            usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        }
        if (ahb_usage & ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER)) != 0 {
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        let ci = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: (&raw const fl).cast::<c_void>(),
            flags: VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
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
        let mut out: VkImage = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        let r = unsafe { (self.create_image)(self.dev, &raw const ci, ptr::null(), &raw mut out) };
        (r, out)
    }

    fn import_ahb(
        &self,
        b: *mut AHardwareBuffer,
        img: VkImage,
    ) -> (
        VkResult,
        VkDeviceMemory,
        VkAndroidHardwareBufferPropertiesANDROID,
    ) {
        let mut props = VkAndroidHardwareBufferPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            pNext: ptr::null_mut(),
            allocationSize: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `b` is a live fake AHB.
        let r = unsafe { (self.get_ahb_props)(self.dev, b, &raw mut props) };
        if r != VK_SUCCESS {
            return (r, vk_null(), props);
        }
        let imp = VkImportAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            buffer: b,
        };
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const imp).cast::<c_void>(),
            image: img,
            buffer: vk_null(),
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ded).cast::<c_void>(),
            allocationSize: props.allocationSize,
            memoryTypeIndex: angle_mem_type(&self.memprops, props.memoryTypeBits),
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `mai` chains dedicated image and AHB import info.
        let ar = unsafe { (self.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem) };
        (ar, mem, props)
    }
}

fn new_ahb(format: u32, usage: u64) -> *mut AHardwareBuffer {
    let d = AHardwareBuffer_Desc {
        width: W,
        height: H,
        layers: 1,
        format,
        usage,
        stride: 0,
        rfu0: 0,
        rfu1: 0,
    };
    let mut b: *mut AHardwareBuffer = ptr::null_mut();
    // SAFETY: `d` and `b` are valid pointers.
    if unsafe { fake_allocate(&raw const d, &raw mut b) } != 0 {
        fatal("fake allocate failed");
    }
    b
}

fn count_color(buf: &[u8], rgba: [u8; 4]) -> u32 {
    let mut good = 0_u32;
    for chunk in buf.as_chunks::<4>().0 {
        if *chunk == rgba {
            good += 1;
        }
    }
    good
}

fn count_fds() -> usize {
    open_fd_count().unwrap_or(0)
}

fn count_dmabufs() -> usize {
    count_fds_matching("/dmabuf:")
}

fn v11<'a>(api10: bool, core: &'a CStr, khr: &'a CStr) -> &'a CStr {
    if api10 { khr } else { core }
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential AHB contract test covering HWUI queries, ANGLE/Skia imports, export, BLOB, negatives, and 2x100 leak cycles"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(e);
    }
    let args: Vec<String> = env::args().collect();
    let halpath = args
        .get(1)
        .map_or("out/host/vulkan.nvidia.so", String::as_str);
    let mut api10 = false;
    let mut linear = false;
    let mut idx = 2_usize;
    while idx < args.len() {
        if args[idx] == "--api" && idx + 1 < args.len() {
            idx += 1;
            api10 = args[idx] == "1.0";
        } else if args[idx] == "--linear" {
            linear = true;
        }
        idx += 1;
    }

    let api_label = if api10 { "1.0" } else { "1.3" };
    let kind_label = if linear {
        "CPU-usage (LINEAR, host-visible)"
    } else {
        "GPU-usage (block-linear)"
    };
    outln(format_args!(
        "ahb-roundtrip: HAL {halpath}, instance apiVersion {api_label}, {kind_label} AHBs"
    ));

    let hal = HalSession::open(halpath, false).unwrap_or_else(|e| fatal(e));
    let gipa = hal.gipa().unwrap_or_else(|e| fatal(e));
    let create_inst = hal.create_instance().unwrap_or_else(|e| fatal(e));

    let ai = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"ahb-roundtrip".as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: if api10 {
            VK_TEST_SYS_VK_API_VERSION_1_0
        } else {
            VK_TEST_SYS_VK_API_VERSION_1_3
        },
    };
    let iexts = [
        c"VK_KHR_get_physical_device_properties2".as_ptr(),
        c"VK_KHR_external_memory_capabilities".as_ptr(),
    ];
    let ici = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &raw const ai,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: if api10 { 2 } else { 0 },
        ppEnabledExtensionNames: iexts.as_ptr(),
    };
    let mut inst: VkInstance = vk_null();
    // SAFETY: `ici` is valid.
    must_vkr("hal->CreateInstance", unsafe {
        create_inst(&raw const ici, ptr::null(), &raw mut inst)
    });

    // SAFETY: `inst` is a live VkInstance; each alias matches its Vulkan command signature.
    let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let get_pd_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let gpdifp2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            gipa,
            inst,
            v11(
                api10,
                c"vkGetPhysicalDeviceImageFormatProperties2",
                c"vkGetPhysicalDeviceImageFormatProperties2KHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let gpdebp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
            gipa,
            inst,
            v11(
                api10,
                c"vkGetPhysicalDeviceExternalBufferProperties",
                c"vkGetPhysicalDeviceExternalBufferPropertiesKHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let get_fmt_props2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFormatProperties2>(
            gipa,
            inst,
            v11(
                api10,
                c"vkGetPhysicalDeviceFormatProperties2",
                c"vkGetPhysicalDeviceFormatProperties2KHR",
            ),
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let enum_de = unsafe {
        instance_pfn::<PFN_vkEnumerateDeviceExtensionProperties>(
            gipa,
            inst,
            c"vkEnumerateDeviceExtensionProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let create_dev = unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
        .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is valid.
    let destroy_inst =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
            .unwrap_or_else(|e| fatal(e));

    let mut npd = 0_u32;
    // SAFETY: query physical device count.
    must_vkr("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, ptr::null_mut())
    });
    let mut pds = [vk_null::<VkPhysicalDevice>(); 8];
    npd = npd.min(8);
    // SAFETY: enumerate up to 8 physical devices.
    must_vkr("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, pds.as_mut_ptr())
    });
    // SAFETY: `pds[..npd]` belong to `inst`.
    let (pd, props) = unsafe { select_nvidia_pd(&pds[..usize_from_u32(npd)], get_pd_props) }
        .unwrap_or_else(|| fatal("no NVIDIA physical device"));
    // SAFETY: plain C struct.
    let mut memprops: VkPhysicalDeviceMemoryProperties = unsafe { zeroed() };
    // SAFETY: `pd` is valid.
    unsafe { get_mp(pd, &raw mut memprops) };

    let mut mtypes = String::new();
    for i in 0..usize_from_u32(memprops.memoryTypeCount) {
        use std::fmt::Write;
        let _ok = write!(mtypes, " {i}={:#x}", memprops.memoryTypes[i].propertyFlags);
    }
    outln(format_args!(
        "  device: {}; memory types:{mtypes}",
        cbuf_to_string(&props.deviceName)
    ));

    let mut checks = Checks::new();

    // 1. Extension list.
    let mut n = 0_u32;
    // SAFETY: query device extension count.
    must_vkr("vkEnumerateDeviceExtensionProperties", unsafe {
        enum_de(pd, ptr::null(), &raw mut n, ptr::null_mut())
    });
    // SAFETY: `VkExtensionProperties` is plain C data.
    let mut de = vec![unsafe { zeroed::<VkExtensionProperties>() }; usize_from_u32(n)];
    // SAFETY: populate `de`.
    must_vkr("vkEnumerateDeviceExtensionProperties", unsafe {
        enum_de(pd, ptr::null(), &raw mut n, de.as_mut_ptr())
    });
    let ahb_ext = CStr::from_bytes_with_nul(
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    )
    .unwrap_or(c"VK_ANDROID_external_memory_android_hardware_buffer");
    let ahb_ext_str = ahb_ext.to_string_lossy();
    let mut ahb_spec = -1_i32;
    let mut qff = false;
    let mut rt = false;
    for ext in &de[..usize_from_u32(n)] {
        let name = cbuf_to_string(&ext.extensionName);
        if name == ahb_ext_str {
            ahb_spec = ext.specVersion.cast_signed();
        }
        if name == "VK_EXT_queue_family_foreign" {
            qff = true;
        }
        if name == "VK_KHR_ray_query" || name == "VK_NV_cuda_kernel_launch" {
            rt = true;
        }
    }
    checks.check(
        ahb_spec == 5 && qff,
        format_args!(
            "device lists VK_ANDROID_external_memory_android_hardware_buffer spec {ahb_spec} and VK_EXT_queue_family_foreign ({n} extensions)"
        ),
    );
    checks.check(
        !rt,
        format_args!("the missing-library group (ray tracing / CUDA) is hidden"),
    );

    // 1b. Image-format query with the AHB handle type (HWUI sequence) + external buffer query.
    {
        let mut ei = VkPhysicalDeviceExternalImageFormatInfo {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            pNext: ptr::null(),
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let mut fi = VkPhysicalDeviceImageFormatInfo2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            pNext: (&raw const ei).cast::<c_void>(),
            format: VK_FORMAT_R8G8B8A8_UNORM,
            type_: VK_IMAGE_TYPE_2D,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            flags: 0,
        };
        let mut hu = VkAndroidHardwareBufferUsageANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID,
            pNext: ptr::null_mut(),
            androidHardwareBufferUsage: 0,
        };
        let mut fp = VkImageFormatProperties2 {
            sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            pNext: (&raw mut hu).cast::<c_void>(),
            // SAFETY: plain C struct.
            imageFormatProperties: unsafe { zeroed() },
        };
        // SAFETY: `pd`, `fi`, and `fp` are valid.
        let r = vkr("GPDIFP2(pd, &fi, &fp)", unsafe {
            gpdifp2(pd, &raw const fi, &raw mut fp)
        });
        checks.check(
            r == VK_SUCCESS
                && hu.androidHardwareBufferUsage == GPU_USAGE
                && fp.pNext == (&raw mut hu).cast::<c_void>()
                && hu.pNext.is_null(),
            format_args!(
                "HWUI query (OPTIMAL, COLOR|SAMPLED|TRANSFER, only VkAndroidHardwareBufferUsageANDROID chained): androidHardwareBufferUsage {:#x}, max {}x{}, mips {}, layers {}",
                hu.androidHardwareBufferUsage,
                fp.imageFormatProperties.maxExtent.width,
                fp.imageFormatProperties.maxExtent.height,
                fp.imageFormatProperties.maxMipLevels,
                fp.imageFormatProperties.maxArrayLayers
            ),
        );

        let mut ep = VkExternalImageFormatProperties {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
            pNext: (&raw mut hu).cast::<c_void>(),
            // SAFETY: plain C struct.
            externalMemoryProperties: unsafe { zeroed() },
        };
        fp.pNext = (&raw mut ep).cast::<c_void>();
        fi.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        let fl = VkImageFormatListCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            pNext: ptr::null(),
            viewFormatCount: 2,
            pViewFormats: ANGLE_VIEWS.as_ptr(),
        };
        ei.pNext = (&raw const fl).cast::<c_void>();
        fi.pNext = (&raw const ei).cast::<c_void>();
        // SAFETY: `fi` and `fp` chains are valid.
        let r = vkr("GPDIFP2(pd, &fi, &fp)", unsafe {
            gpdifp2(pd, &raw const fi, &raw mut fp)
        });
        let m = ep.externalMemoryProperties;
        let want_feat = VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT
            | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
            | VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
        checks.check(
            r == VK_SUCCESS
                && m.externalMemoryFeatures == want_feat
                && m.compatibleHandleTypes
                    == VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
            format_args!(
                "query with MUTABLE + format list and VkExternalImageFormatProperties: features {:#x} compatible {:#x}",
                m.externalMemoryFeatures, m.compatibleHandleTypes
            ),
        );

        fi.format = VK_FORMAT_R8G8B8A8_SRGB;
        fi.flags = 0;
        ei.pNext = ptr::null();
        fi.pNext = (&raw const ei).cast::<c_void>();
        // SAFETY: query SRGB format.
        let r_srgb = vkr("GPDIFP2(pd, &fi, &fp)", unsafe {
            gpdifp2(pd, &raw const fi, &raw mut fp)
        });
        checks.check(
            r_srgb == VK_ERROR_FORMAT_NOT_SUPPORTED,
            format_args!(
                "AHB query for R8G8B8A8_SRGB (no AHB format) -> VK_ERROR_FORMAT_NOT_SUPPORTED"
            ),
        );

        fi.format = VK_FORMAT_R8G8B8A8_UNORM;
        fi.tiling = VK_IMAGE_TILING_LINEAR;
        fi.usage = VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        fp.pNext = (&raw mut hu).cast::<c_void>();
        // SAFETY: query LINEAR format.
        let r_lin = vkr("GPDIFP2(pd, &fi, &fp)", unsafe {
            gpdifp2(pd, &raw const fi, &raw mut fp)
        });
        checks.check(
            r_lin == VK_SUCCESS,
            format_args!("AHB query LINEAR SAMPLED|TRANSFER (CPU-buffer modifier)"),
        );

        let bi = VkPhysicalDeviceExternalBufferInfo {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
            pNext: ptr::null(),
            flags: 0,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let mut ebp = VkExternalBufferProperties {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
            pNext: ptr::null_mut(),
            // SAFETY: plain C struct.
            externalMemoryProperties: unsafe { zeroed() },
        };
        // SAFETY: `pd`, `bi`, and `ebp` are valid.
        unsafe { gpdebp(pd, &raw const bi, &raw mut ebp) };
        checks.check(
            ebp.externalMemoryProperties.externalMemoryFeatures
                == VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
                && ebp.externalMemoryProperties.compatibleHandleTypes
                    == VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
            format_args!(
                "external buffer query (AHB): features {:#x} (import only) compatible {:#x}",
                ebp.externalMemoryProperties.externalMemoryFeatures,
                ebp.externalMemoryProperties.compatibleHandleTypes
            ),
        );
    }

    // Device creation.
    let mut nq = 0_u32;
    // SAFETY: query queue family count.
    unsafe { get_qf(pd, &raw mut nq, ptr::null_mut()) };
    // SAFETY: plain C structs.
    let mut qf = [unsafe { zeroed::<VkQueueFamilyProperties>() }; 16];
    nq = nq.min(16);
    // SAFETY: populate queue family properties.
    unsafe { get_qf(pd, &raw mut nq, qf.as_mut_ptr()) };
    let qfi = (0..nq)
        .find(|&i| (qf[usize_from_u32(i)].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .unwrap_or_else(|| fatal("no graphics queue family"));
    let prio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: qfi,
        queueCount: 1,
        pQueuePriorities: &raw const prio,
    };
    let dexts = [
        ahb_ext.as_ptr(),
        c"VK_EXT_queue_family_foreign".as_ptr(),
        c"VK_KHR_external_memory_fd".as_ptr(),
        c"VK_EXT_external_memory_dma_buf".as_ptr(),
        c"VK_EXT_image_drm_format_modifier".as_ptr(),
        c"VK_KHR_image_format_list".as_ptr(),
        c"VK_KHR_get_memory_requirements2".as_ptr(),
        c"VK_KHR_dedicated_allocation".as_ptr(),
        c"VK_KHR_bind_memory2".as_ptr(),
        c"VK_KHR_external_memory".as_ptr(),
        c"VK_KHR_maintenance1".as_ptr(),
        c"VK_KHR_sampler_ycbcr_conversion".as_ptr(),
    ];
    let s2 = VkPhysicalDeviceSynchronization2Features {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
        pNext: ptr::null_mut(),
        synchronization2: VK_TRUE,
    };
    let pdf = VkPhysicalDevicePrivateDataFeatures {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
        pNext: (&raw const s2).cast_mut().cast::<c_void>(),
        privateData: VK_TRUE,
    };
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: if api10 {
            ptr::null()
        } else {
            (&raw const pdf).cast::<c_void>()
        },
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: if api10 { 12 } else { 6 },
        ppEnabledExtensionNames: dexts.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    let mut dev: VkDevice = vk_null();
    // SAFETY: `pd` and `dci` are valid.
    must_vkr("vkCreateDevice", unsafe {
        create_dev(pd, &raw const dci, ptr::null(), &raw mut dev)
    });

    macro_rules! load_dp {
        ($ty:ty, $name:expr) => {{
            // SAFETY: `$ty` matches `$name` in `<vulkan/vulkan_core.h>`.
            unsafe { device_pfn::<$ty>(dev_proc, dev, $name) }.unwrap_or_else(|e| fatal(e))
        }};
    }
    let get_queue = load_dp!(PFN_vkGetDeviceQueue, c"vkGetDeviceQueue");
    let create_pool = load_dp!(PFN_vkCreateCommandPool, c"vkCreateCommandPool");
    let alloc_cmds = load_dp!(PFN_vkAllocateCommandBuffers, c"vkAllocateCommandBuffers");
    let get_mem_fd = load_dp!(PFN_vkGetMemoryFdKHR, c"vkGetMemoryFdKHR");
    let get_mod_props = load_dp!(
        PFN_vkGetImageDrmFormatModifierPropertiesEXT,
        c"vkGetImageDrmFormatModifierPropertiesEXT"
    );
    let get_subres_layout = load_dp!(
        PFN_vkGetImageSubresourceLayout,
        c"vkGetImageSubresourceLayout"
    );

    let mut queue: VkQueue = vk_null();
    // SAFETY: `dev` and `qfi` are valid.
    unsafe { get_queue(dev, qfi, 0, &raw mut queue) };
    let cpci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: qfi,
    };
    let mut pool: VkCommandPool = vk_null();
    // SAFETY: `dev` and `cpci` are valid.
    must_vkr("vkCreateCommandPool", unsafe {
        create_pool(dev, &raw const cpci, ptr::null(), &raw mut pool)
    });
    let cbai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cmd: VkCommandBuffer = vk_null();
    // SAFETY: `pool` is valid.
    must_vkr("vkAllocateCommandBuffers", unsafe {
        alloc_cmds(dev, &raw const cbai, &raw mut cmd)
    });

    let df = DevFns {
        dev,
        qfi,
        queue,
        pool,
        cmd,
        memprops,
        create_image: load_dp!(PFN_vkCreateImage, c"vkCreateImage"),
        destroy_image: load_dp!(PFN_vkDestroyImage, c"vkDestroyImage"),
        alloc_mem: load_dp!(PFN_vkAllocateMemory, c"vkAllocateMemory"),
        free_mem: load_dp!(PFN_vkFreeMemory, c"vkFreeMemory"),
        bind_img: load_dp!(PFN_vkBindImageMemory, c"vkBindImageMemory"),
        bind_img2: load_dp!(
            PFN_vkBindImageMemory2,
            v11(api10, c"vkBindImageMemory2", c"vkBindImageMemory2KHR")
        ),
        get_img_reqs: load_dp!(
            PFN_vkGetImageMemoryRequirements,
            c"vkGetImageMemoryRequirements"
        ),
        get_img_reqs2: load_dp!(
            PFN_vkGetImageMemoryRequirements2,
            v11(
                api10,
                c"vkGetImageMemoryRequirements2",
                c"vkGetImageMemoryRequirements2KHR"
            )
        ),
        create_buf: load_dp!(PFN_vkCreateBuffer, c"vkCreateBuffer"),
        destroy_buf: load_dp!(PFN_vkDestroyBuffer, c"vkDestroyBuffer"),
        get_buf_reqs: load_dp!(
            PFN_vkGetBufferMemoryRequirements,
            c"vkGetBufferMemoryRequirements"
        ),
        bind_buf: load_dp!(PFN_vkBindBufferMemory, c"vkBindBufferMemory"),
        map_mem: load_dp!(PFN_vkMapMemory, c"vkMapMemory"),
        destroy_pool: load_dp!(PFN_vkDestroyCommandPool, c"vkDestroyCommandPool"),
        begin_cmd: load_dp!(PFN_vkBeginCommandBuffer, c"vkBeginCommandBuffer"),
        end_cmd: load_dp!(PFN_vkEndCommandBuffer, c"vkEndCommandBuffer"),
        reset_cmd: load_dp!(PFN_vkResetCommandBuffer, c"vkResetCommandBuffer"),
        cmd_barrier: load_dp!(PFN_vkCmdPipelineBarrier, c"vkCmdPipelineBarrier"),
        cmd_clear: load_dp!(PFN_vkCmdClearColorImage, c"vkCmdClearColorImage"),
        cmd_copy_i2b: load_dp!(PFN_vkCmdCopyImageToBuffer, c"vkCmdCopyImageToBuffer"),
        cmd_copy_b2i: load_dp!(PFN_vkCmdCopyBufferToImage, c"vkCmdCopyBufferToImage"),
        cmd_fill: load_dp!(PFN_vkCmdFillBuffer, c"vkCmdFillBuffer"),
        cmd_copy_buf: load_dp!(PFN_vkCmdCopyBuffer, c"vkCmdCopyBuffer"),
        queue_submit: load_dp!(PFN_vkQueueSubmit, c"vkQueueSubmit"),
        _queue_wait: load_dp!(PFN_vkQueueWaitIdle, c"vkQueueWaitIdle"),
        create_fence: load_dp!(PFN_vkCreateFence, c"vkCreateFence"),
        destroy_fence: load_dp!(PFN_vkDestroyFence, c"vkDestroyFence"),
        wait_fences: load_dp!(PFN_vkWaitForFences, c"vkWaitForFences"),
        destroy_dev: load_dp!(PFN_vkDestroyDevice, c"vkDestroyDevice"),
        create_view: load_dp!(PFN_vkCreateImageView, c"vkCreateImageView"),
        destroy_view: load_dp!(PFN_vkDestroyImageView, c"vkDestroyImageView"),
        get_ahb_props: load_dp!(
            PFN_vkGetAndroidHardwareBufferPropertiesANDROID,
            c"vkGetAndroidHardwareBufferPropertiesANDROID"
        ),
        get_mem_ahb: load_dp!(
            PFN_vkGetMemoryAndroidHardwareBufferANDROID,
            c"vkGetMemoryAndroidHardwareBufferANDROID"
        ),
        cmd_copy_img: load_dp!(PFN_vkCmdCopyImage, c"vkCmdCopyImage"),
        cmd_blit_img: load_dp!(PFN_vkCmdBlitImage, c"vkCmdBlitImage"),
        cmd_set_event: load_dp!(PFN_vkCmdSetEvent, c"vkCmdSetEvent"),
        cmd_wait_events: load_dp!(PFN_vkCmdWaitEvents, c"vkCmdWaitEvents"),
        create_event: load_dp!(PFN_vkCreateEvent, c"vkCreateEvent"),
        destroy_event: load_dp!(PFN_vkDestroyEvent, c"vkDestroyEvent"),
        cmd_barrier2: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe {
                try_device_pfn::<PFN_vkCmdPipelineBarrier2>(dev_proc, dev, c"vkCmdPipelineBarrier2")
            }
        },
        cmd_copy_i2b2: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe {
                try_device_pfn::<PFN_vkCmdCopyImageToBuffer2>(
                    dev_proc,
                    dev,
                    c"vkCmdCopyImageToBuffer2",
                )
            }
        },
        create_pds: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe {
                try_device_pfn::<PFN_vkCreatePrivateDataSlot>(
                    dev_proc,
                    dev,
                    c"vkCreatePrivateDataSlot",
                )
            }
        },
        destroy_pds: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe {
                try_device_pfn::<PFN_vkDestroyPrivateDataSlot>(
                    dev_proc,
                    dev,
                    c"vkDestroyPrivateDataSlot",
                )
            }
        },
        set_pd: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe { try_device_pfn::<PFN_vkSetPrivateData>(dev_proc, dev, c"vkSetPrivateData") }
        },
        get_pd: if api10 {
            None
        } else {
            // SAFETY: Vulkan 1.3 command.
            unsafe { try_device_pfn::<PFN_vkGetPrivateData>(dev_proc, dev, c"vkGetPrivateData") }
        },
    };

    {
        let mut guard = CTX
            .lock()
            .unwrap_or_else(|e| fatal(format!("CTX lock poisoned: {e}")));
        *guard = Some(FakeCtx {
            pd,
            dev,
            memprops,
            get_fmt_props2,
            create_image: df.create_image,
            destroy_image: df.destroy_image,
            create_buffer: df.create_buf,
            destroy_buffer: df.destroy_buf,
            get_buf_reqs: df.get_buf_reqs,
            get_img_reqs: df.get_img_reqs,
            alloc_mem: df.alloc_mem,
            free_mem: df.free_mem,
            bind_buf: df.bind_buf,
            bind_img: df.bind_img,
            get_mem_fd,
            get_mod_props,
            get_subres_layout,
        });
    }

    // Flush initial device-creation GPU work so capture comparisons are deterministic.
    df.begin();
    df.submit_wait("device creation's GPU work");

    let usage = if linear { CPU_USAGE } else { GPU_USAGE };
    let img_bytes = usize_from_u32(W) * usize_from_u32(H) * 4;
    let rb = df.hostbuf(img_bytes);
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
    let rng = VkImageSubresourceRange {
        aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
        baseMipLevel: 0,
        levelCount: 1,
        baseArrayLayer: 0,
        layerCount: 1,
    };
    let fds_at_start = count_fds();
    let dmabufs_at_start = count_dmabufs();

    // 2. ANGLE's import sequence.
    outln(format_args!("-- ANGLE import sequence"));
    let ahb_a = new_ahb(AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, usage);
    let (fa_fd0, fa_img, fa_modifier, fa_stride0) = {
        // SAFETY: `ahb_a` was just allocated by `new_ahb`.
        let fa = unsafe { fake_ref(ahb_a) };
        (fa.h.fds[0], fa.img, fa.modifier, fa.h.strides[0])
    };
    let mut fp2 = VkAndroidHardwareBufferFormatProperties2ANDROID {
        sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID,
        pNext: ptr::null_mut(),
        format: VK_FORMAT_UNDEFINED,
        externalFormat: 0,
        formatFeatures: 0,
        // SAFETY: plain C struct.
        samplerYcbcrConversionComponents: unsafe { zeroed() },
        suggestedYcbcrModel: 0,
        suggestedYcbcrRange: 0,
        suggestedXChromaOffset: 0,
        suggestedYChromaOffset: 0,
    };
    let mut fpr = VkAndroidHardwareBufferFormatPropertiesANDROID {
        sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
        pNext: (&raw mut fp2).cast::<c_void>(),
        format: VK_FORMAT_UNDEFINED,
        externalFormat: 0,
        formatFeatures: 0,
        // SAFETY: plain C struct.
        samplerYcbcrConversionComponents: unsafe { zeroed() },
        suggestedYcbcrModel: 0,
        suggestedYcbcrRange: 0,
        suggestedXChromaOffset: 0,
        suggestedYChromaOffset: 0,
    };
    let mut ap = VkAndroidHardwareBufferPropertiesANDROID {
        sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
        pNext: (&raw mut fpr).cast::<c_void>(),
        allocationSize: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `ahb_a` is valid.
    must_vkr("vkGetAndroidHardwareBufferPropertiesANDROID", unsafe {
        (df.get_ahb_props)(df.dev, ahb_a, &raw mut ap)
    });
    let dsz = fd_size(fa_fd0);
    let need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT
        | if linear {
            0
        } else {
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
        };
    checks.check(
        ap.allocationSize == dsz
            && ap.memoryTypeBits != 0
            && fpr.format == VK_FORMAT_R8G8B8A8_UNORM
            && fpr.externalFormat != 0
            && (fpr.formatFeatures & need) == need
            && fp2.format == fpr.format
            && (fp2.formatFeatures & 0x7fff_ffff) == u64::from(fpr.formatFeatures)
            && fpr.suggestedYcbcrModel == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
        format_args!(
            "properties: allocationSize {} (dma-buf {dsz}), memoryTypeBits {:#x}, format {}, externalFormat {}, formatFeatures {:#x} (features2 {:#x})",
            ap.allocationSize,
            ap.memoryTypeBits,
            fpr.format,
            fpr.externalFormat,
            fpr.formatFeatures,
            fp2.formatFeatures
        ),
    );
    let skia_choice = if find_memory_type(
        &df.memprops,
        ap.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0,
    )
    .is_none()
    {
        "none -> Skia refuses"
    } else {
        "found"
    };
    outln(format_args!(
        "    ANGLE's memory type for it: {}; Skia's (DEVICE_LOCAL required): {skia_choice}",
        angle_mem_type(&df.memprops, ap.memoryTypeBits)
    ));

    let (cr, wa) = df.angle_image(usage);
    let _cr_log = vkr("angle_image(usage, &wa)", cr);
    checks.check(
        cr == VK_SUCCESS && wa != fa_img,
        format_args!(
            "vkCreateImage(OPTIMAL, MUTABLE + format list, AHB, VkExternalFormatANDROID{{0}}) -> wrapper {:#x}",
            wa.to_u64()
        ),
    );

    let mut slot: VkPrivateDataSlot = vk_null();
    if let (Some(create_pds), Some(set_pd)) = (df.create_pds, df.set_pd) {
        let psci = VkPrivateDataSlotCreateInfo {
            sType: VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        // SAFETY: `df.dev` is valid.
        must_vkr("vkCreatePrivateDataSlot", unsafe {
            create_pds(df.dev, &raw const psci, ptr::null(), &raw mut slot)
        });
        // SAFETY: `wa` and `slot` are valid.
        must_vkr("vkSetPrivateData", unsafe {
            set_pd(df.dev, VK_OBJECT_TYPE_IMAGE, wa.to_u64(), slot, 0x1234_abcd)
        });
    }

    let mut dr = VkMemoryDedicatedRequirements {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        pNext: ptr::null_mut(),
        prefersDedicatedAllocation: 0,
        requiresDedicatedAllocation: 0,
    };
    let mut mr2 = VkMemoryRequirements2 {
        sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        pNext: (&raw mut dr).cast::<c_void>(),
        // SAFETY: plain C struct.
        memoryRequirements: unsafe { zeroed() },
    };
    let mri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: ptr::null(),
        image: wa,
    };
    // SAFETY: `wa` is a live AHB wrapper image.
    unsafe { (df.get_img_reqs2)(df.dev, &raw const mri, &raw mut mr2) };
    checks.check(
        mr2.memoryRequirements.size != 0
            && mr2.memoryRequirements.size <= ap.allocationSize
            && (mr2.memoryRequirements.memoryTypeBits & ap.memoryTypeBits) != 0
            && dr.requiresDedicatedAllocation != 0,
        format_args!(
            "vkGetImageMemoryRequirements2 before memory: {} B (<= allocationSize {}), types {:#x} (overlap with {:#x}), requiresDedicated {}",
            mr2.memoryRequirements.size,
            ap.allocationSize,
            mr2.memoryRequirements.memoryTypeBits,
            ap.memoryTypeBits,
            dr.requiresDedicatedAllocation
        ),
    );

    let (imp_r, ma, _) = df.import_ahb(ahb_a, wa);
    checks.check(
        vkr("import(ahbA, wa, &ma, NULL)", imp_r) == VK_SUCCESS,
        format_args!(
            "vkAllocateMemory(VkImportAndroidHardwareBufferInfoANDROID, dedicated wrapper)"
        ),
    );
    // SAFETY: `ahb_a` is live.
    let refs_after_imp = unsafe { fake_ref(ahb_a) }.refs;
    checks.check(
        refs_after_imp == 2,
        format_args!("the memory holds an AHB reference (refs {refs_after_imp})"),
    );
    // SAFETY: `wa` and `ma` are valid.
    let bind_r = vkr("vkBindImageMemory(dev, wa, ma, 0)", unsafe {
        (df.bind_img)(df.dev, wa, ma, 0)
    });
    checks.check(
        bind_r == VK_SUCCESS,
        format_args!("vkBindImageMemory (v1, as ANGLE)"),
    );
    if let Some(get_pd) = df.get_pd {
        let mut v = 0_u64;
        // SAFETY: `wa` and `slot` are valid.
        unsafe { get_pd(df.dev, VK_OBJECT_TYPE_IMAGE, wa.to_u64(), slot, &raw mut v) };
        checks.check(
            v == 0x1234_abcd,
            format_args!(
                "private data set before the image had memory survives realisation ({v:#x})"
            ),
        );
    }

    let mut views = [vk_null::<VkImageView>(); 2];
    for (i, (&fmt, view_slot)) in ANGLE_VIEWS.iter().zip(views.iter_mut()).enumerate() {
        let vci = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            image: wa,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format: fmt,
            // SAFETY: identity component mapping is all zeros.
            components: unsafe { zeroed() },
            subresourceRange: rng,
        };
        // SAFETY: `wa` is bound and valid.
        let r = vkr("vkCreateImageView", unsafe {
            (df.create_view)(df.dev, &raw const vci, ptr::null(), view_slot)
        });
        let label = if i == 0 {
            "R8G8B8A8_UNORM"
        } else {
            "R8G8B8A8_SRGB"
        };
        checks.check(
            r == VK_SUCCESS,
            format_args!("vkCreateImageView(wrapper, {label})"),
        );
    }

    // Clear through the AHB image (FOREIGN acquire/release), read via the original image.
    let cc = VkClearColorValue {
        float32: [0.2, 0.4, 0.6, 1.0],
    };
    rb.map.fill_u8(0);
    df.begin();
    df.barrier_q(
        wa,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
        df.qfi,
    );
    // SAFETY: `wa` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        (df.cmd_clear)(
            df.cmd,
            wa,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            &raw const cc,
            1,
            &raw const rng,
        );
    }
    df.barrier_q(
        wa,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
        df.qfi,
        VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
    );
    df.submit_wait(
        "clear the AHB image to {0.2,0.4,0.6,1.0} (FOREIGN acquire/release barriers on the wrapper)",
    );

    df.begin();
    df.barrier(
        fa_img,
        VK_IMAGE_LAYOUT_PREINITIALIZED,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    // SAFETY: `fa_img` is in `GENERAL` and `rb.buf` is valid.
    unsafe {
        (df.cmd_copy_i2b)(
            df.cmd,
            fa_img,
            VK_IMAGE_LAYOUT_GENERAL,
            rb.buf,
            1,
            &raw const region,
        );
    }
    df.submit_wait("copy the original (gralloc) image to a host buffer");
    let mut rb_bytes = vec![0_u8; img_bytes];
    rb.map.read_bytes(0, &mut rb_bytes);
    let good = count_color(&rb_bytes, [51, 102, 153, 255]);
    checks.check(
        good == W * H,
        format_args!(
            "clear via AHB image, read via original: {good}/{} texels (first {{{},{},{},{}}}), modifier {fa_modifier:#018x}",
            W * H,
            rb_bytes[0],
            rb_bytes[1],
            rb_bytes[2],
            rb_bytes[3]
        ),
    );

    // Reverse: upload pattern into original, read via AHB image (sync2 + copy2 when available).
    let up = df.hostbuf(img_bytes);
    let mut up_bytes = vec![0_u8; img_bytes];
    for y in 0..H {
        for x in 0..W {
            let off = 4 * usize_from_u32(y * W + x);
            up_bytes[off] = (x & 0xff).to_le_bytes()[0];
            up_bytes[off + 1] = (y & 0xff).to_le_bytes()[0];
            up_bytes[off + 2] = ((x ^ (y.wrapping_mul(7))) & 0xff).to_le_bytes()[0];
            up_bytes[off + 3] = (x.wrapping_add(y.wrapping_mul(3)) & 0xff).to_le_bytes()[0];
        }
    }
    up.map.write_bytes(0, &up_bytes);
    rb.map.fill_u8(0);
    df.begin();
    df.barrier(
        fa_img,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    );
    // SAFETY: `up.buf` and `fa_img` are valid.
    unsafe {
        (df.cmd_copy_b2i)(
            df.cmd,
            up.buf,
            fa_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &raw const region,
        );
    }
    df.barrier(
        fa_img,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL,
    );
    df.submit_wait("upload a per-texel pattern into the original image");

    df.begin();
    let sync2_used = if let (Some(barrier2), Some(copy2)) = (df.cmd_barrier2, df.cmd_copy_i2b2) {
        let b2 = VkImageMemoryBarrier2 {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            pNext: ptr::null(),
            srcStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            srcAccessMask: VK_ACCESS_2_MEMORY_WRITE_BIT,
            dstStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            dstAccessMask: VK_ACCESS_2_MEMORY_READ_BIT,
            oldLayout: VK_IMAGE_LAYOUT_GENERAL,
            newLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
            dstQueueFamilyIndex: df.qfi,
            image: wa,
            subresourceRange: rng,
        };
        let di = VkDependencyInfo {
            sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: ptr::null(),
            dependencyFlags: 0,
            memoryBarrierCount: 0,
            pMemoryBarriers: ptr::null(),
            bufferMemoryBarrierCount: 0,
            pBufferMemoryBarriers: ptr::null(),
            imageMemoryBarrierCount: 1,
            pImageMemoryBarriers: &raw const b2,
        };
        // SAFETY: `df.cmd` is recording and `di` is valid.
        unsafe { barrier2(df.cmd, &raw const di) };
        let r2 = VkBufferImageCopy2 {
            sType: VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            pNext: ptr::null(),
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
        let c2 = VkCopyImageToBufferInfo2 {
            sType: VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            pNext: ptr::null(),
            srcImage: wa,
            srcImageLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dstBuffer: rb.buf,
            regionCount: 1,
            pRegions: &raw const r2,
        };
        // SAFETY: `df.cmd` is recording and `c2` is valid.
        unsafe { copy2(df.cmd, &raw const c2) };
        true
    } else {
        df.barrier_q(
            wa,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
            df.qfi,
        );
        // SAFETY: `wa` and `rb.buf` are valid.
        unsafe {
            (df.cmd_copy_i2b)(
                df.cmd,
                wa,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rb.buf,
                1,
                &raw const region,
            );
        }
        false
    };
    df.submit_wait(if sync2_used {
        "vkCmdPipelineBarrier2 + vkCmdCopyImageToBuffer2 from the AHB image"
    } else {
        "vkCmdPipelineBarrier + vkCmdCopyImageToBuffer from the AHB image"
    });
    rb.map.read_bytes(0, &mut rb_bytes);
    checks.check(
        rb_bytes == up_bytes,
        format_args!(
            "pattern written via the original reads back identically via the AHB image ({W} x {H} texels, stride {fa_stride0} B)"
        ),
    );

    // Copy source, event barrier, and mirrored blit destination on the AHB image.
    {
        let nci = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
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
            usage: VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut nimg: VkImage = vk_null();
        // SAFETY: `df.dev` and `nci` are valid.
        must_vkr("vkCreateImage", unsafe {
            (df.create_image)(df.dev, &raw const nci, ptr::null(), &raw mut nimg)
        });
        // SAFETY: plain C struct.
        let mut nmr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `nimg` is valid.
        unsafe { (df.get_img_reqs)(df.dev, nimg, &raw mut nmr) };
        let nmai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: nmr.size,
            memoryTypeIndex: mem_type_in(
                &df.memprops,
                nmr.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
        };
        let mut nmem: VkDeviceMemory = vk_null();
        // SAFETY: `nmai` is valid.
        must_vkr("vkAllocateMemory", unsafe {
            (df.alloc_mem)(df.dev, &raw const nmai, ptr::null(), &raw mut nmem)
        });
        // SAFETY: `nimg` and `nmem` are valid.
        must_vkr("vkBindImageMemory", unsafe {
            (df.bind_img)(df.dev, nimg, nmem, 0)
        });
        let eci = VkEventCreateInfo {
            sType: VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut ev: VkEvent = vk_null();
        // SAFETY: `df.dev` is valid.
        must_vkr("vkCreateEvent", unsafe {
            (df.create_event)(df.dev, &raw const eci, ptr::null(), &raw mut ev)
        });

        df.begin();
        df.barrier(
            nimg,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        let ic = VkImageCopy {
            srcSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D {
                width: W,
                height: H,
                depth: 1,
            },
        };
        // SAFETY: `wa` and `nimg` are in expected layouts.
        unsafe {
            (df.cmd_copy_img)(
                df.cmd,
                wa,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                nimg,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const ic,
            );
        }
        df.barrier(
            nimg,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        );
        // SAFETY: `ev` is valid.
        unsafe { (df.cmd_set_event)(df.cmd, ev, VK_PIPELINE_STAGE_TRANSFER_BIT) };
        let eb = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
            dstAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            oldLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            newLayout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: wa,
            subresourceRange: rng,
        };
        // SAFETY: `ev` was set earlier in the same command buffer.
        unsafe {
            (df.cmd_wait_events)(
                df.cmd,
                1,
                &raw const ev,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const eb,
            );
        }
        let wi_i32 = W.cast_signed();
        let hi_i32 = H.cast_signed();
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
                    x: wi_i32,
                    y: hi_i32,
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
                VkOffset3D {
                    x: wi_i32,
                    y: 0,
                    z: 0,
                },
                VkOffset3D {
                    x: 0,
                    y: hi_i32,
                    z: 1,
                },
            ],
        };
        // SAFETY: `nimg` and `wa` are valid in their transfer layouts.
        unsafe {
            (df.cmd_blit_img)(
                df.cmd,
                nimg,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                wa,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const bl,
                VK_FILTER_NEAREST,
            );
        }
        df.barrier_q(
            wa,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            df.qfi,
            VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
        );
        df.submit_wait(
            "vkCmdCopyImage(AHB image -> image), vkCmdWaitEvents(barrier on the AHB image), vkCmdBlitImage(image -> AHB image, mirrored in x)",
        );

        rb.map.fill_u8(0);
        df.begin();
        df.barrier(fa_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        // SAFETY: `fa_img` and `rb.buf` are valid.
        unsafe {
            (df.cmd_copy_i2b)(
                df.cmd,
                fa_img,
                VK_IMAGE_LAYOUT_GENERAL,
                rb.buf,
                1,
                &raw const region,
            );
        }
        df.submit_wait("copy the original image to a host buffer");
        rb.map.read_bytes(0, &mut rb_bytes);
        let mut mir = 0_u32;
        for y in 0..H {
            for x in 0..W {
                let dst_off = 4 * usize_from_u32(y * W + x);
                let src_off = 4 * usize_from_u32(y * W + (W - 1 - x));
                if rb_bytes[dst_off..dst_off + 4] == up_bytes[src_off..src_off + 4] {
                    mir += 1;
                }
            }
        }
        checks.check(
            mir == W * H,
            format_args!(
                "copy out of / blit into the AHB image: {mir}/{} texels mirrored as expected",
                W * H
            ),
        );
        // SAFETY: `ev`, `nimg`, and `nmem` are no longer in use after `submit_wait`.
        unsafe { (df.destroy_event)(df.dev, ev, ptr::null()) };
        // SAFETY: `nimg` is idle.
        unsafe { (df.destroy_image)(df.dev, nimg, ptr::null()) };
        // SAFETY: `nmem` is idle.
        unsafe { (df.free_mem)(df.dev, nmem, ptr::null()) };

        // Restore original pattern for Skia import step.
        df.begin();
        df.barrier(
            fa_img,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: `up.buf` and `fa_img` are valid.
        unsafe {
            (df.cmd_copy_b2i)(
                df.cmd,
                up.buf,
                fa_img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const region,
            );
        }
        df.barrier(
            fa_img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
        );
        df.submit_wait("re-upload the pattern into the original image");
    }

    for v in views {
        // SAFETY: `v` is idle.
        unsafe { (df.destroy_view)(df.dev, v, ptr::null()) };
    }
    // SAFETY: wrapper destroyed before its memory.
    unsafe { (df.destroy_image)(df.dev, wa, ptr::null()) };
    // SAFETY: `ma` is unbound and idle.
    unsafe { (df.free_mem)(df.dev, ma, ptr::null()) };
    // SAFETY: `ahb_a` is still live.
    let refs_after_free = unsafe { fake_ref(ahb_a) }.refs;
    checks.check(
        refs_after_free == 1,
        format_args!(
            "image destroyed, then memory freed: AHB reference returned (refs {refs_after_free})"
        ),
    );

    // 3. Skia's import: vkBindImageMemory2, memory freed before image.
    outln(format_args!("-- Skia import sequence"));
    {
        let xf = VkExternalFormatANDROID {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
            pNext: ptr::null_mut(),
            externalFormat: 0,
        };
        let emi = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: (&raw const xf).cast::<c_void>(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let ci = VkImageCreateInfo {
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
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | if linear {
                    0
                } else {
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                },
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut ws: VkImage = vk_null();
        // SAFETY: `ci` is valid.
        must_vkr("vkCreateImage", unsafe {
            (df.create_image)(df.dev, &raw const ci, ptr::null(), &raw mut ws)
        });
        let mut sp = VkAndroidHardwareBufferPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            pNext: ptr::null_mut(),
            allocationSize: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `ahb_a` is valid.
        must_vkr("vkGetAndroidHardwareBufferPropertiesANDROID", unsafe {
            (df.get_ahb_props)(df.dev, ahb_a, &raw mut sp)
        });
        let mtype = if let Some(t) = find_memory_type(
            &df.memprops,
            sp.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
        ) {
            t
        } else {
            outln(format_args!(
                "    memoryTypeBits {:#x} has no DEVICE_LOCAL type: Skia would abandon this buffer; importing with ANGLE's choice instead",
                sp.memoryTypeBits
            ));
            angle_mem_type(&df.memprops, sp.memoryTypeBits)
        };
        let imp = VkImportAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            buffer: ahb_a,
        };
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const imp).cast::<c_void>(),
            image: ws,
            buffer: vk_null(),
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ded).cast::<c_void>(),
            allocationSize: sp.allocationSize,
            memoryTypeIndex: mtype,
        };
        let mut ms: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        must_vkr("vkAllocateMemory", unsafe {
            (df.alloc_mem)(df.dev, &raw const mai, ptr::null(), &raw mut ms)
        });
        let bi = VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: ptr::null(),
            image: ws,
            memory: ms,
            memoryOffset: 0,
        };
        // SAFETY: `bi` is valid.
        let r_b2 = vkr("vkBindImageMemory2(dev, 1, &bi)", unsafe {
            (df.bind_img2)(df.dev, 1, &raw const bi)
        });
        checks.check(
            r_b2 == VK_SUCCESS,
            format_args!("vkBindImageMemory2 (as Skia), memory type {mtype}"),
        );
        rb.map.fill_u8(0);
        df.begin();
        df.barrier_q(
            ws,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
            df.qfi,
        );
        // SAFETY: `ws` and `rb.buf` are valid.
        unsafe {
            (df.cmd_copy_i2b)(
                df.cmd,
                ws,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rb.buf,
                1,
                &raw const region,
            );
        }
        df.submit_wait("copy the Skia-imported image (EXTERNAL-queue acquire) to a host buffer");
        rb.map.read_bytes(0, &mut rb_bytes);
        checks.check(
            rb_bytes == up_bytes,
            format_args!("Skia-style import sees the same pixels"),
        );
        // Free memory before destroying the image (Skia destruction order).
        // SAFETY: `ms` is idle.
        unsafe { (df.free_mem)(df.dev, ms, ptr::null()) };
        // SAFETY: `ws` is idle.
        unsafe { (df.destroy_image)(df.dev, ws, ptr::null()) };
        // SAFETY: `ahb_a` is live.
        let refs_skia = unsafe { fake_ref(ahb_a) }.refs;
        checks.check(
            refs_skia == 1,
            format_args!("memory freed, then image destroyed: refs {refs_skia}"),
        );
    }

    // 4. Export path.
    outln(format_args!("-- export"));
    {
        let (cr_e, we) = df.angle_image(GPU_USAGE);
        must_vkr("angle_image(GPU_USAGE, &we)", cr_e);
        let mut er = VkMemoryRequirements2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            pNext: ptr::null_mut(),
            // SAFETY: plain C struct.
            memoryRequirements: unsafe { zeroed() },
        };
        let eri = VkImageMemoryRequirementsInfo2 {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            pNext: ptr::null(),
            image: we,
        };
        // SAFETY: `we` is valid.
        unsafe { (df.get_img_reqs2)(df.dev, &raw const eri, &raw mut er) };
        let ex = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const ex).cast::<c_void>(),
            image: we,
            buffer: vk_null(),
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ded).cast::<c_void>(),
            allocationSize: er.memoryRequirements.size,
            memoryTypeIndex: mem_type_in(
                &df.memprops,
                er.memoryRequirements.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
        };
        let live0 = FAKE_LIVE.load(Ordering::Relaxed);
        let mut me: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        let ar = vkr("vkAllocateMemory(export AHB, dedicated)", unsafe {
            (df.alloc_mem)(df.dev, &raw const mai, ptr::null(), &raw mut me)
        });
        let live1 = FAKE_LIVE.load(Ordering::Relaxed);
        checks.check(
            ar == VK_SUCCESS && live1 == live0 + 1,
            format_args!(
                "vkAllocateMemory(VkExportMemoryAllocateInfo{{AHB}}, dedicated) allocated an AHB through AHardwareBuffer_allocate (live fake AHBs {live0} -> {live1})"
            ),
        );
        // SAFETY: `we` and `me` are valid.
        must_vkr("vkBindImageMemory", unsafe {
            (df.bind_img)(df.dev, we, me, 0)
        });
        let mut x: *mut AHardwareBuffer = ptr::null_mut();
        let gi = VkMemoryGetAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_MEMORY_GET_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            memory: me,
        };
        // SAFETY: `me` was allocated with AHB export.
        let gr = vkr("vkGetMemoryAndroidHardwareBufferANDROID", unsafe {
            (df.get_mem_ahb)(df.dev, &raw const gi, &raw mut x)
        });
        let (x_refs, x_w, x_h, x_fmt, x_usage) = if x.is_null() {
            (-1, 0, 0, 0, 0)
        } else {
            // SAFETY: `x` was allocated by `fake_allocate`.
            let fx = unsafe { fake_ref(x) };
            (
                fx.refs,
                fx.desc.width,
                fx.desc.height,
                fx.desc.format,
                fx.desc.usage,
            )
        };
        checks.check(
            gr == VK_SUCCESS && !x.is_null() && x_refs == 2,
            format_args!(
                "vkGetMemoryAndroidHardwareBufferANDROID -> AHB {x:p} with a new reference (refs {x_refs}), {x_w}x{x_h} format {x_fmt:#x} usage {x_usage:#x}"
            ),
        );
        let c2 = VkClearColorValue {
            float32: [1.0, 0.0, 0.2, 0.6],
        };
        df.begin();
        df.barrier(
            we,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: `we` is in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            (df.cmd_clear)(
                df.cmd,
                we,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &raw const c2,
                1,
                &raw const rng,
            );
        }
        df.barrier_q(
            we,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            df.qfi,
            VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
        );
        df.submit_wait("clear the exporting image to {1.0,0.0,0.2,0.6}");

        let (cr_i, wi) = df.angle_image(x_usage);
        must_vkr("angle_image(x->desc.usage, &wi)", cr_i);
        let (imp_x, mi, _) = df.import_ahb(x, wi);
        checks.check(
            vkr("import(x, wi, &mi, NULL)", imp_x) == VK_SUCCESS,
            format_args!("import the exported AHB into a second image"),
        );
        // SAFETY: `wi` and `mi` are valid.
        must_vkr("vkBindImageMemory", unsafe {
            (df.bind_img)(df.dev, wi, mi, 0)
        });
        rb.map.fill_u8(0);
        df.begin();
        df.barrier_q(
            wi,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
            df.qfi,
        );
        // SAFETY: `wi` and `rb.buf` are valid.
        unsafe {
            (df.cmd_copy_i2b)(
                df.cmd,
                wi,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rb.buf,
                1,
                &raw const region,
            );
        }
        df.submit_wait("copy the importing image to a host buffer");
        rb.map.read_bytes(0, &mut rb_bytes);
        let good_e = count_color(&rb_bytes, [255, 0, 51, 153]);
        checks.check(
            good_e == W * H,
            format_args!(
                "export -> vkGetMemoryAndroidHardwareBufferANDROID -> import: {good_e}/{} texels == {{255,0,51,153}}",
                W * H
            ),
        );
        // SAFETY: all handles idle after `submit_wait`.
        unsafe { (df.destroy_image)(df.dev, wi, ptr::null()) };
        // SAFETY: `mi` idle.
        unsafe { (df.free_mem)(df.dev, mi, ptr::null()) };
        // SAFETY: `we` idle.
        unsafe { (df.destroy_image)(df.dev, we, ptr::null()) };
        // SAFETY: `me` idle.
        unsafe { (df.free_mem)(df.dev, me, ptr::null()) };
        // SAFETY: release our reference on `x`.
        unsafe { fake_release(x) };
        let live2 = FAKE_LIVE.load(Ordering::Relaxed);
        checks.check(
            live2 == live0,
            format_args!("exported AHB released by the memory and by us: live fake AHBs {live2}"),
        );
    }

    // 5. BLOB AHB as a VkBuffer.
    outln(format_args!("-- BLOB buffer (GL_EXT_external_buffer)"));
    {
        let bd = AHardwareBuffer_Desc {
            width: 65536,
            height: 1,
            layers: 1,
            format: AHARDWAREBUFFER_FORMAT_BLOB,
            usage: ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER),
            stride: 0,
            rfu0: 0,
            rfu1: 0,
        };
        let mut blob: *mut AHardwareBuffer = ptr::null_mut();
        // SAFETY: `bd` and `blob` are valid.
        let alloc_rc = if unsafe { fake_allocate(&raw const bd, &raw mut blob) } == 0 {
            VK_SUCCESS
        } else {
            VK_ERROR_UNKNOWN
        };
        must_vkr("fake_allocate(BLOB)", alloc_rc);
        let eb = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
        };
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&raw const eb).cast::<c_void>(),
            flags: 0,
            size: 65536,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut bb: VkBuffer = vk_null();
        // SAFETY: `bci` is valid.
        let r_bb = vkr("vkCreateBuffer(AHB)", unsafe {
            (df.create_buf)(df.dev, &raw const bci, ptr::null(), &raw mut bb)
        });
        checks.check(
            r_bb == VK_SUCCESS,
            format_args!("vkCreateBuffer(VkExternalMemoryBufferCreateInfo{{AHB}})"),
        );
        let mut bp = VkAndroidHardwareBufferPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            pNext: ptr::null_mut(),
            allocationSize: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `blob` is valid.
        must_vkr("vkGetAndroidHardwareBufferPropertiesANDROID", unsafe {
            (df.get_ahb_props)(df.dev, blob, &raw mut bp)
        });
        let imp = VkImportAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            buffer: blob,
        };
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const imp).cast::<c_void>(),
            image: vk_null(),
            buffer: bb,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ded).cast::<c_void>(),
            allocationSize: bp.allocationSize,
            memoryTypeIndex: angle_mem_type(&df.memprops, bp.memoryTypeBits),
        };
        let mut bm: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        let r_blob_mem = vkr("vkAllocateMemory(BLOB)", unsafe {
            (df.alloc_mem)(df.dev, &raw const mai, ptr::null(), &raw mut bm)
        });
        checks.check(
            r_blob_mem == VK_SUCCESS,
            format_args!(
                "BLOB import with VkMemoryDedicatedAllocateInfo{{buffer}} ({} B, types {:#x})",
                bp.allocationSize, bp.memoryTypeBits
            ),
        );
        // SAFETY: `bb` and `bm` are valid.
        must_vkr("vkBindBufferMemory", unsafe {
            (df.bind_buf)(df.dev, bb, bm, 0)
        });
        // SAFETY: `blob` is valid.
        let blob_orig_buf = unsafe { fake_ref(blob) }.buf;
        df.begin();
        // SAFETY: `bb` is bound to 65536 bytes.
        unsafe { (df.cmd_fill)(df.cmd, bb, 0, 65536, 0xc0ff_ee11) };
        let bmb = VkBufferMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            buffer: blob_orig_buf,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        // SAFETY: `df.cmd` is recording and `bmb` is valid.
        unsafe {
            (df.cmd_barrier)(
                df.cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &raw const bmb,
                0,
                ptr::null(),
            );
        }
        let bc = VkBufferCopy {
            srcOffset: 0,
            dstOffset: 0,
            size: 65536,
        };
        // SAFETY: `blob_orig_buf` and `rb.buf` are valid.
        unsafe { (df.cmd_copy_buf)(df.cmd, blob_orig_buf, rb.buf, 1, &raw const bc) };
        df.submit_wait("fill the imported buffer, read through the original buffer");
        let mut ok_words = 0_u32;
        for i in 0..(65536_usize / 4) {
            if rb.map.read_u32(i) == 0xc0ff_ee11 {
                ok_words += 1;
            }
        }
        checks.check(
            ok_words == 65536 / 4,
            format_args!(
                "BLOB AHB as VkBuffer shares memory: {ok_words}/{} words",
                65536 / 4
            ),
        );
        // SAFETY: idle after `submit_wait`.
        unsafe { (df.destroy_buf)(df.dev, bb, ptr::null()) };
        // SAFETY: `bm` idle.
        unsafe { (df.free_mem)(df.dev, bm, ptr::null()) };
        // SAFETY: release `blob`.
        unsafe { fake_release(blob) };
    }

    // 6. Negative cases.
    outln(format_args!("-- negative cases"));
    {
        let mut y = {
            // SAFETY: `ahb_a` is a live `FakeAhb` whose fields are cloned for negative query probes.
            let fa = unsafe { fake_ref(ahb_a) };
            // SAFETY: `cros_gralloc_handle` is plain C POD; bitwise copy without taking ownership of fds.
            let h_copy = unsafe { ptr::read(&raw const fa.h) };
            Box::new(FakeAhb {
                magic: FAKE_MAGIC,
                refs: 1,
                desc: fa.desc,
                h: h_copy,
                img: vk_null(),
                buf: vk_null(),
                mem: vk_null(),
                modifier: fa.modifier,
            })
        };
        y.desc.format = vk_test_sys::AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420;
        y.h.format = VK_TEST_SYS_DRM_FORMAT_NV12;
        y.h.num_planes = 2;
        let mut yf = VkAndroidHardwareBufferFormatPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
            pNext: ptr::null_mut(),
            format: VK_FORMAT_UNDEFINED,
            externalFormat: 0,
            formatFeatures: 0,
            // SAFETY: plain C struct.
            samplerYcbcrConversionComponents: unsafe { zeroed() },
            suggestedYcbcrModel: 0,
            suggestedYcbcrRange: 0,
            suggestedXChromaOffset: 0,
            suggestedYChromaOffset: 0,
        };
        let mut yp = VkAndroidHardwareBufferPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            pNext: (&raw mut yf).cast::<c_void>(),
            allocationSize: 0,
            memoryTypeBits: 0,
        };
        let y_ptr = (&raw mut *y).cast::<AHardwareBuffer>();
        // SAFETY: `y_ptr` is a valid `FakeAhb` for the duration of this query.
        let r_yuv = vkr("vkGetAndroidHardwareBufferPropertiesANDROID(YUV)", unsafe {
            (df.get_ahb_props)(df.dev, y_ptr, &raw mut yp)
        });
        checks.check(
            r_yuv == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "YUV (NV12, 2 planes) AHB -> VK_ERROR_INVALID_EXTERNAL_HANDLE (the spec's only failure code for the query)"
            ),
        );

        y.desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
        y.h.format = VK_TEST_SYS_DRM_FORMAT_ABGR8888;
        y.h.num_planes = 1;
        y.desc.usage = ahb_usage_u64(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN);
        // SAFETY: `y_ptr` is a valid `FakeAhb`.
        let r_nogpu = vkr(
            "vkGetAndroidHardwareBufferPropertiesANDROID(no GPU)",
            unsafe { (df.get_ahb_props)(df.dev, y_ptr, &raw mut yp) },
        );
        checks.check(
            r_nogpu == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "AHB without GPU usage -> VK_ERROR_INVALID_EXTERNAL_HANDLE (VUID-...-buffer-01884)"
            ),
        );
        drop(y);

        let (cr_n, wn) = df.angle_image(usage);
        must_vkr("angle_image(usage, &wn)", cr_n);
        let mut pm = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: 1 << 20,
            memoryTypeIndex: mem_type_in(
                &df.memprops,
                u32::MAX,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
        };
        let mut plain: VkDeviceMemory = vk_null();
        // SAFETY: `pm` is valid.
        must_vkr("vkAllocateMemory(plain)", unsafe {
            (df.alloc_mem)(df.dev, &raw const pm, ptr::null(), &raw mut plain)
        });
        // SAFETY: testing negative bind with non-AHB memory.
        let r_b1 = vkr("vkBindImageMemory(wn, plain)", unsafe {
            (df.bind_img)(df.dev, wn, plain, 0)
        });
        checks.check(
            r_b1 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "vkBindImageMemory(wrapper, non-AHB memory) -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            ),
        );
        let bi = VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: ptr::null(),
            image: wn,
            memory: plain,
            memoryOffset: 0,
        };
        // SAFETY: testing negative bind2 with non-AHB memory.
        let r_b2 = vkr("vkBindImageMemory2(wn, plain)", unsafe {
            (df.bind_img2)(df.dev, 1, &raw const bi)
        });
        checks.check(
            r_b2 == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "vkBindImageMemory2(wrapper, non-AHB memory) -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            ),
        );
        // SAFETY: `plain` is unused.
        unsafe { (df.free_mem)(df.dev, plain, ptr::null()) };

        let mut ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::null(),
            image: wn,
            buffer: vk_null(),
        };
        pm.pNext = (&raw const ded).cast::<c_void>();
        // SAFETY: negative dedicated non-AHB allocation test.
        let r_ded = vkr("vkAllocateMemory(dedicated non-AHB)", unsafe {
            (df.alloc_mem)(df.dev, &raw const pm, ptr::null(), &raw mut plain)
        });
        checks.check(
            r_ded == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "dedicated non-AHB allocation for a wrapper -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            ),
        );

        let imp = VkImportAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            buffer: ahb_a,
        };
        ded.pNext = (&raw const imp).cast::<c_void>();
        pm.pNext = (&raw const ded).cast::<c_void>();
        pm.allocationSize = ap.allocationSize - 4096;
        pm.memoryTypeIndex = angle_mem_type(&df.memprops, ap.memoryTypeBits);
        // SAFETY: negative wrong-size AHB import test.
        let r_sz = vkr("vkAllocateMemory(wrong allocationSize)", unsafe {
            (df.alloc_mem)(df.dev, &raw const pm, ptr::null(), &raw mut plain)
        });
        checks.check(
            r_sz == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "AHB import with a wrong allocationSize -> VK_ERROR_INVALID_EXTERNAL_HANDLE (VUID-...-allocationSize-02383)"
            ),
        );

        pm.pNext = (&raw const imp).cast::<c_void>();
        pm.allocationSize = ap.allocationSize;
        // SAFETY: negative missing-dedicated-image AHB import test.
        let r_noded = vkr("vkAllocateMemory(no dedicated image)", unsafe {
            (df.alloc_mem)(df.dev, &raw const pm, ptr::null(), &raw mut plain)
        });
        checks.check(
            r_noded == VK_ERROR_INVALID_EXTERNAL_HANDLE,
            format_args!(
                "image-format AHB imported without a dedicated image -> VK_ERROR_INVALID_EXTERNAL_HANDLE (VUID-...-pNext-02384)"
            ),
        );
        // SAFETY: `wn` is unbound.
        unsafe { (df.destroy_image)(df.dev, wn, ptr::null()) };
        // SAFETY: `ahb_a` is live.
        let refs_neg = unsafe { fake_ref(ahb_a) }.refs;
        checks.check(
            refs_neg == 1,
            format_args!("failed imports left no AHB reference behind (refs {refs_neg})"),
        );
    }

    // fd / AHB accounting: 2 x 100 full cycles.
    {
        QUIET.store(true, Ordering::Relaxed);
        let mut fdc = [0_usize; 3];
        fdc[0] = count_fds();
        let mut ok = true;
        for run in 0..2 {
            for iter_idx in 0..100_u32 {
                let ahb_tmp = new_ahb(AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, usage);
                let (cr_w, wrap_img) = df.angle_image(usage);
                if cr_w != VK_SUCCESS {
                    ok = false;
                    // SAFETY: release `ahb_tmp` before breaking.
                    unsafe { fake_release(ahb_tmp) };
                    break;
                }
                let (imp_r, wrap_mem, _) = df.import_ahb(ahb_tmp, wrap_img);
                let bind_ok = if imp_r == VK_SUCCESS {
                    // SAFETY: `wrap_img` and `wrap_mem` are valid.
                    unsafe { (df.bind_img)(df.dev, wrap_img, wrap_mem, 0) == VK_SUCCESS }
                } else {
                    false
                };
                if !bind_ok {
                    ok = false;
                    // SAFETY: destroy `wrap_img`.
                    unsafe { (df.destroy_image)(df.dev, wrap_img, ptr::null()) };
                    if !wrap_mem.is_vk_null() {
                        // SAFETY: free `wrap_mem`.
                        unsafe { (df.free_mem)(df.dev, wrap_mem, ptr::null()) };
                    }
                    // SAFETY: release `ahb_tmp`.
                    unsafe { fake_release(ahb_tmp) };
                    break;
                }
                let vci = VkImageViewCreateInfo {
                    sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    image: wrap_img,
                    viewType: VK_IMAGE_VIEW_TYPE_2D,
                    format: VK_FORMAT_R8G8B8A8_UNORM,
                    // SAFETY: identity component mapping.
                    components: unsafe { zeroed() },
                    subresourceRange: rng,
                };
                let mut view_tmp: VkImageView = vk_null();
                // SAFETY: `wrap_img` is bound.
                if unsafe {
                    (df.create_view)(df.dev, &raw const vci, ptr::null(), &raw mut view_tmp)
                } != VK_SUCCESS
                {
                    ok = false;
                    break;
                }
                // SAFETY: `view_tmp` is unused.
                unsafe { (df.destroy_view)(df.dev, view_tmp, ptr::null()) };
                if (iter_idx & 1) != 0 {
                    // SAFETY: image first, memory second.
                    unsafe { (df.destroy_image)(df.dev, wrap_img, ptr::null()) };
                    // SAFETY: `wrap_mem` is unused.
                    unsafe { (df.free_mem)(df.dev, wrap_mem, ptr::null()) };
                } else {
                    // SAFETY: memory first, image second.
                    unsafe { (df.free_mem)(df.dev, wrap_mem, ptr::null()) };
                    // SAFETY: `wrap_img` is unused.
                    unsafe { (df.destroy_image)(df.dev, wrap_img, ptr::null()) };
                }
                // SAFETY: release `ahb_tmp`.
                unsafe { fake_release(ahb_tmp) };
            }
            fdc[run + 1] = count_fds();
        }
        QUIET.store(false, Ordering::Relaxed);
        let live_now = FAKE_LIVE.load(Ordering::Relaxed);
        checks.check(
            ok && fdc[2] == fdc[1] && fdc[1] == fdc[0],
            format_args!(
                "2 x 100 cycles (allocate AHB, wrapper, import, bind, view, destroy in both orders, release): fd count {} -> {} -> {}, live fake AHBs {live_now}",
                fdc[0], fdc[1], fdc[2]
            ),
        );
    }

    if !slot.is_vk_null()
        && let Some(destroy_pds) = df.destroy_pds
    {
        // SAFETY: `slot` is valid.
        unsafe { destroy_pds(df.dev, slot, ptr::null()) };
    }
    df.hostbuf_free(&up);
    // SAFETY: release `ahb_a`.
    unsafe { fake_release(ahb_a) };
    let live_end = FAKE_LIVE.load(Ordering::Relaxed);
    let dmabufs_end = count_dmabufs();
    let fds_end = count_fds();
    checks.check(
        live_end == 0 && dmabufs_end == dmabufs_at_start,
        format_args!(
            "teardown: live fake AHBs {live_end}, dma-buf fds {dmabufs_end} (start {dmabufs_at_start}), fds {fds_end} (start {fds_at_start})"
        ),
    );

    // Clear callback context before tearing down the device.
    if let Ok(mut guard) = CTX.lock() {
        *guard = None;
    }
    df.hostbuf_free(&rb);
    // SAFETY: `df.pool` is idle.
    unsafe { (df.destroy_pool)(df.dev, df.pool, ptr::null()) };
    // SAFETY: `df.dev` is idle.
    unsafe { (df.destroy_dev)(df.dev, ptr::null()) };
    // SAFETY: `inst` is idle.
    unsafe { destroy_inst(inst, ptr::null()) };
    let _close = hal.close();

    let status = if checks.failures() == 0 { "OK" } else { "FAIL" };
    outln(format_args!(
        "ahb-roundtrip: {} failure(s) -> {status}",
        checks.failures()
    ));
    std::process::exit(checks.exit_code());
}
