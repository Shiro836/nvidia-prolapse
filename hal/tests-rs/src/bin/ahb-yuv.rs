// SPDX-License-Identifier: MIT
//! Host test of `vulkan.nvidia.so`'s NV12/P010 `AHardwareBuffer` import (external formats and
//! `Y'CbCr` sampler conversion) on the real GPU.
//!
//! Exports `nvhal_test_ahb_fns` dynamically (`-C link-arg=-rdynamic` on host) so the HAL finds
//! the fake `AHardwareBuffer` table via `dlsym(RTLD_DEFAULT)`.

use std::env;
use std::ffi::{CStr, c_int, c_void};
use std::mem::zeroed;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

use hal_tests::checks::{Checks, fatal, must};
use hal_tests::hal::HalSession;
use hal_tests::shaders::AHB_YUV_SPV;
use hal_tests::yuv::{YuvSpec, align_up_u32, align_up_u64, pat_u, pat_v, pat_y, reference_rgb};
use nv_rm_core::conv::{u64_from_usize, usize_from_u32};
use vk_probes::io_util::{cbuf_to_string, outln};
use vk_probes::sys::{close_fd, disable_mesa_shader_cache, open_fd_count};
use vk_probes::vk::{
    MappedMem, VkPfn, create_spirv_module_words, device_pfn, find_memory_type, instance_pfn,
    resolve_gdpa, select_nvidia_pd, vk_null,
};
use vk_test_sys::{
    AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420, AHARDWAREBUFFER_FORMAT_YCbCr_P010,
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AHardwareBuffer, AHardwareBuffer_Desc,
    AHardwareBuffer_UsageFlags, CROS_GRALLOC_MAGIC, PFN_vkAllocateCommandBuffers,
    PFN_vkAllocateDescriptorSets, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkBindImageMemory, PFN_vkCmdBindDescriptorSets,
    PFN_vkCmdBindPipeline, PFN_vkCmdDispatch, PFN_vkCmdPipelineBarrier, PFN_vkCmdPushConstants,
    PFN_vkCreateBuffer, PFN_vkCreateCommandPool, PFN_vkCreateComputePipelines,
    PFN_vkCreateDescriptorPool, PFN_vkCreateDescriptorSetLayout, PFN_vkCreateDevice,
    PFN_vkCreateImage, PFN_vkCreateImageView, PFN_vkCreatePipelineLayout, PFN_vkCreateSampler,
    PFN_vkCreateSamplerYcbcrConversion, PFN_vkCreateShaderModule, PFN_vkDestroyBuffer,
    PFN_vkDestroyCommandPool, PFN_vkDestroyDescriptorPool, PFN_vkDestroyDescriptorSetLayout,
    PFN_vkDestroyDevice, PFN_vkDestroyImage, PFN_vkDestroyImageView, PFN_vkDestroyInstance,
    PFN_vkDestroyPipeline, PFN_vkDestroyPipelineLayout, PFN_vkDestroySampler,
    PFN_vkDestroySamplerYcbcrConversion, PFN_vkDestroyShaderModule, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceQueue, PFN_vkGetImageMemoryRequirements, PFN_vkGetImageMemoryRequirements2,
    PFN_vkGetMemoryFdKHR, PFN_vkGetPhysicalDeviceFormatProperties2,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueSubmit,
    PFN_vkQueueWaitIdle, PFN_vkResetCommandBuffer, PFN_vkUpdateDescriptorSets,
    VK_ACCESS_HOST_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_CHROMA_LOCATION_MIDPOINT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_ERROR_INVALID_EXTERNAL_HANDLE,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, VK_FILTER_LINEAR, VK_FILTER_NEAREST,
    VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
    VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    VK_FORMAT_UNDEFINED, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_PLANE_0_BIT,
    VK_IMAGE_ASPECT_PLANE_1_BIT, VK_IMAGE_CREATE_DISJOINT_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_QUEUE_COMPUTE_BIT,
    VK_SAMPLE_COUNT_1_BIT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020, VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
    VK_SAMPLER_YCBCR_RANGE_ITU_NARROW, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID,
    VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
    VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
    VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
    VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
    VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_SUCCESS,
    VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL, VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
    VK_TEST_SYS_DRM_FORMAT_NV12, VK_TEST_SYS_DRM_FORMAT_P010, VK_TEST_SYS_NATIVE_HANDLE_T_SIZE,
    VK_TEST_SYS_VK_API_VERSION_1_3, VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
    VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TRUE, VK_WHOLE_SIZE,
    VkAndroidHardwareBufferFormatPropertiesANDROID, VkAndroidHardwareBufferPropertiesANDROID,
    VkApplicationInfo, VkBuffer, VkBufferCreateInfo, VkBufferMemoryBarrier, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice,
    VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDrmFormatModifierProperties2EXT,
    VkDrmFormatModifierPropertiesList2EXT, VkExportMemoryAllocateInfo, VkExtent3D,
    VkExternalFormatANDROID, VkExternalMemoryBufferCreateInfo, VkExternalMemoryImageCreateInfo,
    VkFilter, VkFormatProperties2, VkImage, VkImageCreateInfo,
    VkImageDrmFormatModifierExplicitCreateInfoEXT, VkImageMemoryBarrier,
    VkImageMemoryRequirementsInfo2, VkImagePlaneMemoryRequirementsInfo, VkImageSubresourceRange,
    VkImageView, VkImageViewCreateInfo, VkImportAndroidHardwareBufferInfoANDROID, VkInstance,
    VkInstanceCreateInfo, VkMemoryAllocateInfo, VkMemoryDedicatedAllocateInfo,
    VkMemoryGetFdInfoKHR, VkMemoryRequirements, VkMemoryRequirements2, VkPhysicalDevice,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceVulkan11Features, VkPipeline,
    VkPipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPushConstantRange, VkQueue, VkQueueFamilyProperties, VkSampler, VkSamplerCreateInfo,
    VkSamplerYcbcrConversion, VkSamplerYcbcrConversionCreateInfo, VkSamplerYcbcrConversionInfo,
    VkSamplerYcbcrModelConversion, VkSamplerYcbcrRange, VkSubmitInfo, VkSubresourceLayout,
    VkWriteDescriptorSet, cros_gralloc_handle, native_handle_t, nvhal_ahb_fns,
};

const FAKE_MAGIC: u32 = 0x5955_5621;
const TOL: f64 = 2.0 / 255.0;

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

#[derive(Clone, Copy)]
struct ReleaseCtx {
    dev: VkDevice,
    destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
}

// SAFETY: single-threaded test harness; `Mutex` guards access without `static mut`.
unsafe impl Send for ReleaseCtx {}

static REL_CTX: Mutex<Option<ReleaseCtx>> = Mutex::new(None);
static FAKE_LIVE: AtomicI32 = AtomicI32::new(0);

#[repr(C)]
struct FakeAhb {
    magic: u32,
    refs: i32,
    desc: AHardwareBuffer_Desc,
    h: cros_gralloc_handle,
    buf: VkBuffer,
    mem: VkDeviceMemory,
    map: MappedMem,
}

unsafe fn fake_ref<'a>(b: *const AHardwareBuffer) -> &'a FakeAhb {
    let f = b.cast::<FakeAhb>();
    // SAFETY: pointer allocated by `fake_yuv`, checked via magic.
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
    // SAFETY: pointer allocated by `fake_yuv`, checked via magic.
    let Some(r) = (unsafe { f.as_mut() }) else {
        fatal(format!("not a fake AHB {b:p}"));
    };
    if r.magic != FAKE_MAGIC {
        fatal(format!("not a fake AHB {b:p}"));
    }
    r
}

unsafe extern "C" fn fake_describe(b: *const AHardwareBuffer, d: *mut AHardwareBuffer_Desc) {
    // SAFETY: `b` is a live `FakeAhb`.
    let desc = unsafe { fake_ref(b) }.desc;
    // SAFETY: `d` is writable.
    unsafe {
        d.write(desc);
    }
}

unsafe extern "C" fn fake_handle(b: *const AHardwareBuffer) -> *const native_handle_t {
    const { assert!(std::mem::offset_of!(FakeAhb, h).is_multiple_of(align_of::<native_handle_t>())) };
    let f = b.cast::<FakeAhb>();
    // SAFETY: validate magic.
    let _checked = unsafe { fake_ref(b) };
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "cros_gralloc_handle is packed, but FakeAhb places `h` at an 8-byte aligned offset verified above"
    )]
    // SAFETY: `h` starts with `base: native_handle_t`.
    unsafe {
        (&raw const (*f).h).cast::<native_handle_t>()
    }
}

unsafe extern "C" fn fake_acquire(b: *mut AHardwareBuffer) {
    // SAFETY: `b` is a live `FakeAhb`.
    let f = unsafe { fake_mut(b) };
    f.refs += 1;
}

unsafe extern "C" fn fake_release(b: *mut AHardwareBuffer) {
    let drop_now = {
        // SAFETY: `b` is a live `FakeAhb`.
        let f = unsafe { fake_mut(b) };
        f.refs -= 1;
        f.refs <= 0
    };
    if !drop_now {
        return;
    }
    let ctx = {
        let guard = REL_CTX
            .lock()
            .unwrap_or_else(|e| fatal(format!("REL_CTX lock poisoned: {e}")));
        (*guard).unwrap_or_else(|| fatal("fake_release called without device context"))
    };
    // SAFETY: refcount reached zero; reclaim Box allocation.
    let mut boxed = unsafe { Box::from_raw(b.cast::<FakeAhb>()) };
    // SAFETY: `boxed.buf` and `boxed.mem` belong to `ctx.dev`.
    unsafe { (ctx.destroy_buf)(ctx.dev, boxed.buf, ptr::null()) };
    // SAFETY: `boxed.mem` is unbound.
    unsafe { (ctx.free_mem)(ctx.dev, boxed.mem, ptr::null()) };
    let fds = { boxed.h.fds };
    for fd in fds {
        close_fd(fd);
    }
    boxed.magic = 0;
    drop(boxed);
    FAKE_LIVE.fetch_sub(1, Ordering::Relaxed);
}

unsafe extern "C" fn fake_allocate(
    _desc: *const AHardwareBuffer_Desc,
    _out: *mut *mut AHardwareBuffer,
) -> c_int {
    // YUV export is not implemented by the HAL.
    -1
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

fn create_memfd(name: &CStr) -> c_int {
    // SAFETY: Linux `memfd_create` syscall takes a NUL-terminated name and `MFD_CLOEXEC`.
    let raw = unsafe { libc::syscall(libc::SYS_memfd_create, name.as_ptr(), libc::MFD_CLOEXEC) };
    c_int::try_from(raw).unwrap_or(-1)
}

struct YuvDev {
    dev: VkDevice,
    qfi: u32,
    queue: VkQueue,
    pool: VkCommandPool,
    cmd: VkCommandBuffer,
    memprops: VkPhysicalDeviceMemoryProperties,
    create_img: <PFN_vkCreateImage as VkPfn>::Fn,
    destroy_img: <PFN_vkDestroyImage as VkPfn>::Fn,
    alloc_mem: <PFN_vkAllocateMemory as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    bind_img: <PFN_vkBindImageMemory as VkPfn>::Fn,
    get_mem_fd: <PFN_vkGetMemoryFdKHR as VkPfn>::Fn,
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
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    queue_wait: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
    create_view: <PFN_vkCreateImageView as VkPfn>::Fn,
    destroy_view: <PFN_vkDestroyImageView as VkPfn>::Fn,
    get_ahb_props: <PFN_vkGetAndroidHardwareBufferPropertiesANDROID as VkPfn>::Fn,
    create_ycbcr: <PFN_vkCreateSamplerYcbcrConversion as VkPfn>::Fn,
    destroy_ycbcr: <PFN_vkDestroySamplerYcbcrConversion as VkPfn>::Fn,
    create_sampler: <PFN_vkCreateSampler as VkPfn>::Fn,
    destroy_sampler: <PFN_vkDestroySampler as VkPfn>::Fn,
    create_dsl: <PFN_vkCreateDescriptorSetLayout as VkPfn>::Fn,
    destroy_dsl: <PFN_vkDestroyDescriptorSetLayout as VkPfn>::Fn,
    create_pl: <PFN_vkCreatePipelineLayout as VkPfn>::Fn,
    destroy_pl: <PFN_vkDestroyPipelineLayout as VkPfn>::Fn,
    create_sm: <PFN_vkCreateShaderModule as VkPfn>::Fn,
    destroy_sm: <PFN_vkDestroyShaderModule as VkPfn>::Fn,
    create_pipes: <PFN_vkCreateComputePipelines as VkPfn>::Fn,
    destroy_pipe: <PFN_vkDestroyPipeline as VkPfn>::Fn,
    create_dp: <PFN_vkCreateDescriptorPool as VkPfn>::Fn,
    destroy_dp: <PFN_vkDestroyDescriptorPool as VkPfn>::Fn,
    alloc_ds: <PFN_vkAllocateDescriptorSets as VkPfn>::Fn,
    update_ds: <PFN_vkUpdateDescriptorSets as VkPfn>::Fn,
    cmd_bind_pipe: <PFN_vkCmdBindPipeline as VkPfn>::Fn,
    cmd_bind_ds: <PFN_vkCmdBindDescriptorSets as VkPfn>::Fn,
    cmd_push: <PFN_vkCmdPushConstants as VkPfn>::Fn,
    cmd_dispatch: <PFN_vkCmdDispatch as VkPfn>::Fn,
    get_img_reqs: <PFN_vkGetImageMemoryRequirements as VkPfn>::Fn,
    get_img_reqs2: <PFN_vkGetImageMemoryRequirements2 as VkPfn>::Fn,
}

impl YuvDev {
    fn yuv_image(
        &self,
        fourcc: u32,
        w: u32,
        h: u32,
        strides: [u32; 2],
        offsets: [u64; 2],
        disjoint: bool,
    ) -> VkImage {
        let planes = [
            VkSubresourceLayout {
                offset: offsets[0],
                size: 0,
                rowPitch: u64::from(strides[0]),
                arrayPitch: 0,
                depthPitch: 0,
            },
            VkSubresourceLayout {
                offset: offsets[1],
                size: 0,
                rowPitch: u64::from(strides[1]),
                arrayPitch: 0,
                depthPitch: 0,
            },
        ];
        let ex = VkImageDrmFormatModifierExplicitCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            pNext: ptr::null(),
            drmFormatModifier: VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR,
            drmFormatModifierPlaneCount: 2,
            pPlaneLayouts: planes.as_ptr(),
        };
        let emi = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: (&raw const ex).cast::<c_void>(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let fmt = if fourcc == VK_TEST_SYS_DRM_FORMAT_P010 {
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        } else {
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
        };
        let ici = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: (&raw const emi).cast::<c_void>(),
            flags: if disjoint {
                VK_IMAGE_CREATE_DISJOINT_BIT
            } else {
                0
            },
            imageType: VK_IMAGE_TYPE_2D,
            format: fmt,
            extent: VkExtent3D {
                width: w,
                height: h,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut img: VkImage = vk_null();
        // SAFETY: `ici` is valid.
        must("vkCreateImage(yuv)", unsafe {
            (self.create_img)(self.dev, &raw const ici, ptr::null(), &raw mut img)
        });
        img
    }

    fn gralloc_plane_layout(
        &self,
        fourcc: u32,
        w: u32,
        h: u32,
        strides: [u32; 2],
        offsets: &mut [u32; 2],
    ) -> u64 {
        let img = self.yuv_image(fourcc, w, h, strides, [0, 0], true);
        // SAFETY: plain C structs.
        let mut preq = [unsafe { zeroed::<VkMemoryRequirements>() }; 2];
        for (p, slot) in preq.iter_mut().enumerate() {
            let pi = VkImagePlaneMemoryRequirementsInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
                pNext: ptr::null(),
                planeAspect: if p == 0 {
                    VK_IMAGE_ASPECT_PLANE_0_BIT
                } else {
                    VK_IMAGE_ASPECT_PLANE_1_BIT
                },
            };
            let mi = VkImageMemoryRequirementsInfo2 {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
                pNext: (&raw const pi).cast::<c_void>(),
                image: img,
            };
            let mut mr = VkMemoryRequirements2 {
                sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                pNext: ptr::null_mut(),
                // SAFETY: plain C struct.
                memoryRequirements: unsafe { zeroed() },
            };
            // SAFETY: `img` is a disjoint YUV image.
            unsafe { (self.get_img_reqs2)(self.dev, &raw const mi, &raw mut mr) };
            *slot = mr.memoryRequirements;
        }
        // SAFETY: `img` is temporary.
        unsafe { (self.destroy_img)(self.dev, img, ptr::null()) };
        let mut off = [0_u64; 2];
        let mut end = 0_u64;
        for p in 0..2 {
            let a = preq[p].alignment.max(1);
            let min_off = u64::from(offsets[p]).max(end);
            off[p] = align_up_u64(min_off, a);
            end = off[p] + preq[p].size;
            offsets[p] = u32::try_from(off[p]).unwrap_or(u32::MAX);
        }
        let img2 = self.yuv_image(fourcc, w, h, strides, off, false);
        // SAFETY: plain C struct.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `img2` is valid.
        unsafe { (self.get_img_reqs)(self.dev, img2, &raw mut mr) };
        // SAFETY: `img2` is temporary.
        unsafe { (self.destroy_img)(self.dev, img2, ptr::null()) };
        mr.size.max(end)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "allocates fake gralloc dma-buf carrier, metadata memfd, and cros_gralloc_handle"
    )]
    fn fake_yuv(
        &self,
        fourcc: u32,
        w: u32,
        h: u32,
        luma_rows: u32,
        extra_offset: u32,
        dataspace: i64,
    ) -> *mut FakeAhb {
        let bpc = if fourcc == VK_TEST_SYS_DRM_FORMAT_P010 {
            2
        } else {
            1
        };
        let stride = align_up_u32(w * bpc, 256);
        let strides = [stride, stride];
        let mut offsets = [0_u32, stride * luma_rows + extra_offset];
        let total_size = self.gralloc_plane_layout(fourcc, w, h, strides, &mut offsets);
        let off1 = offsets[1];
        let size1 = stride * h.div_ceil(2);
        let carrier = align_up_u64(total_size, 4096);

        let eb = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&raw const eb).cast::<c_void>(),
            flags: 0,
            size: carrier,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: VkBuffer = vk_null();
        // SAFETY: `bci` is valid.
        must("vkCreateBuffer(yuv carrier)", unsafe {
            (self.create_buf)(self.dev, &raw const bci, ptr::null(), &raw mut buf)
        });
        // SAFETY: plain C struct.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `buf` is valid.
        unsafe { (self.get_buf_reqs)(self.dev, buf, &raw mut mr) };
        let mtype = find_memory_type(
            &self.memprops,
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
        )
        .unwrap_or_else(|| fatal("no host-coherent memory type for YUV carrier"));
        let ex = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const ex).cast::<c_void>(),
            allocationSize: mr.size,
            memoryTypeIndex: mtype,
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        must("vkAllocateMemory(yuv carrier)", unsafe {
            (self.alloc_mem)(self.dev, &raw const mai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `buf` and `mem` are valid.
        must("vkBindBufferMemory(yuv carrier)", unsafe {
            (self.bind_buf)(self.dev, buf, mem, 0)
        });
        let mut raw_map: *mut c_void = ptr::null_mut();
        // SAFETY: `mem` is host-visible.
        must("vkMapMemory(yuv carrier)", unsafe {
            (self.map_mem)(self.dev, mem, 0, VK_WHOLE_SIZE, 0, &raw mut raw_map)
        });
        let map_len = usize::try_from(carrier).unwrap_or_else(|_| fatal("carrier size overflow"));
        // SAFETY: `raw_map` covers `carrier` mapped bytes.
        let map = unsafe { MappedMem::new(raw_map, map_len) }.unwrap_or_else(|e| fatal(e));

        let mut fd = -1_i32;
        let gfi = VkMemoryGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            memory: mem,
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        // SAFETY: `mem` is exportable dma-buf memory.
        must("vkGetMemoryFdKHR", unsafe {
            (self.get_mem_fd)(self.dev, &raw const gfi, &raw mut fd)
        });
        // SAFETY: `fd` is a valid open descriptor.
        let fd1 = unsafe { libc::dup(fd) };

        // SAFETY: plain C struct.
        let mut handle: cros_gralloc_handle = unsafe { zeroed() };
        handle.fds = [-1; 5];
        handle.fds[0] = fd;
        handle.fds[1] = fd1;
        let mut nfds = 2_i32;
        if dataspace >= 0 {
            let rsize = 4096_usize;
            let md = create_memfd(c"cros-gralloc4-metadata");
            // SAFETY: `md` is a valid memfd when `>= 0`.
            if md < 0 || unsafe { libc::ftruncate(md, 4096) } != 0 {
                fatal("memfd");
            }
            // SAFETY: mapping 4096 bytes of `md` read/write.
            let m = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    rsize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    md,
                    0,
                )
            };
            if m == libc::MAP_FAILED {
                fatal("mmap memfd");
            }
            let ds = i32::try_from(dataspace).unwrap_or(0);
            // SAFETY: offset 1028 fits inside 4096-byte `m`.
            let ds_dst = unsafe { m.cast::<u8>().add(1028) };
            // SAFETY: `ds_dst` is valid for 4 writable bytes.
            unsafe {
                ptr::copy_nonoverlapping(ds.to_ne_bytes().as_ptr(), ds_dst, 4);
            }
            // SAFETY: unmapping `m` with its exact length.
            let _um = unsafe { libc::munmap(m, rsize) };
            handle.fds[2] = md;
            handle.reserved_region_size = u64_from_usize(rsize);
            nfds = 3;
        }
        handle.base.version = VK_TEST_SYS_NATIVE_HANDLE_T_SIZE.cast_signed();
        handle.base.numFds = nfds;
        handle.base.numInts = VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL.cast_signed() - nfds;
        handle.strides[0] = stride;
        handle.strides[1] = stride;
        handle.offsets[0] = 0;
        handle.offsets[1] = off1;
        handle.sizes[0] = stride * h;
        handle.sizes[1] = size1;
        handle.width = w;
        handle.height = h;
        handle.format = fourcc;
        handle.format_modifier = VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR;
        handle.magic = CROS_GRALLOC_MAGIC;
        handle.num_planes = 2;
        handle.total_size = total_size;

        let droid_fmt = if fourcc == VK_TEST_SYS_DRM_FORMAT_P010 {
            AHARDWAREBUFFER_FORMAT_YCbCr_P010
        } else {
            AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420
        };
        let desc = AHardwareBuffer_Desc {
            width: w,
            height: h,
            layers: 1,
            format: droid_fmt,
            usage: ahb_usage_u64(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE),
            stride: w,
            rfu0: 0,
            rfu1: 0,
        };
        handle.droid_format = desc.format.cast_signed();
        handle.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE
            .to_le_bytes()
            .first_chunk::<4>()
            .map_or(0, |b| u32::from_le_bytes(*b).cast_signed());

        FAKE_LIVE.fetch_add(1, Ordering::Relaxed);
        Box::into_raw(Box::new(FakeAhb {
            magic: FAKE_MAGIC,
            refs: 1,
            desc,
            h: handle,
            buf,
            mem,
            map,
        }))
    }
}

fn fill_yuv(ahb: &FakeAhb) {
    let p010 = { ahb.h.format } == VK_TEST_SYS_DRM_FORMAT_P010;
    let width = { ahb.h.width };
    let height = { ahb.h.height };
    let s0 = usize_from_u32(ahb.h.strides[0]);
    let s1 = usize_from_u32(ahb.h.strides[1]);
    let off1 = usize_from_u32(ahb.h.offsets[1]);
    for y in 0..height {
        let row = usize_from_u32(y) * s0;
        for x in 0..width {
            let luma = pat_y(x, y);
            let xi = usize_from_u32(x);
            if p010 {
                let sample = u16::try_from((luma * 4 + (x & 3)) << 6).unwrap_or(0);
                ahb.map.write_bytes(row + xi * 2, &sample.to_le_bytes());
            } else {
                ahb.map.write_u8(row + xi, u8::try_from(luma).unwrap_or(0));
            }
        }
    }
    for y in 0..height.div_ceil(2) {
        let row = off1 + usize_from_u32(y) * s1;
        for x in 0..width.div_ceil(2) {
            let cb = pat_u(x, y);
            let cr = pat_v(x, y);
            let xi = usize_from_u32(x);
            if p010 {
                let uu = u16::try_from((cb * 4 + (y & 3)) << 6).unwrap_or(0);
                let vv = u16::try_from((cr * 4) << 6).unwrap_or(0);
                ahb.map.write_bytes(row + xi * 4, &uu.to_le_bytes());
                ahb.map.write_bytes(row + xi * 4 + 2, &vv.to_le_bytes());
            } else {
                ahb.map
                    .write_u8(row + xi * 2, u8::try_from(cb).unwrap_or(0));
                ahb.map
                    .write_u8(row + xi * 2 + 1, u8::try_from(cr).unwrap_or(0));
            }
        }
    }
}

struct YCase {
    name: &'static str,
    fourcc: u32,
    w: u32,
    h: u32,
    luma_rows: u32,
    extra: u32,
    dataspace: i64,
    want_model: VkSamplerYcbcrModelConversion,
    want_range: VkSamplerYcbcrRange,
    chroma: VkFilter,
}

#[expect(
    clippy::too_many_lines,
    reason = "single NV12/P010 import, YCbCr sampling compute pass, and CPU reference comparison"
)]
fn run_case(d: &YuvDev, c: &YCase, checks: &mut Checks) {
    let fmt_name = if c.fourcc == VK_TEST_SYS_DRM_FORMAT_P010 {
        "P010"
    } else {
        "NV12"
    };
    let ds_prefix = if c.dataspace < 0 { "none " } else { "" };
    let ds_val = if c.dataspace < 0 { 0 } else { c.dataspace };
    let filt_name = if c.chroma == VK_FILTER_LINEAR {
        "LINEAR"
    } else {
        "NEAREST"
    };
    outln(format_args!(
        "case {}: {fmt_name} {}x{}, CbCr at pitch*{}+{}, dataspace {ds_prefix}{ds_val:#x}, chroma filter {filt_name}",
        c.name, c.w, c.h, c.luma_rows, c.extra
    ));

    let f_ptr = d.fake_yuv(c.fourcc, c.w, c.h, c.luma_rows, c.extra, c.dataspace);
    let (off1, stride0, total_size) = {
        // SAFETY: `f_ptr` was just allocated by `fake_yuv`.
        let f = unsafe { &*f_ptr };
        fill_yuv(f);
        (f.h.offsets[1], f.h.strides[0], f.h.total_size)
    };
    outln(format_args!(
        "  gralloc layout: CbCr at {off1}, pitch {stride0}, {} B buffer (handle total_size {total_size})",
        align_up_u64(total_size, 4096)
    ));

    let ahb = f_ptr.cast::<AHardwareBuffer>();
    let want_fmt = if c.fourcc == VK_TEST_SYS_DRM_FORMAT_P010 {
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
    } else {
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
    };
    let mut fp = VkAndroidHardwareBufferFormatPropertiesANDROID {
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
    let mut pp = VkAndroidHardwareBufferPropertiesANDROID {
        sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
        pNext: (&raw mut fp).cast::<c_void>(),
        allocationSize: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `ahb` is valid.
    let r = unsafe { (d.get_ahb_props)(d.dev, ahb, &raw mut pp) };
    let need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT;
    let want_ext_fmt = u64::from(want_fmt);
    checks.check(
        r == VK_SUCCESS
            && fp.format == VK_FORMAT_UNDEFINED
            && fp.externalFormat == want_ext_fmt
            && (fp.formatFeatures & need) == need
            && pp.allocationSize >= total_size
            && pp.memoryTypeBits != 0,
        format_args!(
            "properties: r {r}, format {} (UNDEFINED), externalFormat {} (VkFormat {want_fmt}), features {:#x}, {} B, types {:#x}",
            fp.format, fp.externalFormat, fp.formatFeatures, pp.allocationSize, pp.memoryTypeBits
        ),
    );
    checks.check(
        fp.suggestedYcbcrModel == c.want_model
            && fp.suggestedYcbcrRange == c.want_range
            && fp.suggestedXChromaOffset == VK_CHROMA_LOCATION_MIDPOINT
            && fp.suggestedYChromaOffset == VK_CHROMA_LOCATION_MIDPOINT,
        format_args!(
            "suggested model {} range {} chroma {}/{} (want model {} range {}, midpoint)",
            fp.suggestedYcbcrModel,
            fp.suggestedYcbcrRange,
            fp.suggestedXChromaOffset,
            fp.suggestedYChromaOffset,
            c.want_model,
            c.want_range
        ),
    );
    if r != VK_SUCCESS {
        // SAFETY: release `ahb`.
        unsafe { fake_release(ahb) };
        return;
    }

    let xf = VkExternalFormatANDROID {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
        pNext: ptr::null_mut(),
        externalFormat: fp.externalFormat,
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const xf).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_UNDEFINED,
        extent: VkExtent3D {
            width: c.w,
            height: c.h,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut img: VkImage = vk_null();
    // SAFETY: `ici` is valid.
    must("vkCreateImage", unsafe {
        (d.create_img)(d.dev, &raw const ici, ptr::null(), &raw mut img)
    });
    let imp = VkImportAndroidHardwareBufferInfoANDROID {
        sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
        pNext: ptr::null(),
        buffer: ahb,
    };
    let ded = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: (&raw const imp).cast::<c_void>(),
        image: img,
        buffer: vk_null(),
    };
    let mtype = pp.memoryTypeBits.trailing_zeros();
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const ded).cast::<c_void>(),
        allocationSize: pp.allocationSize,
        memoryTypeIndex: mtype,
    };
    let mut mem: VkDeviceMemory = vk_null();
    // SAFETY: `mai` is valid.
    let alloc_r = unsafe { (d.alloc_mem)(d.dev, &raw const mai, ptr::null(), &raw mut mem) };
    checks.check(
        alloc_r == VK_SUCCESS,
        format_args!("vkAllocateMemory(import AHB, dedicated, type {mtype}) -> {alloc_r}"),
    );
    if alloc_r != VK_SUCCESS {
        // SAFETY: clean up on failure.
        unsafe { (d.destroy_img)(d.dev, img, ptr::null()) };
        // SAFETY: release `ahb`.
        unsafe { fake_release(ahb) };
        return;
    }
    // SAFETY: `img` and `mem` are valid.
    must("vkBindImageMemory", unsafe {
        (d.bind_img)(d.dev, img, mem, 0)
    });

    let yci = VkSamplerYcbcrConversionCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
        pNext: (&raw const xf).cast::<c_void>(),
        format: VK_FORMAT_UNDEFINED,
        ycbcrModel: fp.suggestedYcbcrModel,
        ycbcrRange: fp.suggestedYcbcrRange,
        components: fp.samplerYcbcrConversionComponents,
        xChromaOffset: fp.suggestedXChromaOffset,
        yChromaOffset: fp.suggestedYChromaOffset,
        chromaFilter: c.chroma,
        forceExplicitReconstruction: 0,
    };
    let mut conv: VkSamplerYcbcrConversion = vk_null();
    // SAFETY: `yci` is valid.
    must("vkCreateSamplerYcbcrConversion", unsafe {
        (d.create_ycbcr)(d.dev, &raw const yci, ptr::null(), &raw mut conv)
    });
    let cvi = VkSamplerYcbcrConversionInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
        pNext: ptr::null(),
        conversion: conv,
    };
    let sci = VkSamplerCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: (&raw const cvi).cast::<c_void>(),
        flags: 0,
        magFilter: VK_FILTER_NEAREST,
        minFilter: VK_FILTER_NEAREST,
        mipmapMode: 0,
        addressModeU: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeV: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeW: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        mipLodBias: 0.0,
        anisotropyEnable: 0,
        maxAnisotropy: 0.0,
        compareEnable: 0,
        compareOp: 0,
        minLod: 0.0,
        maxLod: 0.0,
        borderColor: 0,
        unnormalizedCoordinates: 0,
    };
    let mut smp: VkSampler = vk_null();
    // SAFETY: `sci` is valid.
    must("vkCreateSampler", unsafe {
        (d.create_sampler)(d.dev, &raw const sci, ptr::null(), &raw mut smp)
    });
    let vci = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: (&raw const cvi).cast::<c_void>(),
        flags: 0,
        image: img,
        viewType: VK_IMAGE_VIEW_TYPE_2D,
        format: VK_FORMAT_UNDEFINED,
        // SAFETY: identity swizzle is zero.
        components: unsafe { zeroed() },
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    let mut view: VkImageView = vk_null();
    // SAFETY: `vci` is valid.
    must("vkCreateImageView", unsafe {
        (d.create_view)(d.dev, &raw const vci, ptr::null(), &raw mut view)
    });

    let bindings = [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: &raw const smp,
        },
        VkDescriptorSetLayoutBinding {
            binding: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: ptr::null(),
        },
    ];
    let dl = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        bindingCount: 2,
        pBindings: bindings.as_ptr(),
    };
    let mut dsl: VkDescriptorSetLayout = vk_null();
    // SAFETY: `dl` is valid.
    must("vkCreateDescriptorSetLayout", unsafe {
        (d.create_dsl)(d.dev, &raw const dl, ptr::null(), &raw mut dsl)
    });
    let pcr = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: 8,
    };
    let plci = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &raw const dsl,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &raw const pcr,
    };
    let mut pl: VkPipelineLayout = vk_null();
    // SAFETY: `plci` is valid.
    must("vkCreatePipelineLayout", unsafe {
        (d.create_pl)(d.dev, &raw const plci, ptr::null(), &raw mut pl)
    });
    // SAFETY: `d.dev` and `AHB_YUV_SPV` are valid.
    let sm = unsafe { create_spirv_module_words(d.create_sm, d.dev, AHB_YUV_SPV) }
        .unwrap_or_else(|e| fatal(e));
    let cpci = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: sm,
            pName: c"main".as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        layout: pl,
        basePipelineHandle: vk_null(),
        basePipelineIndex: 0,
    };
    let mut pipe: VkPipeline = vk_null();
    // SAFETY: `cpci` is valid.
    must("vkCreateComputePipelines", unsafe {
        (d.create_pipes)(
            d.dev,
            vk_null(),
            1,
            &raw const cpci,
            ptr::null(),
            &raw mut pipe,
        )
    });
    let ps = [
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 1,
        },
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 1,
        },
    ];
    let dpci = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        maxSets: 1,
        poolSizeCount: 2,
        pPoolSizes: ps.as_ptr(),
    };
    let mut dpool: VkDescriptorPool = vk_null();
    // SAFETY: `dpci` is valid.
    must("vkCreateDescriptorPool", unsafe {
        (d.create_dp)(d.dev, &raw const dpci, ptr::null(), &raw mut dpool)
    });
    let dsai = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: ptr::null(),
        descriptorPool: dpool,
        descriptorSetCount: 1,
        pSetLayouts: &raw const dsl,
    };
    let mut set: VkDescriptorSet = vk_null();
    // SAFETY: `dsai` is valid.
    must("vkAllocateDescriptorSets", unsafe {
        (d.alloc_ds)(d.dev, &raw const dsai, &raw mut set)
    });

    let osize_usize = usize_from_u32(c.w) * usize_from_u32(c.h) * 16;
    let obci = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size: u64_from_usize(osize_usize),
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut ob: VkBuffer = vk_null();
    // SAFETY: `obci` is valid.
    must("vkCreateBuffer(out)", unsafe {
        (d.create_buf)(d.dev, &raw const obci, ptr::null(), &raw mut ob)
    });
    // SAFETY: plain C struct.
    let mut omr: VkMemoryRequirements = unsafe { zeroed() };
    // SAFETY: `ob` is valid.
    unsafe { (d.get_buf_reqs)(d.dev, ob, &raw mut omr) };
    let omtype = find_memory_type(
        &d.memprops,
        omr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0,
    )
    .unwrap_or_else(|| fatal("no host-coherent memory type for output buffer"));
    let omai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: omr.size,
        memoryTypeIndex: omtype,
    };
    let mut omem: VkDeviceMemory = vk_null();
    // SAFETY: `omai` is valid.
    must("vkAllocateMemory(out)", unsafe {
        (d.alloc_mem)(d.dev, &raw const omai, ptr::null(), &raw mut omem)
    });
    // SAFETY: `ob` and `omem` are valid.
    must("vkBindBufferMemory(out)", unsafe {
        (d.bind_buf)(d.dev, ob, omem, 0)
    });
    let mut raw_out: *mut c_void = ptr::null_mut();
    // SAFETY: `omem` is host-visible.
    must("vkMapMemory(out)", unsafe {
        (d.map_mem)(d.dev, omem, 0, VK_WHOLE_SIZE, 0, &raw mut raw_out)
    });
    // SAFETY: `raw_out` covers `osize_usize` mapped bytes.
    let out_map = unsafe { MappedMem::new(raw_out, osize_usize) }.unwrap_or_else(|e| fatal(e));
    // Fill with 0xff (NaN) so an unwritten pixel cannot pass.
    out_map.fill_u8(0xff);

    let dii = VkDescriptorImageInfo {
        sampler: vk_null(),
        imageView: view,
        imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    let dbi = VkDescriptorBufferInfo {
        buffer: ob,
        offset: 0,
        range: VK_WHOLE_SIZE,
    };
    let wr = [
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: set,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &raw const dii,
            pBufferInfo: ptr::null(),
            pTexelBufferView: ptr::null(),
        },
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: set,
            dstBinding: 1,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pImageInfo: ptr::null(),
            pBufferInfo: &raw const dbi,
            pTexelBufferView: ptr::null(),
        },
    ];
    // SAFETY: `wr` entries are valid.
    unsafe { (d.update_ds)(d.dev, 2, wr.as_ptr(), 0, ptr::null()) };

    // SAFETY: `d.cmd` is resettable.
    must("vkResetCommandBuffer", unsafe { (d.reset_cmd)(d.cmd, 0) });
    let cbbi = VkCommandBufferBeginInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        pInheritanceInfo: ptr::null(),
    };
    // SAFETY: `d.cmd` is reset.
    must("vkBeginCommandBuffer", unsafe {
        (d.begin_cmd)(d.cmd, &raw const cbbi)
    });
    let ib = VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: 0,
        dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
        oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        newLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT,
        dstQueueFamilyIndex: d.qfi,
        image: img,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    // SAFETY: `d.cmd` is recording.
    unsafe {
        (d.cmd_barrier)(
            d.cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &raw const ib,
        );
    }
    // SAFETY: `pipe` is valid.
    unsafe { (d.cmd_bind_pipe)(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe) };
    // SAFETY: `pl` and `set` are valid.
    unsafe {
        (d.cmd_bind_ds)(
            d.cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pl,
            0,
            1,
            &raw const set,
            0,
            ptr::null(),
        );
    }
    let pc = [c.w, c.h];
    // SAFETY: `pc` is 8 bytes matching the push-constant range.
    unsafe {
        (d.cmd_push)(
            d.cmd,
            pl,
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            8,
            pc.as_ptr().cast::<c_void>(),
        );
    }
    // SAFETY: dispatch grid covers `c.w x c.h`.
    unsafe { (d.cmd_dispatch)(d.cmd, c.w.div_ceil(8), c.h.div_ceil(8), 1) };
    let bb = VkBufferMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
        dstAccessMask: VK_ACCESS_HOST_READ_BIT,
        srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
        buffer: ob,
        offset: 0,
        size: VK_WHOLE_SIZE,
    };
    // SAFETY: `d.cmd` is recording.
    unsafe {
        (d.cmd_barrier)(
            d.cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            0,
            ptr::null(),
            1,
            &raw const bb,
            0,
            ptr::null(),
        );
    }
    // SAFETY: end recording.
    must("vkEndCommandBuffer", unsafe { (d.end_cmd)(d.cmd) });
    let si = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: ptr::null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: ptr::null(),
        pWaitDstStageMask: ptr::null(),
        commandBufferCount: 1,
        pCommandBuffers: &raw const d.cmd,
        signalSemaphoreCount: 0,
        pSignalSemaphores: ptr::null(),
    };
    // SAFETY: `d.queue` and `si` are valid.
    must("vkQueueSubmit", unsafe {
        (d.queue_submit)(d.queue, 1, &raw const si, vk_null())
    });
    // SAFETY: wait for GPU completion.
    must("vkQueueWaitIdle", unsafe { (d.queue_wait)(d.queue) });

    let spec = YuvSpec {
        p010: c.fourcc == VK_TEST_SYS_DRM_FORMAT_P010,
        width: c.w,
        height: c.h,
        model: fp.suggestedYcbcrModel,
        range: fp.suggestedYcbcrRange,
        chroma: c.chroma,
    };
    let mut out_bytes = vec![0_u8; osize_usize];
    out_map.read_bytes(0, &mut out_bytes);
    let read_rgba = |x: u32, y: u32| -> [f64; 4] {
        let base = (usize_from_u32(y) * usize_from_u32(c.w) + usize_from_u32(x)) * 16;
        let mut res = [0.0_f64; 4];
        for (k, slot) in res.iter_mut().enumerate() {
            let off = base + k * 4;
            let f = f32::from_le_bytes([
                out_bytes[off],
                out_bytes[off + 1],
                out_bytes[off + 2],
                out_bytes[off + 3],
            ]);
            *slot = f64::from(f);
        }
        res
    };

    let mut maxd = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut bad = 0_u32;
    let mut worst_x = 0_u32;
    let mut worst_y = 0_u32;
    for y in 0..c.h {
        for x in 0..c.w {
            let rref = reference_rgb(spec, x, y);
            let gpu = read_rgba(x, y);
            for k in 0..3 {
                let clamped = if gpu[k].is_nan() {
                    99.0
                } else {
                    gpu[k].clamp(0.0, 1.0)
                };
                let diff = (clamped - rref[k]).abs();
                sum += diff;
                if diff > maxd {
                    maxd = diff;
                    worst_x = x;
                    worst_y = y;
                }
                if diff > TOL {
                    bad += 1;
                }
            }
            if gpu[3].is_nan() || (gpu[3] - 1.0).abs() > 1e-6 {
                bad += 1;
            }
        }
    }
    let worst_ref = reference_rgb(spec, worst_x, worst_y);
    let worst_gpu = read_rgba(worst_x, worst_y);
    let px_count = c.w * c.h;
    checks.check(
        bad == 0,
        format_args!(
            "{px_count} px x RGB vs CPU reference: max |d| {:.3}/255 (mean {:.4}/255), {bad} component(s) over {:.0}/255; worst ({worst_x},{worst_y}) GPU {:.4} {:.4} {:.4} CPU {:.4} {:.4} {:.4}",
            maxd * 255.0,
            sum * 255.0 / (3.0 * f64::from(px_count)),
            TOL * 255.0,
            worst_gpu[0],
            worst_gpu[1],
            worst_gpu[2],
            worst_ref[0],
            worst_ref[1],
            worst_ref[2]
        ),
    );

    // SAFETY: queue is idle; destroy all case objects.
    unsafe { (d.destroy_buf)(d.dev, ob, ptr::null()) };
    // SAFETY: `omem` unbound.
    unsafe { (d.free_mem)(d.dev, omem, ptr::null()) };
    // SAFETY: `dpool` idle.
    unsafe { (d.destroy_dp)(d.dev, dpool, ptr::null()) };
    // SAFETY: `pipe` idle.
    unsafe { (d.destroy_pipe)(d.dev, pipe, ptr::null()) };
    // SAFETY: `sm` idle.
    unsafe { (d.destroy_sm)(d.dev, sm, ptr::null()) };
    // SAFETY: `pl` idle.
    unsafe { (d.destroy_pl)(d.dev, pl, ptr::null()) };
    // SAFETY: `dsl` idle.
    unsafe { (d.destroy_dsl)(d.dev, dsl, ptr::null()) };
    // SAFETY: `view` idle.
    unsafe { (d.destroy_view)(d.dev, view, ptr::null()) };
    // SAFETY: `smp` idle.
    unsafe { (d.destroy_sampler)(d.dev, smp, ptr::null()) };
    // SAFETY: `conv` idle.
    unsafe { (d.destroy_ycbcr)(d.dev, conv, ptr::null()) };
    // SAFETY: `img` idle.
    unsafe { (d.destroy_img)(d.dev, img, ptr::null()) };
    // SAFETY: `mem` idle.
    unsafe { (d.free_mem)(d.dev, mem, ptr::null()) };
    // SAFETY: release `ahb`.
    unsafe { fake_release(ahb) };
}

#[expect(
    clippy::too_many_lines,
    reason = "negative NV12 handle validation checks (modifier, disjoint fd, misaligned plane)"
)]
fn run_negative(d: &YuvDev, checks: &mut Checks) {
    outln(format_args!("negative cases"));
    let f_ptr = d.fake_yuv(VK_TEST_SYS_DRM_FORMAT_NV12, 256, 120, 120, 0, -1);
    let ahb = f_ptr.cast::<AHardwareBuffer>();
    let mut fp = VkAndroidHardwareBufferFormatPropertiesANDROID {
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
    let mut pp = VkAndroidHardwareBufferPropertiesANDROID {
        sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
        pNext: (&raw mut fp).cast::<c_void>(),
        allocationSize: 0,
        memoryTypeBits: 0,
    };

    // SAFETY: mutate `f_ptr` exclusively between HAL calls.
    unsafe {
        (*f_ptr).h.format_modifier = 0x0300_0000_0060_6014;
    }
    // SAFETY: negative block-linear NV12 query.
    let r_mod = unsafe { (d.get_ahb_props)(d.dev, ahb, &raw mut pp) };
    checks.check(
        r_mod == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!(
            "NV12 handle with a block-linear modifier -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        ),
    );
    // SAFETY: restore linear modifier.
    unsafe {
        (*f_ptr).h.format_modifier = VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR;
    }

    // SAFETY: read plane 1 fd.
    let keep = unsafe { (*f_ptr).h.fds[1] };
    let other = create_memfd(c"not-the-dmabuf");
    // SAFETY: swap plane 1 fd temporarily.
    unsafe {
        (*f_ptr).h.fds[1] = other;
    }
    // SAFETY: negative disjoint plane 1 fd query.
    let r_fd = unsafe { (d.get_ahb_props)(d.dev, ahb, &raw mut pp) };
    checks.check(
        r_fd == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!(
            "NV12 handle whose plane 1 fd is another buffer (disjoint) -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        ),
    );
    // SAFETY: restore plane 1 fd.
    unsafe {
        (*f_ptr).h.fds[1] = keep;
    }
    close_fd(other);

    // SAFETY: read plane 1 offset.
    let off = unsafe { (*f_ptr).h.offsets[1] };
    let bad_off = off + 16;
    // SAFETY: set misaligned plane 1 offset.
    unsafe {
        (*f_ptr).h.offsets[1] = bad_off;
    }
    // SAFETY: `ahb` is valid.
    must("vkGetAndroidHardwareBufferPropertiesANDROID", unsafe {
        (d.get_ahb_props)(d.dev, ahb, &raw mut pp)
    });
    let xf = VkExternalFormatANDROID {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
        pNext: ptr::null_mut(),
        externalFormat: fp.externalFormat,
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const xf).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_UNDEFINED,
        extent: VkExtent3D {
            width: 256,
            height: 120,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_SAMPLED_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut img: VkImage = vk_null();
    // SAFETY: `ici` is valid.
    must("vkCreateImage(neg)", unsafe {
        (d.create_img)(d.dev, &raw const ici, ptr::null(), &raw mut img)
    });
    let imp = VkImportAndroidHardwareBufferInfoANDROID {
        sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
        pNext: ptr::null(),
        buffer: ahb,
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
        allocationSize: pp.allocationSize,
        memoryTypeIndex: pp.memoryTypeBits.trailing_zeros(),
    };
    let mut mem: VkDeviceMemory = vk_null();
    // SAFETY: negative misaligned plane offset test.
    let r_align = unsafe { (d.alloc_mem)(d.dev, &raw const mai, ptr::null(), &raw mut mem) };
    checks.check(
        r_align == VK_ERROR_INVALID_EXTERNAL_HANDLE,
        format_args!(
            "CbCr plane offset {bad_off} (off the per-plane alignment) -> vkAllocateMemory VK_ERROR_INVALID_EXTERNAL_HANDLE (got {r_align})"
        ),
    );
    if r_align == VK_SUCCESS {
        // SAFETY: free unexpectedly succeeded allocation.
        unsafe { (d.free_mem)(d.dev, mem, ptr::null()) };
    }
    // SAFETY: destroy `img`.
    unsafe { (d.destroy_img)(d.dev, img, ptr::null()) };
    // SAFETY: restore offset before releasing `ahb`.
    unsafe {
        (*f_ptr).h.offsets[1] = off;
    }
    // SAFETY: release `ahb`.
    unsafe { fake_release(ahb) };
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential HAL setup, YUV format queries, 6 positive cases, negative cases, and 50-cycle leak check"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(e);
    }
    let args: Vec<String> = env::args().collect();
    let halpath = args
        .get(1)
        .map_or("out/host/vulkan.nvidia.so", String::as_str);
    outln(format_args!("ahb-yuv: HAL {halpath}"));

    let hal = HalSession::open(halpath, false).unwrap_or_else(|e| fatal(e));
    let gipa = hal.gipa().unwrap_or_else(|e| fatal(e));
    let create_inst = hal.create_instance().unwrap_or_else(|e| fatal(e));

    let ai = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"ahb-yuv".as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_3,
    };
    let ici = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &raw const ai,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    let mut inst: VkInstance = vk_null();
    // SAFETY: `ici` is valid.
    must("hal->CreateInstance", unsafe {
        create_inst(&raw const ici, ptr::null(), &raw mut inst)
    });

    // SAFETY: `inst` is live.
    let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let get_pd_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let gpdfp2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFormatProperties2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceFormatProperties2",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let create_dev = unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
        .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is live.
    let destroy_inst =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
            .unwrap_or_else(|e| fatal(e));

    let mut npd = 8_u32;
    let mut pds = [vk_null::<VkPhysicalDevice>(); 8];
    // SAFETY: enumerate up to 8 physical devices.
    must("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, pds.as_mut_ptr())
    });
    // SAFETY: `pds[..npd]` belong to `inst`.
    let (pd, props) = unsafe { select_nvidia_pd(&pds[..usize_from_u32(npd)], get_pd_props) }
        .unwrap_or_else(|| fatal("no NVIDIA physical device"));
    // SAFETY: plain C struct.
    let mut memprops: VkPhysicalDeviceMemoryProperties = unsafe { zeroed() };
    // SAFETY: `pd` is valid.
    unsafe { get_mp(pd, &raw mut memprops) };
    outln(format_args!(
        "  device: {}",
        cbuf_to_string(&props.deviceName)
    ));

    let mut checks = Checks::new();
    let yf = [
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    ];
    for fmt in yf {
        // SAFETY: plain C structs.
        let mut mp = [unsafe { zeroed::<VkDrmFormatModifierProperties2EXT>() }; 16];
        let mut ml = VkDrmFormatModifierPropertiesList2EXT {
            sType: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
            pNext: ptr::null_mut(),
            drmFormatModifierCount: 16,
            pDrmFormatModifierProperties: mp.as_mut_ptr(),
        };
        let mut fp = VkFormatProperties2 {
            sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            pNext: (&raw mut ml).cast::<c_void>(),
            // SAFETY: plain C struct.
            formatProperties: unsafe { zeroed() },
        };
        // SAFETY: `pd` and `fp` are valid.
        unsafe { gpdfp2(pd, fmt, &raw mut fp) };
        let mut lin2 = false;
        let count = usize_from_u32(ml.drmFormatModifierCount.min(16));
        for prop in &mp[..count] {
            if prop.drmFormatModifier == VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR
                && prop.drmFormatModifierPlaneCount == 2
            {
                lin2 = true;
                outln(format_args!(
                    "  VkFormat {fmt}: LINEAR, 2 planes, features {:#x}",
                    prop.drmFormatModifierTilingFeatures
                ));
            }
        }
        checks.check(
            lin2,
            format_args!(
                "VkFormat {fmt} lists DRM_FORMAT_MOD_LINEAR with 2 planes ({} modifier(s))",
                ml.drmFormatModifierCount
            ),
        );
    }

    let mut nq = 16_u32;
    // SAFETY: plain C structs.
    let mut qf = [unsafe { zeroed::<VkQueueFamilyProperties>() }; 16];
    // SAFETY: query queue family properties.
    unsafe { get_qf(pd, &raw mut nq, qf.as_mut_ptr()) };
    let qfi = (0..nq)
        .find(|&i| (qf[usize_from_u32(i)].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
        .unwrap_or_else(|| fatal("no compute queue family"));
    let prio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: qfi,
        queueCount: 1,
        pQueuePriorities: &raw const prio,
    };
    let ahb_ext = CStr::from_bytes_with_nul(
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    )
    .unwrap_or(c"VK_ANDROID_external_memory_android_hardware_buffer");
    let dexts = [
        ahb_ext.as_ptr(),
        c"VK_EXT_queue_family_foreign".as_ptr(),
        c"VK_KHR_external_memory_fd".as_ptr(),
        c"VK_EXT_external_memory_dma_buf".as_ptr(),
        c"VK_EXT_image_drm_format_modifier".as_ptr(),
        c"VK_KHR_image_format_list".as_ptr(),
    ];
    // SAFETY: plain C struct.
    let mut v11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.samplerYcbcrConversion = VK_TRUE;
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: (&raw const v11).cast::<c_void>(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 6,
        ppEnabledExtensionNames: dexts.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    let mut dev: VkDevice = vk_null();
    // SAFETY: `dci` is valid.
    must("vkCreateDevice", unsafe {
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
    // SAFETY: `cpci` is valid.
    must("vkCreateCommandPool", unsafe {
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
    // SAFETY: `cbai` is valid.
    must("vkAllocateCommandBuffers", unsafe {
        alloc_cmds(dev, &raw const cbai, &raw mut cmd)
    });

    let d = YuvDev {
        dev,
        qfi,
        queue,
        pool,
        cmd,
        memprops,
        create_img: load_dp!(PFN_vkCreateImage, c"vkCreateImage"),
        destroy_img: load_dp!(PFN_vkDestroyImage, c"vkDestroyImage"),
        alloc_mem: load_dp!(PFN_vkAllocateMemory, c"vkAllocateMemory"),
        free_mem: load_dp!(PFN_vkFreeMemory, c"vkFreeMemory"),
        bind_img: load_dp!(PFN_vkBindImageMemory, c"vkBindImageMemory"),
        get_mem_fd: load_dp!(PFN_vkGetMemoryFdKHR, c"vkGetMemoryFdKHR"),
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
        queue_submit: load_dp!(PFN_vkQueueSubmit, c"vkQueueSubmit"),
        queue_wait: load_dp!(PFN_vkQueueWaitIdle, c"vkQueueWaitIdle"),
        destroy_dev: load_dp!(PFN_vkDestroyDevice, c"vkDestroyDevice"),
        create_view: load_dp!(PFN_vkCreateImageView, c"vkCreateImageView"),
        destroy_view: load_dp!(PFN_vkDestroyImageView, c"vkDestroyImageView"),
        get_ahb_props: load_dp!(
            PFN_vkGetAndroidHardwareBufferPropertiesANDROID,
            c"vkGetAndroidHardwareBufferPropertiesANDROID"
        ),
        create_ycbcr: load_dp!(
            PFN_vkCreateSamplerYcbcrConversion,
            c"vkCreateSamplerYcbcrConversion"
        ),
        destroy_ycbcr: load_dp!(
            PFN_vkDestroySamplerYcbcrConversion,
            c"vkDestroySamplerYcbcrConversion"
        ),
        create_sampler: load_dp!(PFN_vkCreateSampler, c"vkCreateSampler"),
        destroy_sampler: load_dp!(PFN_vkDestroySampler, c"vkDestroySampler"),
        create_dsl: load_dp!(
            PFN_vkCreateDescriptorSetLayout,
            c"vkCreateDescriptorSetLayout"
        ),
        destroy_dsl: load_dp!(
            PFN_vkDestroyDescriptorSetLayout,
            c"vkDestroyDescriptorSetLayout"
        ),
        create_pl: load_dp!(PFN_vkCreatePipelineLayout, c"vkCreatePipelineLayout"),
        destroy_pl: load_dp!(PFN_vkDestroyPipelineLayout, c"vkDestroyPipelineLayout"),
        create_sm: load_dp!(PFN_vkCreateShaderModule, c"vkCreateShaderModule"),
        destroy_sm: load_dp!(PFN_vkDestroyShaderModule, c"vkDestroyShaderModule"),
        create_pipes: load_dp!(PFN_vkCreateComputePipelines, c"vkCreateComputePipelines"),
        destroy_pipe: load_dp!(PFN_vkDestroyPipeline, c"vkDestroyPipeline"),
        create_dp: load_dp!(PFN_vkCreateDescriptorPool, c"vkCreateDescriptorPool"),
        destroy_dp: load_dp!(PFN_vkDestroyDescriptorPool, c"vkDestroyDescriptorPool"),
        alloc_ds: load_dp!(PFN_vkAllocateDescriptorSets, c"vkAllocateDescriptorSets"),
        update_ds: load_dp!(PFN_vkUpdateDescriptorSets, c"vkUpdateDescriptorSets"),
        cmd_bind_pipe: load_dp!(PFN_vkCmdBindPipeline, c"vkCmdBindPipeline"),
        cmd_bind_ds: load_dp!(PFN_vkCmdBindDescriptorSets, c"vkCmdBindDescriptorSets"),
        cmd_push: load_dp!(PFN_vkCmdPushConstants, c"vkCmdPushConstants"),
        cmd_dispatch: load_dp!(PFN_vkCmdDispatch, c"vkCmdDispatch"),
        get_img_reqs: load_dp!(
            PFN_vkGetImageMemoryRequirements,
            c"vkGetImageMemoryRequirements"
        ),
        get_img_reqs2: load_dp!(
            PFN_vkGetImageMemoryRequirements2,
            c"vkGetImageMemoryRequirements2"
        ),
    };

    {
        let mut guard = REL_CTX
            .lock()
            .unwrap_or_else(|e| fatal(format!("REL_CTX lock poisoned: {e}")));
        *guard = Some(ReleaseCtx {
            dev: d.dev,
            destroy_buf: d.destroy_buf,
            free_mem: d.free_mem,
        });
    }

    // Flush initial device-creation GPU work before recording fd counts.
    {
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `d.cmd` is fresh.
        must("vkBeginCommandBuffer", unsafe {
            (d.begin_cmd)(d.cmd, &raw const bi)
        });
        // SAFETY: end empty command buffer.
        must("vkEndCommandBuffer", unsafe { (d.end_cmd)(d.cmd) });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const d.cmd,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `d.queue` and `si` are valid.
        must("vkQueueSubmit", unsafe {
            (d.queue_submit)(d.queue, 1, &raw const si, vk_null())
        });
        // SAFETY: wait for queue idle.
        must("vkQueueWaitIdle", unsafe { (d.queue_wait)(d.queue) });
    }

    let fds0 = open_fd_count().unwrap_or(0);
    // Dataspace values (graphics-common Dataspace.aidl): STANDARD << 16 | TRANSFER << 22 | RANGE << 27.
    let bt601_625_limited = (2_i64 << 16) | (3_i64 << 22) | (2_i64 << 27);
    let bt2020_limited = (6_i64 << 16) | (7_i64 << 22) | (2_i64 << 27);
    let bt709_full = (1_i64 << 16) | (3_i64 << 22) | (1_i64 << 27);
    let cases = [
        YCase {
            name: "nv12-gralloc-nearest",
            fourcc: VK_TEST_SYS_DRM_FORMAT_NV12,
            w: 854,
            h: 480,
            luma_rows: 480,
            extra: 0,
            dataspace: -1,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_NEAREST,
        },
        YCase {
            name: "nv12-gralloc-linear",
            fourcc: VK_TEST_SYS_DRM_FORMAT_NV12,
            w: 854,
            h: 480,
            luma_rows: 480,
            extra: 0,
            dataspace: -1,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_LINEAR,
        },
        YCase {
            name: "nv12-1080p-padded-bt601",
            fourcc: VK_TEST_SYS_DRM_FORMAT_NV12,
            w: 1920,
            h: 1080,
            luma_rows: 1088,
            extra: 0,
            dataspace: bt601_625_limited,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_LINEAR,
        },
        YCase {
            name: "nv12-odd-chroma-rows-gap-709full",
            fourcc: VK_TEST_SYS_DRM_FORMAT_NV12,
            w: 640,
            h: 362,
            luma_rows: 362,
            extra: 8192,
            dataspace: bt709_full,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
            chroma: VK_FILTER_NEAREST,
        },
        YCase {
            name: "p010-gralloc-bt2020",
            fourcc: VK_TEST_SYS_DRM_FORMAT_P010,
            w: 640,
            h: 360,
            luma_rows: 360,
            extra: 0,
            dataspace: bt2020_limited,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_NEAREST,
        },
        YCase {
            name: "p010-gralloc-linear",
            fourcc: VK_TEST_SYS_DRM_FORMAT_P010,
            w: 1280,
            h: 720,
            luma_rows: 720,
            extra: 0,
            dataspace: -1,
            want_model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            want_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            chroma: VK_FILTER_LINEAR,
        },
    ];
    for c in &cases {
        run_case(&d, c, &mut checks);
    }
    run_negative(&d, &mut checks);

    // 50 import cycles must not leak fds or fake AHB references.
    for i in 0..50_u32 {
        let f_ptr = d.fake_yuv(VK_TEST_SYS_DRM_FORMAT_NV12, 320, 240, 240, 0, 0);
        let ahb = f_ptr.cast::<AHardwareBuffer>();
        let mut fp = VkAndroidHardwareBufferFormatPropertiesANDROID {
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
        let mut pp = VkAndroidHardwareBufferPropertiesANDROID {
            sType: VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID,
            pNext: (&raw mut fp).cast::<c_void>(),
            allocationSize: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `ahb` is valid.
        must("vkGetAndroidHardwareBufferPropertiesANDROID", unsafe {
            (d.get_ahb_props)(d.dev, ahb, &raw mut pp)
        });
        let xf = VkExternalFormatANDROID {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID,
            pNext: ptr::null_mut(),
            externalFormat: fp.externalFormat,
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
            format: VK_FORMAT_UNDEFINED,
            extent: VkExtent3D {
                width: 320,
                height: 240,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut img: VkImage = vk_null();
        // SAFETY: `ci` is valid.
        must("vkCreateImage(cycle)", unsafe {
            (d.create_img)(d.dev, &raw const ci, ptr::null(), &raw mut img)
        });
        let imp = VkImportAndroidHardwareBufferInfoANDROID {
            sType: VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID,
            pNext: ptr::null(),
            buffer: ahb,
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
            allocationSize: pp.allocationSize,
            memoryTypeIndex: pp.memoryTypeBits.trailing_zeros(),
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        must("vkAllocateMemory(cycle)", unsafe {
            (d.alloc_mem)(d.dev, &raw const mai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `img` and `mem` are valid.
        must("vkBindImageMemory(cycle)", unsafe {
            (d.bind_img)(d.dev, img, mem, 0)
        });
        // Memory holds its own reference; release our initial reference now.
        // SAFETY: `ahb` is valid.
        unsafe { fake_release(ahb) };
        if (i & 1) != 0 {
            // SAFETY: destroy image then free memory.
            unsafe { (d.destroy_img)(d.dev, img, ptr::null()) };
            // SAFETY: `mem` idle.
            unsafe { (d.free_mem)(d.dev, mem, ptr::null()) };
        } else {
            // SAFETY: free memory then destroy image.
            unsafe { (d.free_mem)(d.dev, mem, ptr::null()) };
            // SAFETY: `img` idle.
            unsafe { (d.destroy_img)(d.dev, img, ptr::null()) };
        }
    }

    let fds1 = open_fd_count().unwrap_or(0);
    let live_end = FAKE_LIVE.load(Ordering::Relaxed);
    checks.check(
        fds1 == fds0 && live_end == 0,
        format_args!("50 import cycles: fds {fds0} -> {fds1}, live fake AHBs {live_end}"),
    );

    if let Ok(mut guard) = REL_CTX.lock() {
        *guard = None;
    }
    // SAFETY: `d.pool` is idle.
    unsafe { (d.destroy_pool)(d.dev, d.pool, ptr::null()) };
    // SAFETY: `d.dev` is idle.
    unsafe { (d.destroy_dev)(d.dev, ptr::null()) };
    // SAFETY: `inst` is idle.
    unsafe { destroy_inst(inst, ptr::null()) };
    let _close = hal.close();

    let status = if checks.failures() == 0 { "OK" } else { "FAIL" };
    outln(format_args!(
        "ahb-yuv: {} failure(s) -> {status}",
        checks.failures()
    ));
    std::process::exit(checks.exit_code());
}
