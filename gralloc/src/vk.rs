// SPDX-License-Identifier: MIT
//! Process-wide Vulkan ICD device, allocation (`alloc`), and multi-planar layout (`plane_layout`).
//!
//! The Vulkan device is initialized lazily on the first `alloc`, `plane_layout`, or block-linear
//! CPU lock in the process and stored in a `OnceLock` (lock-free on every subsequent call,
//! RUST.md §14). Failure is sticky and re-reported with its remedy. A forked child detects the
//! parent's `ProcessBound` generation mismatch with a single atomic load and refuses to touch
//! the parent's Vulkan handles (RUST.md §13).

use std::{
    collections::HashMap,
    ffi::{CStr, c_char, c_int, c_void},
    ptr,
    sync::{Mutex, OnceLock},
};

use gralloc_logic::{
    device::{
        DrmRdev, GpuCandidate, ICD_INTERFACE_VERSION, NVIDIA_VENDOR_ID,
        select_graphics_queue_family, select_nvidia_gpu, unpack_nvidia_driver_version,
    },
    flags::AllocFlags,
    format::{MultiPlanarFormat, PixelFormat, vk_result_name},
    layout::{
        AllocIntent, DriverFlavor, MAX_MODIFIERS, ModifierCandidate, ModifierList, PlaneMemReq,
        check_two_plane_linear_disjoint, clamp_modifier_count, compute_two_plane_offsets,
        finalize_plane_total_size, format_modifier_list, select_modifier_candidates,
        validate_plane0_layout,
    },
    memory::select_alloc_memory_type,
};
use gralloc_sys::{
    EINVAL, ENODEV, ENOMEM, GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR, GRALLOC_SYS_VK_API_VERSION_1_1,
    VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME, VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT,
    VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, VK_IMAGE_ASPECT_PLANE_0_BIT,
    VK_IMAGE_ASPECT_PLANE_1_BIT, VK_IMAGE_CREATE_DISJOINT_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME,
    VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME, VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
    VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO_KHR,
    VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
    VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, VK_SUCCESS, VkAllocationCallbacks,
    VkApplicationInfo, VkBuffer, VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandBufferResetFlags, VkCommandPool, VkCommandPoolCreateInfo, VkDependencyFlags, VkDevice,
    VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize,
    VkDrmFormatModifierProperties2EXT, VkDrmFormatModifierPropertiesList2EXT,
    VkExportMemoryAllocateInfo, VkExtensionProperties, VkExtent3D, VkExternalImageFormatProperties,
    VkExternalMemoryHandleTypeFlagBits, VkExternalMemoryImageCreateInfo, VkFence,
    VkFenceCreateInfo, VkFormat, VkFormatProperties2, VkImage, VkImageCreateInfo,
    VkImageDrmFormatModifierExplicitCreateInfoEXT, VkImageDrmFormatModifierListCreateInfoEXT,
    VkImageDrmFormatModifierPropertiesEXT, VkImageFormatListCreateInfoKHR,
    VkImageFormatProperties2, VkImageLayout, VkImageMemoryBarrier, VkImageMemoryRequirementsInfo2,
    VkImagePlaneMemoryRequirementsInfo, VkImageSubresource, VkInstance, VkInstanceCreateInfo,
    VkMappedMemoryRange, VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryDedicatedAllocateInfo,
    VkMemoryFdPropertiesKHR, VkMemoryGetFdInfoKHR, VkMemoryMapFlags, VkMemoryRequirements,
    VkMemoryRequirements2, VkPhysicalDevice, VkPhysicalDeviceDrmPropertiesEXT,
    VkPhysicalDeviceExternalImageFormatInfo, VkPhysicalDeviceImageDrmFormatModifierInfoEXT,
    VkPhysicalDeviceImageFormatInfo2, VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties,
    VkPhysicalDeviceProperties2, VkPipelineStageFlags, VkQueue, VkQueueFamilyProperties, VkResult,
    VkSubmitInfo, VkSubresourceLayout, alloc_args,
};
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};

use crate::{
    diag::{log_err, log_info, log_trace},
    os::{
        IcdLibrary, OwnedFd, c_buf_eq_cstr, c_buf_to_string, cast_vk_proc, const_c_int,
        ensure_fd_cloexec,
    },
    process::ProcessBound,
};

#[cfg(feature = "source-rm")]
pub(crate) const DRIVER_FLAVOR: DriverFlavor = DriverFlavor::SourceRm;
#[cfg(not(feature = "source-rm"))]
pub(crate) const DRIVER_FLAVOR: DriverFlavor = DriverFlavor::ProprietaryIcd;

#[cfg(feature = "source-rm")]
const ICD_SONAME: &CStr = c"libvulkan_nouveau.so";
#[cfg(not(feature = "source-rm"))]
const ICD_SONAME: &CStr = c"libEGL_nvidia.so.0";

#[cfg(feature = "source-rm")]
const REMEDY_ICD: &str =
    "install the source-built Mesa NVK ICD and its Rust RM backend in the vendor driver namespace";
#[cfg(all(
    not(feature = "source-rm"),
    target_os = "android",
    target_pointer_width = "64"
))]
const REMEDY_ICD: &str = "NVIDIA native mode must provide the host driver in /vendor_extra/lib64 \
    (dev/native-deploy + the nvidia_native LXC mounts) together with the libnvglibc shims, \
    and the host driver version must match";
#[cfg(all(
    not(feature = "source-rm"),
    target_os = "android",
    target_pointer_width = "32"
))]
const REMEDY_ICD: &str = "NVIDIA native mode must provide the 32-bit host driver (lib32-nvidia-utils) in \
    /vendor_extra/lib (dev/native-deploy + the nvidia_native LXC mounts) together with the \
    32-bit libnvglibc shims, and the host driver version must match";
#[cfg(all(not(feature = "source-rm"), not(target_os = "android")))]
const REMEDY_ICD: &str = "install the NVIDIA proprietary driver (it ships libEGL_nvidia.so.0)";

const REMEDY_DEV: &str = "check that /dev/nvidiactl and /dev/nvidia0 exist and are accessible to \
    this process and that the user-space driver version equals the kernel module's \
    (/proc/driver/nvidia/version)";

/// Non-dispatchable Vulkan null handle (`NULL` on 64-bit, `0u64` on 32-bit).
#[cfg(target_pointer_width = "64")]
#[inline]
pub(crate) const fn vk_null_image() -> VkImage {
    ptr::null_mut()
}
#[cfg(target_pointer_width = "32")]
#[inline]
pub(crate) const fn vk_null_image() -> VkImage {
    0
}

#[cfg(target_pointer_width = "64")]
#[inline]
pub(crate) const fn vk_null_memory() -> VkDeviceMemory {
    ptr::null_mut()
}
#[cfg(target_pointer_width = "32")]
#[inline]
pub(crate) const fn vk_null_memory() -> VkDeviceMemory {
    0
}

#[cfg(target_pointer_width = "64")]
#[inline]
pub(crate) const fn vk_null_buffer() -> VkBuffer {
    ptr::null_mut()
}
#[cfg(target_pointer_width = "32")]
#[inline]
pub(crate) const fn vk_null_buffer() -> VkBuffer {
    0
}

#[cfg(target_pointer_width = "64")]
#[inline]
pub(crate) const fn vk_null_pool() -> VkCommandPool {
    ptr::null_mut()
}
#[cfg(target_pointer_width = "32")]
#[inline]
pub(crate) const fn vk_null_pool() -> VkCommandPool {
    0
}

#[cfg(target_pointer_width = "64")]
#[inline]
pub(crate) const fn vk_null_fence() -> VkFence {
    ptr::null_mut()
}
#[cfg(target_pointer_width = "32")]
#[inline]
pub(crate) const fn vk_null_fence() -> VkFence {
    0
}

type FnNegotiate = unsafe extern "C" fn(*mut u32) -> VkResult;
type FnGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> gralloc_sys::PFN_vkVoidFunction;
type FnCreateInstance = unsafe extern "C" fn(
    *const VkInstanceCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkInstance,
) -> VkResult;
type FnDestroyInstance = unsafe extern "C" fn(VkInstance, *const VkAllocationCallbacks);
type FnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type FnGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type FnGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
type FnEnumerateDeviceExtensionProperties = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type FnCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkDevice,
) -> VkResult;
type FnGetDeviceProcAddr =
    unsafe extern "C" fn(VkDevice, *const c_char) -> gralloc_sys::PFN_vkVoidFunction;
type FnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);

pub(crate) type FnGetPhysicalDeviceFormatProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, VkFormat, *mut VkFormatProperties2);
pub(crate) type FnGetPhysicalDeviceImageFormatProperties2 = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkPhysicalDeviceImageFormatInfo2,
    *mut VkImageFormatProperties2,
) -> VkResult;
pub(crate) type FnCreateImage = unsafe extern "C" fn(
    VkDevice,
    *const VkImageCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkImage,
) -> VkResult;
pub(crate) type FnDestroyImage =
    unsafe extern "C" fn(VkDevice, VkImage, *const VkAllocationCallbacks);
pub(crate) type FnGetImageMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkImage, *mut VkMemoryRequirements);
pub(crate) type FnGetImageMemoryRequirements2 = unsafe extern "C" fn(
    VkDevice,
    *const VkImageMemoryRequirementsInfo2,
    *mut VkMemoryRequirements2,
);
pub(crate) type FnGetImageSubresourceLayout =
    unsafe extern "C" fn(VkDevice, VkImage, *const VkImageSubresource, *mut VkSubresourceLayout);
pub(crate) type FnGetImageDrmFormatModifierPropertiesExt =
    unsafe extern "C" fn(VkDevice, VkImage, *mut VkImageDrmFormatModifierPropertiesEXT) -> VkResult;
pub(crate) type FnAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const VkAllocationCallbacks,
    *mut VkDeviceMemory,
) -> VkResult;
pub(crate) type FnFreeMemory =
    unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const VkAllocationCallbacks);
pub(crate) type FnBindImageMemory =
    unsafe extern "C" fn(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult;
pub(crate) type FnGetMemoryFdKhr =
    unsafe extern "C" fn(VkDevice, *const VkMemoryGetFdInfoKHR, *mut c_int) -> VkResult;
pub(crate) type FnGetMemoryFdPropertiesKhr = unsafe extern "C" fn(
    VkDevice,
    VkExternalMemoryHandleTypeFlagBits,
    c_int,
    *mut VkMemoryFdPropertiesKHR,
) -> VkResult;
pub(crate) type FnCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkBuffer,
) -> VkResult;
pub(crate) type FnDestroyBuffer =
    unsafe extern "C" fn(VkDevice, VkBuffer, *const VkAllocationCallbacks);
pub(crate) type FnGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub(crate) type FnBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
pub(crate) type FnMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkMemoryMapFlags,
    *mut *mut c_void,
) -> VkResult;
pub(crate) type FnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub(crate) type FnFlushMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub(crate) type FnInvalidateMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub(crate) type FnCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkCommandPool,
) -> VkResult;
pub(crate) type FnAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
pub(crate) type FnResetCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkCommandBufferResetFlags) -> VkResult;
pub(crate) type FnBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub(crate) type FnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
pub(crate) type FnCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkPipelineStageFlags,
    VkPipelineStageFlags,
    VkDependencyFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const VkBufferMemoryBarrier,
    u32,
    *const VkImageMemoryBarrier,
);
pub(crate) type FnCmdCopyImageToBuffer = unsafe extern "C" fn(
    VkCommandBuffer,
    VkImage,
    VkImageLayout,
    VkBuffer,
    u32,
    *const VkBufferImageCopy,
);
pub(crate) type FnCmdCopyBufferToImage = unsafe extern "C" fn(
    VkCommandBuffer,
    VkBuffer,
    VkImage,
    VkImageLayout,
    u32,
    *const VkBufferImageCopy,
);
pub(crate) type FnQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
pub(crate) type FnCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const VkAllocationCallbacks,
    *mut VkFence,
) -> VkResult;
pub(crate) type FnWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, gralloc_sys::VkBool32, u64) -> VkResult;
pub(crate) type FnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;

#[derive(Clone, Copy)]
struct CachedModExport {
    exportable: bool,
    dedicated_only: bool,
    max_width: u32,
    max_height: u32,
}

#[derive(Default)]
struct ModifierCache {
    format_mods: HashMap<VkFormat, ([ModifierCandidate; MAX_MODIFIERS], usize)>,
    export_props: HashMap<(VkFormat, u32, u32, bool, u64), CachedModExport>,
}

/// Process-wide Vulkan device and resolved ICD entry points.
pub(crate) struct VkContext {
    pub(crate) bound: ProcessBound,
    pub(crate) _icd: IcdLibrary,
    pub(crate) _instance: VkInstance,
    pub(crate) pd: VkPhysicalDevice,
    pub(crate) device: VkDevice,
    pub(crate) qf: u32,
    pub(crate) queue: VkQueue,
    pub(crate) mem_type_flags: [u32; 32],
    pub(crate) mem_type_count: usize,
    modifier_cache: Mutex<ModifierCache>,
    pub(crate) get_pd_format_props2: FnGetPhysicalDeviceFormatProperties2,
    pub(crate) get_pd_image_format_props2: FnGetPhysicalDeviceImageFormatProperties2,
    pub(crate) create_image: FnCreateImage,
    pub(crate) destroy_image: FnDestroyImage,
    pub(crate) get_image_mem_reqs: FnGetImageMemoryRequirements,
    pub(crate) get_image_mem_reqs2: FnGetImageMemoryRequirements2,
    pub(crate) get_image_subresource_layout: FnGetImageSubresourceLayout,
    pub(crate) get_image_drm_mod_props: FnGetImageDrmFormatModifierPropertiesExt,
    pub(crate) allocate_memory: FnAllocateMemory,
    pub(crate) free_memory: FnFreeMemory,
    pub(crate) bind_image_memory: FnBindImageMemory,
    pub(crate) get_memory_fd: FnGetMemoryFdKhr,
    pub(crate) get_memory_fd_props: FnGetMemoryFdPropertiesKhr,
    pub(crate) create_buffer: FnCreateBuffer,
    pub(crate) destroy_buffer: FnDestroyBuffer,
    pub(crate) get_buffer_mem_reqs: FnGetBufferMemoryRequirements,
    pub(crate) bind_buffer_memory: FnBindBufferMemory,
    pub(crate) map_memory: FnMapMemory,
    pub(crate) unmap_memory: FnUnmapMemory,
    pub(crate) flush_mapped_ranges: FnFlushMappedMemoryRanges,
    pub(crate) invalidate_mapped_ranges: FnInvalidateMappedMemoryRanges,
    pub(crate) create_command_pool: FnCreateCommandPool,
    pub(crate) allocate_command_buffers: FnAllocateCommandBuffers,
    pub(crate) reset_command_buffer: FnResetCommandBuffer,
    pub(crate) begin_command_buffer: FnBeginCommandBuffer,
    pub(crate) end_command_buffer: FnEndCommandBuffer,
    pub(crate) cmd_pipeline_barrier: FnCmdPipelineBarrier,
    pub(crate) cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    pub(crate) cmd_copy_buffer_to_image: FnCmdCopyBufferToImage,
    pub(crate) queue_submit: FnQueueSubmit,
    pub(crate) create_fence: FnCreateFence,
    pub(crate) wait_for_fences: FnWaitForFences,
    pub(crate) reset_fences: FnResetFences,
}

// SAFETY: `VkContext` is immutable after `OnceLock` initialization; Vulkan instance/physical-device
// queries and device-level image/memory creation are thread-safe, and queue/transfer operations
// are externally synchronized by `xfer::XFER`.
unsafe impl Send for VkContext {}
// SAFETY: see `Send` above.
unsafe impl Sync for VkContext {}

impl VkContext {
    /// Active memory type property flags slice (`<= 32` entries).
    pub(crate) fn mem_type_flags(&self) -> &[u32] {
        self.mem_type_flags
            .get(..self.mem_type_count)
            .unwrap_or(&[])
    }

    /// Number of memory types as `u32`.
    pub(crate) fn mem_type_count_u32(&self) -> u32 {
        u32::try_from(self.mem_type_count).unwrap_or(32)
    }
}

static VK_STATE: OnceLock<Result<VkContext, String>> = OnceLock::new();

/// Obtain the process-wide Vulkan device, initializing it lazily on first use.
///
/// Returns `-ENODEV` if initialization failed (sticky) or if the handle was inherited across `fork`.
pub(crate) fn vk_get(rdev: Option<DrmRdev>) -> Result<&'static VkContext, c_int> {
    match VK_STATE.get_or_init(|| init_vk(rdev)) {
        Ok(ctx) => {
            if !ctx.bound.is_current() {
                log_err!(
                    "NVIDIA Vulkan allocator unavailable: device opened by pid {} cannot be used in a forked child",
                    ctx.bound.creator_pid()
                );
                return Err(-const_c_int(ENODEV));
            }
            Ok(ctx)
        }
        Err(msg) => {
            log_err!("NVIDIA Vulkan allocator unavailable: {msg}");
            Err(-const_c_int(ENODEV))
        }
    }
}

/// Obtain an already-initialized Vulkan device (used when tearing down objects created by it).
pub(crate) fn vk_get_existing() -> Option<&'static VkContext> {
    let ctx = VK_STATE.get()?.as_ref().ok()?;
    ctx.bound.is_current().then_some(ctx)
}

/// RAII guard destroying a `VkInstance` on early failure during `init_vk`.
struct InstanceGuard {
    instance: VkInstance,
    destroy: Option<FnDestroyInstance>,
}

impl InstanceGuard {
    fn into_raw(mut self) -> VkInstance {
        let inst = self.instance;
        self.instance = ptr::null_mut();
        inst
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if !self.instance.is_null()
            && let Some(destroy) = self.destroy
        {
            // SAFETY: `self.instance` was created by `vkCreateInstance` and no device was created from it.
            unsafe { destroy(self.instance, ptr::null()) };
        }
    }
}

/// Required device extensions — deliberately excluding external semaphore/fence fd extensions so
/// this device only uses plain `VkFence` synchronization.
const DEVICE_EXTS: [&[u8]; 4] = [
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME,
];

fn ext_cstr(bytes: &'static [u8]) -> &'static CStr {
    CStr::from_bytes_with_nul(bytes).expect("Vulkan extension name constant is NUL-terminated")
}

fn has_ext(exts: &[VkExtensionProperties], target: &CStr) -> bool {
    exts.iter().any(|e| c_buf_eq_cstr(&e.extensionName, target))
}

unsafe fn load_inst_fn<F: Copy>(
    gipa: FnGetInstanceProcAddr,
    inst: VkInstance,
    name: &CStr,
) -> Result<F, String> {
    // SAFETY: `inst` is a valid `VkInstance` (or NULL for global commands) and `name` is NUL-terminated.
    let proc = unsafe { gipa(inst, name.as_ptr()) };
    // SAFETY: caller guarantees `F` matches the Vulkan command prototype for `name`.
    unsafe { cast_vk_proc(proc) }
        .ok_or_else(|| format!("ICD returned no {}", name.to_string_lossy()))
}

unsafe fn load_dev_fn<F: Copy>(
    gdpa: FnGetDeviceProcAddr,
    dev: VkDevice,
    name: &CStr,
) -> Result<F, String> {
    // SAFETY: `dev` is a valid `VkDevice` and `name` is NUL-terminated.
    let proc = unsafe { gdpa(dev, name.as_ptr()) };
    // SAFETY: caller guarantees `F` matches the Vulkan command prototype for `name`.
    unsafe { cast_vk_proc(proc) }
        .ok_or_else(|| format!("ICD returned no {}", name.to_string_lossy()))
}

struct InstanceSetup {
    bound: ProcessBound,
    icd: IcdLibrary,
    inst_guard: InstanceGuard,
    get_pd_format_props2: FnGetPhysicalDeviceFormatProperties2,
    get_pd_image_format_props2: FnGetPhysicalDeviceImageFormatProperties2,
    enum_pds: FnEnumeratePhysicalDevices,
    get_pd_props: FnGetPhysicalDeviceProperties,
    get_pd_props2: FnGetPhysicalDeviceProperties2,
    enum_dev_exts: FnEnumerateDeviceExtensionProperties,
    get_qf_props: FnGetPhysicalDeviceQueueFamilyProperties,
    get_mem_props: FnGetPhysicalDeviceMemoryProperties,
    create_device: FnCreateDevice,
    get_dev_proc_addr: FnGetDeviceProcAddr,
}

fn create_icd_instance() -> Result<InstanceSetup, String> {
    let bound = ProcessBound::new()
        .map_err(|e| format!("pthread_atfork registration failed: errno {e}"))?;

    let soname_str = ICD_SONAME.to_string_lossy();
    let icd = IcdLibrary::open(ICD_SONAME)
        .map_err(|err| format!("cannot dlopen {soname_str}: {err}. Remedy: {REMEDY_ICD}"))?;

    // SAFETY: `vk_icdNegotiateLoaderICDInterfaceVersion` signature from `<vulkan/vk_icd.h>`.
    let negotiate: Option<FnNegotiate> =
        unsafe { icd.resolve_fn(c"vk_icdNegotiateLoaderICDInterfaceVersion") };
    // SAFETY: `vk_icdGetInstanceProcAddr` signature from `<vulkan/vk_icd.h>`.
    let gipa: Option<FnGetInstanceProcAddr> =
        unsafe { icd.resolve_fn(c"vk_icdGetInstanceProcAddr") };
    let (Some(negotiate), Some(gipa)) = (negotiate, gipa) else {
        return Err(format!(
            "{soname_str} does not export vk_icdNegotiateLoaderICDInterfaceVersion/vk_icdGetInstanceProcAddr; \
             it is not the NVIDIA Vulkan ICD this backend was written against. Remedy: {REMEDY_ICD}"
        ));
    };

    let mut iface = ICD_INTERFACE_VERSION;
    // SAFETY: `iface` is a valid mutable `u32` as required by the Khronos ICD negotiation spec.
    let r = unsafe { negotiate(&raw mut iface) };
    if r != VK_SUCCESS || iface < ICD_INTERFACE_VERSION {
        return Err(format!(
            "ICD interface negotiation: {} ({r}), version {iface} (need {ICD_INTERFACE_VERSION}). Remedy: {REMEDY_DEV}",
            vk_result_name(r)
        ));
    }

    // SAFETY: `vkCreateInstance` signature from `<vulkan/vulkan_core.h>`.
    let create_instance: FnCreateInstance =
        unsafe { load_inst_fn(gipa, ptr::null_mut(), c"vkCreateInstance") }?;

    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"gralloc.nvidia".as_ptr(),
        applicationVersion: 0,
        pEngineName: c"libgbm_mesa_wrapper".as_ptr(),
        engineVersion: 0,
        apiVersion: GRALLOC_SYS_VK_API_VERSION_1_1,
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
    let mut instance: VkInstance = ptr::null_mut();
    // SAFETY: `ici` and `instance` are valid pointers for `vkCreateInstance`.
    let r = unsafe { create_instance(&raw const ici, ptr::null(), &raw mut instance) };
    if r != VK_SUCCESS || instance.is_null() {
        return Err(format!(
            "vkCreateInstance: {} ({r}). Remedy: {REMEDY_DEV}",
            vk_result_name(r)
        ));
    }
    let mut inst_guard = InstanceGuard {
        instance,
        destroy: None,
    };

    macro_rules! inst_fn {
        ($ty:ty, $sym:literal) => {
            // SAFETY: `$ty` matches the exact Vulkan C prototype of `$sym` in `<vulkan/vulkan_core.h>`.
            unsafe { load_inst_fn::<$ty>(gipa, inst_guard.instance, $sym) }?
        };
    }

    inst_guard.destroy = Some(inst_fn!(FnDestroyInstance, c"vkDestroyInstance"));
    Ok(InstanceSetup {
        bound,
        icd,
        enum_pds: inst_fn!(FnEnumeratePhysicalDevices, c"vkEnumeratePhysicalDevices"),
        get_pd_props: inst_fn!(
            FnGetPhysicalDeviceProperties,
            c"vkGetPhysicalDeviceProperties"
        ),
        get_pd_props2: inst_fn!(
            FnGetPhysicalDeviceProperties2,
            c"vkGetPhysicalDeviceProperties2"
        ),
        enum_dev_exts: inst_fn!(
            FnEnumerateDeviceExtensionProperties,
            c"vkEnumerateDeviceExtensionProperties"
        ),
        get_qf_props: inst_fn!(
            FnGetPhysicalDeviceQueueFamilyProperties,
            c"vkGetPhysicalDeviceQueueFamilyProperties"
        ),
        get_mem_props: inst_fn!(
            FnGetPhysicalDeviceMemoryProperties,
            c"vkGetPhysicalDeviceMemoryProperties"
        ),
        create_device: inst_fn!(FnCreateDevice, c"vkCreateDevice"),
        get_dev_proc_addr: inst_fn!(FnGetDeviceProcAddr, c"vkGetDeviceProcAddr"),
        get_pd_format_props2: inst_fn!(
            FnGetPhysicalDeviceFormatProperties2,
            c"vkGetPhysicalDeviceFormatProperties2"
        ),
        get_pd_image_format_props2: inst_fn!(
            FnGetPhysicalDeviceImageFormatProperties2,
            c"vkGetPhysicalDeviceImageFormatProperties2"
        ),
        inst_guard,
    })
}

struct PickedGpu {
    pd: VkPhysicalDevice,
    candidate: GpuCandidate,
    name: String,
}

fn inspect_physical_device(
    setup: &InstanceSetup,
    index: usize,
    pd: VkPhysicalDevice,
    drm_ext: &CStr,
) -> Result<(GpuCandidate, Vec<VkExtensionProperties>, String), String> {
    let mut props = std::mem::MaybeUninit::<VkPhysicalDeviceProperties>::zeroed();
    // SAFETY: `pd` is a valid physical device and `props` points to writable aligned storage.
    unsafe { (setup.get_pd_props)(pd, props.as_mut_ptr()) };
    // SAFETY: `vkGetPhysicalDeviceProperties` initialized `props`.
    let props = unsafe { props.assume_init() };
    let name = c_buf_to_string(&props.deviceName);
    if props.vendorID != NVIDIA_VENDOR_ID {
        return Ok((
            GpuCandidate {
                index,
                vendor_id: props.vendorID,
                device_id: props.deviceID,
                driver_version: props.driverVersion,
                has_drm: false,
                has_render: false,
                render_major: 0,
                render_minor: 0,
            },
            Vec::new(),
            name,
        ));
    }

    let exts = query_pd_extensions(setup, pd, &name)?;
    let mut has_drm = false;
    let mut has_render = false;
    let mut render_major = 0i64;
    let mut render_minor = 0i64;
    if has_ext(&exts, drm_ext) {
        let mut drm = VkPhysicalDeviceDrmPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
            pNext: ptr::null_mut(),
            hasPrimary: 0,
            hasRender: 0,
            primaryMajor: 0,
            primaryMinor: 0,
            renderMajor: 0,
            renderMinor: 0,
        };
        // SAFETY: `VkPhysicalDeviceProperties2` is plain C data; `sType` and `pNext` set below.
        let mut p2: VkPhysicalDeviceProperties2 = unsafe { std::mem::zeroed() };
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = (&raw mut drm).cast::<c_void>();
        // SAFETY: `p2` chains `&raw mut drm`, both live for the call.
        unsafe { (setup.get_pd_props2)(pd, &raw mut p2) };
        has_drm = true;
        has_render = drm.hasRender != 0;
        render_major = drm.renderMajor;
        render_minor = drm.renderMinor;
    }

    Ok((
        GpuCandidate {
            index,
            vendor_id: props.vendorID,
            device_id: props.deviceID,
            driver_version: props.driverVersion,
            has_drm,
            has_render,
            render_major,
            render_minor,
        },
        exts,
        name,
    ))
}

fn query_pd_extensions(
    setup: &InstanceSetup,
    pd: VkPhysicalDevice,
    name: &str,
) -> Result<Vec<VkExtensionProperties>, String> {
    let mut ext_count: u32 = 0;
    // SAFETY: queries extension count on valid physical device `pd`.
    let r1 = unsafe { (setup.enum_dev_exts)(pd, ptr::null(), &raw mut ext_count, ptr::null_mut()) };
    if r1 != VK_SUCCESS {
        return Err(format!(
            "vkEnumerateDeviceExtensionProperties failed on \"{name}\""
        ));
    }
    let mut exts = vec![
        // SAFETY: `VkExtensionProperties` is plain C data (`[c_char; 256]` + `u32`).
        unsafe { std::mem::zeroed::<VkExtensionProperties>() };
        usize_from_u32(ext_count).max(1)
    ];
    // SAFETY: `exts` has at least `ext_count` writable elements.
    let r2 =
        unsafe { (setup.enum_dev_exts)(pd, ptr::null(), &raw mut ext_count, exts.as_mut_ptr()) };
    if r2 != VK_SUCCESS {
        return Err(format!(
            "vkEnumerateDeviceExtensionProperties failed on \"{name}\""
        ));
    }
    exts.truncate(usize_from_u32(ext_count));
    Ok(exts)
}

fn pick_physical_device(setup: &InstanceSetup, rdev: Option<DrmRdev>) -> Result<PickedGpu, String> {
    let mut pd_count: u32 = 0;
    // SAFETY: queries physical device count with NULL output pointer.
    let r = unsafe {
        (setup.enum_pds)(
            setup.inst_guard.instance,
            &raw mut pd_count,
            ptr::null_mut(),
        )
    };
    if r != VK_SUCCESS || pd_count == 0 {
        return Err(format!(
            "vkEnumeratePhysicalDevices: {} ({r}), {pd_count} devices. Remedy: {REMEDY_DEV}",
            vk_result_name(r)
        ));
    }
    let mut pds: Vec<VkPhysicalDevice> = vec![ptr::null_mut(); usize_from_u32(pd_count)];
    // SAFETY: `pds` has capacity `pd_count` writable `VkPhysicalDevice` slots.
    let r = unsafe {
        (setup.enum_pds)(
            setup.inst_guard.instance,
            &raw mut pd_count,
            pds.as_mut_ptr(),
        )
    };
    if r != VK_SUCCESS {
        return Err(format!(
            "vkEnumeratePhysicalDevices: {} ({r})",
            vk_result_name(r)
        ));
    }
    pds.truncate(usize_from_u32(pd_count));

    let drm_ext = ext_cstr(VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    let mut candidates = Vec::with_capacity(pds.len());
    let mut pd_exts: Vec<Vec<VkExtensionProperties>> = Vec::with_capacity(pds.len());
    let mut pd_names: Vec<String> = Vec::with_capacity(pds.len());

    for (index, &pd) in pds.iter().enumerate() {
        let (cand, exts, name) = inspect_physical_device(setup, index, pd, drm_ext)?;
        candidates.push(cand);
        pd_exts.push(exts);
        pd_names.push(name);
    }

    let sel = select_nvidia_gpu(&candidates, rdev)
        .map_err(|err| format!("{err}. Remedy: {REMEDY_DEV}"))?;
    let pd = *pds
        .get(sel.index)
        .ok_or_else(|| String::from("selected physical device index out of range"))?;
    let candidate = *candidates
        .get(sel.index)
        .ok_or_else(|| String::from("selected candidate index out of range"))?;
    let name = pd_names.get(sel.index).cloned().unwrap_or_default();
    let exts = pd_exts.get(sel.index).cloned().unwrap_or_default();

    if !sel.matched_rdev {
        let (maj, min) = rdev.map_or((0, 0), |d| (d.major, d.minor));
        log_trace!(
            "DRM fd {maj}:{min} is not \"{name}\" (render {} {}:{}); single NVIDIA GPU, using it",
            if candidate.has_drm { "node" } else { "unknown" },
            candidate.render_major,
            candidate.render_minor
        );
    }

    for ext_bytes in DEVICE_EXTS {
        let ext = ext_cstr(ext_bytes);
        if !has_ext(&exts, ext) {
            return Err(format!(
                "\"{name}\" lacks {}. Remedy: this backend needs NVIDIA driver with dma-buf + DRM format modifier support (515 or newer)",
                ext.to_string_lossy()
            ));
        }
    }
    let ff2_ext = ext_cstr(VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME);
    if !has_ext(&exts, ff2_ext) {
        return Err(format!(
            "\"{name}\" lacks {} (needed for VkDrmFormatModifierPropertiesList2EXT). Remedy: newer NVIDIA driver",
            ff2_ext.to_string_lossy()
        ));
    }

    Ok(PickedGpu {
        pd,
        candidate,
        name,
    })
}

fn create_logical_device(
    setup: &InstanceSetup,
    pick: &PickedGpu,
) -> Result<(VkDevice, u32, [u32; 32], usize), String> {
    let mut qf_count: u32 = 0;
    // SAFETY: queries queue family count on valid physical device `pick.pd`.
    unsafe { (setup.get_qf_props)(pick.pd, &raw mut qf_count, ptr::null_mut()) };
    let clamped_qf = usize_from_u32(qf_count).min(32);
    // SAFETY: `VkQueueFamilyProperties` is plain C data.
    let mut qfs: [VkQueueFamilyProperties; 32] = unsafe { std::mem::zeroed() };
    let mut query_count = const_u32_from_usize(clamped_qf);
    // SAFETY: `qfs` holds at least `query_count` writable entries.
    unsafe { (setup.get_qf_props)(pick.pd, &raw mut query_count, qfs.as_mut_ptr()) };
    let mut flags_buf = [0u32; 32];
    let actual_qf = usize_from_u32(query_count).min(32);
    for (dst, src) in flags_buf.iter_mut().zip(qfs.iter()).take(actual_qf) {
        *dst = src.queueFlags;
    }
    let qf = select_graphics_queue_family(flags_buf.get(..actual_qf).unwrap_or(&[]))
        .ok_or_else(|| format!("\"{}\" has no graphics queue family", pick.name))?;

    let prio: f32 = 1.0;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: qf,
        queueCount: 1,
        pQueuePriorities: &raw const prio,
    };
    let ext_ptrs: [*const c_char; 4] = [
        ext_cstr(DEVICE_EXTS[0]).as_ptr(),
        ext_cstr(DEVICE_EXTS[1]).as_ptr(),
        ext_cstr(DEVICE_EXTS[2]).as_ptr(),
        ext_cstr(DEVICE_EXTS[3]).as_ptr(),
    ];
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: const_u32_from_usize(ext_ptrs.len()),
        ppEnabledExtensionNames: ext_ptrs.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    let mut device: VkDevice = ptr::null_mut();
    // SAFETY: `pick.pd`, `dci`, and `device` are valid pointers for `vkCreateDevice`.
    let r = unsafe { (setup.create_device)(pick.pd, &raw const dci, ptr::null(), &raw mut device) };
    if r != VK_SUCCESS || device.is_null() {
        return Err(format!(
            "vkCreateDevice on \"{}\": {} ({r})",
            pick.name,
            vk_result_name(r)
        ));
    }

    let mut memprops = std::mem::MaybeUninit::<VkPhysicalDeviceMemoryProperties>::zeroed();
    // SAFETY: `pick.pd` is valid and `memprops` points to writable aligned storage.
    unsafe { (setup.get_mem_props)(pick.pd, memprops.as_mut_ptr()) };
    // SAFETY: `vkGetPhysicalDeviceMemoryProperties` initialized `memprops`.
    let memprops = unsafe { memprops.assume_init() };
    let mem_type_count = usize_from_u32(memprops.memoryTypeCount).min(32);
    let mut mem_type_flags = [0u32; 32];
    for (dst, src) in mem_type_flags
        .iter_mut()
        .zip(memprops.memoryTypes.iter())
        .take(mem_type_count)
    {
        *dst = src.propertyFlags;
    }

    Ok((device, qf, mem_type_flags, mem_type_count))
}

fn load_device_context(
    setup: InstanceSetup,
    pick: &PickedGpu,
    device: VkDevice,
    qf: u32,
    mem_type_flags: [u32; 32],
    mem_type_count: usize,
) -> Result<VkContext, String> {
    let get_dev_proc_addr = setup.get_dev_proc_addr;
    macro_rules! dev_fn {
        ($ty:ty, $sym:literal) => {
            // SAFETY: `$ty` matches the exact Vulkan C prototype of `$sym` in `<vulkan/vulkan_core.h>`.
            unsafe { load_dev_fn::<$ty>(get_dev_proc_addr, device, $sym) }?
        };
    }

    let get_device_queue = dev_fn!(FnGetDeviceQueue, c"vkGetDeviceQueue");
    let mut queue: VkQueue = ptr::null_mut();
    // SAFETY: `device` was created with 1 queue in family `qf`.
    unsafe { get_device_queue(device, qf, 0, &raw mut queue) };

    let ctx = VkContext {
        bound: setup.bound,
        _icd: setup.icd,
        _instance: setup.inst_guard.into_raw(),
        pd: pick.pd,
        device,
        qf,
        queue,
        mem_type_flags,
        mem_type_count,
        modifier_cache: Mutex::new(ModifierCache::default()),
        get_pd_format_props2: setup.get_pd_format_props2,
        get_pd_image_format_props2: setup.get_pd_image_format_props2,
        create_image: dev_fn!(FnCreateImage, c"vkCreateImage"),
        destroy_image: dev_fn!(FnDestroyImage, c"vkDestroyImage"),
        get_image_mem_reqs: dev_fn!(
            FnGetImageMemoryRequirements,
            c"vkGetImageMemoryRequirements"
        ),
        get_image_mem_reqs2: dev_fn!(
            FnGetImageMemoryRequirements2,
            c"vkGetImageMemoryRequirements2"
        ),
        get_image_subresource_layout: dev_fn!(
            FnGetImageSubresourceLayout,
            c"vkGetImageSubresourceLayout"
        ),
        get_image_drm_mod_props: dev_fn!(
            FnGetImageDrmFormatModifierPropertiesExt,
            c"vkGetImageDrmFormatModifierPropertiesEXT"
        ),
        allocate_memory: dev_fn!(FnAllocateMemory, c"vkAllocateMemory"),
        free_memory: dev_fn!(FnFreeMemory, c"vkFreeMemory"),
        bind_image_memory: dev_fn!(FnBindImageMemory, c"vkBindImageMemory"),
        get_memory_fd: dev_fn!(FnGetMemoryFdKhr, c"vkGetMemoryFdKHR"),
        get_memory_fd_props: dev_fn!(FnGetMemoryFdPropertiesKhr, c"vkGetMemoryFdPropertiesKHR"),
        create_buffer: dev_fn!(FnCreateBuffer, c"vkCreateBuffer"),
        destroy_buffer: dev_fn!(FnDestroyBuffer, c"vkDestroyBuffer"),
        get_buffer_mem_reqs: dev_fn!(
            FnGetBufferMemoryRequirements,
            c"vkGetBufferMemoryRequirements"
        ),
        bind_buffer_memory: dev_fn!(FnBindBufferMemory, c"vkBindBufferMemory"),
        map_memory: dev_fn!(FnMapMemory, c"vkMapMemory"),
        unmap_memory: dev_fn!(FnUnmapMemory, c"vkUnmapMemory"),
        flush_mapped_ranges: dev_fn!(FnFlushMappedMemoryRanges, c"vkFlushMappedMemoryRanges"),
        invalidate_mapped_ranges: dev_fn!(
            FnInvalidateMappedMemoryRanges,
            c"vkInvalidateMappedMemoryRanges"
        ),
        create_command_pool: dev_fn!(FnCreateCommandPool, c"vkCreateCommandPool"),
        allocate_command_buffers: dev_fn!(FnAllocateCommandBuffers, c"vkAllocateCommandBuffers"),
        reset_command_buffer: dev_fn!(FnResetCommandBuffer, c"vkResetCommandBuffer"),
        begin_command_buffer: dev_fn!(FnBeginCommandBuffer, c"vkBeginCommandBuffer"),
        end_command_buffer: dev_fn!(FnEndCommandBuffer, c"vkEndCommandBuffer"),
        cmd_pipeline_barrier: dev_fn!(FnCmdPipelineBarrier, c"vkCmdPipelineBarrier"),
        cmd_copy_image_to_buffer: dev_fn!(FnCmdCopyImageToBuffer, c"vkCmdCopyImageToBuffer"),
        cmd_copy_buffer_to_image: dev_fn!(FnCmdCopyBufferToImage, c"vkCmdCopyBufferToImage"),
        queue_submit: dev_fn!(FnQueueSubmit, c"vkQueueSubmit"),
        create_fence: dev_fn!(FnCreateFence, c"vkCreateFence"),
        wait_for_fences: dev_fn!(FnWaitForFences, c"vkWaitForFences"),
        reset_fences: dev_fn!(FnResetFences, c"vkResetFences"),
    };

    let (drv_maj, drv_min, drv_patch) = unpack_nvidia_driver_version(pick.candidate.driver_version);
    log_info!(
        "Vulkan device (allocation + block-linear locks) on \"{}\" \
         (vendor 0x{:04x} device 0x{:04x}, driver {drv_maj}.{drv_min}.{drv_patch:02}, render {}:{}) through {}",
        pick.name,
        pick.candidate.vendor_id,
        pick.candidate.device_id,
        pick.candidate.render_major,
        pick.candidate.render_minor,
        ICD_SONAME.to_string_lossy()
    );
    Ok(ctx)
}

fn init_vk(rdev: Option<DrmRdev>) -> Result<VkContext, String> {
    let result = (|| {
        let setup = create_icd_instance()?;
        let pick = pick_physical_device(&setup, rdev)?;
        let (device, qf, mem_type_flags, mem_type_count) = create_logical_device(&setup, &pick)?;
        load_device_context(setup, &pick, device, qf, mem_type_flags, mem_type_count)
    })();
    if let Err(ref msg) = result {
        log_err!("{msg}");
    }
    result
}

/// RAII wrapper for a transient `VkImage`.
struct TransientImage<'a> {
    vk: &'a VkContext,
    handle: VkImage,
}

impl Drop for TransientImage<'_> {
    fn drop(&mut self) {
        if self.handle != vk_null_image() {
            // SAFETY: `self.handle` was created on `self.vk.device` and is owned exclusively here.
            unsafe { (self.vk.destroy_image)(self.vk.device, self.handle, ptr::null()) };
        }
    }
}

/// RAII wrapper for a transient `VkDeviceMemory`.
struct TransientMemory<'a> {
    vk: &'a VkContext,
    handle: VkDeviceMemory,
}

impl Drop for TransientMemory<'_> {
    fn drop(&mut self) {
        if self.handle != vk_null_memory() {
            // SAFETY: `self.handle` was allocated on `self.vk.device` and is owned exclusively here.
            unsafe { (self.vk.free_memory)(self.vk.device, self.handle, ptr::null()) };
        }
    }
}

/// Query up to [`MAX_MODIFIERS`] DRM format modifiers from the physical device,
/// cached per `VkFormat` for the process lifetime (physical device format
/// properties are immutable).
fn query_format_modifiers(
    vk: &VkContext,
    format: VkFormat,
) -> ([ModifierCandidate; MAX_MODIFIERS], usize) {
    if let Ok(cache) = vk.modifier_cache.lock()
        && let Some(&cached) = cache.format_mods.get(&format)
    {
        return cached;
    }
    let mut ml = VkDrmFormatModifierPropertiesList2EXT {
        sType: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
        pNext: ptr::null_mut(),
        drmFormatModifierCount: 0,
        pDrmFormatModifierProperties: ptr::null_mut(),
    };
    // SAFETY: `VkFormatProperties2` is plain C data; `sType` and `pNext` initialized below.
    let mut fp: VkFormatProperties2 = unsafe { std::mem::zeroed() };
    fp.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    fp.pNext = (&raw mut ml).cast::<c_void>();
    // SAFETY: `fp` chains `&raw mut ml`, both live during the call.
    unsafe { (vk.get_pd_format_props2)(vk.pd, format, &raw mut fp) };

    let count = clamp_modifier_count(ml.drmFormatModifierCount);
    // SAFETY: `VkDrmFormatModifierProperties2EXT` is plain C data.
    let mut raw: [VkDrmFormatModifierProperties2EXT; MAX_MODIFIERS] = unsafe { std::mem::zeroed() };
    ml.drmFormatModifierCount = u32::try_from(count).unwrap_or(0);
    ml.pDrmFormatModifierProperties = raw.as_mut_ptr();
    // SAFETY: `raw` has at least `ml.drmFormatModifierCount` writable slots.
    unsafe { (vk.get_pd_format_props2)(vk.pd, format, &raw mut fp) };

    let final_count = clamp_modifier_count(ml.drmFormatModifierCount);
    let mut out = [ModifierCandidate {
        modifier: 0,
        plane_count: 0,
        tiling_features: 0,
    }; MAX_MODIFIERS];
    for (dst, src) in out.iter_mut().zip(raw.iter()).take(final_count) {
        *dst = ModifierCandidate {
            modifier: src.drmFormatModifier,
            plane_count: src.drmFormatModifierPlaneCount,
            tiling_features: src.drmFormatModifierTilingFeatures,
        };
    }
    let result = (out, final_count);
    if let Ok(mut cache) = vk.modifier_cache.lock() {
        cache.format_mods.insert(format, result);
    }
    result
}

/// Filter `sel.candidates` against `vkGetPhysicalDeviceImageFormatProperties2` for dma-buf
/// exportability and extent limits, caching the immutable physical-device query
/// per `(format, usage, flags, has_srgb_list, modifier)`.
fn filter_exportable_modifiers(
    vk: &VkContext,
    intent: &AllocIntent,
    sel: &gralloc_logic::layout::SelectedModifiers,
    fmt_list: Option<&VkImageFormatListCreateInfoKHR>,
) -> (ModifierList, bool) {
    let mut exportable = ModifierList::new();
    let mut dedicated_only = false;
    let has_fmt_list = fmt_list.is_some();
    let fmt_list_ptr = fmt_list.map_or(ptr::null(), |f| ptr::from_ref(f).cast::<c_void>());
    let vk_fmt = intent.format.vk_format();

    for &modifier in sel.candidates.as_slice() {
        let key = (vk_fmt, sel.usage, sel.create_flags, has_fmt_list, modifier);
        let cached = vk
            .modifier_cache
            .lock()
            .ok()
            .and_then(|cache| cache.export_props.get(&key).copied());
        let entry = if let Some(entry) = cached {
            entry
        } else {
            let ext_info = VkPhysicalDeviceExternalImageFormatInfo {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
                pNext: fmt_list_ptr,
                handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let mod_info = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
                pNext: (&raw const ext_info).cast::<c_void>(),
                drmFormatModifier: modifier,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
            };
            let ifi = VkPhysicalDeviceImageFormatInfo2 {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
                pNext: (&raw const mod_info).cast::<c_void>(),
                format: vk_fmt,
                type_: VK_IMAGE_TYPE_2D,
                tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                usage: sel.usage,
                flags: sel.create_flags,
            };
            // SAFETY: `VkExternalImageFormatProperties` is plain C data; `sType` set below.
            let mut ext_props: VkExternalImageFormatProperties = unsafe { std::mem::zeroed() };
            ext_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
            // SAFETY: `VkImageFormatProperties2` is plain C data; `sType` and `pNext` set below.
            let mut ifp: VkImageFormatProperties2 = unsafe { std::mem::zeroed() };
            ifp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
            ifp.pNext = (&raw mut ext_props).cast::<c_void>();

            // SAFETY: `ifi` and `ifp` (with live `pNext` chains) are valid for the query.
            let r = unsafe { (vk.get_pd_image_format_props2)(vk.pd, &raw const ifi, &raw mut ifp) };
            let emf = ext_props.externalMemoryProperties.externalMemoryFeatures;
            let mx = ifp.imageFormatProperties.maxExtent;
            let computed = CachedModExport {
                exportable: r == VK_SUCCESS
                    && (emf & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0,
                dedicated_only: (emf & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0,
                max_width: mx.width,
                max_height: mx.height,
            };
            if let Ok(mut cache) = vk.modifier_cache.lock() {
                cache.export_props.insert(key, computed);
            }
            computed
        };

        if !entry.exportable || intent.width > entry.max_width || intent.height > entry.max_height {
            log_trace!(
                "alloc {}x{} {}: modifier 0x{modifier:016x} rejected by image query (exportable={}, max {}x{})",
                intent.width,
                intent.height,
                intent.format.name(),
                entry.exportable,
                entry.max_width,
                entry.max_height
            );
            continue;
        }
        if entry.dedicated_only {
            dedicated_only = true;
        }
        exportable.push(modifier);
    }
    (exportable, dedicated_only)
}

/// Allocate dedicated exportable memory for `image` and bind it.
fn allocate_and_bind_image_memory<'a>(
    vk: &'a VkContext,
    intent: &AllocIntent,
    sel: &gralloc_logic::layout::SelectedModifiers,
    exportable: &ModifierList,
    image: VkImage,
) -> Result<(TransientMemory<'a>, u64, u32), c_int> {
    let width = intent.width;
    let height = intent.height;
    let format = intent.format;
    let kind_label = sel.kind.label();

    // SAFETY: `VkMemoryRequirements` is plain C data.
    let mut reqs: VkMemoryRequirements = unsafe { std::mem::zeroed() };
    // SAFETY: `image` is a valid `VkImage` on `vk.device`.
    unsafe { (vk.get_image_mem_reqs)(vk.device, image, &raw mut reqs) };

    let cpu_read_often = intent.requires_cpu_cached(sel.linear);
    let mem_sel = match select_alloc_memory_type(
        vk.mem_type_flags(),
        reqs.memoryTypeBits,
        sel.linear,
        cpu_read_often,
    ) {
        Ok(m) => m,
        Err(err) => {
            log_err!(
                "alloc {width}x{height} {} {kind_label}: {err}",
                format.name()
            );
            return Err(-const_c_int(EINVAL));
        }
    };
    if mem_sel.fell_back_to_device_local {
        log_trace!(
            "alloc {width}x{height} {}: memoryTypeBits 0x{:x} has no HOST_VISIBLE|HOST_COHERENT type; CPU buffer goes to DEVICE_LOCAL (mmap through BAR1)",
            format.name(),
            reqs.memoryTypeBits
        );
    }

    let export_info = VkExportMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let dedicated = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: (&raw const export_info).cast::<c_void>(),
        image,
        buffer: vk_null_buffer(),
    };
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const dedicated).cast::<c_void>(),
        allocationSize: reqs.size,
        memoryTypeIndex: mem_sel.index,
    };
    let mut mem = vk_null_memory();
    // SAFETY: `mai` and its `pNext` chain are live for `vkAllocateMemory`.
    let r = unsafe { (vk.allocate_memory)(vk.device, &raw const mai, ptr::null(), &raw mut mem) };
    if r != VK_SUCCESS {
        log_err!(
            "alloc {width}x{height} {} {kind_label}: vkAllocateMemory({} bytes, type {}): {} ({r}), modifiers {}",
            format.name(),
            reqs.size,
            mem_sel.index,
            vk_result_name(r),
            format_modifier_list(exportable.as_slice())
        );
        return Err(-const_c_int(ENOMEM));
    }
    let mem_guard = TransientMemory { vk, handle: mem };

    // SAFETY: `image` and `mem_guard.handle` are valid, compatible handles on `vk.device`.
    let r = unsafe { (vk.bind_image_memory)(vk.device, image, mem_guard.handle, 0) };
    if r != VK_SUCCESS {
        log_err!(
            "alloc {width}x{height} {} {kind_label}: vkBindImageMemory: {} ({r})",
            format.name(),
            vk_result_name(r)
        );
        return Err(-const_c_int(EINVAL));
    }
    Ok((mem_guard, reqs.size, mem_sel.index))
}

/// Create the transient exportable image, allocate and bind dedicated memory, validate plane-0
/// layout, and export the `O_CLOEXEC` dma-buf fd into `args`.
fn create_and_export_image(
    vk: &VkContext,
    intent: &AllocIntent,
    sel: &gralloc_logic::layout::SelectedModifiers,
    exportable: &ModifierList,
    dedicated_only: bool,
    fmt_list: Option<&VkImageFormatListCreateInfoKHR>,
    args: &mut alloc_args,
) -> Result<(), c_int> {
    let width = intent.width;
    let height = intent.height;
    let format = intent.format;
    let kind_label = sel.kind.label();
    let fmt_list_ptr = fmt_list.map_or(ptr::null(), |f| ptr::from_ref(f).cast::<c_void>());

    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: fmt_list_ptr,
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mli = VkImageDrmFormatModifierListCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        pNext: (&raw const emi).cast::<c_void>(),
        drmFormatModifierCount: u32::try_from(exportable.len()).unwrap_or(0),
        pDrmFormatModifiers: exportable.as_slice().as_ptr(),
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const mli).cast::<c_void>(),
        flags: sel.create_flags,
        imageType: VK_IMAGE_TYPE_2D,
        format: format.vk_format(),
        extent: VkExtent3D {
            width,
            height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        usage: sel.usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };

    let mut image = vk_null_image();
    // SAFETY: `ici` and its `pNext` chain are live for `vkCreateImage`.
    let r = unsafe { (vk.create_image)(vk.device, &raw const ici, ptr::null(), &raw mut image) };
    if r != VK_SUCCESS {
        log_err!(
            "alloc {width}x{height} {} {kind_label}: vkCreateImage: {} ({r}), modifiers {}",
            format.name(),
            vk_result_name(r),
            format_modifier_list(exportable.as_slice())
        );
        let code = if r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY {
            ENOMEM
        } else {
            EINVAL
        };
        return Err(-const_c_int(code));
    }

    let img_guard = TransientImage { vk, handle: image };
    let (mem_guard, alloc_size, mem_type_index) =
        allocate_and_bind_image_memory(vk, intent, sel, exportable, img_guard.handle)?;

    let res = export_bound_image(
        vk,
        intent,
        sel,
        img_guard.handle,
        mem_guard.handle,
        alloc_size,
        mem_type_index,
        dedicated_only,
        exportable,
        args,
    );
    // DestroyImage before FreeMemory (matching Vulkan/C teardown order).
    drop(img_guard);
    drop(mem_guard);
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "exporting a bound image carries the image/memory handles and trace metadata from the allocator step"
)]
fn export_bound_image(
    vk: &VkContext,
    intent: &AllocIntent,
    sel: &gralloc_logic::layout::SelectedModifiers,
    image: VkImage,
    mem: VkDeviceMemory,
    alloc_size: u64,
    mem_type_index: u32,
    dedicated_only: bool,
    exportable: &ModifierList,
    args: &mut alloc_args,
) -> Result<(), c_int> {
    let width = intent.width;
    let height = intent.height;
    let format = intent.format;
    let kind_label = sel.kind.label();

    let mut chosen = VkImageDrmFormatModifierPropertiesEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
        pNext: ptr::null_mut(),
        drmFormatModifier: 0,
    };
    // SAFETY: `image` is a valid DRM-modifier `VkImage`.
    let r = unsafe { (vk.get_image_drm_mod_props)(vk.device, image, &raw mut chosen) };
    if r != VK_SUCCESS {
        log_err!(
            "alloc {width}x{height} {} {kind_label}: vkGetImageDrmFormatModifierPropertiesEXT: {} ({r})",
            format.name(),
            vk_result_name(r)
        );
        return Err(-const_c_int(EINVAL));
    }

    let sub = VkImageSubresource {
        aspectMask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
        mipLevel: 0,
        arrayLayer: 0,
    };
    // SAFETY: `VkSubresourceLayout` is plain C data.
    let mut layout: VkSubresourceLayout = unsafe { std::mem::zeroed() };
    // SAFETY: `image` is a single-plane DRM-modifier `VkImage`.
    unsafe { (vk.get_image_subresource_layout)(vk.device, image, &raw const sub, &raw mut layout) };

    let validated = match validate_plane0_layout(
        width,
        format,
        sel.linear,
        intent.mappable(),
        layout.offset,
        layout.rowPitch,
        chosen.drmFormatModifier,
    ) {
        Ok(v) => v,
        Err(err) => {
            log_err!(
                "alloc {width}x{height} {} {kind_label}: {err} size {}",
                format.name(),
                layout.size
            );
            return Err(-const_c_int(EINVAL));
        }
    };

    let gfi = VkMemoryGetFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        pNext: ptr::null(),
        memory: mem,
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut raw_fd: c_int = -1;
    // SAFETY: `mem` was allocated with `DMA_BUF_BIT_EXT` export info.
    let r = unsafe { (vk.get_memory_fd)(vk.device, &raw const gfi, &raw mut raw_fd) };
    let Some(owned_fd) = (r == VK_SUCCESS)
        .then(|| OwnedFd::from_raw(raw_fd))
        .flatten()
    else {
        log_err!(
            "alloc {width}x{height} {} {kind_label}: vkGetMemoryFdKHR: {} ({r}) fd {raw_fd}",
            format.name(),
            vk_result_name(r)
        );
        return Err(-const_c_int(EINVAL));
    };
    ensure_fd_cloexec(owned_fd.as_raw());

    let out_fd = owned_fd.into_raw();
    args.out_fd = out_fd;
    args.out_stride = validated.out_stride;
    args.out_modifier = chosen.drmFormatModifier;
    args.out_map_stride = validated.out_map_stride;

    log_trace!(
        "alloc {width}x{height} {} {kind_label} scanout={} flags 0x{:x} -> fd {out_fd} modifier 0x{:016x} stride {} size {alloc_size} memtype {mem_type_index} (0x{:x}) usage 0x{:x}{}, from [{}]",
        format.name(),
        u8::from(args.use_scanout),
        intent.alloc_flags.raw(),
        args.out_modifier,
        args.out_stride,
        vk.mem_type_flags()
            .get(usize_from_u32(mem_type_index))
            .copied()
            .unwrap_or(0),
        sel.usage,
        if dedicated_only {
            " dedicated-only"
        } else {
            ""
        },
        format_modifier_list(exportable.as_slice())
    );
    Ok(())
}

/// Allocate an exportable dma-buf image through the process-wide Vulkan ICD.
pub(crate) fn alloc_buffer(
    rdev: Option<DrmRdev>,
    args: &mut alloc_args,
    alloc_flags: AllocFlags,
) -> Result<(), c_int> {
    args.out_fd = -1;
    let width = args.width;
    let height = args.height;

    let format = match PixelFormat::try_from(args.drm_format) {
        Ok(f) => f,
        Err(err) => {
            log_err!("alloc {width}x{height}: {err}");
            return Err(-const_c_int(EINVAL));
        }
    };
    let intent = match AllocIntent::new(
        width,
        height,
        format,
        args.force_linear,
        args.needs_map_stride,
        args.use_scanout,
        alloc_flags,
    ) {
        Ok(i) => i,
        Err(err) => {
            log_err!("alloc {width}x{height} {}: {err}", format.name());
            return Err(-const_c_int(EINVAL));
        }
    };

    let vk = vk_get(rdev)?;
    let (dev_mods_buf, dev_mods_len) = query_format_modifiers(vk, format.vk_format());
    let dev_mods = dev_mods_buf.get(..dev_mods_len).unwrap_or(&[]);

    let sel = match select_modifier_candidates(DRIVER_FLAVOR, &intent, dev_mods) {
        Ok(s) => s,
        Err(err) => {
            log_err!(
                "alloc {width}x{height} {} {}: {err}",
                format.name(),
                intent.initial_kind().label()
            );
            return Err(-const_c_int(EINVAL));
        }
    };
    for &skipped in sel.skipped_for_height.as_slice() {
        log_trace!(
            "alloc {width}x{height} {}: modifier 0x{skipped:016x} exceeds the image's block height",
            format.name()
        );
    }

    let view_formats: [VkFormat; 2] = [
        format.vk_format(),
        format
            .srgb_vk_format()
            .unwrap_or(gralloc_sys::VK_FORMAT_UNDEFINED),
    ];
    let fmt_list = VkImageFormatListCreateInfoKHR {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO_KHR,
        pNext: ptr::null(),
        viewFormatCount: 2,
        pViewFormats: view_formats.as_ptr(),
    };
    let opt_fmt_list = format.srgb_vk_format().map(|_| &fmt_list);

    let (exportable, dedicated_only) = filter_exportable_modifiers(vk, &intent, &sel, opt_fmt_list);
    if exportable.is_empty() {
        log_err!(
            "alloc {width}x{height} {} {}: no candidate modifier ({}) is exportable as dma-buf at this size/usage (usage 0x{:x} flags 0x{:x})",
            format.name(),
            sel.kind.label(),
            format_modifier_list(sel.candidates.as_slice()),
            sel.usage,
            sel.create_flags
        );
        return Err(-const_c_int(EINVAL));
    }

    create_and_export_image(
        vk,
        &intent,
        &sel,
        &exportable,
        dedicated_only,
        opt_fmt_list,
        args,
    )
}

fn make_two_plane_layouts(strides: [u32; 2], offsets: [u32; 2]) -> [VkSubresourceLayout; 2] {
    [
        VkSubresourceLayout {
            offset: u64::from(offsets[0]),
            size: 0,
            rowPitch: u64::from(strides[0]),
            arrayPitch: 0,
            depthPitch: 0,
        },
        VkSubresourceLayout {
            offset: u64::from(offsets[1]),
            size: 0,
            rowPitch: u64::from(strides[1]),
            arrayPitch: 0,
            depthPitch: 0,
        },
    ]
}

/// Query per-plane memory requirements using a transient `DISJOINT` LINEAR image.
fn query_disjoint_plane_reqs(
    vk: &VkContext,
    mp: MultiPlanarFormat,
    drm_format: u32,
    width: u32,
    height: u32,
    strides: [u32; 2],
) -> Result<[PlaneMemReq; 2], c_int> {
    let planes = make_two_plane_layouts(strides, [0, 0]);
    let explicit_info = VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: ptr::null(),
        drmFormatModifier: GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
        drmFormatModifierPlaneCount: 2,
        pPlaneLayouts: planes.as_ptr(),
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const explicit_info).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: VK_IMAGE_CREATE_DISJOINT_BIT,
        imageType: VK_IMAGE_TYPE_2D,
        format: mp.vk_format(),
        extent: VkExtent3D {
            width,
            height,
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

    let mut disjoint_img = vk_null_image();
    // SAFETY: `ici` and its `pNext` chain are live for `vkCreateImage`.
    let r = unsafe {
        (vk.create_image)(
            vk.device,
            &raw const ici,
            ptr::null(),
            &raw mut disjoint_img,
        )
    };
    if r != VK_SUCCESS {
        log_err!(
            "plane_layout {width}x{height} format 0x{drm_format:08x}: vkCreateImage(DISJOINT, LINEAR, pitches {}/{}): {} ({r})",
            strides[0],
            strides[1],
            vk_result_name(r)
        );
        let code = if r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY {
            ENOMEM
        } else {
            EINVAL
        };
        return Err(-const_c_int(code));
    }
    let img_guard = TransientImage {
        vk,
        handle: disjoint_img,
    };

    let mut plane_reqs = [PlaneMemReq {
        size: 0,
        alignment: 1,
    }; 2];
    let aspects = [VK_IMAGE_ASPECT_PLANE_0_BIT, VK_IMAGE_ASPECT_PLANE_1_BIT];
    for (dst, &aspect) in plane_reqs.iter_mut().zip(aspects.iter()) {
        let pi = VkImagePlaneMemoryRequirementsInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
            pNext: ptr::null(),
            planeAspect: aspect,
        };
        let mi = VkImageMemoryRequirementsInfo2 {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            pNext: (&raw const pi).cast::<c_void>(),
            image: img_guard.handle,
        };
        // SAFETY: `VkMemoryRequirements2` is plain C data; `sType` set below.
        let mut mr: VkMemoryRequirements2 = unsafe { std::mem::zeroed() };
        mr.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        // SAFETY: `mi` chains `&raw const pi` and `img_guard.handle` is a valid DISJOINT image.
        unsafe { (vk.get_image_mem_reqs2)(vk.device, &raw const mi, &raw mut mr) };
        *dst = PlaneMemReq {
            size: mr.memoryRequirements.size,
            alignment: mr.memoryRequirements.alignment,
        };
    }
    Ok(plane_reqs)
}

/// Validate a non-DISJOINT LINEAR image with the computed offsets and return its required byte size.
fn query_whole_plane_image_size(
    vk: &VkContext,
    mp: MultiPlanarFormat,
    drm_format: u32,
    width: u32,
    height: u32,
    strides: [u32; 2],
    offsets: [u32; 2],
) -> Result<u64, c_int> {
    let planes = make_two_plane_layouts(strides, offsets);
    let explicit_info = VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: ptr::null(),
        drmFormatModifier: GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR,
        drmFormatModifierPlaneCount: 2,
        pPlaneLayouts: planes.as_ptr(),
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const explicit_info).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: mp.vk_format(),
        extent: VkExtent3D {
            width,
            height,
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

    let mut whole_img = vk_null_image();
    // SAFETY: `ici` and its `pNext` chain are live for `vkCreateImage`.
    let r =
        unsafe { (vk.create_image)(vk.device, &raw const ici, ptr::null(), &raw mut whole_img) };
    if r != VK_SUCCESS {
        log_err!(
            "plane_layout {width}x{height} format 0x{drm_format:08x}: vkCreateImage(LINEAR, plane offsets {}/{}, pitches {}/{}): {} ({r}); the driver cannot import this layout",
            offsets[0],
            offsets[1],
            strides[0],
            strides[1],
            vk_result_name(r)
        );
        let code = if r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY {
            ENOMEM
        } else {
            EINVAL
        };
        return Err(-const_c_int(code));
    }
    let img_guard = TransientImage {
        vk,
        handle: whole_img,
    };
    // SAFETY: `VkMemoryRequirements` is plain C data.
    let mut reqs: VkMemoryRequirements = unsafe { std::mem::zeroed() };
    // SAFETY: `img_guard.handle` is a valid `VkImage` on `vk.device`.
    unsafe { (vk.get_image_mem_reqs)(vk.device, img_guard.handle, &raw mut reqs) };
    Ok(reqs.size)
}

/// Compute per-plane offsets and total buffer size for a two-plane LINEAR NV12/P010 buffer.
pub(crate) fn query_plane_layout(
    rdev: Option<DrmRdev>,
    drm_format: u32,
    width: u32,
    height: u32,
    strides: [u32; 2],
    offsets: &mut [u32; 2],
) -> Result<u64, c_int> {
    let mp = match MultiPlanarFormat::try_from(drm_format) {
        Ok(f) => f,
        Err(err) => {
            log_err!("plane_layout {width}x{height}: {err}");
            return Err(-const_c_int(EINVAL));
        }
    };
    if width == 0 || height == 0 {
        log_err!("plane_layout {width}x{height} format 0x{drm_format:08x}: empty extent");
        return Err(-const_c_int(EINVAL));
    }

    let vk = vk_get(rdev)?;
    let (dev_mods_buf, dev_mods_len) = query_format_modifiers(vk, mp.vk_format());
    let dev_mods = dev_mods_buf.get(..dev_mods_len).unwrap_or(&[]);
    if let Err(err) = check_two_plane_linear_disjoint(dev_mods) {
        log_err!("plane_layout {width}x{height} format 0x{drm_format:08x}: {err}");
        return Err(-const_c_int(EINVAL));
    }

    let plane_reqs = query_disjoint_plane_reqs(vk, mp, drm_format, width, height, strides)?;
    let orig_offsets = *offsets;
    let computed = match compute_two_plane_offsets(orig_offsets, plane_reqs) {
        Ok(c) => c,
        Err(err) => {
            log_err!("plane_layout {width}x{height} format 0x{drm_format:08x}: {err}");
            return Err(-const_c_int(EINVAL));
        }
    };
    let whole_size =
        query_whole_plane_image_size(vk, mp, drm_format, width, height, strides, computed.offsets)?;

    let total_size = finalize_plane_total_size(computed.planes_end, whole_size);
    log_trace!(
        "plane_layout {width}x{height} {} format 0x{drm_format:08x} pitches {}/{}: plane offsets {}/{} -> {}/{} (plane requirements {}/{} B, alignment {}/{}), image {whole_size} B, buffer {total_size} B",
        mp.name(),
        strides[0],
        strides[1],
        orig_offsets[0],
        orig_offsets[1],
        computed.offsets[0],
        computed.offsets[1],
        plane_reqs[0].size,
        plane_reqs[1].size,
        plane_reqs[0].alignment,
        plane_reqs[1].alignment
    );
    *offsets = computed.offsets;
    Ok(total_size)
}
