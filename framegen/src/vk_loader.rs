// SPDX-License-Identifier: MIT
//! Dynamic Vulkan 1.1 loader (`libvulkan.so` on Android, `libvulkan.so.1` on host) with typed
//! instance and device dispatch tables. Zero work at `dlopen` (loaded lazily on context init).

use std::{
    ffi::{CStr, c_void},
    ptr,
    sync::OnceLock,
};

use framegen_sys as vk;
use thiserror::Error;

use crate::os::{OsError, SharedLib, ptr_to_fn};

/// Errors from resolving Vulkan loader or device entry points.
#[derive(Debug, Error)]
pub(crate) enum VkLoadError {
    /// Failed to `dlopen` Vulkan loader library or find `vkGetInstanceProcAddr`.
    #[error("failed to load Vulkan library: {0}")]
    Os(#[from] OsError),
    /// A required Vulkan command was missing from the instance or device dispatch table.
    #[error("required Vulkan symbol missing: {0}")]
    MissingSymbol(&'static str),
}

struct LoaderLib {
    _lib: SharedLib,
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

static LOADER: OnceLock<Result<LoaderLib, String>> = OnceLock::new();

pub(crate) fn get_instance_proc_addr_fn() -> Result<vk::PFN_vkGetInstanceProcAddr, VkLoadError> {
    let entry = LOADER.get_or_init(|| {
        #[cfg(target_os = "android")]
        let lib_name = "libvulkan.so";
        #[cfg(not(target_os = "android"))]
        let lib_name = "libvulkan.so.1";

        let lib = SharedLib::open(lib_name).map_err(|e| e.to_string())?;
        // SAFETY: `vkGetInstanceProcAddr` signature matches `vk::PFN_vkGetInstanceProcAddr`.
        let gipa: vk::PFN_vkGetInstanceProcAddr = unsafe {
            lib.sym_fn(c"vkGetInstanceProcAddr")
                .map_err(|e| e.to_string())?
        };
        Ok(LoaderLib {
            _lib: lib,
            get_instance_proc_addr: gipa,
        })
    });
    match entry {
        Ok(l) => Ok(l.get_instance_proc_addr),
        Err(msg) => Err(VkLoadError::Os(OsError::DlOpenFailed {
            name: "libvulkan".to_owned(),
            detail: msg.clone(),
        })),
    }
}

/// Resolve a non-null instance-level Vulkan command pointer.
///
/// # Safety
/// `T` must be the exact `PFN_vk*` type declared for `name` in `<vulkan/vulkan_core.h>`.
pub(crate) unsafe fn load_instance_fn<T: Copy>(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::VkInstance,
    name: &'static CStr,
) -> Result<T, VkLoadError> {
    let gipa_fn = gipa.ok_or(VkLoadError::MissingSymbol("vkGetInstanceProcAddr"))?;
    // SAFETY: `gipa_fn` is a valid `vkGetInstanceProcAddr`, `name` is NUL-terminated.
    let raw = unsafe { gipa_fn(instance, name.as_ptr()) };
    let Some(func) = raw else {
        return Err(VkLoadError::MissingSymbol(
            name.to_str().unwrap_or("vkInstanceFn"),
        ));
    };
    #[expect(
        clippy::as_conversions,
        reason = "PFN_vkVoidFunction (unsafe extern C fn()) -> *const c_void for ptr_to_fn"
    )]
    let raw_ptr = func as *const c_void;
    // SAFETY: caller guarantees `T` matches `name`'s exact Vulkan signature; converting non-null
    // `PFN_vkVoidFunction` via the crate's single `ptr_to_fn` helper.
    Ok(unsafe { ptr_to_fn::<T>(raw_ptr) })
}

/// Resolve an optional instance-level Vulkan command pointer (returns `None` if unavailable).
///
/// # Safety
/// `T` must be the exact `PFN_vk*` type declared for `name` in `<vulkan/vulkan_core.h>`.
pub(crate) unsafe fn try_load_instance_fn<T: Copy>(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::VkInstance,
    name: &'static CStr,
) -> Option<T> {
    let gipa_fn = gipa?;
    // SAFETY: `gipa_fn` is a valid `vkGetInstanceProcAddr`, `name` is NUL-terminated.
    let func = unsafe { gipa_fn(instance, name.as_ptr()) }?;
    #[expect(
        clippy::as_conversions,
        reason = "PFN_vkVoidFunction (unsafe extern C fn()) -> *const c_void for ptr_to_fn"
    )]
    let raw_ptr = func as *const c_void;
    // SAFETY: caller guarantees `T` matches `name`'s exact Vulkan signature.
    Some(unsafe { ptr_to_fn::<T>(raw_ptr) })
}

/// Resolve a device-level Vulkan command pointer (returns `None` if unavailable).
///
/// # Safety
/// `T` must be the exact `PFN_vk*` type declared for `name` in `<vulkan/vulkan_core.h>`.
pub(crate) unsafe fn try_load_device_fn<T: Copy>(
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    device: vk::VkDevice,
    name: &'static CStr,
) -> Option<T> {
    let gdpa_fn = gdpa?;
    // SAFETY: `gdpa_fn` is a valid `vkGetDeviceProcAddr`, `name` is NUL-terminated.
    let func = unsafe { gdpa_fn(device, name.as_ptr()) }?;
    #[expect(
        clippy::as_conversions,
        reason = "PFN_vkVoidFunction (unsafe extern C fn()) -> *const c_void for ptr_to_fn"
    )]
    let raw_ptr = func as *const c_void;
    // SAFETY: caller guarantees `T` matches `name`'s exact Vulkan signature.
    Some(unsafe { ptr_to_fn::<T>(raw_ptr) })
}

/// Resolve a required device-level Vulkan command pointer.
///
/// # Safety
/// `T` must be the exact `PFN_vk*` type declared for `name` in `<vulkan/vulkan_core.h>`.
pub(crate) unsafe fn load_device_fn<T: Copy>(
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    device: vk::VkDevice,
    name: &'static CStr,
) -> Result<T, VkLoadError> {
    // SAFETY: caller guarantees `T` matches `name`'s exact Vulkan signature.
    unsafe { try_load_device_fn(gdpa, device, name) }
        .ok_or_else(|| VkLoadError::MissingSymbol(name.to_str().unwrap_or("vkDeviceFn")))
}

/// Instance-level Vulkan function table.
#[derive(Clone, Copy)]
pub(crate) struct InstanceFns {
    pub(crate) destroy_instance: vk::PFN_vkDestroyInstance,
    pub(crate) enumerate_physical_devices: vk::PFN_vkEnumeratePhysicalDevices,
    pub(crate) get_physical_device_properties: vk::PFN_vkGetPhysicalDeviceProperties,
    pub(crate) get_physical_device_properties2: vk::PFN_vkGetPhysicalDeviceProperties2,
    pub(crate) get_physical_device_features: vk::PFN_vkGetPhysicalDeviceFeatures,
    pub(crate) enumerate_device_extension_properties: vk::PFN_vkEnumerateDeviceExtensionProperties,
    pub(crate) get_physical_device_queue_family_properties:
        vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    pub(crate) get_physical_device_memory_properties: vk::PFN_vkGetPhysicalDeviceMemoryProperties,
    pub(crate) create_device: vk::PFN_vkCreateDevice,
    pub(crate) get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

impl std::fmt::Debug for InstanceFns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InstanceFns { .. }")
    }
}

impl InstanceFns {
    pub(crate) fn load_global(
        gipa: vk::PFN_vkGetInstanceProcAddr,
    ) -> Result<vk::PFN_vkCreateInstance, VkLoadError> {
        // SAFETY: `vkCreateInstance` matches `PFN_vkCreateInstance`.
        unsafe { load_instance_fn(gipa, ptr::null_mut(), c"vkCreateInstance") }
    }

    pub(crate) fn load_instance(
        gipa: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::VkInstance,
    ) -> Result<Self, VkLoadError> {
        // SAFETY: matches `PFN_vkDestroyInstance`.
        let destroy_instance = unsafe { load_instance_fn(gipa, instance, c"vkDestroyInstance") }?;
        // SAFETY: matches `PFN_vkEnumeratePhysicalDevices`.
        let enumerate_physical_devices =
            unsafe { load_instance_fn(gipa, instance, c"vkEnumeratePhysicalDevices") }?;
        // SAFETY: matches `PFN_vkGetPhysicalDeviceProperties`.
        let get_physical_device_properties =
            unsafe { load_instance_fn(gipa, instance, c"vkGetPhysicalDeviceProperties") }?;
        // SAFETY: matches `PFN_vkGetPhysicalDeviceProperties2` when present (Vulkan 1.1+).
        let get_physical_device_properties2 =
            unsafe { try_load_instance_fn(gipa, instance, c"vkGetPhysicalDeviceProperties2") }
                .flatten();
        // SAFETY: matches `PFN_vkGetPhysicalDeviceFeatures`.
        let get_physical_device_features =
            unsafe { load_instance_fn(gipa, instance, c"vkGetPhysicalDeviceFeatures") }?;
        // SAFETY: matches `PFN_vkEnumerateDeviceExtensionProperties`.
        let enumerate_device_extension_properties =
            unsafe { load_instance_fn(gipa, instance, c"vkEnumerateDeviceExtensionProperties") }?;
        // SAFETY: matches `PFN_vkGetPhysicalDeviceQueueFamilyProperties`.
        let get_physical_device_queue_family_properties = unsafe {
            load_instance_fn(gipa, instance, c"vkGetPhysicalDeviceQueueFamilyProperties")
        }?;
        // SAFETY: matches `PFN_vkGetPhysicalDeviceMemoryProperties`.
        let get_physical_device_memory_properties =
            unsafe { load_instance_fn(gipa, instance, c"vkGetPhysicalDeviceMemoryProperties") }?;
        // SAFETY: matches `PFN_vkCreateDevice`.
        let create_device = unsafe { load_instance_fn(gipa, instance, c"vkCreateDevice") }?;
        // SAFETY: matches `PFN_vkGetDeviceProcAddr`.
        let get_device_proc_addr =
            unsafe { load_instance_fn(gipa, instance, c"vkGetDeviceProcAddr") }?;

        Ok(Self {
            destroy_instance,
            enumerate_physical_devices,
            get_physical_device_properties,
            get_physical_device_properties2,
            get_physical_device_features,
            enumerate_device_extension_properties,
            get_physical_device_queue_family_properties,
            get_physical_device_memory_properties,
            create_device,
            get_device_proc_addr,
        })
    }
}

/// Device-level Vulkan function table used by the compute engine.
#[derive(Clone, Copy)]
pub(crate) struct DeviceFns {
    pub(crate) destroy_device: vk::PFN_vkDestroyDevice,
    pub(crate) get_device_queue: vk::PFN_vkGetDeviceQueue,
    pub(crate) device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    pub(crate) queue_submit: vk::PFN_vkQueueSubmit,
    pub(crate) create_image: vk::PFN_vkCreateImage,
    pub(crate) destroy_image: vk::PFN_vkDestroyImage,
    pub(crate) create_image_view: vk::PFN_vkCreateImageView,
    pub(crate) destroy_image_view: vk::PFN_vkDestroyImageView,
    pub(crate) create_sampler: vk::PFN_vkCreateSampler,
    pub(crate) destroy_sampler: vk::PFN_vkDestroySampler,
    pub(crate) get_image_memory_requirements: vk::PFN_vkGetImageMemoryRequirements,
    pub(crate) allocate_memory: vk::PFN_vkAllocateMemory,
    pub(crate) free_memory: vk::PFN_vkFreeMemory,
    pub(crate) bind_image_memory: vk::PFN_vkBindImageMemory,
    pub(crate) create_buffer: vk::PFN_vkCreateBuffer,
    pub(crate) destroy_buffer: vk::PFN_vkDestroyBuffer,
    pub(crate) get_buffer_memory_requirements: vk::PFN_vkGetBufferMemoryRequirements,
    pub(crate) bind_buffer_memory: vk::PFN_vkBindBufferMemory,
    pub(crate) map_memory: vk::PFN_vkMapMemory,
    pub(crate) unmap_memory: vk::PFN_vkUnmapMemory,
    pub(crate) create_command_pool: vk::PFN_vkCreateCommandPool,
    pub(crate) destroy_command_pool: vk::PFN_vkDestroyCommandPool,
    pub(crate) allocate_command_buffers: vk::PFN_vkAllocateCommandBuffers,
    pub(crate) reset_command_buffer: vk::PFN_vkResetCommandBuffer,
    pub(crate) begin_command_buffer: vk::PFN_vkBeginCommandBuffer,
    pub(crate) end_command_buffer: vk::PFN_vkEndCommandBuffer,
    pub(crate) cmd_pipeline_barrier: vk::PFN_vkCmdPipelineBarrier,
    pub(crate) cmd_clear_color_image: vk::PFN_vkCmdClearColorImage,
    pub(crate) cmd_copy_image: vk::PFN_vkCmdCopyImage,
    pub(crate) cmd_blit_image: vk::PFN_vkCmdBlitImage,
    pub(crate) cmd_copy_buffer_to_image: vk::PFN_vkCmdCopyBufferToImage,
    pub(crate) cmd_copy_image_to_buffer: vk::PFN_vkCmdCopyImageToBuffer,
    pub(crate) cmd_bind_pipeline: vk::PFN_vkCmdBindPipeline,
    pub(crate) cmd_bind_descriptor_sets: vk::PFN_vkCmdBindDescriptorSets,
    pub(crate) cmd_push_constants: vk::PFN_vkCmdPushConstants,
    pub(crate) cmd_dispatch: vk::PFN_vkCmdDispatch,
    pub(crate) cmd_reset_query_pool: vk::PFN_vkCmdResetQueryPool,
    pub(crate) cmd_write_timestamp: vk::PFN_vkCmdWriteTimestamp,
    pub(crate) create_query_pool: vk::PFN_vkCreateQueryPool,
    pub(crate) destroy_query_pool: vk::PFN_vkDestroyQueryPool,
    pub(crate) get_query_pool_results: vk::PFN_vkGetQueryPoolResults,
    pub(crate) create_fence: vk::PFN_vkCreateFence,
    pub(crate) destroy_fence: vk::PFN_vkDestroyFence,
    pub(crate) wait_for_fences: vk::PFN_vkWaitForFences,
    pub(crate) reset_fences: vk::PFN_vkResetFences,
    pub(crate) create_semaphore: vk::PFN_vkCreateSemaphore,
    pub(crate) destroy_semaphore: vk::PFN_vkDestroySemaphore,
    pub(crate) create_shader_module: vk::PFN_vkCreateShaderModule,
    pub(crate) destroy_shader_module: vk::PFN_vkDestroyShaderModule,
    pub(crate) create_descriptor_set_layout: vk::PFN_vkCreateDescriptorSetLayout,
    pub(crate) destroy_descriptor_set_layout: vk::PFN_vkDestroyDescriptorSetLayout,
    pub(crate) create_descriptor_pool: vk::PFN_vkCreateDescriptorPool,
    pub(crate) destroy_descriptor_pool: vk::PFN_vkDestroyDescriptorPool,
    pub(crate) allocate_descriptor_sets: vk::PFN_vkAllocateDescriptorSets,
    pub(crate) update_descriptor_sets: vk::PFN_vkUpdateDescriptorSets,
    pub(crate) create_pipeline_layout: vk::PFN_vkCreatePipelineLayout,
    pub(crate) destroy_pipeline_layout: vk::PFN_vkDestroyPipelineLayout,
    pub(crate) create_compute_pipelines: vk::PFN_vkCreateComputePipelines,
    pub(crate) destroy_pipeline: vk::PFN_vkDestroyPipeline,
    pub(crate) get_memory_fd_properties_khr: vk::PFN_vkGetMemoryFdPropertiesKHR,
    pub(crate) import_semaphore_fd_khr: vk::PFN_vkImportSemaphoreFdKHR,
    pub(crate) get_semaphore_fd_khr: vk::PFN_vkGetSemaphoreFdKHR,
}

impl std::fmt::Debug for DeviceFns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceFns { .. }")
    }
}

macro_rules! load_dev_req {
    ($gdpa:expr, $dev:expr, $sym:literal) => {{
        // SAFETY: symbol literal matches the corresponding `vk::PFN_vk*` field type from `vulkan_core.h`.
        unsafe { load_device_fn($gdpa, $dev, $sym)? }
    }};
}

macro_rules! load_dev_opt {
    ($gdpa:expr, $dev:expr, $sym:literal) => {{
        // SAFETY: symbol literal matches the corresponding `vk::PFN_vk*` field type from `vulkan_core.h`.
        unsafe { try_load_device_fn($gdpa, $dev, $sym).flatten() }
    }};
}

impl DeviceFns {
    pub(crate) fn load(
        gdpa: vk::PFN_vkGetDeviceProcAddr,
        dev: vk::VkDevice,
    ) -> Result<Self, VkLoadError> {
        Ok(Self {
            destroy_device: load_dev_req!(gdpa, dev, c"vkDestroyDevice"),
            get_device_queue: load_dev_req!(gdpa, dev, c"vkGetDeviceQueue"),
            device_wait_idle: load_dev_req!(gdpa, dev, c"vkDeviceWaitIdle"),
            queue_submit: load_dev_req!(gdpa, dev, c"vkQueueSubmit"),
            create_image: load_dev_req!(gdpa, dev, c"vkCreateImage"),
            destroy_image: load_dev_req!(gdpa, dev, c"vkDestroyImage"),
            create_image_view: load_dev_req!(gdpa, dev, c"vkCreateImageView"),
            destroy_image_view: load_dev_req!(gdpa, dev, c"vkDestroyImageView"),
            create_sampler: load_dev_req!(gdpa, dev, c"vkCreateSampler"),
            destroy_sampler: load_dev_req!(gdpa, dev, c"vkDestroySampler"),
            get_image_memory_requirements: load_dev_req!(
                gdpa,
                dev,
                c"vkGetImageMemoryRequirements"
            ),
            allocate_memory: load_dev_req!(gdpa, dev, c"vkAllocateMemory"),
            free_memory: load_dev_req!(gdpa, dev, c"vkFreeMemory"),
            bind_image_memory: load_dev_req!(gdpa, dev, c"vkBindImageMemory"),
            create_buffer: load_dev_req!(gdpa, dev, c"vkCreateBuffer"),
            destroy_buffer: load_dev_req!(gdpa, dev, c"vkDestroyBuffer"),
            get_buffer_memory_requirements: load_dev_req!(
                gdpa,
                dev,
                c"vkGetBufferMemoryRequirements"
            ),
            bind_buffer_memory: load_dev_req!(gdpa, dev, c"vkBindBufferMemory"),
            map_memory: load_dev_req!(gdpa, dev, c"vkMapMemory"),
            unmap_memory: load_dev_req!(gdpa, dev, c"vkUnmapMemory"),
            create_command_pool: load_dev_req!(gdpa, dev, c"vkCreateCommandPool"),
            destroy_command_pool: load_dev_req!(gdpa, dev, c"vkDestroyCommandPool"),
            allocate_command_buffers: load_dev_req!(gdpa, dev, c"vkAllocateCommandBuffers"),
            reset_command_buffer: load_dev_req!(gdpa, dev, c"vkResetCommandBuffer"),
            begin_command_buffer: load_dev_req!(gdpa, dev, c"vkBeginCommandBuffer"),
            end_command_buffer: load_dev_req!(gdpa, dev, c"vkEndCommandBuffer"),
            cmd_pipeline_barrier: load_dev_req!(gdpa, dev, c"vkCmdPipelineBarrier"),
            cmd_clear_color_image: load_dev_req!(gdpa, dev, c"vkCmdClearColorImage"),
            cmd_copy_image: load_dev_req!(gdpa, dev, c"vkCmdCopyImage"),
            cmd_blit_image: load_dev_req!(gdpa, dev, c"vkCmdBlitImage"),
            cmd_copy_buffer_to_image: load_dev_req!(gdpa, dev, c"vkCmdCopyBufferToImage"),
            cmd_copy_image_to_buffer: load_dev_req!(gdpa, dev, c"vkCmdCopyImageToBuffer"),
            cmd_bind_pipeline: load_dev_req!(gdpa, dev, c"vkCmdBindPipeline"),
            cmd_bind_descriptor_sets: load_dev_req!(gdpa, dev, c"vkCmdBindDescriptorSets"),
            cmd_push_constants: load_dev_req!(gdpa, dev, c"vkCmdPushConstants"),
            cmd_dispatch: load_dev_req!(gdpa, dev, c"vkCmdDispatch"),
            cmd_reset_query_pool: load_dev_req!(gdpa, dev, c"vkCmdResetQueryPool"),
            cmd_write_timestamp: load_dev_req!(gdpa, dev, c"vkCmdWriteTimestamp"),
            create_query_pool: load_dev_req!(gdpa, dev, c"vkCreateQueryPool"),
            destroy_query_pool: load_dev_req!(gdpa, dev, c"vkDestroyQueryPool"),
            get_query_pool_results: load_dev_req!(gdpa, dev, c"vkGetQueryPoolResults"),
            create_fence: load_dev_req!(gdpa, dev, c"vkCreateFence"),
            destroy_fence: load_dev_req!(gdpa, dev, c"vkDestroyFence"),
            wait_for_fences: load_dev_req!(gdpa, dev, c"vkWaitForFences"),
            reset_fences: load_dev_req!(gdpa, dev, c"vkResetFences"),
            create_semaphore: load_dev_req!(gdpa, dev, c"vkCreateSemaphore"),
            destroy_semaphore: load_dev_req!(gdpa, dev, c"vkDestroySemaphore"),
            create_shader_module: load_dev_req!(gdpa, dev, c"vkCreateShaderModule"),
            destroy_shader_module: load_dev_req!(gdpa, dev, c"vkDestroyShaderModule"),
            create_descriptor_set_layout: load_dev_req!(gdpa, dev, c"vkCreateDescriptorSetLayout"),
            destroy_descriptor_set_layout: load_dev_req!(
                gdpa,
                dev,
                c"vkDestroyDescriptorSetLayout"
            ),
            create_descriptor_pool: load_dev_req!(gdpa, dev, c"vkCreateDescriptorPool"),
            destroy_descriptor_pool: load_dev_req!(gdpa, dev, c"vkDestroyDescriptorPool"),
            allocate_descriptor_sets: load_dev_req!(gdpa, dev, c"vkAllocateDescriptorSets"),
            update_descriptor_sets: load_dev_req!(gdpa, dev, c"vkUpdateDescriptorSets"),
            create_pipeline_layout: load_dev_req!(gdpa, dev, c"vkCreatePipelineLayout"),
            destroy_pipeline_layout: load_dev_req!(gdpa, dev, c"vkDestroyPipelineLayout"),
            create_compute_pipelines: load_dev_req!(gdpa, dev, c"vkCreateComputePipelines"),
            destroy_pipeline: load_dev_req!(gdpa, dev, c"vkDestroyPipeline"),
            get_memory_fd_properties_khr: load_dev_opt!(gdpa, dev, c"vkGetMemoryFdPropertiesKHR"),
            import_semaphore_fd_khr: load_dev_opt!(gdpa, dev, c"vkImportSemaphoreFdKHR"),
            get_semaphore_fd_khr: load_dev_opt!(gdpa, dev, c"vkGetSemaphoreFdKHR"),
        })
    }
}
