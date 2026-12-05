// SPDX-License-Identifier: MIT
//! Process-wide and per-object runtime state for `vulkan.nvidia.so`.
//!
//! Holds the loaded ICD dispatch pointers, `VkInstance` / `VkPhysicalDevice` / `VkDevice` /
//! `VkQueue` / `VkCommandBuffer` registries, per-thread dynamic-TLS command-buffer lookup cache,
//! and shared lock wrappers. Every mutable field is guarded by a `Mutex` or `RwLock` so callers
//! can safely share `Arc<InstanceState>`, `Arc<DeviceState>`, and `Arc<CmdEntry>` across threads.

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use hal_logic::{cmdstate::CmdComputeState, ext::InterceptKind};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C typedefs vary across host (363) and Android NDK (335) headers"
    )
)]
use hal_sys::*;

use crate::{
    astc::AstcDevice,
    gputime::{GtCmdBuf, GtDevice},
    nd::nd_to_u64,
    os::DynLibrary,
};

/// Emulation disposition for a compressed texture family (ASTC LDR or ETC2/EAC) on one physical
/// device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmulState {
    /// Emulated via compute decode in this HAL.
    Emulate,
    /// Supported natively by the ICD.
    Native,
    /// Neither native nor emulatable (prerequisite missing; see `why`).
    Unavailable,
}

/// Per-physical-device compressed-format probe result (cached on [`InstanceState`]).
#[derive(Debug, Clone)]
pub(crate) struct AstcPdState {
    pub(crate) pd_addr: usize,
    pub(crate) state: EmulState,
    pub(crate) why: String,
    pub(crate) feat: [VkFormatFeatureFlags; 2],
    pub(crate) etc2_state: EmulState,
    pub(crate) etc2_why: String,
    pub(crate) etc2_feat: [VkFormatFeatureFlags; 10],
    pub(crate) usage: VkImageUsageFlags,
    pub(crate) flags: VkImageCreateFlags,
    pub(crate) nq: u32,
    pub(crate) qflags: [VkQueueFlags; 16],
}

/// One entry in the `imgxlate` or `cmdstate` intercept tables.
#[derive(Clone, Copy)]
pub(crate) struct InterceptEntry {
    pub(crate) fn_ptr: PFN_vkVoidFunction,
    pub(crate) kind: InterceptKind,
    /// ICD entry point name that must exist for this command to be offered (`None` = always).
    pub(crate) needs: Option<&'static str>,
}

// SAFETY: `PFN_vkVoidFunction` is a plain static C function pointer; `InterceptEntry` is immutable.
unsafe impl Sync for InterceptEntry {}

/// Process-wide loaded ICD handle and global entry points.
pub(crate) struct IcdState {
    pub(crate) dl: Option<DynLibrary>,
    pub(crate) open_refs: u32,
    pub(crate) gipa: PFN_vkGetInstanceProcAddr,
    pub(crate) create_instance: PFN_vkCreateInstance,
    pub(crate) enum_inst_exts: PFN_vkEnumerateInstanceExtensionProperties,
    pub(crate) enum_inst_ver: PFN_vkEnumerateInstanceVersion,
}

impl IcdState {
    const fn new() -> Self {
        Self {
            dl: None,
            open_refs: 0,
            gipa: None,
            create_instance: None,
            enum_inst_exts: None,
            enum_inst_ver: None,
        }
    }
}

/// ICD entry points of every command that takes a `VkImage` (directly or in a struct) or that
/// the AHB implementation intercepts.
#[derive(Default, Clone, Copy)]
#[expect(
    non_snake_case,
    reason = "mirrors exact Vulkan command names for macro dispatch"
)]
pub(crate) struct XlFns {
    pub(crate) BindImageMemory: PFN_vkBindImageMemory,
    pub(crate) GetImageMemoryRequirements: PFN_vkGetImageMemoryRequirements,
    pub(crate) GetImageMemoryRequirements2: PFN_vkGetImageMemoryRequirements2,
    pub(crate) GetImageMemoryRequirements2KHR: PFN_vkGetImageMemoryRequirements2,
    pub(crate) GetImageSparseMemoryRequirements: PFN_vkGetImageSparseMemoryRequirements,
    pub(crate) GetImageSparseMemoryRequirements2: PFN_vkGetImageSparseMemoryRequirements2,
    pub(crate) GetImageSparseMemoryRequirements2KHR: PFN_vkGetImageSparseMemoryRequirements2,
    pub(crate) GetImageSubresourceLayout: PFN_vkGetImageSubresourceLayout,
    pub(crate) GetImageSubresourceLayout2: PFN_vkGetImageSubresourceLayout2,
    pub(crate) GetImageSubresourceLayout2KHR: PFN_vkGetImageSubresourceLayout2,
    pub(crate) GetImageSubresourceLayout2EXT: PFN_vkGetImageSubresourceLayout2,
    pub(crate) GetImageDrmFormatModifierPropertiesEXT: PFN_vkGetImageDrmFormatModifierPropertiesEXT,
    pub(crate) CreateImageView: PFN_vkCreateImageView,
    pub(crate) CmdBlitImage: PFN_vkCmdBlitImage,
    pub(crate) CmdBlitImage2: PFN_vkCmdBlitImage2,
    pub(crate) CmdBlitImage2KHR: PFN_vkCmdBlitImage2,
    pub(crate) CmdClearColorImage: PFN_vkCmdClearColorImage,
    pub(crate) CmdClearDepthStencilImage: PFN_vkCmdClearDepthStencilImage,
    pub(crate) CmdCopyBufferToImage: PFN_vkCmdCopyBufferToImage,
    pub(crate) CmdCopyBufferToImage2: PFN_vkCmdCopyBufferToImage2,
    pub(crate) CmdCopyBufferToImage2KHR: PFN_vkCmdCopyBufferToImage2,
    pub(crate) CmdCopyImage: PFN_vkCmdCopyImage,
    pub(crate) CmdCopyImage2: PFN_vkCmdCopyImage2,
    pub(crate) CmdCopyImage2KHR: PFN_vkCmdCopyImage2,
    pub(crate) CmdCopyImageToBuffer: PFN_vkCmdCopyImageToBuffer,
    pub(crate) CmdCopyImageToBuffer2: PFN_vkCmdCopyImageToBuffer2,
    pub(crate) CmdCopyImageToBuffer2KHR: PFN_vkCmdCopyImageToBuffer2,
    pub(crate) CmdResolveImage: PFN_vkCmdResolveImage,
    pub(crate) CmdResolveImage2: PFN_vkCmdResolveImage2,
    pub(crate) CmdResolveImage2KHR: PFN_vkCmdResolveImage2,
    pub(crate) CmdPipelineBarrier: PFN_vkCmdPipelineBarrier,
    pub(crate) CmdPipelineBarrier2: PFN_vkCmdPipelineBarrier2,
    pub(crate) CmdPipelineBarrier2KHR: PFN_vkCmdPipelineBarrier2,
    pub(crate) CmdWaitEvents: PFN_vkCmdWaitEvents,
    pub(crate) CmdWaitEvents2: PFN_vkCmdWaitEvents2,
    pub(crate) CmdWaitEvents2KHR: PFN_vkCmdWaitEvents2,
    pub(crate) CmdSetEvent2: PFN_vkCmdSetEvent2,
    pub(crate) CmdSetEvent2KHR: PFN_vkCmdSetEvent2,
    pub(crate) CopyImageToImage: PFN_vkCopyImageToImage,
    pub(crate) CopyImageToImageEXT: PFN_vkCopyImageToImage,
    pub(crate) CopyImageToMemory: PFN_vkCopyImageToMemory,
    pub(crate) CopyImageToMemoryEXT: PFN_vkCopyImageToMemory,
    pub(crate) CopyMemoryToImage: PFN_vkCopyMemoryToImage,
    pub(crate) CopyMemoryToImageEXT: PFN_vkCopyMemoryToImage,
    pub(crate) TransitionImageLayout: PFN_vkTransitionImageLayout,
    pub(crate) TransitionImageLayoutEXT: PFN_vkTransitionImageLayout,
    pub(crate) GetImageOpaqueCaptureDescriptorDataEXT: PFN_vkGetImageOpaqueCaptureDescriptorDataEXT,
    pub(crate) CmdCopyMemoryToImageIndirectNV: PFN_vkCmdCopyMemoryToImageIndirectNV,
    pub(crate) QueueBindSparse: PFN_vkQueueBindSparse,
    pub(crate) SetDebugUtilsObjectNameEXT: PFN_vkSetDebugUtilsObjectNameEXT,
    pub(crate) SetDebugUtilsObjectTagEXT: PFN_vkSetDebugUtilsObjectTagEXT,
    pub(crate) DebugMarkerSetObjectNameEXT: PFN_vkDebugMarkerSetObjectNameEXT,
    pub(crate) DebugMarkerSetObjectTagEXT: PFN_vkDebugMarkerSetObjectTagEXT,
    pub(crate) SetPrivateData: PFN_vkSetPrivateData,
    pub(crate) SetPrivateDataEXT: PFN_vkSetPrivateData,
    pub(crate) GetPrivateData: PFN_vkGetPrivateData,
    pub(crate) GetPrivateDataEXT: PFN_vkGetPrivateData,
    pub(crate) DestroyPrivateDataSlot: PFN_vkDestroyPrivateDataSlot,
    pub(crate) DestroyPrivateDataSlotEXT: PFN_vkDestroyPrivateDataSlot,
    pub(crate) GetDeviceImageMemoryRequirements: PFN_vkGetDeviceImageMemoryRequirements,
    pub(crate) GetDeviceImageMemoryRequirementsKHR: PFN_vkGetDeviceImageMemoryRequirements,
    pub(crate) GetDeviceImageSparseMemoryRequirements: PFN_vkGetDeviceImageSparseMemoryRequirements,
    pub(crate) GetDeviceImageSparseMemoryRequirementsKHR:
        PFN_vkGetDeviceImageSparseMemoryRequirements,
    pub(crate) GetDeviceImageSubresourceLayout: PFN_vkGetDeviceImageSubresourceLayout,
    pub(crate) GetDeviceImageSubresourceLayoutKHR: PFN_vkGetDeviceImageSubresourceLayout,
    pub(crate) GetDeviceBufferMemoryRequirements: PFN_vkGetDeviceBufferMemoryRequirements,
    pub(crate) GetDeviceBufferMemoryRequirementsKHR: PFN_vkGetDeviceBufferMemoryRequirements,
    pub(crate) CreateBuffer: PFN_vkCreateBuffer,
    pub(crate) CreateSamplerYcbcrConversion: PFN_vkCreateSamplerYcbcrConversion,
    pub(crate) CreateSamplerYcbcrConversionKHR: PFN_vkCreateSamplerYcbcrConversion,
    pub(crate) FreeCommandBuffers: PFN_vkFreeCommandBuffers,
    pub(crate) DestroyCommandPool: PFN_vkDestroyCommandPool,
    pub(crate) CmdCopyMemoryToImageIndirectKHR: PFN_vkCmdCopyMemoryToImageIndirectKHR,
    #[cfg(not(target_os = "android"))]
    pub(crate) CmdCopyMemoryToImageKHR: PFN_vkCmdCopyMemoryToImageKHR,
    #[cfg(not(target_os = "android"))]
    pub(crate) CmdCopyImageToMemoryKHR: PFN_vkCmdCopyImageToMemoryKHR,
    #[cfg(not(target_os = "android"))]
    pub(crate) WriteResourceDescriptorsEXT: PFN_vkWriteResourceDescriptorsEXT,
    #[cfg(not(target_os = "android"))]
    pub(crate) GetImageOpaqueCaptureDataEXT: PFN_vkGetImageOpaqueCaptureDataEXT,
}

/// ICD entry points of compute-state shadow commands and the compressed-texture decoder's own
/// Vulkan 1.0 core calls.
#[derive(Default, Clone, Copy)]
#[expect(
    non_snake_case,
    reason = "mirrors exact Vulkan command names for macro dispatch"
)]
pub(crate) struct CsFns {
    pub(crate) BeginCommandBuffer: PFN_vkBeginCommandBuffer,
    pub(crate) CreateCommandPool: PFN_vkCreateCommandPool,
    pub(crate) CmdBindPipeline: PFN_vkCmdBindPipeline,
    pub(crate) CmdBindDescriptorSets: PFN_vkCmdBindDescriptorSets,
    pub(crate) CmdBindDescriptorSets2: PFN_vkCmdBindDescriptorSets2,
    pub(crate) CmdBindDescriptorSets2KHR: PFN_vkCmdBindDescriptorSets2,
    pub(crate) CmdPushConstants: PFN_vkCmdPushConstants,
    pub(crate) CmdPushConstants2: PFN_vkCmdPushConstants2,
    pub(crate) CmdPushConstants2KHR: PFN_vkCmdPushConstants2,
    pub(crate) CmdPushDescriptorSet: PFN_vkCmdPushDescriptorSet,
    pub(crate) CmdPushDescriptorSetKHR: PFN_vkCmdPushDescriptorSet,
    pub(crate) CmdPushDescriptorSet2: PFN_vkCmdPushDescriptorSet2,
    pub(crate) CmdPushDescriptorSet2KHR: PFN_vkCmdPushDescriptorSet2,
    pub(crate) CmdPushDescriptorSetWithTemplate: PFN_vkCmdPushDescriptorSetWithTemplate,
    pub(crate) CmdPushDescriptorSetWithTemplateKHR: PFN_vkCmdPushDescriptorSetWithTemplate,
    pub(crate) CmdPushDescriptorSetWithTemplate2: PFN_vkCmdPushDescriptorSetWithTemplate2,
    pub(crate) CmdPushDescriptorSetWithTemplate2KHR: PFN_vkCmdPushDescriptorSetWithTemplate2,
    pub(crate) CmdSetDescriptorBufferOffsetsEXT: PFN_vkCmdSetDescriptorBufferOffsetsEXT,
    pub(crate) CmdSetDescriptorBufferOffsets2EXT: PFN_vkCmdSetDescriptorBufferOffsets2EXT,
    pub(crate) CmdBindDescriptorBufferEmbeddedSamplersEXT:
        PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT,
    pub(crate) CmdBindDescriptorBufferEmbeddedSamplers2EXT:
        PFN_vkCmdBindDescriptorBufferEmbeddedSamplers2EXT,
    pub(crate) CmdBindShadersEXT: PFN_vkCmdBindShadersEXT,
    pub(crate) CmdBeginConditionalRenderingEXT: PFN_vkCmdBeginConditionalRenderingEXT,
    pub(crate) CmdEndConditionalRenderingEXT: PFN_vkCmdEndConditionalRenderingEXT,
    #[cfg(not(target_os = "android"))]
    pub(crate) CmdBindSamplerHeapEXT: PFN_vkCmdBindSamplerHeapEXT,
    #[cfg(not(target_os = "android"))]
    pub(crate) CmdBindResourceHeapEXT: PFN_vkCmdBindResourceHeapEXT,
    #[cfg(not(target_os = "android"))]
    pub(crate) CmdPushDataEXT: PFN_vkCmdPushDataEXT,
    // Decoder's own Vulkan 1.0 core entry points
    pub(crate) CmdDispatch: PFN_vkCmdDispatch,
    pub(crate) DestroyImageView: PFN_vkDestroyImageView,
    pub(crate) CreateDescriptorSetLayout: PFN_vkCreateDescriptorSetLayout,
    pub(crate) DestroyDescriptorSetLayout: PFN_vkDestroyDescriptorSetLayout,
    pub(crate) CreatePipelineLayout: PFN_vkCreatePipelineLayout,
    pub(crate) DestroyPipelineLayout: PFN_vkDestroyPipelineLayout,
    pub(crate) CreateShaderModule: PFN_vkCreateShaderModule,
    pub(crate) DestroyShaderModule: PFN_vkDestroyShaderModule,
    pub(crate) CreateComputePipelines: PFN_vkCreateComputePipelines,
    pub(crate) DestroyPipeline: PFN_vkDestroyPipeline,
    pub(crate) DestroyBuffer: PFN_vkDestroyBuffer,
    pub(crate) GetBufferMemoryRequirements: PFN_vkGetBufferMemoryRequirements,
    pub(crate) BindBufferMemory: PFN_vkBindBufferMemory,
    pub(crate) MapMemory: PFN_vkMapMemory,
    pub(crate) UnmapMemory: PFN_vkUnmapMemory,
    pub(crate) CreateBufferView: PFN_vkCreateBufferView,
    pub(crate) DestroyBufferView: PFN_vkDestroyBufferView,
    pub(crate) CreateDescriptorPool: PFN_vkCreateDescriptorPool,
    pub(crate) DestroyDescriptorPool: PFN_vkDestroyDescriptorPool,
    pub(crate) AllocateDescriptorSets: PFN_vkAllocateDescriptorSets,
    pub(crate) FreeDescriptorSets: PFN_vkFreeDescriptorSets,
    pub(crate) UpdateDescriptorSets: PFN_vkUpdateDescriptorSets,
}

/// Per-instance HAL state, keyed by `VkInstance` address.
#[expect(non_snake_case, reason = "mirrors exact Vulkan command names")]
pub(crate) struct InstanceState {
    pub(crate) handle: VkInstance,
    pub(crate) api_version: u32,
    pub(crate) bound: crate::process::ProcessBound,
    pub(crate) DestroyInstance: PFN_vkDestroyInstance,
    pub(crate) EnumeratePhysicalDevices: PFN_vkEnumeratePhysicalDevices,
    pub(crate) EnumeratePhysicalDeviceGroups: PFN_vkEnumeratePhysicalDeviceGroups,
    pub(crate) EnumeratePhysicalDeviceGroupsKHR: PFN_vkEnumeratePhysicalDeviceGroups,
    pub(crate) EnumerateDeviceExtensionProperties: PFN_vkEnumerateDeviceExtensionProperties,
    pub(crate) CreateDevice: PFN_vkCreateDevice,
    pub(crate) GetPhysicalDeviceProperties: PFN_vkGetPhysicalDeviceProperties,
    pub(crate) GetPhysicalDeviceProperties2: PFN_vkGetPhysicalDeviceProperties2,
    pub(crate) GetPhysicalDeviceProperties2KHR: PFN_vkGetPhysicalDeviceProperties2,
    pub(crate) GetPhysicalDeviceMemoryProperties: PFN_vkGetPhysicalDeviceMemoryProperties,
    pub(crate) GetPhysicalDeviceImageFormatProperties2:
        PFN_vkGetPhysicalDeviceImageFormatProperties2,
    pub(crate) GetPhysicalDeviceFormatProperties2: PFN_vkGetPhysicalDeviceFormatProperties2,
    pub(crate) GPDIFP2_core: PFN_vkGetPhysicalDeviceImageFormatProperties2,
    pub(crate) GPDIFP2_khr: PFN_vkGetPhysicalDeviceImageFormatProperties2,
    pub(crate) GPDEBP_core: PFN_vkGetPhysicalDeviceExternalBufferProperties,
    pub(crate) GPDEBP_khr: PFN_vkGetPhysicalDeviceExternalBufferProperties,
    pub(crate) GetDeviceProcAddr: PFN_vkGetDeviceProcAddr,
    pub(crate) GetPhysicalDeviceFeatures: PFN_vkGetPhysicalDeviceFeatures,
    pub(crate) GPDF2_core: PFN_vkGetPhysicalDeviceFeatures2,
    pub(crate) GPDF2_khr: PFN_vkGetPhysicalDeviceFeatures2,
    pub(crate) GetPhysicalDeviceFormatProperties: PFN_vkGetPhysicalDeviceFormatProperties,
    pub(crate) GPDFP2_core: PFN_vkGetPhysicalDeviceFormatProperties2,
    pub(crate) GPDFP2_khr: PFN_vkGetPhysicalDeviceFormatProperties2,
    pub(crate) GetPhysicalDeviceImageFormatProperties: PFN_vkGetPhysicalDeviceImageFormatProperties,
    pub(crate) GetPhysicalDeviceQueueFamilyProperties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    pub(crate) astc_pds: Mutex<Vec<Arc<AstcPdState>>>,
}

// SAFETY: `VkInstance` is an opaque Vulkan handle safe to pass across threads; mutable state
// (`astc_pds`) is guarded by a `Mutex`.
unsafe impl Send for InstanceState {}
// SAFETY: all fields are immutable function pointers/values or `Mutex`-guarded.
unsafe impl Sync for InstanceState {}

/// Tracked ANB-imported image and its dedicated `VkDeviceMemory`.
#[derive(Clone, Copy)]
pub(crate) struct AnbImage {
    pub(crate) image: VkImage,
    pub(crate) memory: VkDeviceMemory,
}

/// Private data stored by the HAL for Android loader-owned `VkSwapchainKHR` / `VkSurfaceKHR`.
#[derive(Clone, Copy)]
pub(crate) struct LoaderPdEntry {
    pub(crate) obj_type: VkObjectType,
    pub(crate) handle: u64,
    pub(crate) slot: u64,
    pub(crate) data: u64,
}

/// Mutable per-device collections guarded by one device-local `Mutex`.
pub(crate) struct DeviceMutable {
    pub(crate) anb_images: Vec<AnbImage>,
    pub(crate) fence_pool: Vec<VkFence>,
    pub(crate) loader_pd: Vec<LoaderPdEntry>,
}

// SAFETY: `VkImage`/`VkDeviceMemory`/`VkFence` are opaque Vulkan handles only accessed under mutex.
unsafe impl Send for DeviceMutable {}

/// Per-device HAL state, keyed by `VkDevice` address.
#[expect(non_snake_case, reason = "mirrors exact Vulkan command names")]
#[expect(
    clippy::struct_excessive_bools,
    reason = "four independent per-device feature and driver-workaround flags"
)]
pub(crate) struct DeviceState {
    pub(crate) handle: VkDevice,
    pub(crate) physical_device: VkPhysicalDevice,
    pub(crate) inst: Arc<InstanceState>,
    pub(crate) api_version: u32,
    pub(crate) anb_enabled: bool,
    pub(crate) ahb_enabled: bool,
    pub(crate) acquire_wait_fence: bool,
    pub(crate) acquire_wait_semaphore: bool,
    pub(crate) mem_props: VkPhysicalDeviceMemoryProperties,

    pub(crate) GetDeviceProcAddr: PFN_vkGetDeviceProcAddr,
    pub(crate) DestroyDevice: PFN_vkDestroyDevice,
    pub(crate) GetDeviceQueue: PFN_vkGetDeviceQueue,
    pub(crate) GetDeviceQueue2: PFN_vkGetDeviceQueue2,
    pub(crate) AllocateCommandBuffers: PFN_vkAllocateCommandBuffers,
    pub(crate) CreateImage: PFN_vkCreateImage,
    pub(crate) DestroyImage: PFN_vkDestroyImage,
    pub(crate) BindImageMemory2: PFN_vkBindImageMemory2,
    pub(crate) BindImageMemory2KHR: PFN_vkBindImageMemory2,

    pub(crate) anb_BindImageMemory2: PFN_vkBindImageMemory2,
    pub(crate) anb_GetImageMemoryRequirements2: PFN_vkGetImageMemoryRequirements2,
    pub(crate) GetMemoryFdPropertiesKHR: PFN_vkGetMemoryFdPropertiesKHR,
    pub(crate) AllocateMemory: PFN_vkAllocateMemory,
    pub(crate) FreeMemory: PFN_vkFreeMemory,
    pub(crate) ImportSemaphoreFdKHR: PFN_vkImportSemaphoreFdKHR,
    pub(crate) ImportFenceFdKHR: PFN_vkImportFenceFdKHR,
    pub(crate) QueueSubmit: PFN_vkQueueSubmit,
    pub(crate) CreateFence: PFN_vkCreateFence,
    pub(crate) DestroyFence: PFN_vkDestroyFence,
    pub(crate) GetFenceStatus: PFN_vkGetFenceStatus,
    pub(crate) ResetFences: PFN_vkResetFences,
    pub(crate) WaitForFences: PFN_vkWaitForFences,
    pub(crate) GetFenceFdKHR: PFN_vkGetFenceFdKHR,

    pub(crate) xl: XlFns,
    pub(crate) cs: CsFns,
    pub(crate) astc: Option<Arc<AstcDevice>>,
    pub(crate) astc_pd: Arc<AstcPdState>,
    pub(crate) gt: Option<Arc<GtDevice>>,
    pub(crate) mem_remap: [u8; 32],
    pub(crate) mutable: Mutex<DeviceMutable>,
}

// SAFETY: Vulkan handles (`VkDevice`, `VkPhysicalDevice`) are opaque process tokens; all mutable
// fields are inside `Mutex` or `Arc` with interior synchronization.
unsafe impl Send for DeviceState {}
// SAFETY: see above; every field is immutable after `DeviceState` publication or synchronized.
unsafe impl Sync for DeviceState {}

/// Tracked command buffer entry (command buffer -> device, pool, queue family, compute shadow,
/// GPU timing state).
pub(crate) struct CmdEntry {
    pub(crate) dev: Arc<DeviceState>,
    pub(crate) pool_key: u64,
    pub(crate) family: u32,
    pub(crate) has_compute_push: AtomicBool,
    pub(crate) cs: Mutex<Option<CmdComputeState>>,
    pub(crate) gt: Mutex<Option<GtCmdBuf>>,
}

// SAFETY: `Arc<DeviceState>` is `Send + Sync` and `cs`/`gt` are `Mutex`-protected.
unsafe impl Send for CmdEntry {}
// SAFETY: see above.
unsafe impl Sync for CmdEntry {}

// ---- Process-wide registries ----

pub(crate) static ICD_STATE: Mutex<IcdState> = Mutex::new(IcdState::new());

static INSTANCES: LazyLock<RwLock<HashMap<usize, Arc<InstanceState>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static PHYSDEVS: LazyLock<RwLock<HashMap<usize, Arc<InstanceState>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static DEVICES: LazyLock<RwLock<HashMap<usize, Arc<DeviceState>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static QUEUES: LazyLock<RwLock<HashMap<usize, Arc<DeviceState>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static CMDS: LazyLock<RwLock<HashMap<usize, Arc<CmdEntry>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static POOLS: LazyLock<RwLock<HashMap<u64, u32>>> = LazyLock::new(|| RwLock::new(HashMap::new()));

/// Generation bumped whenever any entry is removed from `CMDS`, invalidating per-thread caches.
static CMD_GEN: AtomicU64 = AtomicU64::new(1);

const CMD_CACHE_SLOTS: usize = 4;

struct CmdTlsCache {
    generation: u64,
    next: usize,
    slots: [Option<(usize, Arc<CmdEntry>)>; CMD_CACHE_SLOTS],
}

impl CmdTlsCache {
    const fn new() -> Self {
        Self {
            generation: 0,
            next: 0,
            slots: [None, None, None, None],
        }
    }
}

thread_local! {
    #[cfg_attr(
        target_os = "android",
        expect(
            clippy::missing_const_for_thread_local,
            reason = "initializer is already const; Android os-key thread_local expansion triggers this lint"
        )
    )]
    static CMD_CACHE: RefCell<CmdTlsCache> = const { RefCell::new(CmdTlsCache::new()) };
}

// ---- Registry operations ----

/// Return the loaded ICD's `vk_icdGetInstanceProcAddr` (or `None` if `hal_open` has not run).
pub(crate) fn icd_gipa() -> PFN_vkGetInstanceProcAddr {
    ICD_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gipa
}

pub(crate) fn instance_put(handle: VkInstance, inst: Arc<InstanceState>) {
    INSTANCES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle.addr(), inst);
}

pub(crate) fn instance_get(handle: VkInstance) -> Option<Arc<InstanceState>> {
    if handle.is_null() {
        return None;
    }
    INSTANCES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle.addr())
        .cloned()
}

pub(crate) fn instance_del(handle: VkInstance) -> Option<Arc<InstanceState>> {
    let inst = INSTANCES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&handle.addr());
    if let Some(ref s) = inst {
        PHYSDEVS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, v| !Arc::ptr_eq(v, s));
    }
    inst
}

pub(crate) fn instance_count() -> usize {
    INSTANCES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

pub(crate) fn clear_empty_instance_maps() {
    INSTANCES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .shrink_to_fit();
    PHYSDEVS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .shrink_to_fit();
}

pub(crate) fn physdev_put(
    pd: VkPhysicalDevice,
    inst: Arc<InstanceState>,
) -> Option<Arc<InstanceState>> {
    PHYSDEVS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(pd.addr(), inst)
}

pub(crate) fn physdev_instance(pd: VkPhysicalDevice) -> Option<Arc<InstanceState>> {
    if pd.is_null() {
        return None;
    }
    PHYSDEVS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&pd.addr())
        .cloned()
}

pub(crate) fn device_put(handle: VkDevice, dev: Arc<DeviceState>) {
    DEVICES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle.addr(), dev);
}

pub(crate) fn device_get(handle: VkDevice) -> Option<Arc<DeviceState>> {
    if handle.is_null() {
        return None;
    }
    DEVICES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle.addr())
        .cloned()
}

pub(crate) fn device_del(handle: VkDevice) -> Option<Arc<DeviceState>> {
    let dev = DEVICES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&handle.addr());
    if let Some(ref d) = dev {
        QUEUES
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, v| !Arc::ptr_eq(v, d));
    }
    dev
}

pub(crate) fn queue_put(q: VkQueue, dev: Arc<DeviceState>) {
    QUEUES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(q.addr(), dev);
}

pub(crate) fn queue_device(q: VkQueue) -> Option<Arc<DeviceState>> {
    if q.is_null() {
        return None;
    }
    QUEUES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&q.addr())
        .cloned()
}

pub(crate) fn pool_put(pool: VkCommandPool, family: u32) {
    let k = nd_to_u64(pool);
    if k != 0 {
        POOLS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(k, family);
    }
}

pub(crate) fn pool_family(pool: VkCommandPool) -> u32 {
    let k = nd_to_u64(pool);
    if k == 0 {
        return u32::MAX;
    }
    POOLS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&k)
        .copied()
        .unwrap_or(u32::MAX)
}

pub(crate) fn pool_forget(pool: VkCommandPool) {
    let k = nd_to_u64(pool);
    if k != 0 {
        POOLS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&k);
    }
}

/// Record newly allocated command buffers for `dev` and `pool`.
pub(crate) fn cmd_track(dev: &Arc<DeviceState>, pool: VkCommandPool, cmds: &[VkCommandBuffer]) {
    let family = pool_family(pool);
    let pool_key = nd_to_u64(pool);
    let mut map = CMDS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &cb in cmds {
        if cb.is_null() {
            continue;
        }
        let entry = Arc::new(CmdEntry {
            dev: Arc::clone(dev),
            pool_key,
            family,
            has_compute_push: AtomicBool::new(false),
            cs: Mutex::new(None),
            gt: Mutex::new(None),
        });
        if let Some(old) = map.insert(cb.addr(), entry) {
            if let Some(gt) = old
                .gt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                crate::gputime::gt_cb_free(gt);
            }
            CMD_GEN.fetch_add(1, Ordering::Release);
        }
    }
}

/// Look up a tracked command buffer via the per-thread dynamic-TLS 4-slot cache.
pub(crate) fn cmd_get(cb: VkCommandBuffer) -> Option<Arc<CmdEntry>> {
    if cb.is_null() {
        return None;
    }
    let key = cb.addr();
    // Acquire pairs with Release bumps on removal so stale TLS entries are never reused.
    let generation = CMD_GEN.load(Ordering::Acquire);
    let cached = CMD_CACHE.with(|cell| {
        let c = cell.borrow();
        if c.generation == generation {
            for slot in &c.slots {
                if let Some((k, ref entry)) = *slot
                    && k == key
                {
                    return Some(Arc::clone(entry));
                }
            }
        }
        None
    });
    if cached.is_some() {
        return cached;
    }
    let entry = CMDS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .cloned()?;
    let gen_after = CMD_GEN.load(Ordering::Acquire);
    CMD_CACHE.with(|cell| {
        let mut c = cell.borrow_mut();
        if c.generation != gen_after {
            c.slots = [None, None, None, None];
            c.generation = gen_after;
            c.next = 0;
        }
        let idx = c.next;
        c.slots[idx] = Some((key, Arc::clone(&entry)));
        c.next = (idx + 1) & (CMD_CACHE_SLOTS - 1);
    });
    Some(entry)
}

/// Hot-path helper: extract a `Copy` value from a command buffer's `CmdEntry` directly from the
/// per-thread TLS cache without touching any atomic refcount or lock.
#[inline]
pub(crate) fn cmd_fast_extract_entry<T: Copy>(
    cb: VkCommandBuffer,
    f: impl FnOnce(&CmdEntry) -> T,
) -> Option<T> {
    if cb.is_null() {
        return None;
    }
    let key = cb.addr();
    let generation = CMD_GEN.load(Ordering::Acquire);
    let mut f = Some(f);
    let hit = CMD_CACHE.with(|cell| {
        let c = cell.borrow();
        if c.generation == generation {
            for slot in &c.slots {
                if let Some((k, ref entry)) = *slot
                    && k == key
                {
                    return f.take().map(|func| func(entry));
                }
            }
        }
        None
    });
    if hit.is_some() {
        return hit;
    }
    let entry = cmd_get(cb)?;
    f.take().map(|func| func(&entry))
}

/// Hot-path helper: extract a `Copy` field (typically an ICD function pointer) from the command
/// buffer's `DeviceState` directly from the per-thread TLS cache without touching any atomic
/// refcount or lock.
#[inline]
pub(crate) fn cmd_fast_extract<T: Copy>(
    cb: VkCommandBuffer,
    f: impl FnOnce(&DeviceState) -> T,
) -> Option<T> {
    cmd_fast_extract_entry(cb, |e| f(&e.dev))
}

/// Look up the owning device of `cb`.
pub(crate) fn cmd_device(cb: VkCommandBuffer) -> Option<Arc<DeviceState>> {
    cmd_get(cb).map(|e| Arc::clone(&e.dev))
}

/// Forget specific freed command buffers and harvest their GPU-timing pools if active.
pub(crate) fn cmd_forget_list(cmds: &[VkCommandBuffer]) {
    let mut removed = Vec::new();
    {
        let mut map = CMDS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &cb in cmds {
            if !cb.is_null()
                && let Some(e) = map.remove(&cb.addr())
            {
                removed.push(e);
            }
        }
    }
    if !removed.is_empty() {
        CMD_GEN.fetch_add(1, Ordering::Release);
        for e in removed {
            if let Some(gt) =
                e.gt.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            {
                crate::gputime::gt_cb_free(gt);
            }
        }
    }
}

/// Forget all command buffers belonging to `pool` (on `vkDestroyCommandPool`).
pub(crate) fn cmd_forget_pool(pool: VkCommandPool) {
    let pool_key = nd_to_u64(pool);
    let mut removed = Vec::new();
    {
        let mut map = CMDS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, e| {
            if e.pool_key == pool_key {
                removed.push(Arc::clone(e));
                false
            } else {
                true
            }
        });
    }
    if !removed.is_empty() {
        CMD_GEN.fetch_add(1, Ordering::Release);
        for e in removed {
            if let Some(gt) =
                e.gt.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            {
                crate::gputime::gt_cb_free(gt);
            }
        }
    }
}

/// Forget all command buffers belonging to `dev` (on `vkDestroyDevice`).
pub(crate) fn cmd_device_forget(dev: &Arc<DeviceState>) {
    let mut removed = Vec::new();
    {
        let mut map = CMDS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, e| {
            if Arc::ptr_eq(&e.dev, dev) {
                removed.push(Arc::clone(e));
                false
            } else {
                true
            }
        });
    }
    if !removed.is_empty() {
        CMD_GEN.fetch_add(1, Ordering::Release);
        for e in removed {
            if let Some(gt) =
                e.gt.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            {
                crate::gputime::gt_cb_free(gt);
            }
        }
    }
}
