// SPDX-License-Identifier: MIT
//! Shared Vulkan setup, buffer/image/sparse-memory helpers, and sampling pipeline used by both
//! `astc-roundtrip` and `etc2-roundtrip`.

use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::ptr;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::io_util::{
    cbuf_to_string, outln, vk_version_major, vk_version_minor, vk_version_patch,
};
use vk_probes::vk::{
    MappedMem, VkPfn, create_spirv_module_words, device_pfn, find_memory_type, instance_pfn,
    resolve_gdpa, select_nvidia_pd, try_device_pfn, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateDescriptorSets, PFN_vkAllocateMemory,
    PFN_vkBeginCommandBuffer, PFN_vkBindBufferMemory, PFN_vkBindImageMemory,
    PFN_vkBindImageMemory2, PFN_vkCmdBindDescriptorSets, PFN_vkCmdBindPipeline, PFN_vkCmdBlitImage,
    PFN_vkCmdCopyBufferToImage, PFN_vkCmdCopyImage, PFN_vkCmdCopyImageToBuffer, PFN_vkCmdDispatch,
    PFN_vkCmdPipelineBarrier, PFN_vkCmdPushConstants, PFN_vkCreateBuffer, PFN_vkCreateCommandPool,
    PFN_vkCreateComputePipelines, PFN_vkCreateDescriptorPool, PFN_vkCreateDescriptorSetLayout,
    PFN_vkCreateDevice, PFN_vkCreateImage, PFN_vkCreateImageView, PFN_vkCreatePipelineLayout,
    PFN_vkCreateSampler, PFN_vkCreateShaderModule, PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool,
    PFN_vkDestroyDescriptorPool, PFN_vkDestroyDescriptorSetLayout, PFN_vkDestroyDevice,
    PFN_vkDestroyImage, PFN_vkDestroyImageView, PFN_vkDestroyInstance, PFN_vkDestroyPipeline,
    PFN_vkDestroyPipelineLayout, PFN_vkDestroySampler, PFN_vkDestroyShaderModule,
    PFN_vkEndCommandBuffer, PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetBufferMemoryRequirements, PFN_vkGetDeviceQueue, PFN_vkGetImageMemoryRequirements,
    PFN_vkGetPhysicalDeviceFeatures, PFN_vkGetPhysicalDeviceFeatures2,
    PFN_vkGetPhysicalDeviceFormatProperties, PFN_vkGetPhysicalDeviceFormatProperties2,
    PFN_vkGetPhysicalDeviceImageFormatProperties, PFN_vkGetPhysicalDeviceImageFormatProperties2,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueBindSparse,
    PFN_vkQueueSubmit, PFN_vkQueueWaitIdle, PFN_vkUpdateDescriptorSets, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FILTER_NEAREST, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
    VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_SUCCESS,
    VK_TEST_SYS_VK_API_VERSION_1_1, VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
    VK_TEST_SYS_VK_REMAINING_ARRAY_LAYERS, VK_TEST_SYS_VK_REMAINING_MIP_LEVELS, VK_TRUE,
    VK_WHOLE_SIZE, VkAccessFlags, VkApplicationInfo, VkBindImageMemoryInfo, VkBindSparseInfo,
    VkBuffer, VkBufferCreateInfo, VkBufferUsageFlags, VkCommandBuffer, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo, VkComputePipelineCreateInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorSet, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice, VkDeviceCreateInfo,
    VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize, VkExtent3D, VkFormat, VkImage,
    VkImageCreateFlags, VkImageCreateInfo, VkImageFormatProperties, VkImageLayout,
    VkImageMemoryBarrier, VkImageSubresourceRange, VkImageUsageFlags, VkImageView, VkInstance,
    VkInstanceCreateInfo, VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryDedicatedAllocateInfo,
    VkMemoryPropertyFlags, VkMemoryRequirements, VkPhysicalDevice, VkPhysicalDeviceFeatures,
    VkPhysicalDeviceMemoryProperties, VkPipeline, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineStageFlags, VkPushConstantRange, VkQueue,
    VkQueueFamilyProperties, VkQueueFlags, VkSampler, VkSamplerCreateInfo, VkShaderModule,
    VkSparseImageOpaqueMemoryBindInfo, VkSparseMemoryBind, VkSubmitInfo, VkWriteDescriptorSet,
};

use crate::checks::{Checks, fatal, must};
use crate::hal::HalSession;

/// Host-visible coherent buffer with its volatile [`MappedMem`] view.
#[derive(Debug, Clone, Copy)]
pub struct HostBuf {
    /// Vulkan buffer handle.
    pub buf: VkBuffer,
    /// Backing memory handle.
    pub mem: VkDeviceMemory,
    /// Volatile byte accessor over the mapped range.
    pub mapped: MappedMem,
    /// Requested logical byte size.
    pub size: VkDeviceSize,
}

/// Which compressed texture feature to enable when creating the test `VkDevice`.
#[derive(Debug, Clone, Copy)]
pub enum CompressedCodec {
    /// `VkPhysicalDeviceFeatures::textureCompressionASTC_LDR`.
    AstcLdr,
    /// `VkPhysicalDeviceFeatures::textureCompressionETC2`.
    Etc2,
}

/// Parameters for [`CompressedDevice::barrier`].
#[derive(Debug, Clone, Copy)]
pub struct ImageBarrierSpec {
    /// Source image layout.
    pub from: VkImageLayout,
    /// Destination image layout.
    pub to: VkImageLayout,
    /// Source access mask.
    pub src_access: VkAccessFlags,
    /// Destination access mask.
    pub dst_access: VkAccessFlags,
    /// Source pipeline stage mask.
    pub src_stage: VkPipelineStageFlags,
    /// Destination pipeline stage mask.
    pub dst_stage: VkPipelineStageFlags,
}

/// Instance-level HAL state before logical device creation (used for physical-device format
/// queries before creating the device).
pub struct CompressedInstance {
    /// Open HAL module handle.
    pub hal: HalSession,
    /// Requested Vulkan API version (`1.0` or `1.3`).
    pub api: u32,
    /// `vkGetInstanceProcAddr`.
    pub gipa: <vk_test_sys::PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    /// `vkGetDeviceProcAddr`.
    pub dev_proc: <vk_test_sys::PFN_vkGetDeviceProcAddr as VkPfn>::Fn,
    /// Live `VkInstance`.
    pub inst: VkInstance,
    /// Selected NVIDIA physical device (`vendorID == 0x10de`).
    pub pd: VkPhysicalDevice,
    /// Physical device features queried with `vkGetPhysicalDeviceFeatures`.
    pub features: VkPhysicalDeviceFeatures,
    /// Physical device memory properties.
    pub memprops: VkPhysicalDeviceMemoryProperties,
    /// `vkGetPhysicalDeviceFeatures2` (present on API >= 1.1).
    pub get_features2: Option<<PFN_vkGetPhysicalDeviceFeatures2 as VkPfn>::Fn>,
    /// `vkGetPhysicalDeviceFormatProperties`.
    pub get_fmt_props: <PFN_vkGetPhysicalDeviceFormatProperties as VkPfn>::Fn,
    /// `vkGetPhysicalDeviceFormatProperties2` (present on API >= 1.1).
    pub get_fmt_props2: Option<<PFN_vkGetPhysicalDeviceFormatProperties2 as VkPfn>::Fn>,
    /// `vkGetPhysicalDeviceImageFormatProperties`.
    pub get_img_fmt_props: <PFN_vkGetPhysicalDeviceImageFormatProperties as VkPfn>::Fn,
    /// `vkGetPhysicalDeviceImageFormatProperties2` (present on API >= 1.1).
    pub get_img_fmt_props2: Option<<PFN_vkGetPhysicalDeviceImageFormatProperties2 as VkPfn>::Fn>,
    /// `vkGetPhysicalDeviceQueueFamilyProperties`.
    pub get_qf: <PFN_vkGetPhysicalDeviceQueueFamilyProperties as VkPfn>::Fn,
    /// `vkCreateDevice`.
    pub create_device: <PFN_vkCreateDevice as VkPfn>::Fn,
    /// `vkDestroyInstance`.
    pub destroy_instance: <PFN_vkDestroyInstance as VkPfn>::Fn,
}

type V11InstanceFns = (
    Option<<PFN_vkGetPhysicalDeviceFeatures2 as VkPfn>::Fn>,
    Option<<PFN_vkGetPhysicalDeviceFormatProperties2 as VkPfn>::Fn>,
    Option<<PFN_vkGetPhysicalDeviceImageFormatProperties2 as VkPfn>::Fn>,
);

fn load_v11_instance_fns(
    gipa: <vk_test_sys::PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    inst: VkInstance,
    api: u32,
) -> V11InstanceFns {
    if api < VK_TEST_SYS_VK_API_VERSION_1_1 {
        return (None, None, None);
    }
    // SAFETY: `inst` is a live Vulkan 1.1+ instance and the PFN alias matches the command name.
    let f2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFeatures2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceFeatures2",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is a live Vulkan 1.1+ instance and the PFN alias matches the command name.
    let fp2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFormatProperties2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceFormatProperties2",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is a live Vulkan 1.1+ instance and the PFN alias matches the command name.
    let ifp2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceImageFormatProperties2",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    (Some(f2), Some(fp2), Some(ifp2))
}

unsafe fn query_nvidia_pd(
    gipa: <vk_test_sys::PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    inst: VkInstance,
) -> (
    VkPhysicalDevice,
    VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceFeatures,
) {
    // SAFETY: `inst` is a live VkInstance and the PFN types match Vulkan core signatures.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is a live VkInstance and the PFN type matches Vulkan core signature.
    let get_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is a live VkInstance and the PFN type matches Vulkan core signature.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `inst` is a live VkInstance and the PFN type matches Vulkan core signature.
    let get_features = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFeatures>(gipa, inst, c"vkGetPhysicalDeviceFeatures")
    }
    .unwrap_or_else(|e| fatal(e));

    let mut npd = 0_u32;
    // SAFETY: count query on live `inst`.
    must("EnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, ptr::null_mut())
    });
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(npd)];
    // SAFETY: `pds` holds `npd` entries.
    must("EnumeratePhysicalDevices", unsafe {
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

    let mut features: VkPhysicalDeviceFeatures = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `pd` and `features` are valid.
    unsafe { get_features(pd, &raw mut features) };

    (pd, memprops, features)
}

impl CompressedInstance {
    /// Open `halpath`, create a `VkInstance` at `api`, and select the NVIDIA physical device.
    pub fn open(app_name: &CStr, halpath: &str, api: u32) -> Self {
        let hal = HalSession::open(halpath, false)
            .unwrap_or_else(|e| fatal(format!("open {halpath}: {e}")));
        let gipa = hal.gipa().unwrap_or_else(|e| fatal(e));
        let create_inst = hal.create_instance().unwrap_or_else(|e| fatal(e));

        let ai = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: 1,
            pEngineName: ptr::null(),
            engineVersion: 0,
            apiVersion: api,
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
        // SAFETY: `ici` and `inst` are valid.
        must("CreateInstance", unsafe {
            create_inst(&raw const ici, ptr::null(), &raw mut inst)
        });

        macro_rules! load_ip {
            ($ty:ty, $name:expr) => {{
                // SAFETY: `$ty` matches `$name` in `<vulkan/vulkan_core.h>`.
                unsafe { instance_pfn::<$ty>(gipa, inst, $name) }.unwrap_or_else(|e| fatal(e))
            }};
        }
        // SAFETY: `inst` is a live VkInstance.
        let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));
        let get_fmt_props = load_ip!(
            PFN_vkGetPhysicalDeviceFormatProperties,
            c"vkGetPhysicalDeviceFormatProperties"
        );
        let get_img_fmt_props = load_ip!(
            PFN_vkGetPhysicalDeviceImageFormatProperties,
            c"vkGetPhysicalDeviceImageFormatProperties"
        );
        let get_qf = load_ip!(
            PFN_vkGetPhysicalDeviceQueueFamilyProperties,
            c"vkGetPhysicalDeviceQueueFamilyProperties"
        );
        let create_device = load_ip!(PFN_vkCreateDevice, c"vkCreateDevice");
        let destroy_instance = load_ip!(PFN_vkDestroyInstance, c"vkDestroyInstance");
        let (get_features2, get_fmt_props2, get_img_fmt_props2) =
            load_v11_instance_fns(gipa, inst, api);

        let (pd, memprops, features) = {
            // SAFETY: `inst` and `gipa` are valid.
            unsafe { query_nvidia_pd(gipa, inst) }
        };

        Self {
            hal,
            api,
            gipa,
            dev_proc,
            inst,
            pd,
            features,
            memprops,
            get_features2,
            get_fmt_props,
            get_fmt_props2,
            get_img_fmt_props,
            get_img_fmt_props2,
            get_qf,
            create_device,
            destroy_instance,
        }
    }

    /// Verify every required `(usage, create_flags)` combination that dEQP
    /// `image_format_properties.2d.optimal.*` queries for formats `first..=last`.
    pub fn check_deqp_format_combinations(
        &self,
        checks: &mut Checks,
        first: VkFormat,
        last: VkFormat,
        count_label: &str,
    ) {
        let mut req = 0_u32;
        let mut refused = 0_u32;
        let mut first_fmt = 0_u32;
        let mut first_u = 0_u32;
        let mut first_c = 0_u32;
        let mut ifp: VkImageFormatProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        for fm in first..=last {
            for u in 1_u32..=7 {
                let mut set = 0_u32;
                if (u & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 {
                    set |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
                    if self.features.sparseBinding != 0 {
                        set |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT
                            | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
                    }
                    if self.features.sparseResidencyAliased != 0 {
                        set |=
                            VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
                    }
                }
                for c in 0..=set {
                    if (c & !set) != 0
                        || ((c
                            & (VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
                                | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))
                            != 0
                            && (c & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0)
                    {
                        continue;
                    }
                    if (c & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) != 0 {
                        continue;
                    }
                    req += 1;
                    // SAFETY: `self.pd` and `ifp` are valid.
                    let rc = unsafe {
                        (self.get_img_fmt_props)(
                            self.pd,
                            fm,
                            VK_IMAGE_TYPE_2D,
                            VK_IMAGE_TILING_OPTIMAL,
                            u,
                            c,
                            &raw mut ifp,
                        )
                    };
                    if rc != VK_SUCCESS {
                        if refused == 0 {
                            first_fmt = fm;
                            first_u = u;
                            first_c = c;
                        }
                        refused += 1;
                    }
                }
            }
        }
        checks.check(
            refused == 0,
            format_args!(
                "dEQP image_format_properties required combinations ({count_label}, 2D OPTIMAL, sparseBinding {}, sparseResidencyAliased {}): {req} queried, {refused} refused (first: format {first_fmt} usage 0x{first_u:x} flags 0x{first_c:x})",
                self.features.sparseBinding, self.features.sparseResidencyAliased
            ),
        );
    }

    /// Destroy the `VkInstance` and close the HAL module.
    pub fn destroy(self) {
        // SAFETY: device was already destroyed.
        unsafe { (self.destroy_instance)(self.inst, ptr::null()) };
        let _close_rc = self.hal.close();
    }
}

/// Device, queue, command pool, sampling pipeline, and Vulkan entry points for compressed texture
/// round-trip tests.
pub struct CompressedDevice {
    /// API version (`1.0` or `1.3`).
    pub api: u32,
    /// `VkDevice`.
    pub dev: VkDevice,
    /// Graphics + compute `VkQueue`.
    pub queue: VkQueue,
    /// Queue family flags of `queue`.
    pub qflags: VkQueueFlags,
    /// Memory properties of the physical device.
    pub memprops: VkPhysicalDeviceMemoryProperties,
    /// Command pool for one-time command buffers.
    pub cpool: VkCommandPool,
    /// Nearest sampler.
    pub sampler: VkSampler,
    /// Sampling descriptor set layout.
    pub dsl: VkDescriptorSetLayout,
    /// Sampling pipeline layout.
    pub pl: VkPipelineLayout,
    /// Sampling shader module.
    pub sm: VkShaderModule,
    /// Sampling compute pipeline.
    pub pipe: VkPipeline,
    /// `vkCreateImage`.
    pub create_image: <PFN_vkCreateImage as VkPfn>::Fn,
    /// `vkDestroyImage`.
    pub destroy_image: <PFN_vkDestroyImage as VkPfn>::Fn,
    /// `vkGetImageMemoryRequirements`.
    pub get_img_req: <PFN_vkGetImageMemoryRequirements as VkPfn>::Fn,
    /// `vkAllocateMemory`.
    pub alloc_mem: <PFN_vkAllocateMemory as VkPfn>::Fn,
    /// `vkFreeMemory`.
    pub free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    /// `vkBindImageMemory`.
    pub bind_img: <PFN_vkBindImageMemory as VkPfn>::Fn,
    /// `vkBindImageMemory2` (present on API >= 1.1).
    pub bind_img2: Option<<PFN_vkBindImageMemory2 as VkPfn>::Fn>,
    /// `vkQueueBindSparse` (optional when sparse binding unsupported).
    pub bind_sparse: Option<<PFN_vkQueueBindSparse as VkPfn>::Fn>,
    /// `vkCreateBuffer`.
    pub create_buf: <PFN_vkCreateBuffer as VkPfn>::Fn,
    /// `vkDestroyBuffer`.
    pub destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    /// `vkGetBufferMemoryRequirements`.
    pub get_buf_req: <PFN_vkGetBufferMemoryRequirements as VkPfn>::Fn,
    /// `vkBindBufferMemory`.
    pub bind_buf: <PFN_vkBindBufferMemory as VkPfn>::Fn,
    /// `vkMapMemory`.
    pub map_mem: <PFN_vkMapMemory as VkPfn>::Fn,
    /// `vkCreateImageView`.
    pub create_view: <PFN_vkCreateImageView as VkPfn>::Fn,
    /// `vkDestroyImageView`.
    pub destroy_view: <PFN_vkDestroyImageView as VkPfn>::Fn,
    /// `vkDestroySampler`.
    pub destroy_sampler: <PFN_vkDestroySampler as VkPfn>::Fn,
    /// `vkDestroyDescriptorSetLayout`.
    pub destroy_dsl: <PFN_vkDestroyDescriptorSetLayout as VkPfn>::Fn,
    /// `vkDestroyPipelineLayout`.
    pub destroy_pl: <PFN_vkDestroyPipelineLayout as VkPfn>::Fn,
    /// `vkDestroyShaderModule`.
    pub destroy_sm: <PFN_vkDestroyShaderModule as VkPfn>::Fn,
    /// `vkDestroyPipeline`.
    pub destroy_pipe: <PFN_vkDestroyPipeline as VkPfn>::Fn,
    /// `vkCreateDescriptorPool`.
    pub create_dpool: <PFN_vkCreateDescriptorPool as VkPfn>::Fn,
    /// `vkDestroyDescriptorPool`.
    pub destroy_dpool: <PFN_vkDestroyDescriptorPool as VkPfn>::Fn,
    /// `vkAllocateDescriptorSets`.
    pub alloc_ds: <PFN_vkAllocateDescriptorSets as VkPfn>::Fn,
    /// `vkUpdateDescriptorSets`.
    pub update_ds: <PFN_vkUpdateDescriptorSets as VkPfn>::Fn,
    /// `vkDestroyCommandPool`.
    pub destroy_cpool: <PFN_vkDestroyCommandPool as VkPfn>::Fn,
    /// `vkAllocateCommandBuffers`.
    pub alloc_cb: <PFN_vkAllocateCommandBuffers as VkPfn>::Fn,
    /// `vkBeginCommandBuffer`.
    pub begin_cb: <PFN_vkBeginCommandBuffer as VkPfn>::Fn,
    /// `vkEndCommandBuffer`.
    pub end_cb: <PFN_vkEndCommandBuffer as VkPfn>::Fn,
    /// `vkQueueSubmit`.
    pub queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    /// `vkQueueWaitIdle`.
    pub queue_wait_idle: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    /// `vkCmdPipelineBarrier`.
    pub cmd_barrier: <PFN_vkCmdPipelineBarrier as VkPfn>::Fn,
    /// `vkCmdCopyBufferToImage`.
    pub cmd_copy_b2i: <PFN_vkCmdCopyBufferToImage as VkPfn>::Fn,
    /// `vkCmdCopyImageToBuffer`.
    pub cmd_copy_i2b: <PFN_vkCmdCopyImageToBuffer as VkPfn>::Fn,
    /// `vkCmdCopyImage`.
    pub cmd_copy_img: <PFN_vkCmdCopyImage as VkPfn>::Fn,
    /// `vkCmdBlitImage`.
    pub cmd_blit_img: <PFN_vkCmdBlitImage as VkPfn>::Fn,
    /// `vkCmdBindPipeline`.
    pub cmd_bind_pipe: <PFN_vkCmdBindPipeline as VkPfn>::Fn,
    /// `vkCmdBindDescriptorSets`.
    pub cmd_bind_ds: <PFN_vkCmdBindDescriptorSets as VkPfn>::Fn,
    /// `vkCmdPushConstants`.
    pub cmd_push: <PFN_vkCmdPushConstants as VkPfn>::Fn,
    /// `vkCmdDispatch`.
    pub cmd_dispatch: <PFN_vkCmdDispatch as VkPfn>::Fn,
    /// `vkDestroyDevice`.
    pub destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
}

impl CompressedDevice {
    /// Create the logical device with `codec` enabled and build the compute sampling pipeline.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves all core Vulkan device entry points and creates the sampling pipeline once"
    )]
    pub fn create(
        ci: &CompressedInstance,
        checks: &mut Checks,
        codec: CompressedCodec,
        shader_words: &[u32],
        pc_bytes: u32,
    ) -> Self {
        let mut nq = 0_u32;
        // SAFETY: count query.
        unsafe { (ci.get_qf)(ci.pd, &raw mut nq, ptr::null_mut()) };
        let mut qf: Vec<VkQueueFamilyProperties> = vec![
            // SAFETY: plain C struct.
            unsafe { zeroed() };
            usize_from_u32(nq)
        ];
        // SAFETY: `qf` holds `nq` entries.
        unsafe { (ci.get_qf)(ci.pd, &raw mut nq, qf.as_mut_ptr()) };
        let both = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        let qfi = qf
            .iter()
            .enumerate()
            .find(|(_, q)| (q.queueFlags & both) == both)
            .and_then(|(i, _)| u32::try_from(i).ok())
            .unwrap_or_else(|| fatal("no graphics+compute queue family"));
        let qflags = qf[usize_from_u32(qfi)].queueFlags;

        let prio = 1.0_f32;
        let qci = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfi,
            queueCount: 1,
            pQueuePriorities: &raw const prio,
        };
        let mut ef: VkPhysicalDeviceFeatures = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        let feat_label = match codec {
            CompressedCodec::AstcLdr => {
                ef.textureCompressionASTC_LDR = VK_TRUE;
                "textureCompressionASTC_LDR"
            }
            CompressedCodec::Etc2 => {
                ef.textureCompressionETC2 = VK_TRUE;
                "textureCompressionETC2"
            }
        };
        ef.sparseBinding = ci.features.sparseBinding;
        ef.sparseResidencyAliased = ci.features.sparseResidencyAliased;
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
            pEnabledFeatures: &raw const ef,
        };
        let mut dev: VkDevice = vk_null();
        // SAFETY: `ci.pd`, `dci`, and `dev` are valid.
        let rd = unsafe { (ci.create_device)(ci.pd, &raw const dci, ptr::null(), &raw mut dev) };
        checks.check(
            rd == VK_SUCCESS,
            format_args!("vkCreateDevice with {feat_label} enabled -> {rd}"),
        );
        if rd != VK_SUCCESS {
            std::process::exit(2);
        }

        macro_rules! ld {
            ($ty:ty, $name:expr) => {{
                // SAFETY: `$ty` matches `$name`'s Vulkan device function signature.
                unsafe { device_pfn::<$ty>(ci.dev_proc, dev, $name) }.unwrap_or_else(|e| fatal(e))
            }};
        }

        let create_image = ld!(PFN_vkCreateImage, c"vkCreateImage");
        let destroy_image = ld!(PFN_vkDestroyImage, c"vkDestroyImage");
        let get_img_req = ld!(
            PFN_vkGetImageMemoryRequirements,
            c"vkGetImageMemoryRequirements"
        );
        let alloc_mem = ld!(PFN_vkAllocateMemory, c"vkAllocateMemory");
        let free_mem = ld!(PFN_vkFreeMemory, c"vkFreeMemory");
        let bind_img = ld!(PFN_vkBindImageMemory, c"vkBindImageMemory");
        let bind_img2 = if ci.api >= VK_TEST_SYS_VK_API_VERSION_1_1 {
            // SAFETY: `vkBindImageMemory2` core on >= 1.1.
            unsafe {
                try_device_pfn::<PFN_vkBindImageMemory2>(ci.dev_proc, dev, c"vkBindImageMemory2")
            }
        } else {
            None
        };
        // SAFETY: `vkQueueBindSparse` is optional if sparse binding is unused.
        let bind_sparse = unsafe {
            try_device_pfn::<PFN_vkQueueBindSparse>(ci.dev_proc, dev, c"vkQueueBindSparse")
        };
        let create_buf = ld!(PFN_vkCreateBuffer, c"vkCreateBuffer");
        let destroy_buf = ld!(PFN_vkDestroyBuffer, c"vkDestroyBuffer");
        let get_buf_req = ld!(
            PFN_vkGetBufferMemoryRequirements,
            c"vkGetBufferMemoryRequirements"
        );
        let bind_buf = ld!(PFN_vkBindBufferMemory, c"vkBindBufferMemory");
        let map_mem = ld!(PFN_vkMapMemory, c"vkMapMemory");
        let create_view = ld!(PFN_vkCreateImageView, c"vkCreateImageView");
        let destroy_view = ld!(PFN_vkDestroyImageView, c"vkDestroyImageView");
        let create_sampler = ld!(PFN_vkCreateSampler, c"vkCreateSampler");
        let destroy_sampler = ld!(PFN_vkDestroySampler, c"vkDestroySampler");
        let create_dsl = ld!(
            PFN_vkCreateDescriptorSetLayout,
            c"vkCreateDescriptorSetLayout"
        );
        let destroy_dsl = ld!(
            PFN_vkDestroyDescriptorSetLayout,
            c"vkDestroyDescriptorSetLayout"
        );
        let create_pl = ld!(PFN_vkCreatePipelineLayout, c"vkCreatePipelineLayout");
        let destroy_pl = ld!(PFN_vkDestroyPipelineLayout, c"vkDestroyPipelineLayout");
        let create_sm = ld!(PFN_vkCreateShaderModule, c"vkCreateShaderModule");
        let destroy_sm = ld!(PFN_vkDestroyShaderModule, c"vkDestroyShaderModule");
        let create_cp = ld!(PFN_vkCreateComputePipelines, c"vkCreateComputePipelines");
        let destroy_pipe = ld!(PFN_vkDestroyPipeline, c"vkDestroyPipeline");
        let create_desc_pool = ld!(PFN_vkCreateDescriptorPool, c"vkCreateDescriptorPool");
        let destroy_desc_pool = ld!(PFN_vkDestroyDescriptorPool, c"vkDestroyDescriptorPool");
        let alloc_ds = ld!(PFN_vkAllocateDescriptorSets, c"vkAllocateDescriptorSets");
        let update_ds = ld!(PFN_vkUpdateDescriptorSets, c"vkUpdateDescriptorSets");
        let create_cmd_pool = ld!(PFN_vkCreateCommandPool, c"vkCreateCommandPool");
        let destroy_cmd_pool = ld!(PFN_vkDestroyCommandPool, c"vkDestroyCommandPool");
        let alloc_cb = ld!(PFN_vkAllocateCommandBuffers, c"vkAllocateCommandBuffers");
        let begin_cb = ld!(PFN_vkBeginCommandBuffer, c"vkBeginCommandBuffer");
        let end_cb = ld!(PFN_vkEndCommandBuffer, c"vkEndCommandBuffer");
        let queue_submit = ld!(PFN_vkQueueSubmit, c"vkQueueSubmit");
        let queue_wait_idle = ld!(PFN_vkQueueWaitIdle, c"vkQueueWaitIdle");
        let get_queue = ld!(PFN_vkGetDeviceQueue, c"vkGetDeviceQueue");
        let cmd_barrier = ld!(PFN_vkCmdPipelineBarrier, c"vkCmdPipelineBarrier");
        let cmd_copy_b2i = ld!(PFN_vkCmdCopyBufferToImage, c"vkCmdCopyBufferToImage");
        let cmd_copy_i2b = ld!(PFN_vkCmdCopyImageToBuffer, c"vkCmdCopyImageToBuffer");
        let cmd_copy_img = ld!(PFN_vkCmdCopyImage, c"vkCmdCopyImage");
        let cmd_blit_img = ld!(PFN_vkCmdBlitImage, c"vkCmdBlitImage");
        let cmd_bind_pipe = ld!(PFN_vkCmdBindPipeline, c"vkCmdBindPipeline");
        let cmd_bind_ds = ld!(PFN_vkCmdBindDescriptorSets, c"vkCmdBindDescriptorSets");
        let cmd_push = ld!(PFN_vkCmdPushConstants, c"vkCmdPushConstants");
        let cmd_dispatch = ld!(PFN_vkCmdDispatch, c"vkCmdDispatch");
        let destroy_dev = ld!(PFN_vkDestroyDevice, c"vkDestroyDevice");

        let mut queue: VkQueue = vk_null();
        // SAFETY: `dev` and `qfi` are valid.
        unsafe { get_queue(dev, qfi, 0, &raw mut queue) };

        let cpci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfi,
        };
        let mut cpool: VkCommandPool = vk_null();
        // SAFETY: `dev` and `cpci` are valid.
        must("vkCreateCommandPool", unsafe {
            create_cmd_pool(dev, &raw const cpci, ptr::null(), &raw mut cpool)
        });

        let mut sci: VkSamplerCreateInfo = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.maxLod = 16.0;
        let mut sampler: VkSampler = vk_null();
        // SAFETY: `dev` and `sci` are valid.
        must("vkCreateSampler", unsafe {
            create_sampler(dev, &raw const sci, ptr::null(), &raw mut sampler)
        });

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: ptr::null(),
            },
        ];
        let dslci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: 2,
            pBindings: bindings.as_ptr(),
        };
        let mut dsl: VkDescriptorSetLayout = vk_null();
        // SAFETY: `dev` and `dslci` are valid.
        must("vkCreateDescriptorSetLayout", unsafe {
            create_dsl(dev, &raw const dslci, ptr::null(), &raw mut dsl)
        });

        let pcr = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: pc_bytes,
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
        // SAFETY: `dev` and `plci` are valid.
        must("vkCreatePipelineLayout", unsafe {
            create_pl(dev, &raw const plci, ptr::null(), &raw mut pl)
        });

        // SAFETY: `create_sm`, `dev`, and `shader_words` are valid.
        let sm = unsafe { create_spirv_module_words(create_sm, dev, shader_words) }
            .unwrap_or_else(|e| fatal(e));

        let pipe_ci = VkComputePipelineCreateInfo {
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
            basePipelineIndex: -1,
        };
        let mut pipe: VkPipeline = vk_null();
        // SAFETY: `dev` and `pipe_ci` are valid.
        must("vkCreateComputePipelines", unsafe {
            create_cp(
                dev,
                vk_null(),
                1,
                &raw const pipe_ci,
                ptr::null(),
                &raw mut pipe,
            )
        });

        Self {
            api: ci.api,
            dev,
            queue,
            qflags,
            memprops: ci.memprops,
            cpool,
            sampler,
            dsl,
            pl,
            sm,
            pipe,
            create_image,
            destroy_image,
            get_img_req,
            alloc_mem,
            free_mem,
            bind_img,
            bind_img2,
            bind_sparse,
            create_buf,
            destroy_buf,
            get_buf_req,
            bind_buf,
            map_mem,
            create_view,
            destroy_view,
            destroy_sampler,
            destroy_dsl,
            destroy_pl,
            destroy_sm,
            destroy_pipe,
            create_dpool: create_desc_pool,
            destroy_dpool: destroy_desc_pool,
            alloc_ds,
            update_ds,
            destroy_cpool: destroy_cmd_pool,
            alloc_cb,
            begin_cb,
            end_cb,
            queue_submit,
            queue_wait_idle,
            cmd_barrier,
            cmd_copy_b2i,
            cmd_copy_i2b,
            cmd_copy_img,
            cmd_blit_img,
            cmd_bind_pipe,
            cmd_bind_ds,
            cmd_push,
            cmd_dispatch,
            destroy_dev,
        }
    }

    /// Find a memory type matching `bits` and `want`, or exit 2.
    pub fn mem_type(&self, bits: u32, want: VkMemoryPropertyFlags) -> u32 {
        find_memory_type(&self.memprops, bits, want, 0)
            .unwrap_or_else(|| fatal(format!("no memory type 0x{bits:x} with flags 0x{want:x}")))
    }

    /// Allocate, bind, map, and zero-fill a host-visible coherent buffer.
    pub fn mkbuf(&self, size: VkDeviceSize, usage: VkBufferUsageFlags) -> HostBuf {
        let ci = VkBufferCreateInfo {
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
        // SAFETY: `self.dev` and `ci` are valid.
        must("vkCreateBuffer", unsafe {
            (self.create_buf)(self.dev, &raw const ci, ptr::null(), &raw mut buf)
        });
        let mut mr: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `buf` is valid.
        unsafe { (self.get_buf_req)(self.dev, buf, &raw mut mr) };
        let ai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: self.mem_type(
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ),
        };
        let mut mem: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `ai` are valid.
        must("vkAllocateMemory", unsafe {
            (self.alloc_mem)(self.dev, &raw const ai, ptr::null(), &raw mut mem)
        });
        // SAFETY: `buf` and `mem` are valid.
        must("vkBindBufferMemory", unsafe {
            (self.bind_buf)(self.dev, buf, mem, 0)
        });
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `mem` is host-visible.
        must("vkMapMemory", unsafe {
            (self.map_mem)(self.dev, mem, 0, VK_WHOLE_SIZE, 0, &raw mut raw)
        });
        let len = usize::try_from(size).unwrap_or_else(|_| fatal("buffer size overflow"));
        // SAFETY: `vkMapMemory` succeeded for at least `len` bytes.
        let mapped = unsafe { MappedMem::new(raw, len) }.unwrap_or_else(|e| fatal(e));
        mapped.fill_u8(0);
        HostBuf {
            buf,
            mem,
            mapped,
            size,
        }
    }

    /// Destroy a host buffer and free its memory.
    pub fn rmbuf(&self, b: &HostBuf) {
        // SAFETY: device is idle.
        unsafe { (self.destroy_buf)(self.dev, b.buf, ptr::null()) };
        // SAFETY: buffer destroyed.
        unsafe { (self.free_mem)(self.dev, b.mem, ptr::null()) };
    }

    /// Create an optimal 2D image.
    pub fn mkimage(
        &self,
        format: VkFormat,
        extent: (u32, u32),
        mips_layers: (u32, u32),
        usage: VkImageUsageFlags,
        flags: VkImageCreateFlags,
    ) -> VkImage {
        let (w, h) = extent;
        let (mips, layers) = mips_layers;
        let ci = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags,
            imageType: VK_IMAGE_TYPE_2D,
            format,
            extent: VkExtent3D {
                width: w,
                height: h,
                depth: 1,
            },
            mipLevels: mips,
            arrayLayers: layers,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut img: VkImage = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        must("vkCreateImage", unsafe {
            (self.create_image)(self.dev, &raw const ci, ptr::null(), &raw mut img)
        });
        img
    }

    unsafe fn bind_sparse_memory(&self, img: VkImage, mr: VkMemoryRequirements) -> VkDeviceMemory {
        let ai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: self.mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        let mut m: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `ai` are valid.
        must("vkAllocateMemory(sparse)", unsafe {
            (self.alloc_mem)(self.dev, &raw const ai, ptr::null(), &raw mut m)
        });
        let half = (mr.size / 2 / mr.alignment) * mr.alignment;
        let binds = [
            VkSparseMemoryBind {
                resourceOffset: 0,
                size: half,
                memory: m,
                memoryOffset: 0,
                flags: 0,
            },
            VkSparseMemoryBind {
                resourceOffset: half,
                size: mr.size - half,
                memory: m,
                memoryOffset: half,
                flags: 0,
            },
        ];
        let ob = VkSparseImageOpaqueMemoryBindInfo {
            image: img,
            bindCount: if half != 0 { 2 } else { 1 },
            pBinds: if half != 0 {
                binds.as_ptr()
            } else {
                &raw const binds[1]
            },
        };
        let bsi = VkBindSparseInfo {
            sType: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            bufferBindCount: 0,
            pBufferBinds: ptr::null(),
            imageOpaqueBindCount: 1,
            pImageOpaqueBinds: &raw const ob,
            imageBindCount: 0,
            pImageBinds: ptr::null(),
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        let bind_sparse = self
            .bind_sparse
            .unwrap_or_else(|| fatal("vkQueueBindSparse missing"));
        // SAFETY: `self.queue` and `bsi` are valid.
        must("vkQueueBindSparse", unsafe {
            bind_sparse(self.queue, 1, &raw const bsi, vk_null())
        });
        // SAFETY: drain queue.
        must("vkQueueWaitIdle", unsafe {
            (self.queue_wait_idle)(self.queue)
        });
        m
    }

    /// Allocate device-local memory for `img` and bind it (regular, dedicated, or two-chunk
    /// opaque `vkQueueBindSparse`).
    ///
    /// # Safety
    /// `img` must be a live unbound `VkImage` belonging to `self.dev`.
    pub unsafe fn image_memory(
        &self,
        img: VkImage,
        dedicated: bool,
        sparse: bool,
    ) -> VkDeviceMemory {
        let mut mr: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `img` is valid.
        unsafe { (self.get_img_req)(self.dev, img, &raw mut mr) };
        if sparse {
            // SAFETY: `img` and `mr` are valid for `self.dev`.
            return unsafe { self.bind_sparse_memory(img, mr) };
        }
        let ded = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::null(),
            image: img,
            buffer: vk_null(),
        };
        let use_ded = dedicated && self.api >= VK_TEST_SYS_VK_API_VERSION_1_1;
        let ai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: if use_ded {
                (&raw const ded).cast::<c_void>()
            } else {
                ptr::null()
            },
            allocationSize: mr.size,
            memoryTypeIndex: self.mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        let mut m: VkDeviceMemory = vk_null();
        // SAFETY: `self.dev` and `ai` are valid.
        must("vkAllocateMemory", unsafe {
            (self.alloc_mem)(self.dev, &raw const ai, ptr::null(), &raw mut m)
        });
        if let Some(bind2) = self.bind_img2 {
            let bi = VkBindImageMemoryInfo {
                sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                pNext: ptr::null(),
                image: img,
                memory: m,
                memoryOffset: 0,
            };
            // SAFETY: `self.dev` and `bi` are valid.
            must("vkBindImageMemory2", unsafe {
                bind2(self.dev, 1, &raw const bi)
            });
        } else {
            // SAFETY: `self.dev`, `img`, and `m` are valid.
            must("vkBindImageMemory", unsafe {
                (self.bind_img)(self.dev, img, m, 0)
            });
        }
        m
    }

    /// Record a whole-image color barrier on `cb`.
    ///
    /// # Safety
    /// `cb` must be a recording command buffer and `img` must belong to `self.dev`.
    pub unsafe fn barrier(&self, cb: VkCommandBuffer, img: VkImage, spec: ImageBarrierSpec) {
        let b = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: spec.src_access,
            dstAccessMask: spec.dst_access,
            oldLayout: spec.from,
            newLayout: spec.to,
            srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: img,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: VK_TEST_SYS_VK_REMAINING_MIP_LEVELS,
                baseArrayLayer: 0,
                layerCount: VK_TEST_SYS_VK_REMAINING_ARRAY_LAYERS,
            },
        };
        // SAFETY: `cb` is recording and `b` is valid.
        unsafe {
            (self.cmd_barrier)(
                cb,
                spec.src_stage,
                spec.dst_stage,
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

    /// Record a shader+transfer write -> host read memory barrier.
    ///
    /// # Safety
    /// `cb` must be a recording command buffer belonging to `self.dev`.
    pub unsafe fn host_barrier(&self, cb: VkCommandBuffer) {
        let m = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
        };
        // SAFETY: `cb` is recording and `m` is valid.
        unsafe {
            (self.cmd_barrier)(
                cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &raw const m,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Allocate and begin a one-time primary command buffer.
    pub fn begin(&self) -> VkCommandBuffer {
        let ai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.cpool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cb: VkCommandBuffer = vk_null();
        // SAFETY: `self.dev` and `ai` are valid.
        must("vkAllocateCommandBuffers", unsafe {
            (self.alloc_cb)(self.dev, &raw const ai, &raw mut cb)
        });
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `cb` and `bi` are valid.
        must("vkBeginCommandBuffer", unsafe {
            (self.begin_cb)(cb, &raw const bi)
        });
        cb
    }

    /// End `cb`, submit on `self.queue`, and wait until idle.
    ///
    /// # Safety
    /// `cb` must be a recording command buffer allocated from `self.cpool`.
    pub unsafe fn submit(&self, cb: VkCommandBuffer) {
        // SAFETY: `cb` is recording.
        must("vkEndCommandBuffer", unsafe { (self.end_cb)(cb) });
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `self.queue` and `si` are valid.
        must("vkQueueSubmit", unsafe {
            (self.queue_submit)(self.queue, 1, &raw const si, vk_null())
        });
        // SAFETY: wait for completion.
        must("vkQueueWaitIdle", unsafe {
            (self.queue_wait_idle)(self.queue)
        });
    }

    /// Update a sampling descriptor set with `(view, out_buf)`.
    ///
    /// # Safety
    /// `set`, `view`, and `out_buf` must be valid Vulkan handles belonging to `self.dev`.
    pub unsafe fn bind_set(&self, set: VkDescriptorSet, view: VkImageView, out_buf: VkBuffer) {
        let ii = VkDescriptorImageInfo {
            sampler: self.sampler,
            imageView: view,
            imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let bi = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: set,
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                pImageInfo: &raw const ii,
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
                pBufferInfo: &raw const bi,
                pTexelBufferView: ptr::null(),
            },
        ];
        // SAFETY: `set`, `ii`, and `bi` are valid through the call.
        unsafe { (self.update_ds)(self.dev, 2, writes.as_ptr(), 0, ptr::null()) };
    }

    /// Destroy the sampling pipeline, command pool, and logical device.
    pub fn destroy(self) {
        // SAFETY: device is idle.
        unsafe { (self.destroy_pipe)(self.dev, self.pipe, ptr::null()) };
        // SAFETY: pipeline destroyed.
        unsafe { (self.destroy_sm)(self.dev, self.sm, ptr::null()) };
        // SAFETY: pipeline destroyed.
        unsafe { (self.destroy_pl)(self.dev, self.pl, ptr::null()) };
        // SAFETY: layout destroyed.
        unsafe { (self.destroy_dsl)(self.dev, self.dsl, ptr::null()) };
        // SAFETY: descriptor pools destroyed.
        unsafe { (self.destroy_sampler)(self.dev, self.sampler, ptr::null()) };
        // SAFETY: queue is idle.
        unsafe { (self.destroy_cpool)(self.dev, self.cpool, ptr::null()) };
        // SAFETY: all child device objects destroyed.
        unsafe { (self.destroy_dev)(self.dev, ptr::null()) };
    }
}

impl std::fmt::Debug for CompressedInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompressedInstance")
            .field("api", &self.api)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for CompressedDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompressedDevice")
            .field("api", &self.api)
            .finish_non_exhaustive()
    }
}
