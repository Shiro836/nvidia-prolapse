// SPDX-License-Identifier: MIT
//! Independent `VK_KHR_copy_memory_indirect` diagnostic on a compute-only queue family.
//!
//! Each iteration records `vkCmdCopyMemoryIndirectKHR` (two commands, source -> destination), a
//! pipeline barrier (transfer write -> shader read), and a compute dispatch that reads the copied
//! words, then verifies every output word.
//!
//! Usage:
//! `native-vulkan-copy-indirect --driver /absolute/library.so --transform transform.spv [--iterations N]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::{size_of, zeroed};
use std::ptr;

use nv_rm_core::conv::{const_u32_from_usize, u64_from_usize, usize_from_u32};
use vk_probes::dl::DynLib;
use vk_probes::io_util::{cbuf_to_string, die, errln, outln};
use vk_probes::vk::{
    MappedMem, device_pfn, find_host_coherent_type, instance_pfn, load_gipa, load_spirv_module,
    resolve_create_instance, resolve_gdpa, select_nvidia_pd, vk_check, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateDescriptorSets, PFN_vkAllocateMemory,
    PFN_vkBeginCommandBuffer, PFN_vkBindBufferMemory, PFN_vkCmdBindDescriptorSets,
    PFN_vkCmdBindPipeline, PFN_vkCmdCopyMemoryIndirectKHR, PFN_vkCmdDispatch,
    PFN_vkCmdPipelineBarrier, PFN_vkCmdPushConstants, PFN_vkCreateBuffer, PFN_vkCreateCommandPool,
    PFN_vkCreateComputePipelines, PFN_vkCreateDescriptorPool, PFN_vkCreateDescriptorSetLayout,
    PFN_vkCreateDevice, PFN_vkCreateFence, PFN_vkCreatePipelineLayout, PFN_vkCreateShaderModule,
    PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDescriptorPool,
    PFN_vkDestroyDescriptorSetLayout, PFN_vkDestroyDevice, PFN_vkDestroyFence,
    PFN_vkDestroyInstance, PFN_vkDestroyPipeline, PFN_vkDestroyPipelineLayout,
    PFN_vkDestroyShaderModule, PFN_vkDeviceWaitIdle, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferDeviceAddress,
    PFN_vkGetBufferMemoryRequirements, PFN_vkGetDeviceQueue, PFN_vkGetPhysicalDeviceFeatures2,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueSubmit,
    PFN_vkResetCommandBuffer, PFN_vkResetFences, PFN_vkUpdateDescriptorSets, PFN_vkWaitForFences,
    VK_ACCESS_HOST_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_COMPUTE_BIT,
    VK_QUEUE_GRAPHICS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_TEST_SYS_VK_API_VERSION_1_3, VK_TRUE,
    VkApplicationInfo, VkBuffer, VkBufferCreateInfo, VkBufferDeviceAddressInfo, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkComputePipelineCreateInfo, VkCopyMemoryIndirectCommandKHR, VkCopyMemoryIndirectInfoKHR,
    VkDescriptorBufferInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice, VkDeviceAddress,
    VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize, VkFence,
    VkFenceCreateInfo, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateFlagsInfo,
    VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryRequirements, VkPhysicalDevice,
    VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR, VkPhysicalDeviceFeatures2,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceVulkan12Features, VkPipeline,
    VkPipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPushConstantRange, VkQueue, VkQueueFamilyProperties, VkStridedDeviceAddressRangeKHR,
    VkSubmitInfo, VkWriteDescriptorSet,
};

const WORDS: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
struct Parameters {
    count: u32,
    multiplier: u32,
    addend: u32,
    xor_mask: u32,
}

macro_rules! load_dev {
    ($gdpa:expr, $dev:expr, $ty:ty, $name:literal) => {{
        let c = CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
            .expect("static CStr literal");
        // SAFETY: `$ty` matches `$name`'s Vulkan device function signature.
        unsafe { device_pfn::<$ty>($gdpa, $dev, c) }.unwrap_or_else(|e| die(e))
    }};
}

struct BdaBuffer {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped: MappedMem,
    address: VkDeviceAddress,
}

fn parse_u32_auto(s: &str) -> Result<u32, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|err| format!("invalid integer {s}: {err}"))
    } else {
        s.parse::<u32>()
            .map_err(|err| format!("invalid integer {s}: {err}"))
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "linear copy-memory-indirect consumer diagnostic kept together for teardown clarity"
)]
fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut driver: Option<String> = None;
    let mut transform_path: Option<String> = None;
    let mut iterations = 1000_u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--driver" if i + 1 < args.len() => {
                i += 1;
                driver = Some(args[i].clone());
            }
            "--transform" if i + 1 < args.len() => {
                i += 1;
                transform_path = Some(args[i].clone());
            }
            "--iterations" if i + 1 < args.len() => {
                i += 1;
                iterations = parse_u32_auto(&args[i]).unwrap_or_else(|e| die(e));
            }
            _ => die(
                "usage: copy-indirect --driver /absolute/library.so --transform transform.spv [--iterations N]",
            ),
        }
        i += 1;
    }
    let (Some(driver), Some(transform_path)) = (driver, transform_path) else {
        die("provide an absolute --driver and --transform");
    };
    if !driver.starts_with('/') || iterations == 0 {
        die("provide an absolute --driver and --transform");
    }

    let lib = DynLib::open(&driver).unwrap_or_else(|e| {
        errln(format_args!("dlopen: {e}"));
        std::process::exit(1);
    });
    let gipa = load_gipa(&lib, true, false)
        .unwrap_or_else(|_| die("library lacks vk_icdGetInstanceProcAddr"));
    // SAFETY: `gipa` is valid.
    let create_inst = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die(e));
    let app_name = c"copy-memory-indirect consumer probe";
    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: app_name.as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_3,
    };
    let inst_info = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &raw const app,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    let mut instance: VkInstance = vk_null();
    // SAFETY: `inst_info` and `instance` are valid.
    vk_check(
        unsafe { create_inst(&raw const inst_info, ptr::null(), &raw mut instance) },
        "vkCreateInstance",
    );

    // SAFETY: core Vulkan 1.3 instance functions.
    let destroy_instance =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, instance, c"vkDestroyInstance") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `vkEnumeratePhysicalDevices`.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(
            gipa,
            instance,
            c"vkEnumeratePhysicalDevices",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceProperties`.
    let get_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceQueueFamilyProperties`.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceMemoryProperties`.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceFeatures2`.
    let get_features2 = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceFeatures2>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceFeatures2",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkCreateDevice`.
    let create_dev =
        unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, instance, c"vkCreateDevice") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetDeviceProcAddr`.
    let dev_proc = unsafe { resolve_gdpa(gipa, instance) }.unwrap_or_else(|e| die(e));

    let mut pd_count = 0_u32;
    // SAFETY: count query.
    vk_check(
        unsafe { enum_pds(instance, &raw mut pd_count, ptr::null_mut()) },
        "vkEnumeratePhysicalDevices",
    );
    if pd_count == 0 || pd_count > 64 {
        die("invalid physical device count");
    }
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(pd_count)];
    // SAFETY: `pds` holds `pd_count` entries.
    vk_check(
        unsafe { enum_pds(instance, &raw mut pd_count, pds.as_mut_ptr()) },
        "vkEnumeratePhysicalDevices",
    );
    // SAFETY: `pds` belong to `instance`.
    let (physical, properties) = unsafe { select_nvidia_pd(&pds, get_props) }
        .unwrap_or_else(|| die("no NVIDIA physical device (vendor 0x10de)"));
    outln(format_args!(
        "device: {}",
        cbuf_to_string(&properties.deviceName)
    ));

    let mut mp: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `physical` and `mp` are valid.
    unsafe { get_mp(physical, &raw mut mp) };

    let mut q_count = 0_u32;
    // SAFETY: count query.
    unsafe { get_qf(physical, &raw mut q_count, ptr::null_mut()) };
    if q_count == 0 || q_count > 64 {
        die("invalid queue family count");
    }
    let mut families: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(q_count)
    ];
    // SAFETY: `families` holds `q_count` entries.
    unsafe { get_qf(physical, &raw mut q_count, families.as_mut_ptr()) };
    let Some(family) = families
        .iter()
        .enumerate()
        .find(|(_, f)| {
            f.queueCount > 0
                && (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0
                && (f.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0
        })
        .and_then(|(idx, _)| u32::try_from(idx).ok())
    else {
        outln(format_args!("SKIP: no compute-only queue family"));
        std::process::exit(77);
    };

    let mut copy_features = VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR,
        pNext: ptr::null_mut(),
        indirectMemoryCopy: 0,
        indirectMemoryToImageCopy: 0,
    };
    let mut features12: VkPhysicalDeviceVulkan12Features = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.pNext = (&raw mut copy_features).cast::<c_void>();
    let mut features: VkPhysicalDeviceFeatures2 = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = (&raw mut features12).cast::<c_void>();
    // SAFETY: `physical` and `features` pNext chain are valid.
    unsafe { get_features2(physical, &raw mut features) };
    if copy_features.indirectMemoryCopy == 0 || features12.bufferDeviceAddress == 0 {
        die("indirectMemoryCopy or bufferDeviceAddress unsupported");
    }

    let mut enable_copy = VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR,
        pNext: ptr::null_mut(),
        indirectMemoryCopy: VK_TRUE,
        indirectMemoryToImageCopy: 0,
    };
    let mut enable12: VkPhysicalDeviceVulkan12Features = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    enable12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enable12.pNext = (&raw mut enable_copy).cast::<c_void>();
    enable12.bufferDeviceAddress = VK_TRUE;

    let priority = 1.0_f32;
    let queue_info = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: family,
        queueCount: 1,
        pQueuePriorities: &raw const priority,
    };
    let ext = c"VK_KHR_copy_memory_indirect".as_ptr();
    let dev_info = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: (&raw const enable12).cast::<c_void>(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const queue_info,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 1,
        ppEnabledExtensionNames: &raw const ext,
        pEnabledFeatures: ptr::null(),
    };
    let mut device: VkDevice = vk_null();
    // SAFETY: `physical`, `dev_info`, and `device` are valid.
    vk_check(
        unsafe { create_dev(physical, &raw const dev_info, ptr::null(), &raw mut device) },
        "vkCreateDevice",
    );

    let destroy_device = load_dev!(dev_proc, device, PFN_vkDestroyDevice, "vkDestroyDevice");
    let get_queue = load_dev!(dev_proc, device, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
    let create_buf = load_dev!(dev_proc, device, PFN_vkCreateBuffer, "vkCreateBuffer");
    let destroy_buf = load_dev!(dev_proc, device, PFN_vkDestroyBuffer, "vkDestroyBuffer");
    let get_buf_req = load_dev!(
        dev_proc,
        device,
        PFN_vkGetBufferMemoryRequirements,
        "vkGetBufferMemoryRequirements"
    );
    let alloc_mem = load_dev!(dev_proc, device, PFN_vkAllocateMemory, "vkAllocateMemory");
    let free_mem = load_dev!(dev_proc, device, PFN_vkFreeMemory, "vkFreeMemory");
    let bind_buf = load_dev!(
        dev_proc,
        device,
        PFN_vkBindBufferMemory,
        "vkBindBufferMemory"
    );
    let map_mem = load_dev!(dev_proc, device, PFN_vkMapMemory, "vkMapMemory");
    let get_bda = load_dev!(
        dev_proc,
        device,
        PFN_vkGetBufferDeviceAddress,
        "vkGetBufferDeviceAddress"
    );
    let create_sm = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateShaderModule,
        "vkCreateShaderModule"
    );
    let destroy_sm = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyShaderModule,
        "vkDestroyShaderModule"
    );
    let create_dsl = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateDescriptorSetLayout,
        "vkCreateDescriptorSetLayout"
    );
    let destroy_dsl = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyDescriptorSetLayout,
        "vkDestroyDescriptorSetLayout"
    );
    let create_pl = load_dev!(
        dev_proc,
        device,
        PFN_vkCreatePipelineLayout,
        "vkCreatePipelineLayout"
    );
    let destroy_pl = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyPipelineLayout,
        "vkDestroyPipelineLayout"
    );
    let create_cp = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateComputePipelines,
        "vkCreateComputePipelines"
    );
    let destroy_pipe = load_dev!(dev_proc, device, PFN_vkDestroyPipeline, "vkDestroyPipeline");
    let create_desc_pool = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateDescriptorPool,
        "vkCreateDescriptorPool"
    );
    let destroy_dp = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyDescriptorPool,
        "vkDestroyDescriptorPool"
    );
    let alloc_ds = load_dev!(
        dev_proc,
        device,
        PFN_vkAllocateDescriptorSets,
        "vkAllocateDescriptorSets"
    );
    let update_ds = load_dev!(
        dev_proc,
        device,
        PFN_vkUpdateDescriptorSets,
        "vkUpdateDescriptorSets"
    );
    let create_cmd_pool = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateCommandPool,
        "vkCreateCommandPool"
    );
    let destroy_cmd_pool = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyCommandPool,
        "vkDestroyCommandPool"
    );
    let alloc_cb = load_dev!(
        dev_proc,
        device,
        PFN_vkAllocateCommandBuffers,
        "vkAllocateCommandBuffers"
    );
    let reset_cb = load_dev!(
        dev_proc,
        device,
        PFN_vkResetCommandBuffer,
        "vkResetCommandBuffer"
    );
    let begin_cb = load_dev!(
        dev_proc,
        device,
        PFN_vkBeginCommandBuffer,
        "vkBeginCommandBuffer"
    );
    let end_cb = load_dev!(
        dev_proc,
        device,
        PFN_vkEndCommandBuffer,
        "vkEndCommandBuffer"
    );
    let cmd_bind_pipe = load_dev!(dev_proc, device, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
    let cmd_bind_ds = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdBindDescriptorSets,
        "vkCmdBindDescriptorSets"
    );
    let cmd_push = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdPushConstants,
        "vkCmdPushConstants"
    );
    let cmd_dispatch = load_dev!(dev_proc, device, PFN_vkCmdDispatch, "vkCmdDispatch");
    let cmd_barrier = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdPipelineBarrier,
        "vkCmdPipelineBarrier"
    );
    let cmd_copy_indirect = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdCopyMemoryIndirectKHR,
        "vkCmdCopyMemoryIndirectKHR"
    );
    let create_fence = load_dev!(dev_proc, device, PFN_vkCreateFence, "vkCreateFence");
    let destroy_fence = load_dev!(dev_proc, device, PFN_vkDestroyFence, "vkDestroyFence");
    let wait_fences = load_dev!(dev_proc, device, PFN_vkWaitForFences, "vkWaitForFences");
    let reset_fences = load_dev!(dev_proc, device, PFN_vkResetFences, "vkResetFences");
    let queue_submit = load_dev!(dev_proc, device, PFN_vkQueueSubmit, "vkQueueSubmit");
    let device_wait_idle = load_dev!(dev_proc, device, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");

    let mut queue: VkQueue = vk_null();
    // SAFETY: `device` and `family` are valid.
    unsafe { get_queue(device, family, 0, &raw mut queue) };

    let make_buf = |size: VkDeviceSize| -> BdaBuffer {
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buffer: VkBuffer = vk_null();
        // SAFETY: `device`, `info`, and `buffer` are valid.
        vk_check(
            unsafe { create_buf(device, &raw const info, ptr::null(), &raw mut buffer) },
            "vkCreateBuffer",
        );
        let mut req: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `device`, `buffer`, and `req` are valid.
        unsafe { get_buf_req(device, buffer, &raw mut req) };
        let mem_type = find_host_coherent_type(&mp, req.memoryTypeBits)
            .unwrap_or_else(|| die("no HOST_VISIBLE | HOST_COHERENT memory type"));
        let flags_info = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const flags_info).cast::<c_void>(),
            allocationSize: req.size,
            memoryTypeIndex: mem_type,
        };
        let mut memory: VkDeviceMemory = vk_null();
        // SAFETY: `device`, `alloc`, and `memory` are valid.
        vk_check(
            unsafe { alloc_mem(device, &raw const alloc, ptr::null(), &raw mut memory) },
            "vkAllocateMemory",
        );
        // SAFETY: `buffer` and `memory` are valid.
        vk_check(
            unsafe { bind_buf(device, buffer, memory, 0) },
            "vkBindBufferMemory",
        );
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `memory` is host-visible and at least `size` bytes.
        vk_check(
            unsafe { map_mem(device, memory, 0, size, 0, &raw mut raw_ptr) },
            "vkMapMemory",
        );
        let sz = usize::try_from(size).unwrap_or_else(|_| die("size overflow"));
        // SAFETY: `vkMapMemory` succeeded for `sz` bytes.
        let mapped = unsafe { MappedMem::new(raw_ptr, sz) }.unwrap_or_else(|e| die(e));
        let addr_info = VkBufferDeviceAddressInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            pNext: ptr::null(),
            buffer,
        };
        // SAFETY: `buffer` has `SHADER_DEVICE_ADDRESS_BIT` and bound device-address memory.
        let address = unsafe { get_bda(device, &raw const addr_info) };
        if address == 0 {
            die("vkGetBufferDeviceAddress returned 0");
        }
        BdaBuffer {
            buffer,
            memory,
            mapped,
            address,
        }
    };

    let bytes = u64::from(WORDS) * 4;
    let source = make_buf(bytes);
    let copied = make_buf(bytes);
    let output = make_buf(bytes);
    let commands = make_buf(4096);

    // SAFETY: `create_sm` and `device` are valid.
    let shader =
        unsafe { load_spirv_module(create_sm, device, &transform_path) }.unwrap_or_else(|e| die(e));

    let bindings = [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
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
    let set_info = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        bindingCount: 2,
        pBindings: bindings.as_ptr(),
    };
    let mut set_layout: VkDescriptorSetLayout = vk_null();
    // SAFETY: valid device and create info.
    vk_check(
        unsafe {
            create_dsl(
                device,
                &raw const set_info,
                ptr::null(),
                &raw mut set_layout,
            )
        },
        "vkCreateDescriptorSetLayout",
    );

    let range = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: const_u32_from_usize(size_of::<Parameters>()),
    };
    let layout_info = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &raw const set_layout,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &raw const range,
    };
    let mut layout: VkPipelineLayout = vk_null();
    // SAFETY: valid device and layout info.
    vk_check(
        unsafe { create_pl(device, &raw const layout_info, ptr::null(), &raw mut layout) },
        "vkCreatePipelineLayout",
    );

    let entry_main = c"main";
    let pipeline_info = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader,
            pName: entry_main.as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        layout,
        basePipelineHandle: vk_null(),
        basePipelineIndex: 0,
    };
    let mut pipeline: VkPipeline = vk_null();
    // SAFETY: valid device and pipeline info.
    vk_check(
        unsafe {
            create_cp(
                device,
                vk_null(),
                1,
                &raw const pipeline_info,
                ptr::null(),
                &raw mut pipeline,
            )
        },
        "vkCreateComputePipelines",
    );

    let pool_size = VkDescriptorPoolSize {
        type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount: 2,
    };
    let pool_info = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        maxSets: 1,
        poolSizeCount: 1,
        pPoolSizes: &raw const pool_size,
    };
    let mut desc_pool: VkDescriptorPool = vk_null();
    // SAFETY: valid device and pool info.
    vk_check(
        unsafe {
            create_desc_pool(
                device,
                &raw const pool_info,
                ptr::null(),
                &raw mut desc_pool,
            )
        },
        "vkCreateDescriptorPool",
    );
    let set_alloc = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: ptr::null(),
        descriptorPool: desc_pool,
        descriptorSetCount: 1,
        pSetLayouts: &raw const set_layout,
    };
    let mut set: VkDescriptorSet = vk_null();
    // SAFETY: valid device and alloc info.
    vk_check(
        unsafe { alloc_ds(device, &raw const set_alloc, &raw mut set) },
        "vkAllocateDescriptorSets",
    );
    let infos = [
        VkDescriptorBufferInfo {
            buffer: copied.buffer,
            offset: 0,
            range: bytes,
        },
        VkDescriptorBufferInfo {
            buffer: output.buffer,
            offset: 0,
            range: bytes,
        },
    ];
    let writes = [
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: set,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pImageInfo: ptr::null(),
            pBufferInfo: &raw const infos[0],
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
            pBufferInfo: &raw const infos[1],
            pTexelBufferView: ptr::null(),
        },
    ];
    // SAFETY: valid device and descriptor writes.
    unsafe { update_ds(device, 2, writes.as_ptr(), 0, ptr::null()) };

    // Two indirect copy commands: lower and upper half of the buffer.
    let cmd_stride = size_of::<VkCopyMemoryIndirectCommandKHR>();
    let half_bytes = u64::from(WORDS / 2) * 4;
    for idx in 0_u64..2 {
        let cmd_item = VkCopyMemoryIndirectCommandKHR {
            srcAddress: source.address + idx * half_bytes,
            dstAddress: copied.address + idx * half_bytes,
            size: half_bytes,
        };
        let mut raw_bytes = vec![0_u8; cmd_stride];
        // SAFETY: `cmd_item` is a `#[repr(C)]` struct of three `u64`s (24 bytes, no padding).
        unsafe {
            ptr::copy_nonoverlapping(
                (&raw const cmd_item).cast::<u8>(),
                raw_bytes.as_mut_ptr(),
                cmd_stride,
            );
        }
        let offset = usize::try_from(idx).expect("0 or 1") * cmd_stride;
        commands.mapped.write_bytes(offset, &raw_bytes);
    }

    let cmd_pool_info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: family,
    };
    let mut cmd_pool: VkCommandPool = vk_null();
    // SAFETY: valid device and pool info.
    vk_check(
        unsafe {
            create_cmd_pool(
                device,
                &raw const cmd_pool_info,
                ptr::null(),
                &raw mut cmd_pool,
            )
        },
        "vkCreateCommandPool",
    );
    let cb_alloc = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut command: VkCommandBuffer = vk_null();
    // SAFETY: valid device and alloc info.
    vk_check(
        unsafe { alloc_cb(device, &raw const cb_alloc, &raw mut command) },
        "vkAllocateCommandBuffers",
    );
    let fence_info = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut fence: VkFence = vk_null();
    // SAFETY: valid device and fence info.
    vk_check(
        unsafe { create_fence(device, &raw const fence_info, ptr::null(), &raw mut fence) },
        "vkCreateFence",
    );

    let cmd_stride_u64 = u64_from_usize(cmd_stride);
    for it in 0..iterations {
        for idx in 0..WORDS {
            let i_us = usize_from_u32(idx);
            source
                .mapped
                .write_u32(i_us, idx.wrapping_mul(2_654_435_761).wrapping_add(it));
            copied.mapped.write_u32(i_us, 0xdead_beef);
            output.mapped.write_u32(i_us, 0xcafe_f00d);
        }
        let parameters = Parameters {
            count: WORDS,
            multiplier: 3 + (it % 7),
            addend: it,
            xor_mask: 0x5a5a_0000_u32 ^ it,
        };
        // SAFETY: command buffer is idle.
        vk_check(unsafe { reset_cb(command, 0) }, "vkResetCommandBuffer");
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: valid command buffer and begin info.
        vk_check(
            unsafe { begin_cb(command, &raw const begin) },
            "vkBeginCommandBuffer",
        );
        let copy_info = VkCopyMemoryIndirectInfoKHR {
            sType: VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR,
            pNext: ptr::null(),
            srcCopyFlags: 0,
            dstCopyFlags: 0,
            copyCount: 2,
            copyAddressRange: VkStridedDeviceAddressRangeKHR {
                address: commands.address,
                size: 2 * cmd_stride_u64,
                stride: cmd_stride_u64,
            },
        };
        // SAFETY: `command` is recording and `commands.address` holds 2 valid copy commands.
        unsafe { cmd_copy_indirect(command, &raw const copy_info) };
        let mem_barrier = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
        };
        // SAFETY: `command` is recording.
        unsafe {
            cmd_barrier(
                command,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &raw const mem_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        // SAFETY: `command` is recording.
        unsafe {
            cmd_bind_pipe(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        }
        // SAFETY: `command` is recording.
        unsafe {
            cmd_bind_ds(
                command,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &raw const set,
                0,
                ptr::null(),
            );
        }
        // SAFETY: `parameters` matches push constant range.
        unsafe {
            cmd_push(
                command,
                layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                const_u32_from_usize(size_of::<Parameters>()),
                (&raw const parameters).cast::<c_void>(),
            );
        }
        // SAFETY: compute pipeline and descriptor set are bound.
        unsafe { cmd_dispatch(command, WORDS / 64, 1, 1) };
        let host_barrier = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
        };
        // SAFETY: `command` is recording.
        unsafe {
            cmd_barrier(
                command,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &raw const host_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        // SAFETY: `command` is recording.
        vk_check(unsafe { end_cb(command) }, "vkEndCommandBuffer");
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const command,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: valid queue, submit info, and fence.
        vk_check(
            unsafe { queue_submit(queue, 1, &raw const submit, fence) },
            "vkQueueSubmit",
        );
        // SAFETY: bounded 10 s wait.
        vk_check(
            unsafe { wait_fences(device, 1, &raw const fence, VK_TRUE, 10_000_000_000) },
            "vkWaitForFences",
        );
        // SAFETY: fence is idle.
        vk_check(
            unsafe { reset_fences(device, 1, &raw const fence) },
            "vkResetFences",
        );

        for idx in 0..WORDS {
            let i_us = usize_from_u32(idx);
            let src_w = source.mapped.read_u32(i_us);
            let cpy_w = copied.mapped.read_u32(i_us);
            let out_w = output.mapped.read_u32(i_us);
            let wanted = (src_w ^ parameters.xor_mask)
                .wrapping_add(idx.wrapping_mul(parameters.multiplier))
                .wrapping_add(parameters.addend);
            if out_w != wanted || cpy_w != src_w {
                errln(format_args!(
                    "FAIL: iteration {it} word {idx}: output {out_w:08x} != {wanted:08x}, copied {cpy_w:08x} != {src_w:08x}"
                ));
                std::process::exit(1);
            }
        }
    }

    outln(format_args!(
        "copy-indirect: {iterations} iterations of copy (2 commands) -> barrier -> dispatch reading the copy: all {WORDS} words correct"
    ));

    // SAFETY: valid device.
    vk_check(unsafe { device_wait_idle(device) }, "vkDeviceWaitIdle");
    // SAFETY: device is idle; destroy resources in reverse order.
    unsafe { destroy_fence(device, fence, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_cmd_pool(device, cmd_pool, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_dp(device, desc_pool, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_pipe(device, pipeline, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_pl(device, layout, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_dsl(device, set_layout, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_sm(device, shader, ptr::null()) };
    for b in [&source, &copied, &output, &commands] {
        // SAFETY: idle.
        unsafe { destroy_buf(device, b.buffer, ptr::null()) };
        // SAFETY: buffer destroyed.
        unsafe { free_mem(device, b.memory, ptr::null()) };
    }
    // SAFETY: all child objects destroyed.
    unsafe { destroy_device(device, ptr::null()) };
    // SAFETY: device destroyed.
    unsafe { destroy_instance(instance, ptr::null()) };
}
