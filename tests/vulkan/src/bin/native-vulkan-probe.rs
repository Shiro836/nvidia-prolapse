// SPDX-License-Identifier: MIT
//! Independent Vulkan 1.0 compute/copy diagnostic probe.
//!
//! Usage:
//! `native-vulkan-probe --driver /absolute/library.so --shader generate.spv --transform transform.spv`
//! `[--loader|--icd] [--expect-driver nvidia-prolapse|glibc-shim] [--allow-stock-driver] [--negative]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::{size_of, zeroed};
use std::ptr;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::identity::{ExpectDriver, print_runtime_maps};
use vk_probes::io_util::{
    align_up, cbuf_to_string, die, errln, outln, vk_version_major, vk_version_minor,
    vk_version_patch,
};
use vk_probes::sys::{
    android_logger_close, android_runtime_init, disable_mesa_shader_cache, dump_fds, open_fd_count,
};
use vk_probes::vk::{
    MappedMem, VkHandle, device_fn, find_host_coherent_type, instance_pfn, load_gipa,
    load_spirv_module, resolve_create_instance, resolve_gdpa, select_nvidia_pd, try_instance_fn,
    vk_check, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateDescriptorSets, PFN_vkAllocateMemory,
    PFN_vkBeginCommandBuffer, PFN_vkBindBufferMemory, PFN_vkCmdBindDescriptorSets,
    PFN_vkCmdBindPipeline, PFN_vkCmdCopyBuffer, PFN_vkCmdDispatch, PFN_vkCmdPipelineBarrier,
    PFN_vkCmdPushConstants, PFN_vkCreateBuffer, PFN_vkCreateCommandPool,
    PFN_vkCreateComputePipelines, PFN_vkCreateDescriptorPool, PFN_vkCreateDescriptorSetLayout,
    PFN_vkCreateDevice, PFN_vkCreateFence, PFN_vkCreatePipelineLayout, PFN_vkCreateShaderModule,
    PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDescriptorPool,
    PFN_vkDestroyDescriptorSetLayout, PFN_vkDestroyDevice, PFN_vkDestroyFence,
    PFN_vkDestroyInstance, PFN_vkDestroyPipeline, PFN_vkDestroyPipelineLayout,
    PFN_vkDestroyShaderModule, PFN_vkDeviceWaitIdle, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceQueue, PFN_vkGetFenceStatus, PFN_vkGetPhysicalDeviceFeatures,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueSubmit,
    PFN_vkQueueWaitIdle, PFN_vkResetCommandBuffer, PFN_vkResetFences, PFN_vkUnmapMemory,
    PFN_vkUpdateDescriptorSets, PFN_vkWaitForFences, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_ERROR_EXTENSION_NOT_PRESENT, VK_ERROR_FEATURE_NOT_PRESENT, VK_FALSE, VK_MAX_MEMORY_TYPES,
    VK_NOT_READY, VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_COMPUTE_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_TEST_SYS_VK_API_VERSION_1_0,
    VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TIMEOUT, VK_TRUE, VkAccessFlags, VkApplicationInfo,
    VkBool32, VkBuffer, VkBufferCopy, VkBufferCreateInfo, VkBufferMemoryBarrier, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice,
    VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize, VkFence,
    VkFenceCreateInfo, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkPhysicalDevice, VkPhysicalDeviceFeatures,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkPipelineStageFlags, VkQueue,
    VkQueueFamilyProperties, VkShaderModule, VkSubmitInfo, VkWriteDescriptorSet,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Parameters {
    count: u32,
    multiplier: u32,
    addend: u32,
    xor_mask: u32,
}

struct DevApi {
    destroy_device: PFN_vkDestroyDevice,
    get_device_queue: PFN_vkGetDeviceQueue,
    create_buffer: PFN_vkCreateBuffer,
    destroy_buffer: PFN_vkDestroyBuffer,
    get_buffer_memory_requirements: PFN_vkGetBufferMemoryRequirements,
    allocate_memory: PFN_vkAllocateMemory,
    free_memory: PFN_vkFreeMemory,
    bind_buffer_memory: PFN_vkBindBufferMemory,
    map_memory: PFN_vkMapMemory,
    unmap_memory: PFN_vkUnmapMemory,
    create_shader_module: PFN_vkCreateShaderModule,
    destroy_shader_module: PFN_vkDestroyShaderModule,
    create_descriptor_set_layout: PFN_vkCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: PFN_vkDestroyDescriptorSetLayout,
    create_pipeline_layout: PFN_vkCreatePipelineLayout,
    destroy_pipeline_layout: PFN_vkDestroyPipelineLayout,
    create_compute_pipelines: PFN_vkCreateComputePipelines,
    destroy_pipeline: PFN_vkDestroyPipeline,
    create_descriptor_pool: PFN_vkCreateDescriptorPool,
    destroy_descriptor_pool: PFN_vkDestroyDescriptorPool,
    allocate_descriptor_sets: PFN_vkAllocateDescriptorSets,
    update_descriptor_sets: PFN_vkUpdateDescriptorSets,
    create_command_pool: PFN_vkCreateCommandPool,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    reset_command_buffer: PFN_vkResetCommandBuffer,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    cmd_bind_pipeline: PFN_vkCmdBindPipeline,
    cmd_bind_descriptor_sets: PFN_vkCmdBindDescriptorSets,
    cmd_push_constants: PFN_vkCmdPushConstants,
    cmd_dispatch: PFN_vkCmdDispatch,
    cmd_pipeline_barrier: PFN_vkCmdPipelineBarrier,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    create_fence: PFN_vkCreateFence,
    destroy_fence: PFN_vkDestroyFence,
    get_fence_status: PFN_vkGetFenceStatus,
    wait_for_fences: PFN_vkWaitForFences,
    reset_fences: PFN_vkResetFences,
    queue_submit: PFN_vkQueueSubmit,
    queue_wait_idle: PFN_vkQueueWaitIdle,
    device_wait_idle: PFN_vkDeviceWaitIdle,
}

macro_rules! load_dev {
    ($gdpa:expr, $dev:expr, $name:literal) => {{
        let c = CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
            .expect("static CStr literal");
        // SAFETY: `$name` matches the Vulkan device function pointer field type in `DevApi`.
        Some(unsafe { device_fn($gdpa, $dev, c) }.unwrap_or_else(|e| die(e)))
    }};
}

struct ProbeBuffer {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    allocation_size: VkDeviceSize,
    binding_offset: VkDeviceSize,
    descriptor_offset: VkDeviceSize,
    mapped: MappedMem,
    canary: u32,
}

fn create_buffer(
    api: &DevApi,
    device: VkDevice,
    mp: &VkPhysicalDeviceMemoryProperties,
    props: &VkPhysicalDeviceProperties,
    canary: u32,
) -> ProbeBuffer {
    let descriptor_offset =
        align_up(64, props.limits.minStorageBufferOffsetAlignment).unwrap_or_else(|e| die(e));
    let info = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size: descriptor_offset + 1024 * 4 + 256,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: VkBuffer = vk_null();
    let create_buf = api.create_buffer.expect("vkCreateBuffer loaded");
    // SAFETY: `device`, `info`, and `buffer` are valid.
    vk_check(
        unsafe { create_buf(device, &raw const info, ptr::null(), &raw mut buffer) },
        "vkCreateBuffer",
    );
    let mut req: VkMemoryRequirements = {
        // SAFETY: `VkMemoryRequirements` is plain C data.
        unsafe { zeroed() }
    };
    let get_req = api
        .get_buffer_memory_requirements
        .expect("vkGetBufferMemoryRequirements loaded");
    // SAFETY: `device`, `buffer`, and `req` are valid.
    unsafe { get_req(device, buffer, &raw mut req) };
    if req.size < info.size {
        die("buffer memory requirement is smaller than buffer");
    }
    let binding_offset = align_up(4096, req.alignment).unwrap_or_else(|e| die(e));
    let allocation_size =
        align_up(binding_offset + req.size + 256, 4096).unwrap_or_else(|e| die(e));
    let mem_type = find_host_coherent_type(mp, req.memoryTypeBits)
        .unwrap_or_else(|| die("probe requires a HOST_VISIBLE | HOST_COHERENT buffer memory type"));
    let alloc_info = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: allocation_size,
        memoryTypeIndex: mem_type,
    };
    let mut memory: VkDeviceMemory = vk_null();
    let alloc_mem = api.allocate_memory.expect("vkAllocateMemory loaded");
    // SAFETY: `device`, `alloc_info`, and `memory` are valid.
    vk_check(
        unsafe { alloc_mem(device, &raw const alloc_info, ptr::null(), &raw mut memory) },
        "vkAllocateMemory",
    );
    let bind_mem = api.bind_buffer_memory.expect("vkBindBufferMemory loaded");
    // SAFETY: `device`, `buffer`, `memory`, and aligned `binding_offset` are valid.
    vk_check(
        unsafe { bind_mem(device, buffer, memory, binding_offset) },
        "vkBindBufferMemory",
    );
    let mut raw_ptr: *mut c_void = ptr::null_mut();
    let map_mem = api.map_memory.expect("vkMapMemory loaded");
    // SAFETY: `device`, `memory`, `allocation_size`, and `raw_ptr` are valid.
    vk_check(
        unsafe { map_mem(device, memory, 0, allocation_size, 0, &raw mut raw_ptr) },
        "vkMapMemory",
    );
    let alloc_usize = usize::try_from(allocation_size).unwrap_or_else(|_| die("allocation size"));
    // SAFETY: `vkMapMemory` succeeded for `alloc_usize` host-visible coherent bytes.
    let mapped = unsafe { MappedMem::new(raw_ptr, alloc_usize) }
        .unwrap_or_else(|_| die("vkMapMemory returned a NULL address"));
    outln(format_args!(
        "buffer: allocation={allocation_size} bind-offset={binding_offset} descriptor-offset={descriptor_offset}"
    ));
    ProbeBuffer {
        buffer,
        memory,
        allocation_size,
        binding_offset,
        descriptor_offset,
        mapped,
        canary,
    }
}

fn verify_buffer(buf: &ProbeBuffer, expected: &[u32], name: &str) {
    let first = usize::try_from((buf.binding_offset + buf.descriptor_offset) / 4)
        .unwrap_or_else(|_| die("offset overflow"));
    let words = usize::try_from(buf.allocation_size / 4).unwrap_or_else(|_| die("size overflow"));
    for i in 0..words {
        let in_payload = i >= first && i < first + expected.len();
        let wanted = if in_payload {
            expected[i - first]
        } else {
            buf.canary
        };
        let got = buf.mapped.read_u32(i);
        if got != wanted {
            let kind = if in_payload { "payload" } else { "canary" };
            die(format!(
                "{name} allocation word {i}: {got:08x} != {wanted:08x} ({kind})"
            ));
        }
    }
}

#[derive(Clone, Copy)]
struct BarrierSpec {
    src_access: VkAccessFlags,
    dst_access: VkAccessFlags,
    src_stage: VkPipelineStageFlags,
    dst_stage: VkPipelineStageFlags,
}

fn record_barrier(
    api: &DevApi,
    cmd: VkCommandBuffer,
    buf: &ProbeBuffer,
    count: u32,
    spec: BarrierSpec,
) {
    let barrier = VkBufferMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: spec.src_access,
        dstAccessMask: spec.dst_access,
        srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
        buffer: buf.buffer,
        offset: buf.descriptor_offset,
        size: u64::from(count) * 4,
    };
    let cmd_barrier = api
        .cmd_pipeline_barrier
        .expect("vkCmdPipelineBarrier loaded");
    // SAFETY: `cmd` is recording and `barrier` points to one valid barrier struct.
    unsafe {
        cmd_barrier(
            cmd,
            spec.src_stage,
            spec.dst_stage,
            0,
            0,
            ptr::null(),
            1,
            &raw const barrier,
            0,
            ptr::null(),
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "linear Vulkan compute/copy probe sequence kept together for clear resource teardown order"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        errln(format_args!("{e}"));
        std::process::exit(2);
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let mut driver: Option<String> = None;
    let mut generator_path: Option<String> = None;
    let mut transform_path: Option<String> = None;
    let mut loader = false;
    let mut allow_stock = false;
    let mut negative = false;
    let mut icd = false;
    let mut expect = ExpectDriver::NvidiaProlapse;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--loader" => loader = true,
            "--icd" => icd = true,
            "--negative" => negative = true,
            "--allow-stock-driver" => allow_stock = true,
            "--expect-driver" if i + 1 < args.len() => {
                i += 1;
                expect = ExpectDriver::parse(&args[i]).unwrap_or_else(|e| die(e));
            }
            "--driver" if i + 1 < args.len() => {
                i += 1;
                driver = Some(args[i].clone());
            }
            "--shader" if i + 1 < args.len() => {
                i += 1;
                generator_path = Some(args[i].clone());
            }
            "--transform" if i + 1 < args.len() => {
                i += 1;
                transform_path = Some(args[i].clone());
            }
            _ => die(
                "usage: PROBE --driver /absolute/library.so --shader generate.spv --transform transform.spv [--loader|--icd] [--expect-driver nvidia-prolapse|glibc-shim] [--allow-stock-driver] [--negative]",
            ),
        }
        i += 1;
    }
    let (Some(driver), Some(generator_path), Some(transform_path)) =
        (driver, generator_path, transform_path)
    else {
        die("provide an absolute --driver path plus --shader and --transform SPIR-V paths");
    };
    if !driver.starts_with('/') {
        die("provide an absolute --driver path plus --shader and --transform SPIR-V paths");
    }
    if loader && env::var_os("VK_DRIVER_FILES").is_none() {
        die("--loader requires explicit VK_DRIVER_FILES ICD manifest");
    }
    if loader && icd {
        die("select either --loader or --icd");
    }

    android_runtime_init();
    let descriptors_before = open_fd_count().unwrap_or_else(|e| die(e));
    let lib = DynLib::open(&driver).unwrap_or_else(|e| {
        errln(format_args!("dlopen: {e}"));
        std::process::exit(1);
    });
    let gipa = load_gipa(&lib, icd, false).unwrap_or_else(|e| {
        errln(format_args!("{e}"));
        std::process::exit(1);
    });
    // SAFETY: `gipa` is a valid `vkGetInstanceProcAddr` pointer from `lib`.
    let create_instance = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die(e));
    let app_name = c"Independent source-built compute probe";
    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: app_name.as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_0,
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
        unsafe { create_instance(&raw const inst_info, ptr::null(), &raw mut instance) },
        "vkCreateInstance",
    );

    // SAFETY: each symbol name matches its Vulkan core instance function signature.
    let destroy_instance =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, instance, c"vkDestroyInstance") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `vkEnumeratePhysicalDevices` matches `PFN_vkEnumeratePhysicalDevices`.
    let enum_pds_fn = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(
            gipa,
            instance,
            c"vkEnumeratePhysicalDevices",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceProperties` matches `PFN_vkGetPhysicalDeviceProperties`.
    let get_pd_props_fn = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceQueueFamilyProperties` matches its core signature.
    let get_qf_fn = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceMemoryProperties` matches its core signature.
    let get_mp_fn = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkCreateDevice` matches `PFN_vkCreateDevice`.
    let create_dev_fn =
        unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, instance, c"vkCreateDevice") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `gipa` and `instance` are valid.
    let dev_proc = unsafe { resolve_gdpa(gipa, instance) }.unwrap_or_else(|e| die(e));

    let mut pd_count = 0_u32;
    // SAFETY: count query with NULL output pointer.
    vk_check(
        unsafe { enum_pds_fn(instance, &raw mut pd_count, ptr::null_mut()) },
        "vkEnumeratePhysicalDevices",
    );
    if pd_count == 0 || pd_count > 64 {
        die("invalid physical device count");
    }
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(pd_count)];
    // SAFETY: `pds` holds `pd_count` writable slots.
    vk_check(
        unsafe { enum_pds_fn(instance, &raw mut pd_count, pds.as_mut_ptr()) },
        "vkEnumeratePhysicalDevices",
    );
    // SAFETY: `pds` belong to live `instance`.
    let (physical, properties) = unsafe { select_nvidia_pd(&pds, get_pd_props_fn) }
        .unwrap_or_else(|| die("no NVIDIA physical device (vendor 0x10de)"));
    outln(format_args!(
        "device: {} vendor={:04x} device={:04x} API={}.{}.{}",
        cbuf_to_string(&properties.deviceName),
        properties.vendorID,
        properties.deviceID,
        vk_version_major(properties.apiVersion),
        vk_version_minor(properties.apiVersion),
        vk_version_patch(properties.apiVersion),
    ));

    let mut memory_properties: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct valid when zeroed.
        unsafe { zeroed() }
    };
    // SAFETY: `physical` and `memory_properties` are valid.
    unsafe { get_mp_fn(physical, &raw mut memory_properties) };
    if memory_properties.memoryTypeCount > VK_MAX_MEMORY_TYPES {
        die("invalid memory type count");
    }

    let mut q_count = 0_u32;
    // SAFETY: count query with NULL output pointer.
    unsafe { get_qf_fn(physical, &raw mut q_count, ptr::null_mut()) };
    if q_count == 0 || q_count > 64 {
        die("invalid queue family count");
    }
    let mut queues: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct valid when zeroed.
        unsafe { zeroed() };
        usize_from_u32(q_count)
    ];
    // SAFETY: `queues` has `q_count` writable entries.
    unsafe { get_qf_fn(physical, &raw mut q_count, queues.as_mut_ptr()) };
    let family = queues
        .iter()
        .enumerate()
        .find(|(_, q)| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
        .and_then(|(idx, _)| u32::try_from(idx).ok())
        .unwrap_or_else(|| die("no compute queue family"));

    let priority = 1.0_f32;
    let queue_info = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: family,
        queueCount: 1,
        pQueuePriorities: &raw const priority,
    };
    let device_info = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const queue_info,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
        pEnabledFeatures: ptr::null(),
    };

    if negative {
        let missing_ext = c"VK_NV_native_probe_intentionally_missing_extension";
        let missing_ptr = missing_ext.as_ptr();
        let rejected_info = VkDeviceCreateInfo {
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: &raw const missing_ptr,
            ..device_info
        };
        let mut rejected: VkDevice = vk_null();
        // SAFETY: negative test passes an intentionally unknown extension name.
        let res = unsafe {
            create_dev_fn(
                physical,
                &raw const rejected_info,
                ptr::null(),
                &raw mut rejected,
            )
        };
        if res != VK_ERROR_EXTENSION_NOT_PRESENT {
            die(format!(
                "unknown device extension returned {res} instead of VK_ERROR_EXTENSION_NOT_PRESENT"
            ));
        }
        outln(format_args!(
            "negative: unknown device extension rejected with VK_ERROR_EXTENSION_NOT_PRESENT"
        ));
        // SAFETY: `vkGetPhysicalDeviceFeatures` matches `PFN_vkGetPhysicalDeviceFeatures`.
        let get_features: PFN_vkGetPhysicalDeviceFeatures =
            unsafe { try_instance_fn(gipa, instance, c"vkGetPhysicalDeviceFeatures") };
        let get_features_fn =
            get_features.unwrap_or_else(|| die("--negative requires vkGetPhysicalDeviceFeatures"));
        let mut supported: VkPhysicalDeviceFeatures = {
            // SAFETY: plain C struct of `VkBool32` fields.
            unsafe { zeroed() }
        };
        // SAFETY: `physical` and `supported` are valid.
        unsafe { get_features_fn(physical, &raw mut supported) };
        let n_bools = size_of::<VkPhysicalDeviceFeatures>() / size_of::<VkBool32>();
        let mut supported_bytes = vec![0_u8; size_of::<VkPhysicalDeviceFeatures>()];
        // SAFETY: `supported` is initialized and non-overlapping with `supported_bytes`.
        unsafe {
            ptr::copy_nonoverlapping(
                (&raw const supported).cast::<u8>(),
                supported_bytes.as_mut_ptr(),
                supported_bytes.len(),
            );
        }
        let mut unsupported_offset = None;
        for idx in 0..n_bools {
            let off = idx * size_of::<VkBool32>();
            let val = u32::from_ne_bytes([
                supported_bytes[off],
                supported_bytes[off + 1],
                supported_bytes[off + 2],
                supported_bytes[off + 3],
            ]);
            if val == VK_FALSE {
                unsupported_offset = Some(off);
                break;
            }
        }
        if let Some(off) = unsupported_offset {
            let mut requested: VkPhysicalDeviceFeatures = {
                // SAFETY: plain C struct of `VkBool32` fields.
                unsafe { zeroed() }
            };
            let enabled_bytes = VK_TRUE.to_ne_bytes();
            let req_ptr = (&raw mut requested).cast::<u8>();
            // SAFETY: `off + 4 <= size_of::<VkPhysicalDeviceFeatures>()`.
            let dst = unsafe { req_ptr.add(off) };
            // SAFETY: writing one `VkBool32` at a `VkBool32`-aligned field offset.
            unsafe { ptr::copy_nonoverlapping(enabled_bytes.as_ptr(), dst, enabled_bytes.len()) };
            let rejected_feat = VkDeviceCreateInfo {
                pEnabledFeatures: &raw const requested,
                ..device_info
            };
            let mut rej_dev: VkDevice = vk_null();
            // SAFETY: negative test requests one unsupported core feature.
            let res = unsafe {
                create_dev_fn(
                    physical,
                    &raw const rejected_feat,
                    ptr::null(),
                    &raw mut rej_dev,
                )
            };
            if res != VK_ERROR_FEATURE_NOT_PRESENT {
                die(format!(
                    "unsupported feature at offset {off} returned {res} instead of VK_ERROR_FEATURE_NOT_PRESENT"
                ));
            }
            outln(format_args!(
                "negative: unsupported core feature at byte offset {off} rejected with VK_ERROR_FEATURE_NOT_PRESENT"
            ));
        } else {
            outln(format_args!(
                "negative: all core features reported supported; unsupported-feature check not applicable"
            ));
        }
    }

    let mut device: VkDevice = vk_null();
    // SAFETY: `physical`, `device_info`, and `device` are valid.
    vk_check(
        unsafe {
            create_dev_fn(
                physical,
                &raw const device_info,
                ptr::null(),
                &raw mut device,
            )
        },
        "vkCreateDevice",
    );

    let api = DevApi {
        destroy_device: load_dev!(dev_proc, device, "vkDestroyDevice"),
        get_device_queue: load_dev!(dev_proc, device, "vkGetDeviceQueue"),
        create_buffer: load_dev!(dev_proc, device, "vkCreateBuffer"),
        destroy_buffer: load_dev!(dev_proc, device, "vkDestroyBuffer"),
        get_buffer_memory_requirements: load_dev!(
            dev_proc,
            device,
            "vkGetBufferMemoryRequirements"
        ),
        allocate_memory: load_dev!(dev_proc, device, "vkAllocateMemory"),
        free_memory: load_dev!(dev_proc, device, "vkFreeMemory"),
        bind_buffer_memory: load_dev!(dev_proc, device, "vkBindBufferMemory"),
        map_memory: load_dev!(dev_proc, device, "vkMapMemory"),
        unmap_memory: load_dev!(dev_proc, device, "vkUnmapMemory"),
        create_shader_module: load_dev!(dev_proc, device, "vkCreateShaderModule"),
        destroy_shader_module: load_dev!(dev_proc, device, "vkDestroyShaderModule"),
        create_descriptor_set_layout: load_dev!(dev_proc, device, "vkCreateDescriptorSetLayout"),
        destroy_descriptor_set_layout: load_dev!(dev_proc, device, "vkDestroyDescriptorSetLayout"),
        create_pipeline_layout: load_dev!(dev_proc, device, "vkCreatePipelineLayout"),
        destroy_pipeline_layout: load_dev!(dev_proc, device, "vkDestroyPipelineLayout"),
        create_compute_pipelines: load_dev!(dev_proc, device, "vkCreateComputePipelines"),
        destroy_pipeline: load_dev!(dev_proc, device, "vkDestroyPipeline"),
        create_descriptor_pool: load_dev!(dev_proc, device, "vkCreateDescriptorPool"),
        destroy_descriptor_pool: load_dev!(dev_proc, device, "vkDestroyDescriptorPool"),
        allocate_descriptor_sets: load_dev!(dev_proc, device, "vkAllocateDescriptorSets"),
        update_descriptor_sets: load_dev!(dev_proc, device, "vkUpdateDescriptorSets"),
        create_command_pool: load_dev!(dev_proc, device, "vkCreateCommandPool"),
        destroy_command_pool: load_dev!(dev_proc, device, "vkDestroyCommandPool"),
        allocate_command_buffers: load_dev!(dev_proc, device, "vkAllocateCommandBuffers"),
        reset_command_buffer: load_dev!(dev_proc, device, "vkResetCommandBuffer"),
        begin_command_buffer: load_dev!(dev_proc, device, "vkBeginCommandBuffer"),
        end_command_buffer: load_dev!(dev_proc, device, "vkEndCommandBuffer"),
        cmd_bind_pipeline: load_dev!(dev_proc, device, "vkCmdBindPipeline"),
        cmd_bind_descriptor_sets: load_dev!(dev_proc, device, "vkCmdBindDescriptorSets"),
        cmd_push_constants: load_dev!(dev_proc, device, "vkCmdPushConstants"),
        cmd_dispatch: load_dev!(dev_proc, device, "vkCmdDispatch"),
        cmd_pipeline_barrier: load_dev!(dev_proc, device, "vkCmdPipelineBarrier"),
        cmd_copy_buffer: load_dev!(dev_proc, device, "vkCmdCopyBuffer"),
        create_fence: load_dev!(dev_proc, device, "vkCreateFence"),
        destroy_fence: load_dev!(dev_proc, device, "vkDestroyFence"),
        get_fence_status: load_dev!(dev_proc, device, "vkGetFenceStatus"),
        wait_for_fences: load_dev!(dev_proc, device, "vkWaitForFences"),
        reset_fences: load_dev!(dev_proc, device, "vkResetFences"),
        queue_submit: load_dev!(dev_proc, device, "vkQueueSubmit"),
        queue_wait_idle: load_dev!(dev_proc, device, "vkQueueWaitIdle"),
        device_wait_idle: load_dev!(dev_proc, device, "vkDeviceWaitIdle"),
    };

    let mut queue: VkQueue = vk_null();
    // SAFETY: `device` and `family` are valid.
    unsafe { api.get_device_queue.expect("loaded")(device, family, 0, &raw mut queue) };
    if queue.is_vk_null() {
        die("vkGetDeviceQueue returned NULL");
    }

    let buffers = [
        create_buffer(&api, device, &memory_properties, &properties, 0xa55a_f00d),
        create_buffer(&api, device, &memory_properties, &properties, 0xb66b_1337),
        create_buffer(&api, device, &memory_properties, &properties, 0xc77c_9876),
    ];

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
    // SAFETY: `device`, `set_info`, and `set_layout` are valid.
    vk_check(
        unsafe {
            api.create_descriptor_set_layout.expect("loaded")(
                device,
                &raw const set_info,
                ptr::null(),
                &raw mut set_layout,
            )
        },
        "vkCreateDescriptorSetLayout",
    );

    let push_range = vk_test_sys::VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: nv_rm_core::conv::const_u32_from_usize(size_of::<Parameters>()),
    };
    let layout_info = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &raw const set_layout,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &raw const push_range,
    };
    let mut layout: VkPipelineLayout = vk_null();
    // SAFETY: `device`, `layout_info`, and `layout` are valid.
    vk_check(
        unsafe {
            api.create_pipeline_layout.expect("loaded")(
                device,
                &raw const layout_info,
                ptr::null(),
                &raw mut layout,
            )
        },
        "vkCreatePipelineLayout",
    );

    let create_sm = api.create_shader_module.expect("loaded");
    // SAFETY: `create_sm` and `device` are valid.
    let generator =
        unsafe { load_spirv_module(create_sm, device, &generator_path) }.unwrap_or_else(|e| die(e));
    // SAFETY: `create_sm` and `device` are valid.
    let transform =
        unsafe { load_spirv_module(create_sm, device, &transform_path) }.unwrap_or_else(|e| die(e));

    let entry_main = c"main";
    let make_pipeline = |shader: VkShaderModule| -> VkPipeline {
        let info = VkComputePipelineCreateInfo {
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
        let mut pipe: VkPipeline = vk_null();
        // SAFETY: `device`, `info`, and `pipe` are valid.
        vk_check(
            unsafe {
                api.create_compute_pipelines.expect("loaded")(
                    device,
                    vk_null(),
                    1,
                    &raw const info,
                    ptr::null(),
                    &raw mut pipe,
                )
            },
            "vkCreateComputePipelines",
        );
        pipe
    };
    let pipelines = [make_pipeline(generator), make_pipeline(transform)];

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
    let mut descriptor_pool: VkDescriptorPool = vk_null();
    // SAFETY: `device`, `pool_info`, and `descriptor_pool` are valid.
    vk_check(
        unsafe {
            api.create_descriptor_pool.expect("loaded")(
                device,
                &raw const pool_info,
                ptr::null(),
                &raw mut descriptor_pool,
            )
        },
        "vkCreateDescriptorPool",
    );

    let set_alloc = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: ptr::null(),
        descriptorPool: descriptor_pool,
        descriptorSetCount: 1,
        pSetLayouts: &raw const set_layout,
    };
    let mut descriptor_set: VkDescriptorSet = vk_null();
    // SAFETY: `device`, `set_alloc`, and `descriptor_set` are valid.
    vk_check(
        unsafe {
            api.allocate_descriptor_sets.expect("loaded")(
                device,
                &raw const set_alloc,
                &raw mut descriptor_set,
            )
        },
        "vkAllocateDescriptorSets",
    );

    let cmd_pool_info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: family,
    };
    let mut cmd_pool: VkCommandPool = vk_null();
    // SAFETY: `device`, `cmd_pool_info`, and `cmd_pool` are valid.
    vk_check(
        unsafe {
            api.create_command_pool.expect("loaded")(
                device,
                &raw const cmd_pool_info,
                ptr::null(),
                &raw mut cmd_pool,
            )
        },
        "vkCreateCommandPool",
    );

    let cmd_alloc = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut command: VkCommandBuffer = vk_null();
    // SAFETY: `device`, `cmd_alloc`, and `command` are valid.
    vk_check(
        unsafe {
            api.allocate_command_buffers.expect("loaded")(
                device,
                &raw const cmd_alloc,
                &raw mut command,
            )
        },
        "vkAllocateCommandBuffers",
    );

    let fence_info = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut fence: VkFence = vk_null();
    // SAFETY: `device`, `fence_info`, and `fence` are valid.
    vk_check(
        unsafe {
            api.create_fence.expect("loaded")(
                device,
                &raw const fence_info,
                ptr::null(),
                &raw mut fence,
            )
        },
        "vkCreateFence",
    );

    let counts = [1_u32, 63, 64, 65, 257, 1024];
    let mut total = 0_u32;
    for (round_idx, &count) in counts.iter().enumerate() {
        let round = u32::try_from(round_idx).expect("round count fits u32");
        let source = &buffers[round_idx % 3];
        let destination = &buffers[(round_idx + 1) % 3];
        let copy = &buffers[(round_idx + 2) % 3];
        for b in &buffers {
            b.mapped.fill_u32(b.canary);
        }
        // SAFETY: `device` and `fence` are valid.
        if unsafe { api.get_fence_status.expect("loaded")(device, fence) } != VK_NOT_READY {
            die("new/reset fence must be unsignalled");
        }
        // SAFETY: `device` and `fence` are valid.
        if unsafe { api.wait_for_fences.expect("loaded")(device, 1, &raw const fence, VK_TRUE, 0) }
            != VK_TIMEOUT
        {
            die("zero timeout on unsignalled fence must return VK_TIMEOUT");
        }

        let buf_infos = [
            VkDescriptorBufferInfo {
                buffer: source.buffer,
                offset: source.descriptor_offset,
                range: u64::from(count) * 4,
            },
            VkDescriptorBufferInfo {
                buffer: destination.buffer,
                offset: destination.descriptor_offset,
                range: u64::from(count) * 4,
            },
        ];
        let writes = [
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: descriptor_set,
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &raw const buf_infos[0],
                pTexelBufferView: ptr::null(),
            },
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: descriptor_set,
                dstBinding: 1,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &raw const buf_infos[1],
                pTexelBufferView: ptr::null(),
            },
        ];
        // SAFETY: `device` and `writes` are valid.
        unsafe {
            api.update_descriptor_sets.expect("loaded")(device, 2, writes.as_ptr(), 0, ptr::null());
        }

        let generate = Parameters {
            count,
            multiplier: 0x0001_2345_u32.wrapping_add(round.wrapping_mul(14)),
            addend: 0xfedc_ba98_u32.wrapping_add(round.wrapping_mul(331)),
            xor_mask: 0,
        };
        let modify = Parameters {
            count,
            multiplier: 97_u32.wrapping_add(round.wrapping_mul(2)),
            addend: 0x7654_3210_u32.wrapping_sub(round.wrapping_mul(277)),
            xor_mask: 0xdead_beef_u32 ^ round.wrapping_mul(123),
        };
        let mut source_expected = Vec::with_capacity(usize_from_u32(count));
        let mut result_expected = Vec::with_capacity(usize_from_u32(count));
        for idx in 0..count {
            let s = idx
                .wrapping_mul(generate.multiplier)
                .wrapping_add(generate.addend);
            let r = (s ^ modify.xor_mask)
                .wrapping_add(idx.wrapping_mul(modify.multiplier))
                .wrapping_add(modify.addend);
            source_expected.push(s);
            result_expected.push(r);
        }

        // SAFETY: `command` is valid and idle.
        vk_check(
            unsafe { api.reset_command_buffer.expect("loaded")(command, 0) },
            "vkResetCommandBuffer",
        );
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `command` and `begin` are valid.
        vk_check(
            unsafe { api.begin_command_buffer.expect("loaded")(command, &raw const begin) },
            "vkBeginCommandBuffer",
        );
        // SAFETY: `command`, `layout`, and `descriptor_set` are valid.
        unsafe {
            api.cmd_bind_descriptor_sets.expect("loaded")(
                command,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &raw const descriptor_set,
                0,
                ptr::null(),
            );
        }
        // SAFETY: `command` and `pipelines[0]` are valid.
        unsafe {
            api.cmd_bind_pipeline.expect("loaded")(
                command,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipelines[0],
            );
        }
        // SAFETY: `generate` matches push constant range size.
        unsafe {
            api.cmd_push_constants.expect("loaded")(
                command,
                layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                nv_rm_core::conv::const_u32_from_usize(size_of::<Parameters>()),
                (&raw const generate).cast::<c_void>(),
            );
        }
        let groups = count.div_ceil(64);
        // SAFETY: compute pipeline and descriptor set are bound.
        unsafe { api.cmd_dispatch.expect("loaded")(command, groups, 1, 1) };
        record_barrier(
            &api,
            command,
            source,
            count,
            BarrierSpec {
                src_access: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access: VK_ACCESS_SHADER_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            },
        );
        // SAFETY: `command` and `pipelines[1]` are valid.
        unsafe {
            api.cmd_bind_pipeline.expect("loaded")(
                command,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipelines[1],
            );
        }
        // SAFETY: `modify` matches push constant range size.
        unsafe {
            api.cmd_push_constants.expect("loaded")(
                command,
                layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                nv_rm_core::conv::const_u32_from_usize(size_of::<Parameters>()),
                (&raw const modify).cast::<c_void>(),
            );
        }
        // SAFETY: compute pipeline and descriptor set are bound.
        unsafe { api.cmd_dispatch.expect("loaded")(command, groups, 1, 1) };
        record_barrier(
            &api,
            command,
            destination,
            count,
            BarrierSpec {
                src_access: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access: VK_ACCESS_TRANSFER_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
            },
        );
        let region = VkBufferCopy {
            srcOffset: destination.descriptor_offset,
            dstOffset: copy.descriptor_offset,
            size: u64::from(count) * 4,
        };
        // SAFETY: `command`, buffers, and `region` are valid.
        unsafe {
            api.cmd_copy_buffer.expect("loaded")(
                command,
                destination.buffer,
                copy.buffer,
                1,
                &raw const region,
            );
        }
        record_barrier(
            &api,
            command,
            source,
            count,
            BarrierSpec {
                src_access: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access: VK_ACCESS_HOST_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage: VK_PIPELINE_STAGE_HOST_BIT,
            },
        );
        record_barrier(
            &api,
            command,
            destination,
            count,
            BarrierSpec {
                src_access: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access: VK_ACCESS_HOST_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage: VK_PIPELINE_STAGE_HOST_BIT,
            },
        );
        record_barrier(
            &api,
            command,
            copy,
            count,
            BarrierSpec {
                src_access: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access: VK_ACCESS_HOST_READ_BIT,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_HOST_BIT,
            },
        );
        // SAFETY: `command` is recording.
        vk_check(
            unsafe { api.end_command_buffer.expect("loaded")(command) },
            "vkEndCommandBuffer",
        );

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
        // SAFETY: `queue`, `submit`, and `fence` are valid.
        vk_check(
            unsafe { api.queue_submit.expect("loaded")(queue, 1, &raw const submit, fence) },
            "vkQueueSubmit",
        );
        // SAFETY: bounded 10 s fence wait.
        vk_check(
            unsafe {
                api.wait_for_fences.expect("loaded")(
                    device,
                    1,
                    &raw const fence,
                    VK_TRUE,
                    10_000_000_000,
                )
            },
            "vkWaitForFences",
        );
        // SAFETY: `device` and `fence` are valid.
        vk_check(
            unsafe { api.get_fence_status.expect("loaded")(device, fence) },
            "vkGetFenceStatus",
        );
        verify_buffer(source, &source_expected, "generator");
        verify_buffer(destination, &result_expected, "transform");
        verify_buffer(copy, &result_expected, "GPU copy");
        // SAFETY: `fence` is signalled and no submission uses it.
        vk_check(
            unsafe { api.reset_fences.expect("loaded")(device, 1, &raw const fence) },
            "vkResetFences",
        );
        outln(format_args!(
            "round {}: count={count} groups={groups} generate/transform/copy correct; guards intact; fence reset",
            round + 1
        ));
        total += count;
    }

    // SAFETY: `device` and `fence` are valid.
    let final_status = unsafe { api.get_fence_status.expect("loaded")(device, fence) };
    // SAFETY: `device` and `fence` are valid.
    let final_wait =
        unsafe { api.wait_for_fences.expect("loaded")(device, 1, &raw const fence, VK_TRUE, 0) };
    if final_status != VK_NOT_READY || final_wait != VK_TIMEOUT {
        die("final fence reset failed");
    }
    // SAFETY: `queue` is valid.
    vk_check(
        unsafe { api.queue_wait_idle.expect("loaded")(queue) },
        "vkQueueWaitIdle",
    );
    // SAFETY: `device` is valid.
    vk_check(
        unsafe { api.device_wait_idle.expect("loaded")(device) },
        "vkDeviceWaitIdle",
    );

    if !allow_stock && let Err(why) = expect.check_proc_maps() {
        errln(format_args!("{}", why.trim_end()));
        std::process::exit(1);
    }
    if print_runtime_maps().is_err() {
        die("cannot inspect runtime library mappings");
    }

    // Teardown in strict reverse dependency order.
    // SAFETY: device is idle and all handles belong to `device`.
    unsafe { api.destroy_fence.expect("loaded")(device, fence, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { api.destroy_command_pool.expect("loaded")(device, cmd_pool, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { api.destroy_descriptor_pool.expect("loaded")(device, descriptor_pool, ptr::null()) };
    for p in pipelines {
        // SAFETY: device is idle.
        unsafe { api.destroy_pipeline.expect("loaded")(device, p, ptr::null()) };
    }
    // SAFETY: device is idle.
    unsafe { api.destroy_shader_module.expect("loaded")(device, generator, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { api.destroy_shader_module.expect("loaded")(device, transform, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { api.destroy_pipeline_layout.expect("loaded")(device, layout, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { api.destroy_descriptor_set_layout.expect("loaded")(device, set_layout, ptr::null()) };
    for b in &buffers {
        // SAFETY: `b.memory` is currently mapped.
        unsafe { api.unmap_memory.expect("loaded")(device, b.memory) };
        // SAFETY: device is idle.
        unsafe { api.destroy_buffer.expect("loaded")(device, b.buffer, ptr::null()) };
        // SAFETY: `b.buffer` is destroyed and `b.memory` is unmapped.
        unsafe { api.free_memory.expect("loaded")(device, b.memory, ptr::null()) };
    }
    // SAFETY: all child device objects have been destroyed.
    unsafe { api.destroy_device.expect("loaded")(device, ptr::null()) };
    // SAFETY: device has been destroyed.
    unsafe { destroy_instance(instance, ptr::null()) };
    android_logger_close();
    lib.close().unwrap_or_else(|_| die("dlclose failed"));

    let descriptors_after = open_fd_count().unwrap_or_else(|e| die(e));
    outln(format_args!(
        "file descriptors before/after: {descriptors_before}/{descriptors_after}"
    ));
    if descriptors_after != descriptors_before {
        dump_fds();
    }
    if !expect.fds_checked() && !allow_stock {
        outln(format_args!(
            "file descriptors held by the driver, which stays loaded (glibc-shim): listed above"
        ));
    } else if descriptors_after != descriptors_before {
        die("file descriptor count changed after full Vulkan resource cleanup");
    }
    outln(format_args!(
        "PASS: Vulkan compute subset, two shaders, six sizes, {} output words checked across three buffers; not Vulkan conformance",
        total * 3
    ));
}
