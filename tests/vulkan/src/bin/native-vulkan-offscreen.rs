// SPDX-License-Identifier: MIT
//! Independent Vulkan graphics probe: fullscreen triangle -> optimal tiled RGBA8 image ->
//! GPU image-to-buffer copy -> pixel and readback-guard verification.
//!
//! Usage:
//! `native-vulkan-offscreen ICD.so offscreen.vert.spv offscreen.frag.spv`
//! `[--stock-control | --expect-driver nvidia-prolapse|glibc-shim]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::ptr;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::identity::ExpectDriver;
use vk_probes::io_util::{cbuf_to_string, die, errln, outln};
use vk_probes::sys::{
    android_logger_close, android_runtime_init, disable_mesa_shader_cache, open_fd_count,
};
use vk_probes::vk::{
    MappedMem, device_pfn, find_memory_type, instance_pfn, load_gipa, load_spirv_module,
    resolve_create_instance, resolve_gdpa, select_nvidia_pd, vk_check, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkBindImageMemory, PFN_vkCmdBeginRenderPass, PFN_vkCmdBindPipeline,
    PFN_vkCmdCopyImageToBuffer, PFN_vkCmdDraw, PFN_vkCmdEndRenderPass, PFN_vkCmdPipelineBarrier,
    PFN_vkCmdPushConstants, PFN_vkCreateBuffer, PFN_vkCreateCommandPool, PFN_vkCreateDevice,
    PFN_vkCreateFence, PFN_vkCreateFramebuffer, PFN_vkCreateGraphicsPipelines, PFN_vkCreateImage,
    PFN_vkCreateImageView, PFN_vkCreatePipelineLayout, PFN_vkCreateRenderPass,
    PFN_vkCreateShaderModule, PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDevice,
    PFN_vkDestroyFence, PFN_vkDestroyFramebuffer, PFN_vkDestroyImage, PFN_vkDestroyImageView,
    PFN_vkDestroyInstance, PFN_vkDestroyPipeline, PFN_vkDestroyPipelineLayout,
    PFN_vkDestroyRenderPass, PFN_vkDestroyShaderModule, PFN_vkDeviceWaitIdle,
    PFN_vkEndCommandBuffer, PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetBufferMemoryRequirements, PFN_vkGetDeviceQueue, PFN_vkGetImageMemoryRequirements,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueSubmit,
    PFN_vkResetCommandBuffer, PFN_vkResetFences, PFN_vkUnmapMemory, PFN_vkWaitForFences,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
    VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COLOR_COMPONENT_A_BIT, VK_COLOR_COMPONENT_B_BIT,
    VK_COLOR_COMPONENT_G_BIT, VK_COLOR_COMPONENT_R_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_CULL_MODE_NONE, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_GRAPHICS_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUBPASS_CONTENTS_INLINE, VK_SUBPASS_EXTERNAL,
    VK_TEST_SYS_VK_API_VERSION_1_0, VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TRUE, VK_WHOLE_SIZE,
    VkApplicationInfo, VkAttachmentDescription, VkAttachmentReference, VkBuffer,
    VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier, VkClearColorValue, VkClearValue,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool,
    VkCommandPoolCreateInfo, VkComponentMapping, VkDevice, VkDeviceCreateInfo, VkDeviceMemory,
    VkDeviceQueueCreateInfo, VkExtent2D, VkExtent3D, VkFence, VkFenceCreateInfo, VkFramebuffer,
    VkFramebufferCreateInfo, VkGraphicsPipelineCreateInfo, VkImage, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateInfo,
    VkMemoryPropertyFlags, VkMemoryRequirements, VkOffset2D, VkOffset3D, VkPhysicalDevice,
    VkPhysicalDeviceMemoryProperties, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkPushConstantRange,
    VkQueue, VkQueueFamilyProperties, VkRect2D, VkRenderPass, VkRenderPassBeginInfo,
    VkRenderPassCreateInfo, VkSubmitInfo, VkSubpassDependency, VkSubpassDescription, VkViewport,
};

const WIDTH: u32 = 37;
const HEIGHT: u32 = 19;
const PIXELS: u32 = WIDTH * HEIGHT;
const GUARD: usize = 64;
const PAYLOAD: usize = 37 * 19 * 4;
const BUFFER_SIZE: usize = PAYLOAD + 2 * GUARD;

macro_rules! load_dev {
    ($gdpa:expr, $dev:expr, $ty:ty, $name:literal) => {{
        let c = CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
            .expect("static CStr literal");
        // SAFETY: `$ty` matches `$name`'s Vulkan core device function pointer signature.
        unsafe { device_pfn::<$ty>($gdpa, $dev, c) }.unwrap_or_else(|e| die(e))
    }};
}

#[derive(Clone, Copy)]
enum OffscreenMode {
    Full,
    Clear,
    NoClear,
    Empty,
    Copy,
}

impl OffscreenMode {
    const fn do_clear(self) -> bool {
        matches!(self, Self::Full | Self::Clear)
    }

    const fn do_draw(self) -> bool {
        matches!(self, Self::Full | Self::NoClear)
    }

    const fn do_pass(self) -> bool {
        matches!(self, Self::Full | Self::Clear | Self::NoClear)
    }

    const fn do_copy_only(self) -> bool {
        matches!(self, Self::Copy)
    }
}

fn parse_mode(mode: &str) -> OffscreenMode {
    match mode {
        "full" => OffscreenMode::Full,
        "clear" => OffscreenMode::Clear,
        "noclear" => OffscreenMode::NoClear,
        "empty" => OffscreenMode::Empty,
        "copy" => OffscreenMode::Copy,
        _ => die("unknown NVP_OFFSCREEN_MODE (full|clear|noclear|empty|copy)"),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "linear graphics render-pass + readback probe kept together for clear teardown order"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        errln(format_args!("{e}"));
        std::process::exit(2);
    }
    let args: Vec<String> = env::args().collect();
    let stock_control = args.len() == 5 && args[4] == "--stock-control";
    let expect_given = args.len() == 6 && args[4] == "--expect-driver";
    let expect = if expect_given {
        match ExpectDriver::parse(&args[5]) {
            Ok(e) => e,
            Err(msg) => {
                errln(format_args!("{msg}"));
                std::process::exit(2);
            }
        }
    } else {
        ExpectDriver::NvidiaProlapse
    };
    if args.len() != 4 && !stock_control && !expect_given {
        errln(format_args!(
            "usage: {} ICD.so offscreen.vert.spv offscreen.frag.spv [--stock-control | --expect-driver nvidia-prolapse|glibc-shim]",
            args[0]
        ));
        std::process::exit(2);
    }

    android_runtime_init();
    let mode_env = env::var("NVP_OFFSCREEN_MODE").ok();
    let mode_str = mode_env
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("full");
    let flags = parse_mode(mode_str);
    if mode_env.is_some() {
        outln(format_args!("mode: {mode_str}"));
    }

    let before = open_fd_count().unwrap_or_else(|e| die(e));
    let lib = DynLib::open(&args[1]).unwrap_or_else(|e| die(e));
    let gipa =
        load_gipa(&lib, true, true).unwrap_or_else(|_| die("vk_icdGetInstanceProcAddr missing"));
    // SAFETY: `gipa` is valid.
    let create_instance = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die(e));
    let app_name = c"source-native offscreen probe";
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

    // SAFETY: standard core Vulkan instance functions.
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
    let get_pd_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceProperties",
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
    // SAFETY: `vkGetPhysicalDeviceQueueFamilyProperties`.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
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
    if pd_count == 0 {
        die("no Vulkan GPU");
    }
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(pd_count)];
    // SAFETY: `pds` has `pd_count` entries.
    vk_check(
        unsafe { enum_pds(instance, &raw mut pd_count, pds.as_mut_ptr()) },
        "vkEnumeratePhysicalDevices",
    );
    // SAFETY: `pds` belong to `instance`.
    let (selected, props) = unsafe { select_nvidia_pd(&pds, get_pd_props) }
        .unwrap_or_else(|| die("no NVIDIA-vendor device"));
    outln(format_args!(
        "GPU: {} vendor={:04x} device={:04x}",
        cbuf_to_string(&props.deviceName),
        props.vendorID,
        props.deviceID
    ));

    let mut mp: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `selected` and `mp` are valid.
    unsafe { get_mp(selected, &raw mut mp) };

    let mut q_count = 0_u32;
    // SAFETY: count query.
    unsafe { get_qf(selected, &raw mut q_count, ptr::null_mut()) };
    let mut queues: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(q_count)
    ];
    // SAFETY: `queues` holds `q_count` entries.
    unsafe { get_qf(selected, &raw mut q_count, queues.as_mut_ptr()) };
    let family = queues
        .iter()
        .enumerate()
        .find(|(_, q)| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .and_then(|(i, _)| u32::try_from(i).ok())
        .unwrap_or_else(|| die("no graphics queue"));

    let prio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: family,
        queueCount: 1,
        pQueuePriorities: &raw const prio,
    };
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
        pEnabledFeatures: ptr::null(),
    };
    let mut device: VkDevice = vk_null();
    // SAFETY: `selected`, `dci`, and `device` are valid.
    vk_check(
        unsafe { create_dev(selected, &raw const dci, ptr::null(), &raw mut device) },
        "vkCreateDevice",
    );

    let destroy_device = load_dev!(dev_proc, device, PFN_vkDestroyDevice, "vkDestroyDevice");
    let get_queue = load_dev!(dev_proc, device, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
    let create_image = load_dev!(dev_proc, device, PFN_vkCreateImage, "vkCreateImage");
    let destroy_image = load_dev!(dev_proc, device, PFN_vkDestroyImage, "vkDestroyImage");
    let get_img_req = load_dev!(
        dev_proc,
        device,
        PFN_vkGetImageMemoryRequirements,
        "vkGetImageMemoryRequirements"
    );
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
    let bind_img = load_dev!(dev_proc, device, PFN_vkBindImageMemory, "vkBindImageMemory");
    let bind_buf = load_dev!(
        dev_proc,
        device,
        PFN_vkBindBufferMemory,
        "vkBindBufferMemory"
    );
    let map_mem = load_dev!(dev_proc, device, PFN_vkMapMemory, "vkMapMemory");
    let unmap_mem = load_dev!(dev_proc, device, PFN_vkUnmapMemory, "vkUnmapMemory");
    let create_view = load_dev!(dev_proc, device, PFN_vkCreateImageView, "vkCreateImageView");
    let destroy_view = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyImageView,
        "vkDestroyImageView"
    );
    let create_rp = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateRenderPass,
        "vkCreateRenderPass"
    );
    let destroy_rp = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyRenderPass,
        "vkDestroyRenderPass"
    );
    let create_fb = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateFramebuffer,
        "vkCreateFramebuffer"
    );
    let destroy_fb = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroyFramebuffer,
        "vkDestroyFramebuffer"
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
    let create_gfx_pipe = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateGraphicsPipelines,
        "vkCreateGraphicsPipelines"
    );
    let destroy_pipe = load_dev!(dev_proc, device, PFN_vkDestroyPipeline, "vkDestroyPipeline");
    let create_pool = load_dev!(
        dev_proc,
        device,
        PFN_vkCreateCommandPool,
        "vkCreateCommandPool"
    );
    let destroy_pool = load_dev!(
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
    let cmd_begin_rp = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdBeginRenderPass,
        "vkCmdBeginRenderPass"
    );
    let cmd_end_rp = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdEndRenderPass,
        "vkCmdEndRenderPass"
    );
    let cmd_bind_pipe = load_dev!(dev_proc, device, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
    let cmd_push = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdPushConstants,
        "vkCmdPushConstants"
    );
    let cmd_draw = load_dev!(dev_proc, device, PFN_vkCmdDraw, "vkCmdDraw");
    let cmd_copy_i2b = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdCopyImageToBuffer,
        "vkCmdCopyImageToBuffer"
    );
    let cmd_barrier = load_dev!(
        dev_proc,
        device,
        PFN_vkCmdPipelineBarrier,
        "vkCmdPipelineBarrier"
    );
    let create_fence = load_dev!(dev_proc, device, PFN_vkCreateFence, "vkCreateFence");
    let destroy_fence = load_dev!(dev_proc, device, PFN_vkDestroyFence, "vkDestroyFence");
    let reset_fences = load_dev!(dev_proc, device, PFN_vkResetFences, "vkResetFences");
    let wait_fences = load_dev!(dev_proc, device, PFN_vkWaitForFences, "vkWaitForFences");
    let queue_submit = load_dev!(dev_proc, device, PFN_vkQueueSubmit, "vkQueueSubmit");
    let device_wait_idle = load_dev!(dev_proc, device, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");

    let mut queue: VkQueue = vk_null();
    // SAFETY: `device` and `family` are valid.
    unsafe { get_queue(device, family, 0, &raw mut queue) };

    let alloc_for =
        |req: VkMemoryRequirements, prop_flags: VkMemoryPropertyFlags| -> VkDeviceMemory {
            let idx = find_memory_type(&mp, req.memoryTypeBits, prop_flags, 0)
                .unwrap_or_else(|| die("required Vulkan memory type unavailable"));
            let info = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: ptr::null(),
                allocationSize: req.size,
                memoryTypeIndex: idx,
            };
            let mut mem: VkDeviceMemory = vk_null();
            // SAFETY: `device`, `info`, and `mem` are valid.
            vk_check(
                unsafe { alloc_mem(device, &raw const info, ptr::null(), &raw mut mem) },
                "vkAllocateMemory",
            );
            mem
        };

    let image_info = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: WIDTH,
            height: HEIGHT,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut image: VkImage = vk_null();
    // SAFETY: `device`, `image_info`, and `image` are valid.
    vk_check(
        unsafe { create_image(device, &raw const image_info, ptr::null(), &raw mut image) },
        "vkCreateImage",
    );
    let mut img_req: VkMemoryRequirements = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `device`, `image`, and `img_req` are valid.
    unsafe { get_img_req(device, image, &raw mut img_req) };
    let image_memory = alloc_for(img_req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // SAFETY: `image` and `image_memory` are valid.
    vk_check(
        unsafe { bind_img(device, image, image_memory, 0) },
        "vkBindImageMemory",
    );

    let buffer_info = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size: nv_rm_core::conv::u64_from_usize(BUFFER_SIZE),
        usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: VkBuffer = vk_null();
    // SAFETY: `device`, `buffer_info`, and `buffer` are valid.
    vk_check(
        unsafe { create_buf(device, &raw const buffer_info, ptr::null(), &raw mut buffer) },
        "vkCreateBuffer",
    );
    let mut buf_req: VkMemoryRequirements = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `device`, `buffer`, and `buf_req` are valid.
    unsafe { get_buf_req(device, buffer, &raw mut buf_req) };
    let buffer_memory = alloc_for(
        buf_req,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    );
    // SAFETY: `buffer` and `buffer_memory` are valid.
    vk_check(
        unsafe { bind_buf(device, buffer, buffer_memory, 0) },
        "vkBindBufferMemory",
    );
    let mut raw_mapped: *mut c_void = ptr::null_mut();
    // SAFETY: `buffer_memory` is host-visible and at least `BUFFER_SIZE` bytes.
    vk_check(
        unsafe {
            map_mem(
                device,
                buffer_memory,
                0,
                nv_rm_core::conv::u64_from_usize(BUFFER_SIZE),
                0,
                &raw mut raw_mapped,
            )
        },
        "vkMapMemory",
    );
    // SAFETY: `vkMapMemory` succeeded for `BUFFER_SIZE` bytes.
    let mapped = unsafe { MappedMem::new(raw_mapped, BUFFER_SIZE) }.unwrap_or_else(|e| die(e));

    let view_info = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        image,
        viewType: VK_IMAGE_VIEW_TYPE_2D,
        format: image_info.format,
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
    // SAFETY: `device`, `view_info`, and `view` are valid.
    vk_check(
        unsafe { create_view(device, &raw const view_info, ptr::null(), &raw mut view) },
        "vkCreateImageView",
    );

    let attachment = VkAttachmentDescription {
        flags: 0,
        format: image_info.format,
        samples: VK_SAMPLE_COUNT_1_BIT,
        loadOp: if flags.do_clear() {
            VK_ATTACHMENT_LOAD_OP_CLEAR
        } else {
            VK_ATTACHMENT_LOAD_OP_DONT_CARE
        },
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        finalLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    let reference = VkAttachmentReference {
        attachment: 0,
        layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    let subpass = VkSubpassDescription {
        flags: 0,
        pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
        inputAttachmentCount: 0,
        pInputAttachments: ptr::null(),
        colorAttachmentCount: 1,
        pColorAttachments: &raw const reference,
        pResolveAttachments: ptr::null(),
        pDepthStencilAttachment: ptr::null(),
        preserveAttachmentCount: 0,
        pPreserveAttachments: ptr::null(),
    };
    let dependencies = [
        VkSubpassDependency {
            srcSubpass: VK_SUBPASS_EXTERNAL.cast_unsigned(),
            dstSubpass: 0,
            srcStageMask: VK_PIPELINE_STAGE_TRANSFER_BIT,
            dstStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            srcAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
            dstAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dependencyFlags: 0,
        },
        VkSubpassDependency {
            srcSubpass: 0,
            dstSubpass: VK_SUBPASS_EXTERNAL.cast_unsigned(),
            srcStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            dstStageMask: VK_PIPELINE_STAGE_TRANSFER_BIT,
            srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
            dependencyFlags: 0,
        },
    ];
    let pass_info = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        attachmentCount: 1,
        pAttachments: &raw const attachment,
        subpassCount: 1,
        pSubpasses: &raw const subpass,
        dependencyCount: 2,
        pDependencies: dependencies.as_ptr(),
    };
    let mut pass: VkRenderPass = vk_null();
    // SAFETY: `device`, `pass_info`, and `pass` are valid.
    vk_check(
        unsafe { create_rp(device, &raw const pass_info, ptr::null(), &raw mut pass) },
        "vkCreateRenderPass",
    );

    let fb_info = VkFramebufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        renderPass: pass,
        attachmentCount: 1,
        pAttachments: &raw const view,
        width: WIDTH,
        height: HEIGHT,
        layers: 1,
    };
    let mut framebuffer: VkFramebuffer = vk_null();
    // SAFETY: `device`, `fb_info`, and `framebuffer` are valid.
    vk_check(
        unsafe {
            create_fb(
                device,
                &raw const fb_info,
                ptr::null(),
                &raw mut framebuffer,
            )
        },
        "vkCreateFramebuffer",
    );

    let create_sm_fn = create_sm;
    // SAFETY: `create_sm_fn` and `device` are valid.
    let vertex =
        unsafe { load_spirv_module(create_sm_fn, device, &args[2]) }.unwrap_or_else(|e| die(e));
    // SAFETY: `create_sm_fn` and `device` are valid.
    let fragment =
        unsafe { load_spirv_module(create_sm_fn, device, &args[3]) }.unwrap_or_else(|e| die(e));

    let push = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
        offset: 0,
        size: 4,
    };
    let layout_info = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        setLayoutCount: 0,
        pSetLayouts: ptr::null(),
        pushConstantRangeCount: 1,
        pPushConstantRanges: &raw const push,
    };
    let mut layout: VkPipelineLayout = vk_null();
    // SAFETY: `device`, `layout_info`, and `layout` are valid.
    vk_check(
        unsafe { create_pl(device, &raw const layout_info, ptr::null(), &raw mut layout) },
        "vkCreatePipelineLayout",
    );

    let entry_main = c"main";
    let stages = [
        VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: vertex,
            pName: entry_main.as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
            module: fragment,
            pName: entry_main.as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
    ];
    let vertex_input = VkPipelineVertexInputStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        vertexBindingDescriptionCount: 0,
        pVertexBindingDescriptions: ptr::null(),
        vertexAttributeDescriptionCount: 0,
        pVertexAttributeDescriptions: ptr::null(),
    };
    let assembly = VkPipelineInputAssemblyStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        primitiveRestartEnable: 0,
    };
    let viewport = VkViewport {
        x: 0.0,
        y: 0.0,
        width: 37.0_f32,
        height: 19.0_f32,
        minDepth: 0.0,
        maxDepth: 1.0,
    };
    let scissor = VkRect2D {
        offset: VkOffset2D { x: 0, y: 0 },
        extent: VkExtent2D {
            width: WIDTH,
            height: HEIGHT,
        },
    };
    let viewport_info = VkPipelineViewportStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        viewportCount: 1,
        pViewports: &raw const viewport,
        scissorCount: 1,
        pScissors: &raw const scissor,
    };
    let raster = VkPipelineRasterizationStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        depthClampEnable: 0,
        rasterizerDiscardEnable: 0,
        polygonMode: VK_POLYGON_MODE_FILL,
        cullMode: VK_CULL_MODE_NONE,
        frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE,
        depthBiasEnable: 0,
        depthBiasConstantFactor: 0.0,
        depthBiasClamp: 0.0,
        depthBiasSlopeFactor: 0.0,
        lineWidth: 1.0,
    };
    let multisample = VkPipelineMultisampleStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        rasterizationSamples: VK_SAMPLE_COUNT_1_BIT,
        sampleShadingEnable: 0,
        minSampleShading: 0.0,
        pSampleMask: ptr::null(),
        alphaToCoverageEnable: 0,
        alphaToOneEnable: 0,
    };
    let blend_attachment = VkPipelineColorBlendAttachmentState {
        blendEnable: 0,
        srcColorBlendFactor: 0,
        dstColorBlendFactor: 0,
        colorBlendOp: 0,
        srcAlphaBlendFactor: 0,
        dstAlphaBlendFactor: 0,
        alphaBlendOp: 0,
        colorWriteMask: VK_COLOR_COMPONENT_R_BIT
            | VK_COLOR_COMPONENT_G_BIT
            | VK_COLOR_COMPONENT_B_BIT
            | VK_COLOR_COMPONENT_A_BIT,
    };
    let blend = VkPipelineColorBlendStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        logicOpEnable: 0,
        logicOp: 0,
        attachmentCount: 1,
        pAttachments: &raw const blend_attachment,
        blendConstants: [0.0; 4],
    };
    let pipeline_info = VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stageCount: 2,
        pStages: stages.as_ptr(),
        pVertexInputState: &raw const vertex_input,
        pInputAssemblyState: &raw const assembly,
        pTessellationState: ptr::null(),
        pViewportState: &raw const viewport_info,
        pRasterizationState: &raw const raster,
        pMultisampleState: &raw const multisample,
        pDepthStencilState: ptr::null(),
        pColorBlendState: &raw const blend,
        pDynamicState: ptr::null(),
        layout,
        renderPass: pass,
        subpass: 0,
        basePipelineHandle: vk_null(),
        basePipelineIndex: 0,
    };
    let mut pipeline: VkPipeline = vk_null();
    // SAFETY: `device`, `pipeline_info`, and `pipeline` are valid.
    vk_check(
        unsafe {
            create_gfx_pipe(
                device,
                vk_null(),
                1,
                &raw const pipeline_info,
                ptr::null(),
                &raw mut pipeline,
            )
        },
        "vkCreateGraphicsPipelines",
    );

    let pool_info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: family,
    };
    let mut pool: VkCommandPool = vk_null();
    // SAFETY: `device`, `pool_info`, and `pool` are valid.
    vk_check(
        unsafe { create_pool(device, &raw const pool_info, ptr::null(), &raw mut pool) },
        "vkCreateCommandPool",
    );
    let cb_alloc = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: ptr::null(),
        commandPool: pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut command: VkCommandBuffer = vk_null();
    // SAFETY: `device`, `cb_alloc`, and `command` are valid.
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
    // SAFETY: `device`, `fence_info`, and `fence` are valid.
    vk_check(
        unsafe { create_fence(device, &raw const fence_info, ptr::null(), &raw mut fence) },
        "vkCreateFence",
    );

    for phase in 0_u32..3 {
        mapped.fill_u8(0xcd);
        // SAFETY: `command` is idle.
        vk_check(unsafe { reset_cb(command, 0) }, "vkResetCommandBuffer");
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: 0,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `command` and `begin` are valid.
        vk_check(
            unsafe { begin_cb(command, &raw const begin) },
            "vkBeginCommandBuffer",
        );
        let clear = VkClearValue {
            color: VkClearColorValue {
                float32: [0.0, 0.0, 1.0, 0.0],
            },
        };
        let render = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: ptr::null(),
            renderPass: pass,
            framebuffer,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D {
                    width: WIDTH,
                    height: HEIGHT,
                },
            },
            clearValueCount: 1,
            pClearValues: &raw const clear,
        };
        let copy = VkBufferImageCopy {
            bufferOffset: nv_rm_core::conv::u64_from_usize(GUARD),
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
                width: WIDTH,
                height: HEIGHT,
                depth: 1,
            },
        };
        if flags.do_copy_only() {
            let to_src = VkImageMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                pNext: ptr::null(),
                srcAccessMask: 0,
                dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
                oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                newLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                image,
                subresourceRange: VkImageSubresourceRange {
                    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                    baseMipLevel: 0,
                    levelCount: 1,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
            };
            // SAFETY: `command` is recording and `to_src` is valid.
            unsafe {
                cmd_barrier(
                    command,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &raw const to_src,
                );
            }
            // SAFETY: `command`, `image`, `buffer`, and `copy` are valid.
            unsafe {
                cmd_copy_i2b(
                    command,
                    image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    buffer,
                    1,
                    &raw const copy,
                );
            }
        }
        if flags.do_pass() {
            // SAFETY: `command` is recording and `render` is valid.
            unsafe {
                cmd_begin_rp(command, &raw const render, VK_SUBPASS_CONTENTS_INLINE);
            }
            if flags.do_draw() {
                // SAFETY: inside render pass.
                unsafe {
                    cmd_bind_pipe(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                }
                // SAFETY: `phase` matches 4-byte fragment push constant range.
                unsafe {
                    cmd_push(
                        command,
                        layout,
                        VK_SHADER_STAGE_FRAGMENT_BIT,
                        0,
                        4,
                        (&raw const phase).cast::<c_void>(),
                    );
                }
                // SAFETY: graphics pipeline is bound inside active render pass.
                unsafe { cmd_draw(command, 3, 1, 0, 0) };
            }
            // SAFETY: closes active render pass.
            unsafe { cmd_end_rp(command) };
            // SAFETY: `image` transitioned to `TRANSFER_SRC_OPTIMAL` by render pass `finalLayout`.
            unsafe {
                cmd_copy_i2b(
                    command,
                    image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    buffer,
                    1,
                    &raw const copy,
                );
            }
            let barrier = VkBufferMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                pNext: ptr::null(),
                srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask: VK_ACCESS_HOST_READ_BIT,
                srcQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                buffer,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            // SAFETY: `command` is recording and `barrier` is valid.
            unsafe {
                cmd_barrier(
                    command,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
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
        // SAFETY: `command` is recording.
        vk_check(unsafe { end_cb(command) }, "vkEndCommandBuffer");
        // SAFETY: `fence` is not in use.
        vk_check(
            unsafe { reset_fences(device, 1, &raw const fence) },
            "vkResetFences",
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
            unsafe { queue_submit(queue, 1, &raw const submit, fence) },
            "vkQueueSubmit",
        );
        // SAFETY: bounded 10 s wait.
        vk_check(
            unsafe { wait_fences(device, 1, &raw const fence, VK_TRUE, 10_000_000_000) },
            "vkWaitForFences",
        );
        if flags.do_copy_only() {
            for idx in 0..GUARD {
                if mapped.read_u8(idx) != 0xcd || mapped.read_u8(GUARD + PAYLOAD + idx) != 0xcd {
                    die("readback guard modified");
                }
            }
            outln(format_args!("phase {phase}: copy-only submit completed"));
            continue;
        }
        if !flags.do_pass() {
            outln(format_args!("phase {phase}: empty submit completed"));
            continue;
        }
        for idx in 0..GUARD {
            if mapped.read_u8(idx) != 0xcd || mapped.read_u8(GUARD + PAYLOAD + idx) != 0xcd {
                die("readback guard modified");
            }
        }
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let expected = if flags.do_draw() {
                    [
                        if ((x + phase) & 1) != 0 { 255 } else { 0 },
                        if ((y + phase) & 1) != 0 { 255 } else { 0 },
                        64,
                        255,
                    ]
                } else {
                    [0, 0, 255, 0]
                };
                let off = GUARD + usize_from_u32((y * WIDTH + x) * 4);
                let mut actual = [0_u8; 4];
                mapped.read_bytes(off, &mut actual);
                if actual != expected {
                    errln(format_args!(
                        "pixel({x},{y}) phase{phase} got {},{},{},{} expected {},{},{},{}",
                        actual[0],
                        actual[1],
                        actual[2],
                        actual[3],
                        expected[0],
                        expected[1],
                        expected[2],
                        expected[3]
                    ));
                    die("pixel mismatch");
                }
            }
        }
        outln(format_args!(
            "phase {phase}: {PIXELS} pixels + 128 guard bytes correct"
        ));
    }

    // SAFETY: `device` is valid.
    vk_check(unsafe { device_wait_idle(device) }, "vkDeviceWaitIdle");
    if !stock_control && let Err(why) = expect.check_proc_maps() {
        die(why.trim_end());
    }

    // SAFETY: device is idle; destroy resources in reverse order.
    unsafe { destroy_fence(device, fence, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_pool(device, pool, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_pipe(device, pipeline, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_pl(device, layout, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_sm(device, fragment, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_sm(device, vertex, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_fb(device, framebuffer, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_rp(device, pass, ptr::null()) };
    // SAFETY: device is idle.
    unsafe { destroy_view(device, view, ptr::null()) };
    // SAFETY: `buffer_memory` is mapped.
    unsafe { unmap_mem(device, buffer_memory) };
    // SAFETY: device is idle.
    unsafe { destroy_buf(device, buffer, ptr::null()) };
    // SAFETY: buffer destroyed and memory unmapped.
    unsafe { free_mem(device, buffer_memory, ptr::null()) };
    // SAFETY: view destroyed.
    unsafe { destroy_image(device, image, ptr::null()) };
    // SAFETY: image destroyed.
    unsafe { free_mem(device, image_memory, ptr::null()) };
    // SAFETY: all child device objects destroyed.
    unsafe { destroy_device(device, ptr::null()) };
    // SAFETY: device destroyed.
    unsafe { destroy_instance(instance, ptr::null()) };
    android_logger_close();
    let _close = lib.close();

    let after = open_fd_count().unwrap_or_else(|e| die(e));
    let identity = if stock_control {
        "explicit stock control"
    } else if expect == ExpectDriver::GlibcShim {
        "NVIDIA's driver through the glibc-compat shims"
    } else {
        "no NVIDIA userspace/shim"
    };
    if stock_control || expect.fds_checked() {
        if after != before {
            die("file descriptor leak");
        }
    } else if after != before {
        outln(format_args!(
            "fd {before} -> {after}: held by the driver, which stays loaded (glibc-shim)"
        ));
    }
    outln(format_args!(
        "PASS: {} rendered pixels; fd {before} -> {after}; {identity}",
        PIXELS * 3
    ));
}
