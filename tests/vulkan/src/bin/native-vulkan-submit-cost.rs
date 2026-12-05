// SPDX-License-Identifier: MIT
//! CPU cost microbenchmark of the per-submit, reached-timeline-wait, and map/unmap paths.
//!
//! Usage: `native-vulkan-submit-cost --driver /absolute/libvulkan_nouveau.so [--count N]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::ptr;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::{cbuf_to_string, die, errln, outln};
use vk_probes::sys::Clock;
use vk_probes::vk::{
    device_pfn, find_memory_type, instance_pfn, load_gipa, resolve_create_instance, resolve_gdpa,
    select_nvidia_pd, vk_check, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkCmdFillBuffer, PFN_vkCreateBuffer, PFN_vkCreateCommandPool,
    PFN_vkCreateDevice, PFN_vkCreateSemaphore, PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool,
    PFN_vkDestroyDevice, PFN_vkDestroyInstance, PFN_vkDestroySemaphore, PFN_vkDeviceWaitIdle,
    PFN_vkEndCommandBuffer, PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetBufferMemoryRequirements, PFN_vkGetDeviceQueue,
    PFN_vkGetPhysicalDeviceMemoryProperties, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkMapMemory, PFN_vkQueueSubmit,
    PFN_vkSignalSemaphore, PFN_vkUnmapMemory, PFN_vkWaitSemaphores,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, VK_INCOMPLETE,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_QUEUE_GRAPHICS_BIT,
    VK_SEMAPHORE_TYPE_TIMELINE, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_SUCCESS,
    VK_TEST_SYS_VK_API_VERSION_1_2, VK_TRUE, VK_WHOLE_SIZE, VkApplicationInfo, VkBuffer,
    VkBufferCreateInfo, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkDevice, VkDeviceCreateInfo, VkDeviceMemory,
    VkDeviceQueueCreateInfo, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceVulkan12Features, VkQueue, VkQueueFamilyProperties, VkSemaphore,
    VkSemaphoreCreateInfo, VkSemaphoreTypeCreateInfo, VkSemaphoreWaitInfo, VkSubmitInfo,
    VkTimelineSemaphoreSubmitInfo,
};

macro_rules! load_dev {
    ($gdpa:expr, $dev:expr, $ty:ty, $name:literal) => {{
        let c = CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
            .expect("static CStr literal");
        // SAFETY: `$ty` matches `$name`'s Vulkan 1.2 device function signature.
        unsafe { device_pfn::<$ty>($gdpa, $dev, c) }.unwrap_or_else(|e| die(e))
    }};
}

fn report(what: &str, start: Clock, count: u64) {
    let end = Clock::now().unwrap_or_else(|e| die(e));
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "benchmark ns/op reporting uses IEEE 754 f64 division"
    )]
    let (thread_ns, proc_ns, wall_ns) = (
        (end.thread - start.thread) as f64 / count as f64,
        (end.process - start.process) as f64 / count as f64,
        (end.wall - start.wall) as f64 / count as f64,
    );
    outln(format_args!(
        "{what:<12} count={count} thread_cpu_ns_per_op={thread_ns:.1} process_cpu_ns_per_op={proc_ns:.1} wall_ns_per_op={wall_ns:.1}"
    ));
}

#[expect(
    clippy::too_many_lines,
    reason = "self-contained microbenchmark keeps warm-up, timed loops, and teardown linear"
)]
fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut driver: Option<String> = None;
    let mut count = 200_000_u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--driver" if i + 1 < args.len() => {
                i += 1;
                driver = Some(args[i].clone());
            }
            "--count" if i + 1 < args.len() => {
                i += 1;
                count = args[i]
                    .parse::<u64>()
                    .unwrap_or_else(|_| die("invalid --count"));
            }
            _ => die("usage: submit-cost --driver /absolute/libvulkan_nouveau.so [--count N]"),
        }
        i += 1;
    }
    let driver =
        driver.unwrap_or_else(|| die("provide an absolute --driver path and a positive --count"));
    if !driver.starts_with('/') || count == 0 {
        die("provide an absolute --driver path and a positive --count");
    }

    let lib = DynLib::open(&driver).unwrap_or_else(|e| {
        errln(format_args!("dlopen: {e}"));
        std::process::exit(1);
    });
    let gipa = load_gipa(&lib, true, false)
        .unwrap_or_else(|_| die("driver lacks vk_icdGetInstanceProcAddr"));
    // SAFETY: `gipa` is valid.
    let create_inst = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die(e));
    let app_name = c"submit cost";
    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: app_name.as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_2,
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
    // SAFETY: valid create info and out pointer.
    vk_check(
        unsafe { create_inst(&raw const inst_info, ptr::null(), &raw mut instance) },
        "vkCreateInstance",
    );

    // SAFETY: Vulkan 1.2 instance functions.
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
    // SAFETY: `vkCreateDevice`.
    let create_dev =
        unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, instance, c"vkCreateDevice") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetDeviceProcAddr`.
    let dev_proc = unsafe { resolve_gdpa(gipa, instance) }.unwrap_or_else(|e| die(e));

    let mut pd_count = 8_u32;
    let mut pds = [vk_null::<VkPhysicalDevice>(); 8];
    // SAFETY: `pds` holds 8 slots.
    let enumerated = unsafe { enum_pds(instance, &raw mut pd_count, pds.as_mut_ptr()) };
    if enumerated != VK_SUCCESS && enumerated != VK_INCOMPLETE {
        die("vkEnumeratePhysicalDevices");
    }
    // SAFETY: `pds[..pd_count]` belong to `instance`.
    let (physical, props) =
        unsafe { select_nvidia_pd(&pds[..usize_from_u32(pd_count)], get_props) }
            .unwrap_or_else(|| die("no NVIDIA physical device"));
    outln(format_args!(
        "device: {} ({:04x}:{:04x})",
        cbuf_to_string(&props.deviceName),
        props.vendorID,
        props.deviceID
    ));

    let mut q_count = 16_u32;
    let mut families: [VkQueueFamilyProperties; 16] = [
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        16
    ];
    // SAFETY: `families` holds 16 slots.
    unsafe { get_qf(physical, &raw mut q_count, families.as_mut_ptr()) };
    let family = families[..usize_from_u32(q_count)]
        .iter()
        .enumerate()
        .find(|(_, f)| (f.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .and_then(|(idx, _)| u32::try_from(idx).ok())
        .unwrap_or_else(|| die("no graphics queue family"));

    let priority = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: family,
        queueCount: 1,
        pQueuePriorities: &raw const priority,
    };
    let mut features12: VkPhysicalDeviceVulkan12Features = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.timelineSemaphore = VK_TRUE;
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: (&raw const features12).cast::<c_void>(),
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
    // SAFETY: valid device create info.
    vk_check(
        unsafe { create_dev(physical, &raw const dci, ptr::null(), &raw mut device) },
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
    let unmap_mem = load_dev!(dev_proc, device, PFN_vkUnmapMemory, "vkUnmapMemory");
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
    let cmd_fill = load_dev!(dev_proc, device, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
    let create_sem = load_dev!(dev_proc, device, PFN_vkCreateSemaphore, "vkCreateSemaphore");
    let destroy_sem = load_dev!(
        dev_proc,
        device,
        PFN_vkDestroySemaphore,
        "vkDestroySemaphore"
    );
    let _signal_sem = load_dev!(dev_proc, device, PFN_vkSignalSemaphore, "vkSignalSemaphore");
    let wait_sems = load_dev!(dev_proc, device, PFN_vkWaitSemaphores, "vkWaitSemaphores");
    let queue_submit = load_dev!(dev_proc, device, PFN_vkQueueSubmit, "vkQueueSubmit");
    let device_wait_idle = load_dev!(dev_proc, device, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");

    let mut queue: VkQueue = vk_null();
    // SAFETY: valid device and family.
    unsafe { get_queue(device, family, 0, &raw mut queue) };

    let buf_info = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size: 4096,
        usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: VkBuffer = vk_null();
    // SAFETY: valid device and buffer info.
    vk_check(
        unsafe { create_buf(device, &raw const buf_info, ptr::null(), &raw mut buffer) },
        "vkCreateBuffer",
    );
    let mut req: VkMemoryRequirements = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: valid device and buffer.
    unsafe { get_buf_req(device, buffer, &raw mut req) };
    let mut mp: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: valid physical device.
    unsafe { get_mp(physical, &raw mut mp) };
    let mem_type = find_memory_type(
        &mp,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        0,
    )
    .unwrap_or_else(|| die("no host-visible memory type"));
    let alloc = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: req.size,
        memoryTypeIndex: mem_type,
    };
    let mut buf_mem: VkDeviceMemory = vk_null();
    // SAFETY: valid device and alloc info.
    vk_check(
        unsafe { alloc_mem(device, &raw const alloc, ptr::null(), &raw mut buf_mem) },
        "vkAllocateMemory",
    );
    // SAFETY: valid buffer and memory.
    vk_check(
        unsafe { bind_buf(device, buffer, buf_mem, 0) },
        "vkBindBufferMemory",
    );

    let pool_info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: family,
    };
    let mut pool: VkCommandPool = vk_null();
    // SAFETY: valid device and pool info.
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
    // SAFETY: valid device and alloc info.
    vk_check(
        unsafe { alloc_cb(device, &raw const cb_alloc, &raw mut command) },
        "vkAllocateCommandBuffers",
    );
    let begin = VkCommandBufferBeginInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
        pInheritanceInfo: ptr::null(),
    };
    // SAFETY: valid command buffer.
    vk_check(
        unsafe { begin_cb(command, &raw const begin) },
        "vkBeginCommandBuffer",
    );
    // SAFETY: recording command buffer.
    unsafe { cmd_fill(command, buffer, 0, 4, 0x5eed) };
    // SAFETY: recording command buffer.
    vk_check(unsafe { end_cb(command) }, "vkEndCommandBuffer");

    let make_timeline = |initial: u64| -> VkSemaphore {
        let sem_type = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: initial,
        };
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const sem_type).cast::<c_void>(),
            flags: 0,
        };
        let mut s: VkSemaphore = vk_null();
        // SAFETY: valid device and semaphore info.
        vk_check(
            unsafe { create_sem(device, &raw const info, ptr::null(), &raw mut s) },
            "vkCreateSemaphore",
        );
        s
    };

    let wait_sems_fn = wait_sems;
    let wait_value = |sem: VkSemaphore, val: u64| {
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: ptr::null(),
            flags: 0,
            semaphoreCount: 1,
            pSemaphores: &raw const sem,
            pValues: &raw const val,
        };
        // Bounded 30 s wait for benchmark drain; matches `vkWaitSemaphores` contract.
        // SAFETY: `device` and `info` are valid.
        vk_check(
            unsafe { wait_sems_fn(device, &raw const info, 30_000_000_000) },
            "vkWaitSemaphores",
        );
    };

    let ready = make_timeline(1);
    let done = make_timeline(0);
    let wait_value_one = 1_u64;
    let mut signal_value = 0_u64;
    let stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    let queue_submit_fn = queue_submit;
    let window = 256_u64;

    for phase in 0..2 {
        let total = if phase == 1 { count } else { 1000 };
        let start = Clock::now().unwrap_or_else(|e| die(e));
        for _ in 0..total {
            signal_value += 1;
            let values = VkTimelineSemaphoreSubmitInfo {
                sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreValueCount: 1,
                pWaitSemaphoreValues: &raw const wait_value_one,
                signalSemaphoreValueCount: 1,
                pSignalSemaphoreValues: &raw const signal_value,
            };
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: (&raw const values).cast::<c_void>(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &raw const ready,
                pWaitDstStageMask: &raw const stage,
                commandBufferCount: 1,
                pCommandBuffers: &raw const command,
                signalSemaphoreCount: 1,
                pSignalSemaphores: &raw const done,
            };
            // SAFETY: valid queue and submit info.
            vk_check(
                unsafe { queue_submit_fn(queue, 1, &raw const submit, vk_null()) },
                "vkQueueSubmit",
            );
            if signal_value.is_multiple_of(window) {
                wait_value(done, signal_value);
            }
        }
        wait_value(done, signal_value);
        if phase == 1 {
            report("submit", start, total);
        }
    }

    let start = Clock::now().unwrap_or_else(|e| die(e));
    for _ in 0..count {
        wait_value(done, signal_value);
    }
    report("wait-reached", start, count);

    let map_fn = map_mem;
    let unmap_fn = unmap_mem;
    let start = Clock::now().unwrap_or_else(|e| die(e));
    for _ in 0..count {
        let mut mapped: *mut c_void = ptr::null_mut();
        // SAFETY: `buf_mem` is host-visible and unmapped.
        vk_check(
            unsafe { map_fn(device, buf_mem, 0, VK_WHOLE_SIZE, 0, &raw mut mapped) },
            "vkMapMemory",
        );
        if mapped.is_null() {
            die("vkMapMemory returned NULL");
        }
        // SAFETY: `buf_mem` was just mapped above.
        unsafe { unmap_fn(device, buf_mem) };
    }
    report("map-unmap", start, count);

    // SAFETY: valid device.
    vk_check(unsafe { device_wait_idle(device) }, "vkDeviceWaitIdle");
    // SAFETY: device is idle.
    unsafe { destroy_sem(device, ready, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_sem(device, done, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_pool(device, pool, ptr::null()) };
    // SAFETY: idle.
    unsafe { destroy_buf(device, buffer, ptr::null()) };
    // SAFETY: buffer destroyed.
    unsafe { free_mem(device, buf_mem, ptr::null()) };
    // SAFETY: all child objects destroyed.
    unsafe { destroy_device(device, ptr::null()) };
    // SAFETY: device destroyed.
    unsafe { destroy_instance(instance, ptr::null()) };
    lib.close().unwrap_or_else(|_| die("dlclose"));
    outln(format_args!("submit cost: PASS"));
}
