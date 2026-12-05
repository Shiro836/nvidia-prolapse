// SPDX-License-Identifier: MIT
//! Independent Vulkan external dma-buf and sync-file interoperability probe.
//!
//! Two independent `VkDevice`s share a GPU buffer with explicit queue-family ownership and
//! `SYNC_FD` semaphore/fence transfer.
//!
//! Usage:
//! `native-vulkan-interop --driver /absolute/ICD.so [--expect-driver nvidia-prolapse|glibc-shim] [--allow-stock-driver]`

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::ptr;

use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::identity::ExpectDriver;
use vk_probes::io_util::{cbuf_to_string, die, errln, outln};
use vk_probes::sys::{
    android_logger_close, android_runtime_init, disable_mesa_shader_cache, dump_fds, open_fd_count,
};
use vk_probes::vk::{
    MappedMem, VkHandle, device_fn, find_memory_type, instance_pfn, load_gipa,
    resolve_create_instance, resolve_gdpa, select_nvidia_pd, vk_check, vk_null,
};
use vk_test_sys::{
    PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory, PFN_vkBeginCommandBuffer,
    PFN_vkBindBufferMemory, PFN_vkCmdCopyBuffer, PFN_vkCmdPipelineBarrier, PFN_vkCreateBuffer,
    PFN_vkCreateCommandPool, PFN_vkCreateDevice, PFN_vkCreateFence, PFN_vkCreateSemaphore,
    PFN_vkDestroyBuffer, PFN_vkDestroyCommandPool, PFN_vkDestroyDevice, PFN_vkDestroyFence,
    PFN_vkDestroyInstance, PFN_vkDestroySemaphore, PFN_vkDeviceWaitIdle, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetDeviceProcAddr, PFN_vkGetDeviceQueue, PFN_vkGetFenceFdKHR, PFN_vkGetFenceStatus,
    PFN_vkGetMemoryFdKHR, PFN_vkGetMemoryFdPropertiesKHR,
    PFN_vkGetPhysicalDeviceExternalBufferProperties,
    PFN_vkGetPhysicalDeviceExternalFenceProperties,
    PFN_vkGetPhysicalDeviceExternalSemaphoreProperties, PFN_vkGetPhysicalDeviceMemoryProperties,
    PFN_vkGetPhysicalDeviceProperties, PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    PFN_vkGetSemaphoreFdKHR, PFN_vkImportFenceFdKHR, PFN_vkImportSemaphoreFdKHR, PFN_vkMapMemory,
    PFN_vkQueueSubmit, PFN_vkResetCommandBuffer, PFN_vkResetFences, PFN_vkUnmapMemory,
    PFN_vkWaitForFences, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT, VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT,
    VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT, VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,
    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT, VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT,
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, VK_FENCE_IMPORT_TEMPORARY_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_QUEUE_COMPUTE_BIT, VK_SEMAPHORE_IMPORT_TEMPORARY_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
    VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
    VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_TEST_SYS_VK_API_VERSION_1_1,
    VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL, VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED, VK_TRUE,
    VK_WHOLE_SIZE, VkAccessFlags, VkApplicationInfo, VkBuffer, VkBufferCopy, VkBufferCreateInfo,
    VkBufferMemoryBarrier, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPool, VkCommandPoolCreateInfo, VkDevice, VkDeviceCreateInfo, VkDeviceMemory,
    VkDeviceQueueCreateInfo, VkDeviceSize, VkExportFenceCreateInfo, VkExportMemoryAllocateInfo,
    VkExportSemaphoreCreateInfo, VkExternalBufferProperties, VkExternalFenceProperties,
    VkExternalMemoryBufferCreateInfo, VkExternalSemaphoreProperties, VkFence, VkFenceCreateInfo,
    VkFenceGetFdInfoKHR, VkImportFenceFdInfoKHR, VkImportMemoryFdInfoKHR,
    VkImportSemaphoreFdInfoKHR, VkInstance, VkInstanceCreateInfo, VkMemoryAllocateInfo,
    VkMemoryDedicatedAllocateInfo, VkMemoryFdPropertiesKHR, VkMemoryGetFdInfoKHR,
    VkMemoryRequirements, VkPhysicalDevice, VkPhysicalDeviceExternalBufferInfo,
    VkPhysicalDeviceExternalFenceInfo, VkPhysicalDeviceExternalSemaphoreInfo,
    VkPhysicalDeviceMemoryProperties, VkPipelineStageFlags, VkQueue, VkQueueFamilyProperties,
    VkSemaphore, VkSemaphoreCreateInfo, VkSemaphoreGetFdInfoKHR, VkSubmitInfo,
};

fn require(good: bool, op: &str) {
    if !good {
        let e = std::io::Error::last_os_error();
        die(format!(
            "{op} (errno {}: {e})",
            e.raw_os_error().unwrap_or(0)
        ));
    }
}

macro_rules! load_dev {
    ($gdpa:expr, $dev:expr, $name:literal) => {{
        let c = CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes())
            .expect("static CStr literal");
        // SAFETY: `$name` matches its Vulkan device function signature.
        Some(unsafe { device_fn($gdpa, $dev, c) }.unwrap_or_else(|e| die(e)))
    }};
}

struct InteropDevice {
    handle: VkDevice,
    queue: VkQueue,
    pool: VkCommandPool,
    command: VkCommandBuffer,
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
    get_memory_fd_khr: PFN_vkGetMemoryFdKHR,
    get_memory_fd_properties_khr: PFN_vkGetMemoryFdPropertiesKHR,
    create_command_pool: PFN_vkCreateCommandPool,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    reset_command_buffer: PFN_vkResetCommandBuffer,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    cmd_pipeline_barrier: PFN_vkCmdPipelineBarrier,
    create_fence: PFN_vkCreateFence,
    destroy_fence: PFN_vkDestroyFence,
    wait_for_fences: PFN_vkWaitForFences,
    reset_fences: PFN_vkResetFences,
    get_fence_status: PFN_vkGetFenceStatus,
    get_fence_fd_khr: PFN_vkGetFenceFdKHR,
    import_fence_fd_khr: PFN_vkImportFenceFdKHR,
    create_semaphore: PFN_vkCreateSemaphore,
    destroy_semaphore: PFN_vkDestroySemaphore,
    get_semaphore_fd_khr: PFN_vkGetSemaphoreFdKHR,
    import_semaphore_fd_khr: PFN_vkImportSemaphoreFdKHR,
    queue_submit: PFN_vkQueueSubmit,
    device_wait_idle: PFN_vkDeviceWaitIdle,
}

struct InteropBuffer {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    allocation_size: VkDeviceSize,
    mapped: Option<MappedMem>,
}

#[derive(Clone, Copy)]
struct BarrierSpec {
    src: VkAccessFlags,
    dst: VkAccessFlags,
    src_family: u32,
    dst_family: u32,
    src_stage: VkPipelineStageFlags,
    dst_stage: VkPipelineStageFlags,
}

impl InteropDevice {
    fn new(
        create: <PFN_vkCreateDevice as vk_probes::vk::VkPfn>::Fn,
        dev_proc: <PFN_vkGetDeviceProcAddr as vk_probes::vk::VkPfn>::Fn,
        physical: VkPhysicalDevice,
        queue_family: u32,
    ) -> Self {
        let priority = 1.0_f32;
        let q = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: queue_family,
            queueCount: 1,
            pQueuePriorities: &raw const priority,
        };
        let exts = [
            c"VK_KHR_external_memory_fd".as_ptr(),
            c"VK_EXT_external_memory_dma_buf".as_ptr(),
            c"VK_KHR_external_fence_fd".as_ptr(),
            c"VK_KHR_external_semaphore_fd".as_ptr(),
        ];
        let info = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const q,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 4,
            ppEnabledExtensionNames: exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut handle: VkDevice = vk_null();
        // SAFETY: `physical`, `info`, and `handle` are valid.
        vk_check(
            unsafe { create(physical, &raw const info, ptr::null(), &raw mut handle) },
            "vkCreateDevice",
        );
        let mut dev = Self {
            handle,
            queue: vk_null(),
            pool: vk_null(),
            command: vk_null(),
            destroy_device: load_dev!(dev_proc, handle, "vkDestroyDevice"),
            get_device_queue: load_dev!(dev_proc, handle, "vkGetDeviceQueue"),
            create_buffer: load_dev!(dev_proc, handle, "vkCreateBuffer"),
            destroy_buffer: load_dev!(dev_proc, handle, "vkDestroyBuffer"),
            get_buffer_memory_requirements: load_dev!(
                dev_proc,
                handle,
                "vkGetBufferMemoryRequirements"
            ),
            allocate_memory: load_dev!(dev_proc, handle, "vkAllocateMemory"),
            free_memory: load_dev!(dev_proc, handle, "vkFreeMemory"),
            bind_buffer_memory: load_dev!(dev_proc, handle, "vkBindBufferMemory"),
            map_memory: load_dev!(dev_proc, handle, "vkMapMemory"),
            unmap_memory: load_dev!(dev_proc, handle, "vkUnmapMemory"),
            get_memory_fd_khr: load_dev!(dev_proc, handle, "vkGetMemoryFdKHR"),
            get_memory_fd_properties_khr: load_dev!(dev_proc, handle, "vkGetMemoryFdPropertiesKHR"),
            create_command_pool: load_dev!(dev_proc, handle, "vkCreateCommandPool"),
            destroy_command_pool: load_dev!(dev_proc, handle, "vkDestroyCommandPool"),
            allocate_command_buffers: load_dev!(dev_proc, handle, "vkAllocateCommandBuffers"),
            reset_command_buffer: load_dev!(dev_proc, handle, "vkResetCommandBuffer"),
            begin_command_buffer: load_dev!(dev_proc, handle, "vkBeginCommandBuffer"),
            end_command_buffer: load_dev!(dev_proc, handle, "vkEndCommandBuffer"),
            cmd_copy_buffer: load_dev!(dev_proc, handle, "vkCmdCopyBuffer"),
            cmd_pipeline_barrier: load_dev!(dev_proc, handle, "vkCmdPipelineBarrier"),
            create_fence: load_dev!(dev_proc, handle, "vkCreateFence"),
            destroy_fence: load_dev!(dev_proc, handle, "vkDestroyFence"),
            wait_for_fences: load_dev!(dev_proc, handle, "vkWaitForFences"),
            reset_fences: load_dev!(dev_proc, handle, "vkResetFences"),
            get_fence_status: load_dev!(dev_proc, handle, "vkGetFenceStatus"),
            get_fence_fd_khr: load_dev!(dev_proc, handle, "vkGetFenceFdKHR"),
            import_fence_fd_khr: load_dev!(dev_proc, handle, "vkImportFenceFdKHR"),
            create_semaphore: load_dev!(dev_proc, handle, "vkCreateSemaphore"),
            destroy_semaphore: load_dev!(dev_proc, handle, "vkDestroySemaphore"),
            get_semaphore_fd_khr: load_dev!(dev_proc, handle, "vkGetSemaphoreFdKHR"),
            import_semaphore_fd_khr: load_dev!(dev_proc, handle, "vkImportSemaphoreFdKHR"),
            queue_submit: load_dev!(dev_proc, handle, "vkQueueSubmit"),
            device_wait_idle: load_dev!(dev_proc, handle, "vkDeviceWaitIdle"),
        };
        dev.init_queue_and_drain(queue_family);
        dev
    }

    fn init_queue_and_drain(&mut self, queue_family: u32) {
        // SAFETY: `self.handle` and `queue_family` are valid.
        unsafe {
            self.get_device_queue.expect("loaded")(
                self.handle,
                queue_family,
                0,
                &raw mut self.queue,
            );
        }
        require(!self.queue.is_vk_null(), "compute queue");
        let pool_info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: queue_family,
        };
        // SAFETY: `self.handle` and `pool_info` are valid.
        vk_check(
            unsafe {
                self.create_command_pool.expect("loaded")(
                    self.handle,
                    &raw const pool_info,
                    ptr::null(),
                    &raw mut self.pool,
                )
            },
            "vkCreateCommandPool",
        );
        let cmd_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        // SAFETY: `self.handle` and `cmd_info` are valid.
        vk_check(
            unsafe {
                self.allocate_command_buffers.expect("loaded")(
                    self.handle,
                    &raw const cmd_info,
                    &raw mut self.command,
                )
            },
            "vkAllocateCommandBuffers",
        );
        // Drain initial device setup work so deferred frees during subsequent dma-buf property
        // queries stay deterministic across command-stream captures.
        self.begin();
        // SAFETY: `self.command` is recording.
        vk_check(
            unsafe { self.end_command_buffer.expect("loaded")(self.command) },
            "vkEndCommandBuffer",
        );
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const self.command,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `self.queue` and `submit` are valid.
        vk_check(
            unsafe {
                self.queue_submit.expect("loaded")(self.queue, 1, &raw const submit, vk_null())
            },
            "vkQueueSubmit",
        );
        // SAFETY: `self.handle` is valid.
        vk_check(
            unsafe { self.device_wait_idle.expect("loaded")(self.handle) },
            "vkDeviceWaitIdle",
        );
    }

    fn begin(&self) {
        // SAFETY: `self.command` is idle.
        vk_check(
            unsafe { self.reset_command_buffer.expect("loaded")(self.command, 0) },
            "vkResetCommandBuffer",
        );
        let info = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `self.command` and `info` are valid.
        vk_check(
            unsafe { self.begin_command_buffer.expect("loaded")(self.command, &raw const info) },
            "vkBeginCommandBuffer",
        );
    }

    fn barrier(&self, buf: &InteropBuffer, spec: BarrierSpec) {
        let info = VkBufferMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: spec.src,
            dstAccessMask: spec.dst,
            srcQueueFamilyIndex: spec.src_family,
            dstQueueFamilyIndex: spec.dst_family,
            buffer: buf.buffer,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        // SAFETY: `self.command` is recording and `info` is valid.
        unsafe {
            self.cmd_pipeline_barrier.expect("loaded")(
                self.command,
                spec.src_stage,
                spec.dst_stage,
                0,
                0,
                ptr::null(),
                1,
                &raw const info,
                0,
                ptr::null(),
            );
        }
    }

    fn allocate_buffer_memory(
        &self,
        buffer: VkBuffer,
        req: VkMemoryRequirements,
        mem_type: u32,
        shared: bool,
        import_fd: i32,
    ) -> VkDeviceMemory {
        let export = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let import = VkImportMemoryFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            pNext: ptr::null(),
            handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            fd: import_fd,
        };
        let dedicated = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: if import_fd >= 0 {
                (&raw const import).cast::<c_void>()
            } else if shared {
                (&raw const export).cast::<c_void>()
            } else {
                ptr::null()
            },
            image: vk_null(),
            buffer,
        };
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const dedicated).cast::<c_void>(),
            allocationSize: req.size,
            memoryTypeIndex: mem_type,
        };
        let mut memory: VkDeviceMemory = vk_null();
        // SAFETY: `self.handle`, `alloc`, and `memory` are valid.
        vk_check(
            unsafe {
                self.allocate_memory.expect("loaded")(
                    self.handle,
                    &raw const alloc,
                    ptr::null(),
                    &raw mut memory,
                )
            },
            "vkAllocateMemory",
        );
        // SAFETY: `buffer` and `memory` are valid.
        vk_check(
            unsafe { self.bind_buffer_memory.expect("loaded")(self.handle, buffer, memory, 0) },
            "vkBindBufferMemory",
        );
        memory
    }

    fn create_buffer(
        &self,
        mp: &VkPhysicalDeviceMemoryProperties,
        shared: bool,
        import_fd: i32,
        host: bool,
    ) -> InteropBuffer {
        let external = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: if shared {
                (&raw const external).cast::<c_void>()
            } else {
                ptr::null()
            },
            flags: 0,
            size: 65536,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buffer: VkBuffer = vk_null();
        // SAFETY: `self.handle`, `info`, and `buffer` are valid.
        vk_check(
            unsafe {
                self.create_buffer.expect("loaded")(
                    self.handle,
                    &raw const info,
                    ptr::null(),
                    &raw mut buffer,
                )
            },
            "vkCreateBuffer",
        );
        let mut req: VkMemoryRequirements = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        // SAFETY: `self.handle`, `buffer`, and `req` are valid.
        unsafe {
            self.get_buffer_memory_requirements.expect("loaded")(self.handle, buffer, &raw mut req);
        }
        let mut bits = req.memoryTypeBits;
        if import_fd >= 0 {
            let mut fdprops = VkMemoryFdPropertiesKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
                pNext: ptr::null_mut(),
                memoryTypeBits: 0,
            };
            // SAFETY: `import_fd` is a live dma-buf fd.
            vk_check(
                unsafe {
                    self.get_memory_fd_properties_khr.expect("loaded")(
                        self.handle,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                        import_fd,
                        &raw mut fdprops,
                    )
                },
                "vkGetMemoryFdPropertiesKHR",
            );
            bits &= fdprops.memoryTypeBits;
        }
        let needed = if host {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        } else {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };
        let mem_type = find_memory_type(mp, bits, needed, 0)
            .unwrap_or_else(|| die("compatible external/host memory type"));
        let memory = self.allocate_buffer_memory(buffer, req, mem_type, shared, import_fd);
        let mapped = if host {
            let mut p: *mut c_void = ptr::null_mut();
            // SAFETY: `memory` is host-visible and `req.size` bytes.
            vk_check(
                unsafe {
                    self.map_memory.expect("loaded")(
                        self.handle,
                        memory,
                        0,
                        req.size,
                        0,
                        &raw mut p,
                    )
                },
                "vkMapMemory",
            );
            let sz = usize::try_from(req.size).unwrap_or_else(|_| die("buffer size overflow"));
            // SAFETY: `vkMapMemory` succeeded for `sz` bytes.
            Some(unsafe { MappedMem::new(p, sz) }.unwrap_or_else(|_| die("mapped host buffer")))
        } else {
            None
        };
        InteropBuffer {
            buffer,
            memory,
            allocation_size: req.size,
            mapped,
        }
    }

    fn destroy_buffer(&self, b: &InteropBuffer) {
        if b.mapped.is_some() {
            // SAFETY: `b.memory` is currently mapped.
            unsafe { self.unmap_memory.expect("loaded")(self.handle, b.memory) };
        }
        // SAFETY: device is idle.
        unsafe { self.destroy_buffer.expect("loaded")(self.handle, b.buffer, ptr::null()) };
        // SAFETY: buffer is destroyed and memory is unmapped.
        unsafe { self.free_memory.expect("loaded")(self.handle, b.memory, ptr::null()) };
    }

    fn fence(&self, external: bool) -> VkFence {
        let exp = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let info = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: if external {
                (&raw const exp).cast::<c_void>()
            } else {
                ptr::null()
            },
            flags: 0,
        };
        let mut f: VkFence = vk_null();
        // SAFETY: `self.handle`, `info`, and `f` are valid.
        vk_check(
            unsafe {
                self.create_fence.expect("loaded")(
                    self.handle,
                    &raw const info,
                    ptr::null(),
                    &raw mut f,
                )
            },
            "vkCreateFence",
        );
        f
    }

    fn semaphore(&self, external: bool) -> VkSemaphore {
        let exp = VkExportSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: if external {
                (&raw const exp).cast::<c_void>()
            } else {
                ptr::null()
            },
            flags: 0,
        };
        let mut s: VkSemaphore = vk_null();
        // SAFETY: `self.handle`, `info`, and `s` are valid.
        vk_check(
            unsafe {
                self.create_semaphore.expect("loaded")(
                    self.handle,
                    &raw const info,
                    ptr::null(),
                    &raw mut s,
                )
            },
            "vkCreateSemaphore",
        );
        s
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "two-device dma-buf + sync_fd interop sequence kept linear for explicit teardown order"
)]
fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        errln(format_args!("{e}"));
        std::process::exit(2);
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let mut driver: Option<String> = None;
    let mut allow_stock = false;
    let mut expect = ExpectDriver::NvidiaProlapse;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--driver" if i + 1 < args.len() => {
                i += 1;
                driver = Some(args[i].clone());
            }
            "--allow-stock-driver" => allow_stock = true,
            "--expect-driver" if i + 1 < args.len() => {
                i += 1;
                expect = ExpectDriver::parse(&args[i]).unwrap_or_else(|e| die(e));
            }
            _ => die(
                "usage: PROBE --driver /absolute/ICD.so [--expect-driver nvidia-prolapse|glibc-shim] [--allow-stock-driver]",
            ),
        }
        i += 1;
    }
    let driver = driver.unwrap_or_else(|| die("absolute driver path"));
    require(driver.starts_with('/'), "absolute driver path");

    android_runtime_init();
    let before = open_fd_count().unwrap_or_else(|e| die(e));
    let lib = DynLib::open(&driver).unwrap_or_else(|e| {
        errln(format_args!("dlopen: {e}"));
        std::process::exit(1);
    });
    let gipa = load_gipa(&lib, false, true).unwrap_or_else(|_| die("vkGetInstanceProcAddr"));
    // SAFETY: `gipa` is valid.
    let create_inst = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die(e));
    let app_name = c"Independent external memory and sync probe";
    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: app_name.as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_1,
    };
    let ci = VkInstanceCreateInfo {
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
    // SAFETY: `ci` and `instance` are valid.
    vk_check(
        unsafe { create_inst(&raw const ci, ptr::null(), &raw mut instance) },
        "vkCreateInstance",
    );

    // SAFETY: Vulkan 1.1 core instance entry points.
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
    // SAFETY: `vkGetPhysicalDeviceExternalBufferProperties`.
    let get_ext_buf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceExternalBufferProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceExternalFenceProperties`.
    let get_ext_fence = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceExternalFenceProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceExternalFenceProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetPhysicalDeviceExternalSemaphoreProperties`.
    let get_ext_sem = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
            gipa,
            instance,
            c"vkGetPhysicalDeviceExternalSemaphoreProperties",
        )
    }
    .unwrap_or_else(|e| die(e));
    // SAFETY: `vkCreateDevice`.
    let create_dev =
        unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, instance, c"vkCreateDevice") }
            .unwrap_or_else(|e| die(e));
    // SAFETY: `vkGetDeviceProcAddr`.
    let dev_proc = unsafe { resolve_gdpa(gipa, instance) }.unwrap_or_else(|e| die(e));

    let mut n = 0_u32;
    // SAFETY: count query.
    vk_check(
        unsafe { enum_pds(instance, &raw mut n, ptr::null_mut()) },
        "vkEnumeratePhysicalDevices",
    );
    require(n > 0 && n <= 64, "physical device count");
    let mut devices = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(n)];
    // SAFETY: `devices` holds `n` slots.
    vk_check(
        unsafe { enum_pds(instance, &raw mut n, devices.as_mut_ptr()) },
        "vkEnumeratePhysicalDevices",
    );
    // SAFETY: `devices` belong to `instance`.
    let (physical, props) = unsafe { select_nvidia_pd(&devices, get_props) }
        .unwrap_or_else(|| die("NVIDIA vendor device"));
    outln(format_args!(
        "device: {} vendor={:04x} device={:04x}",
        cbuf_to_string(&props.deviceName),
        props.vendorID,
        props.deviceID
    ));

    let mut mp: VkPhysicalDeviceMemoryProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    // SAFETY: `physical` and `mp` are valid.
    unsafe { get_mp(physical, &raw mut mp) };
    require(mp.memoryTypeCount <= 32, "memory type count");

    let mut qn = 0_u32;
    // SAFETY: count query.
    unsafe { get_qf(physical, &raw mut qn, ptr::null_mut()) };
    require(qn > 0 && qn <= 64, "queue families");
    let mut queues: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(qn)
    ];
    // SAFETY: `queues` has `qn` slots.
    unsafe { get_qf(physical, &raw mut qn, queues.as_mut_ptr()) };
    let queue_family = queues
        .iter()
        .enumerate()
        .find(|(_, q)| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
        .and_then(|(idx, _)| u32::try_from(idx).ok())
        .unwrap_or_else(|| die("compute queue family"));

    let buf_info = VkPhysicalDeviceExternalBufferInfo {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        pNext: ptr::null(),
        flags: 0,
        usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut buf_props: VkExternalBufferProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    buf_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    // SAFETY: `physical`, `buf_info`, and `buf_props` are valid.
    unsafe { get_ext_buf(physical, &raw const buf_info, &raw mut buf_props) };
    let mem_need =
        VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    require(
        (buf_props.externalMemoryProperties.externalMemoryFeatures & mem_need) == mem_need,
        "DMA-BUF import/export support",
    );

    let fence_info = VkPhysicalDeviceExternalFenceInfo {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO,
        pNext: ptr::null(),
        handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    let mut fence_props: VkExternalFenceProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    fence_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
    // SAFETY: `physical`, `fence_info`, and `fence_props` are valid.
    unsafe { get_ext_fence(physical, &raw const fence_info, &raw mut fence_props) };
    let fence_need =
        VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT;
    require(
        (fence_props.externalFenceFeatures & fence_need) == fence_need,
        "fence sync-fd import/export support",
    );

    let sem_info = VkPhysicalDeviceExternalSemaphoreInfo {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        pNext: ptr::null(),
        handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    let mut sem_props: VkExternalSemaphoreProperties = {
        // SAFETY: plain C struct.
        unsafe { zeroed() }
    };
    sem_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
    // SAFETY: `physical`, `sem_info`, and `sem_props` are valid.
    unsafe { get_ext_sem(physical, &raw const sem_info, &raw mut sem_props) };
    let sem_need =
        VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
    require(
        (sem_props.externalSemaphoreFeatures & sem_need) == sem_need,
        "semaphore sync-fd import/export support",
    );
    outln(format_args!(
        "capabilities: DMA-BUF=0x{:x} fenceSYNC_FD=0x{:x} semaphoreSYNC_FD=0x{:x}",
        buf_props.externalMemoryProperties.externalMemoryFeatures,
        fence_props.externalFenceFeatures,
        sem_props.externalSemaphoreFeatures
    ));

    let producer = InteropDevice::new(create_dev, dev_proc, physical, queue_family);
    let consumer = InteropDevice::new(create_dev, dev_proc, physical, queue_family);
    let upload = producer.create_buffer(&mp, false, -1, true);
    let shared = producer.create_buffer(&mp, true, -1, false);
    let readback = consumer.create_buffer(&mp, false, -1, true);

    let get_fd = VkMemoryGetFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        pNext: ptr::null(),
        memory: shared.memory,
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut dmabuf_fd = -1_i32;
    // SAFETY: `producer.handle`, `get_fd`, and `dmabuf_fd` are valid.
    vk_check(
        unsafe {
            producer.get_memory_fd_khr.expect("loaded")(
                producer.handle,
                &raw const get_fd,
                &raw mut dmabuf_fd,
            )
        },
        "vkGetMemoryFdKHR",
    );
    require(dmabuf_fd >= 0, "DMA-BUF exported fd");
    let imported = consumer.create_buffer(&mp, true, dmabuf_fd, false);
    require(
        imported.allocation_size <= shared.allocation_size,
        "import fits exporter allocation",
    );

    let exported_fence = producer.fence(true);
    let imported_fence = consumer.fence(false);
    let done = consumer.fence(false);
    let exported_sem = producer.semaphore(true);
    let imported_sem = consumer.semaphore(false);

    let upload_map = upload.mapped.expect("upload buffer is host-mapped");
    let readback_map = readback.mapped.expect("readback buffer is host-mapped");
    let counts = [13_u32, 4096, 127];
    let mut total = 0_u32;

    for (round_idx, &count) in counts.iter().enumerate() {
        let round = u32::try_from(round_idx).expect("round index fits u32");
        upload_map.fill_u32(0xf0f0_0f0f);
        readback_map.fill_u32(0xa55a_a55a);
        for idx in 0..count {
            let val = idx.wrapping_mul(0x0001_2345).wrapping_add(0xabcd_e000)
                ^ round.wrapping_mul(0x8765_4321);
            upload_map.write_u32(64 + usize_from_u32(idx), val);
        }

        producer.begin();
        if round > 0 {
            producer.barrier(
                &shared,
                BarrierSpec {
                    src: 0,
                    dst: VK_ACCESS_TRANSFER_WRITE_BIT,
                    src_family: VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                    dst_family: queue_family,
                    src_stage: VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    dst_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                },
            );
        }
        let p_copy = VkBufferCopy {
            srcOffset: 256,
            dstOffset: 512,
            size: u64::from(count) * 4,
        };
        // SAFETY: `producer.command` is recording.
        unsafe {
            producer.cmd_copy_buffer.expect("loaded")(
                producer.command,
                upload.buffer,
                shared.buffer,
                1,
                &raw const p_copy,
            );
        }
        producer.barrier(
            &shared,
            BarrierSpec {
                src: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst: 0,
                src_family: queue_family,
                dst_family: VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            },
        );
        // SAFETY: `producer.command` is recording.
        vk_check(
            unsafe { producer.end_command_buffer.expect("loaded")(producer.command) },
            "producer vkEndCommandBuffer",
        );
        let p_submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const producer.command,
            signalSemaphoreCount: 1,
            pSignalSemaphores: &raw const exported_sem,
        };
        // SAFETY: `producer.queue`, `p_submit`, and `exported_fence` are valid.
        vk_check(
            unsafe {
                producer.queue_submit.expect("loaded")(
                    producer.queue,
                    1,
                    &raw const p_submit,
                    exported_fence,
                )
            },
            "producer vkQueueSubmit",
        );

        let get_sem = VkSemaphoreGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            semaphore: exported_sem,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut sem_fd = -2_i32;
        // SAFETY: `exported_sem` was signalled by `p_submit`.
        vk_check(
            unsafe {
                producer.get_semaphore_fd_khr.expect("loaded")(
                    producer.handle,
                    &raw const get_sem,
                    &raw mut sem_fd,
                )
            },
            "vkGetSemaphoreFdKHR",
        );
        require(sem_fd >= -1, "semaphore fd is valid or already signalled");

        let get_fence = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: exported_fence,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut fence_fd = -2_i32;
        // SAFETY: `exported_fence` was signalled by `p_submit`.
        vk_check(
            unsafe {
                producer.get_fence_fd_khr.expect("loaded")(
                    producer.handle,
                    &raw const get_fence,
                    &raw mut fence_fd,
                )
            },
            "vkGetFenceFdKHR",
        );
        require(fence_fd >= -1, "fence fd is valid or already signalled");
        outln(format_args!(
            "round {} exported semaphore-fd={sem_fd} fence-fd={fence_fd}",
            round + 1
        ));

        let imp_sem = VkImportSemaphoreFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            pNext: ptr::null(),
            semaphore: imported_sem,
            flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            fd: sem_fd,
        };
        // SAFETY: transfers ownership of `sem_fd` to `consumer`.
        vk_check(
            unsafe {
                consumer.import_semaphore_fd_khr.expect("loaded")(
                    consumer.handle,
                    &raw const imp_sem,
                )
            },
            "vkImportSemaphoreFdKHR",
        );

        let imp_fence = VkImportFenceFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: imported_fence,
            flags: VK_FENCE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
            fd: fence_fd,
        };
        // SAFETY: transfers ownership of `fence_fd` to `consumer`.
        vk_check(
            unsafe {
                consumer.import_fence_fd_khr.expect("loaded")(consumer.handle, &raw const imp_fence)
            },
            "vkImportFenceFdKHR",
        );

        consumer.begin();
        consumer.barrier(
            &imported,
            BarrierSpec {
                src: 0,
                dst: VK_ACCESS_TRANSFER_READ_BIT,
                src_family: VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                dst_family: queue_family,
                src_stage: VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                dst_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
            },
        );
        let c_copy = VkBufferCopy {
            srcOffset: 512,
            dstOffset: 1024,
            size: u64::from(count) * 4,
        };
        // SAFETY: `consumer.command` is recording.
        unsafe {
            consumer.cmd_copy_buffer.expect("loaded")(
                consumer.command,
                imported.buffer,
                readback.buffer,
                1,
                &raw const c_copy,
            );
        }
        consumer.barrier(
            &imported,
            BarrierSpec {
                src: VK_ACCESS_TRANSFER_READ_BIT,
                dst: 0,
                src_family: queue_family,
                dst_family: VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            },
        );
        consumer.barrier(
            &readback,
            BarrierSpec {
                src: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst: VK_ACCESS_HOST_READ_BIT,
                src_family: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                dst_family: VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED,
                src_stage: VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage: VK_PIPELINE_STAGE_HOST_BIT,
            },
        );
        // SAFETY: `consumer.command` is recording.
        vk_check(
            unsafe { consumer.end_command_buffer.expect("loaded")(consumer.command) },
            "consumer vkEndCommandBuffer",
        );

        let wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        let c_submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &raw const imported_sem,
            pWaitDstStageMask: &raw const wait_stage,
            commandBufferCount: 1,
            pCommandBuffers: &raw const consumer.command,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `consumer.queue`, `c_submit`, and `done` are valid.
        vk_check(
            unsafe {
                consumer.queue_submit.expect("loaded")(consumer.queue, 1, &raw const c_submit, done)
            },
            "consumer vkQueueSubmit",
        );
        // SAFETY: bounded 10 s wait.
        vk_check(
            unsafe {
                consumer.wait_for_fences.expect("loaded")(
                    consumer.handle,
                    1,
                    &raw const done,
                    VK_TRUE,
                    10_000_000_000,
                )
            },
            "wait done fence",
        );
        // SAFETY: bounded 10 s wait.
        vk_check(
            unsafe {
                consumer.wait_for_fences.expect("loaded")(
                    consumer.handle,
                    1,
                    &raw const imported_fence,
                    VK_TRUE,
                    10_000_000_000,
                )
            },
            "wait imported fence",
        );
        // SAFETY: `imported_fence` is valid.
        vk_check(
            unsafe { consumer.get_fence_status.expect("loaded")(consumer.handle, imported_fence) },
            "get imported fence status",
        );

        let words = usize::try_from(readback.allocation_size / 4).unwrap_or_else(|_| die("size"));
        let count_us = usize_from_u32(count);
        for idx in 0..words {
            let expected = if idx >= 256 && idx < 256 + count_us {
                let rel = u32::try_from(idx - 256).expect("relative index fits u32");
                rel.wrapping_mul(0x0001_2345).wrapping_add(0xabcd_e000)
                    ^ round.wrapping_mul(0x8765_4321)
            } else {
                0xa55a_a55a
            };
            require(
                readback_map.read_u32(idx) == expected,
                "cross-device GPU-copy bytes and guards",
            );
        }

        // SAFETY: fences are idle after waits.
        vk_check(
            unsafe { consumer.reset_fences.expect("loaded")(consumer.handle, 1, &raw const done) },
            "reset done",
        );
        // SAFETY: `imported_fence` is idle.
        vk_check(
            unsafe {
                consumer.reset_fences.expect("loaded")(
                    consumer.handle,
                    1,
                    &raw const imported_fence,
                )
            },
            "reset imported_fence",
        );
        // SAFETY: `exported_fence` is idle.
        vk_check(
            unsafe {
                producer.reset_fences.expect("loaded")(
                    producer.handle,
                    1,
                    &raw const exported_fence,
                )
            },
            "reset exported_fence",
        );
        total += count;
        outln(format_args!(
            "round {}: {count} words transferred through DMA-BUF; semaphore/fence SYNC_FD imported; guards intact",
            round + 1
        ));
    }

    // SAFETY: devices are valid.
    vk_check(
        unsafe { producer.device_wait_idle.expect("loaded")(producer.handle) },
        "producer DeviceWaitIdle",
    );
    // SAFETY: devices are valid.
    vk_check(
        unsafe { consumer.device_wait_idle.expect("loaded")(consumer.handle) },
        "consumer DeviceWaitIdle",
    );
    if !allow_stock && let Err(why) = expect.check_proc_maps() {
        die(why.trim_end());
    }

    // SAFETY: both devices are idle; destroy in reverse order.
    unsafe {
        producer.destroy_fence.expect("loaded")(producer.handle, exported_fence, ptr::null());
    }
    // SAFETY: idle.
    unsafe {
        consumer.destroy_fence.expect("loaded")(consumer.handle, imported_fence, ptr::null());
    }
    // SAFETY: idle.
    unsafe { consumer.destroy_fence.expect("loaded")(consumer.handle, done, ptr::null()) };
    // SAFETY: idle.
    unsafe {
        producer.destroy_semaphore.expect("loaded")(producer.handle, exported_sem, ptr::null());
    }
    // SAFETY: idle.
    unsafe {
        consumer.destroy_semaphore.expect("loaded")(consumer.handle, imported_sem, ptr::null());
    }
    producer.destroy_buffer(&upload);
    producer.destroy_buffer(&shared);
    consumer.destroy_buffer(&readback);
    consumer.destroy_buffer(&imported);
    // SAFETY: idle.
    unsafe {
        producer.destroy_command_pool.expect("loaded")(producer.handle, producer.pool, ptr::null());
    }
    // SAFETY: idle.
    unsafe {
        consumer.destroy_command_pool.expect("loaded")(consumer.handle, consumer.pool, ptr::null());
    }
    // SAFETY: all child objects destroyed.
    unsafe { producer.destroy_device.expect("loaded")(producer.handle, ptr::null()) };
    // SAFETY: all child objects destroyed.
    unsafe { consumer.destroy_device.expect("loaded")(consumer.handle, ptr::null()) };
    // SAFETY: both devices destroyed.
    unsafe { destroy_instance(instance, ptr::null()) };
    android_logger_close();
    require(lib.close().is_ok(), "dlclose");

    let after = open_fd_count().unwrap_or_else(|e| die(e));
    outln(format_args!("file descriptors {before} -> {after}"));
    if before != after {
        dump_fds();
    }
    if allow_stock || expect.fds_checked() {
        require(before == after, "fd leak");
    } else if before != after {
        outln(format_args!(
            "file descriptors held by the driver, which stays loaded (glibc-shim): listed above"
        ));
    }
    outln(format_args!(
        "PASS: {total} cross-device GPU-copy words, DMA-BUF ownership and SYNC_FD semaphore/fence round trips; no image presentation tested"
    ));
}
