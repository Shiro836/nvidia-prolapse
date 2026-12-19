// SPDX-License-Identifier: MIT
//! Real-GPU end-to-end tests for `libnv_framegen.so` (MIT `openfg` FFX Optical Flow + `ui_mask` +
//! BSD-3-Clause Qualcomm SGSR 1 + HUD/Toast) and windowless `nvpresent-daemon` Smooth Motion IPC.
//!
//! Marked `#[ignore]` so `cargo test --workspace` stays GPU-free; executed via `tools/gpu-run`.

#![cfg(not(target_os = "android"))]
#![expect(
    clippy::too_many_lines,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "GPU E2E test harness prints pass timings/PSNR and computes pixel metrics"
)]

use std::{
    ffi::{CStr, c_void},
    os::fd::{AsRawFd as _, FromRawFd, OwnedFd},
    path::PathBuf,
    process::{Command, Stdio},
    ptr,
    time::{Duration, Instant},
};

use framegen_sys::{self as vk, vk_null};
use nv_framegen::{
    nv_fg_abi_version, nv_fg_create, nv_fg_destroy, nv_fg_get_stats, nv_fg_process_frame,
    nv_fg_register_output_ring, nv_fg_set_config, nv_fg_show_toast,
    os::{SharedLib, ptr_to_fn},
};
use nv_rm_core::conv::{const_u32_from_usize, u64_from_usize, usize_from_u32};

const NVIDIA_VENDOR_ID: u32 = 0x10de;

/// Minimal host Vulkan helper for allocating exportable LINEAR `dma-buf` images and reading/writing pixels.
struct TestVk {
    _lib: SharedLib,
    instance: vk::VkInstance,
    device: vk::VkDevice,
    queue: vk::VkQueue,
    cmd_pool: vk::VkCommandPool,
    mem_props: vk::VkPhysicalDeviceMemoryProperties,
    destroy_instance: vk::PFN_vkDestroyInstance,
    destroy_device: vk::PFN_vkDestroyDevice,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    create_image: vk::PFN_vkCreateImage,
    destroy_image: vk::PFN_vkDestroyImage,
    get_image_mem_req: vk::PFN_vkGetImageMemoryRequirements,
    get_image_subresource_layout: vk::PFN_vkGetImageSubresourceLayout,
    allocate_memory: vk::PFN_vkAllocateMemory,
    free_memory: vk::PFN_vkFreeMemory,
    bind_image_memory: vk::PFN_vkBindImageMemory,
    get_mem_fd: vk::PFN_vkGetMemoryFdKHR,
    create_buffer: vk::PFN_vkCreateBuffer,
    destroy_buffer: vk::PFN_vkDestroyBuffer,
    get_buf_mem_req: vk::PFN_vkGetBufferMemoryRequirements,
    bind_buffer_memory: vk::PFN_vkBindBufferMemory,
    map_memory: vk::PFN_vkMapMemory,
    unmap_memory: vk::PFN_vkUnmapMemory,
    destroy_cmd_pool: vk::PFN_vkDestroyCommandPool,
    alloc_cmd_bufs: vk::PFN_vkAllocateCommandBuffers,
    free_cmd_bufs: vk::PFN_vkFreeCommandBuffers,
    begin_cmd_buf: vk::PFN_vkBeginCommandBuffer,
    end_cmd_buf: vk::PFN_vkEndCommandBuffer,
    cmd_barrier: vk::PFN_vkCmdPipelineBarrier,
    cmd_copy_b2i: vk::PFN_vkCmdCopyBufferToImage,
    cmd_copy_i2b: vk::PFN_vkCmdCopyImageToBuffer,
    queue_submit: vk::PFN_vkQueueSubmit,
    queue_wait_idle: vk::PFN_vkQueueWaitIdle,
}

struct ExportedDmabuf {
    id: u64,
    fd: OwnedFd,
    image: vk::VkImage,
    memory: vk::VkDeviceMemory,
    width: u32,
    height: u32,
    stride: u32,
    drm_format: u32,
}

impl ExportedDmabuf {
    fn desc(&self) -> vk::nv_fg_dmabuf_t {
        vk::nv_fg_dmabuf_t {
            buffer_id: self.id,
            prime_fd: self.fd.as_raw_fd(),
            width: self.width,
            height: self.height,
            stride: self.stride,
            offset: 0,
            drm_format: self.drm_format,
            modifier: vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_LINEAR,
        }
    }
}

impl TestVk {
    fn new() -> Self {
        let lib = SharedLib::open("libvulkan.so.1").expect("open libvulkan.so.1");
        // SAFETY: `vkGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
        let gipa: vk::PFN_vkGetInstanceProcAddr =
            unsafe { lib.sym_fn(c"vkGetInstanceProcAddr").expect("gipa") };
        let gipa_fn = gipa.expect("non-null gipa");
        let load_i = |inst: vk::VkInstance, name: &CStr| -> *const c_void {
            // SAFETY: valid gipa and NUL-terminated name.
            unsafe { gipa_fn(inst, name.as_ptr()) }.expect("vk inst fn") as *const c_void
        };

        let app_info = vk::VkApplicationInfo {
            sType: vk::VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"fg_e2e".as_ptr(),
            applicationVersion: 1,
            pEngineName: c"fg_e2e".as_ptr(),
            engineVersion: 1,
            apiVersion: vk::FRAMEGEN_SYS_VK_API_VERSION_1_1,
        };
        let ici = vk::VkInstanceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &raw const app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        // SAFETY: matches `PFN_vkCreateInstance`.
        let create_inst: vk::PFN_vkCreateInstance =
            unsafe { ptr_to_fn(load_i(ptr::null_mut(), c"vkCreateInstance")) };
        let mut instance: vk::VkInstance = ptr::null_mut();
        // SAFETY: `ici` is valid.
        let r = unsafe { create_inst.expect("ci")(&raw const ici, ptr::null(), &raw mut instance) };
        assert_eq!(r, vk::VK_SUCCESS);

        // SAFETY: matches `PFN_vkDestroyInstance`.
        let destroy_instance: vk::PFN_vkDestroyInstance =
            unsafe { ptr_to_fn(load_i(instance, c"vkDestroyInstance")) };
        // SAFETY: matches `PFN_vkEnumeratePhysicalDevices`.
        let enum_phys: vk::PFN_vkEnumeratePhysicalDevices =
            unsafe { ptr_to_fn(load_i(instance, c"vkEnumeratePhysicalDevices")) };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceProperties`.
        let get_props: vk::PFN_vkGetPhysicalDeviceProperties =
            unsafe { ptr_to_fn(load_i(instance, c"vkGetPhysicalDeviceProperties")) };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceQueueFamilyProperties`.
        let get_qfs: vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties = unsafe {
            ptr_to_fn(load_i(
                instance,
                c"vkGetPhysicalDeviceQueueFamilyProperties",
            ))
        };
        // SAFETY: matches `PFN_vkGetPhysicalDeviceMemoryProperties`.
        let get_mp: vk::PFN_vkGetPhysicalDeviceMemoryProperties =
            unsafe { ptr_to_fn(load_i(instance, c"vkGetPhysicalDeviceMemoryProperties")) };
        // SAFETY: matches `PFN_vkCreateDevice`.
        let create_dev: vk::PFN_vkCreateDevice =
            unsafe { ptr_to_fn(load_i(instance, c"vkCreateDevice")) };
        // SAFETY: matches `PFN_vkGetDeviceProcAddr`.
        let get_dev_proc: vk::PFN_vkGetDeviceProcAddr =
            unsafe { ptr_to_fn(load_i(instance, c"vkGetDeviceProcAddr")) };

        let mut count = 0u32;
        // SAFETY: querying device count.
        let r = unsafe { enum_phys.expect("ep")(instance, &raw mut count, ptr::null_mut()) };
        assert_eq!(r, vk::VK_SUCCESS);
        let mut phys_list = vec![ptr::null_mut(); usize_from_u32(count)];
        // SAFETY: `phys_list` has length `count`.
        let r = unsafe { enum_phys.expect("ep")(instance, &raw mut count, phys_list.as_mut_ptr()) };
        assert_eq!(r, vk::VK_SUCCESS);
        let mut phys = ptr::null_mut();
        for &d in &phys_list {
            // SAFETY: plain C struct.
            let mut props: vk::VkPhysicalDeviceProperties = unsafe { core::mem::zeroed() };
            // SAFETY: `d` is valid.
            unsafe { get_props.expect("gp")(d, &raw mut props) };
            if props.vendorID == NVIDIA_VENDOR_ID {
                phys = d;
                break;
            }
        }
        assert!(!phys.is_null(), "NVIDIA GPU (0x10de) required for E2E test");

        let mut qf_count = 0u32;
        // SAFETY: querying queue family count.
        unsafe { get_qfs.expect("qf")(phys, &raw mut qf_count, ptr::null_mut()) };
        // SAFETY: plain C struct.
        let zero_qf: vk::VkQueueFamilyProperties = unsafe { core::mem::zeroed() };
        let mut qfs = vec![zero_qf; usize_from_u32(qf_count)];
        // SAFETY: `qfs` has length `qf_count`.
        unsafe { get_qfs.expect("qf")(phys, &raw mut qf_count, qfs.as_mut_ptr()) };
        let qfam = qfs
            .iter()
            .position(|q| (q.queueFlags & vk::VK_QUEUE_GRAPHICS_BIT) != 0)
            .expect("gfx queue") as u32;

        // SAFETY: plain C struct.
        let mut mem_props: vk::VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
        // SAFETY: querying memory properties.
        unsafe { get_mp.expect("mp")(phys, &raw mut mem_props) };

        let prio = 1.0f32;
        let qci = vk::VkDeviceQueueCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: qfam,
            queueCount: 1,
            pQueuePriorities: &raw const prio,
        };
        let exts = [
            c"VK_KHR_external_memory_fd".as_ptr(),
            c"VK_EXT_external_memory_dma_buf".as_ptr(),
            c"VK_EXT_image_drm_format_modifier".as_ptr(),
        ];
        let dci = vk::VkDeviceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: const_u32_from_usize(exts.len()),
            ppEnabledExtensionNames: exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device: vk::VkDevice = ptr::null_mut();
        // SAFETY: `dci` is valid.
        let r =
            unsafe { create_dev.expect("cd")(phys, &raw const dci, ptr::null(), &raw mut device) };
        assert_eq!(r, vk::VK_SUCCESS);

        let dev_proc_fn = get_dev_proc.expect("gdpa");
        macro_rules! ld {
            ($sym:literal) => {{
                // SAFETY: symbol literal matches its `vk::PFN_vk*` type.
                let raw = unsafe { dev_proc_fn(device, $sym.as_ptr()) }.expect("vk dev fn")
                    as *const c_void;
                // SAFETY: matches `PFN` type.
                unsafe { ptr_to_fn(raw) }
            }};
        }

        let get_queue: vk::PFN_vkGetDeviceQueue = ld!(c"vkGetDeviceQueue");
        let mut queue: vk::VkQueue = ptr::null_mut();
        // SAFETY: queue 0 on `qfam` exists.
        unsafe { get_queue.expect("gq")(device, qfam, 0, &raw mut queue) };

        let create_cmd_pool: vk::PFN_vkCreateCommandPool = ld!(c"vkCreateCommandPool");
        let cpci = vk::VkCommandPoolCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: qfam,
        };
        let mut cmd_pool: vk::VkCommandPool = vk_null();
        // SAFETY: `cpci` is valid.
        let r = unsafe {
            create_cmd_pool.expect("ccp")(device, &raw const cpci, ptr::null(), &raw mut cmd_pool)
        };
        assert_eq!(r, vk::VK_SUCCESS);

        Self {
            _lib: lib,
            instance,
            device,
            queue,
            cmd_pool,
            mem_props,
            destroy_instance,
            destroy_device: ld!(c"vkDestroyDevice"),
            device_wait_idle: ld!(c"vkDeviceWaitIdle"),
            create_image: ld!(c"vkCreateImage"),
            destroy_image: ld!(c"vkDestroyImage"),
            get_image_mem_req: ld!(c"vkGetImageMemoryRequirements"),
            get_image_subresource_layout: ld!(c"vkGetImageSubresourceLayout"),
            allocate_memory: ld!(c"vkAllocateMemory"),
            free_memory: ld!(c"vkFreeMemory"),
            bind_image_memory: ld!(c"vkBindImageMemory"),
            get_mem_fd: ld!(c"vkGetMemoryFdKHR"),
            create_buffer: ld!(c"vkCreateBuffer"),
            destroy_buffer: ld!(c"vkDestroyBuffer"),
            get_buf_mem_req: ld!(c"vkGetBufferMemoryRequirements"),
            bind_buffer_memory: ld!(c"vkBindBufferMemory"),
            map_memory: ld!(c"vkMapMemory"),
            unmap_memory: ld!(c"vkUnmapMemory"),
            destroy_cmd_pool: ld!(c"vkDestroyCommandPool"),
            alloc_cmd_bufs: ld!(c"vkAllocateCommandBuffers"),
            free_cmd_bufs: ld!(c"vkFreeCommandBuffers"),
            begin_cmd_buf: ld!(c"vkBeginCommandBuffer"),
            end_cmd_buf: ld!(c"vkEndCommandBuffer"),
            cmd_barrier: ld!(c"vkCmdPipelineBarrier"),
            cmd_copy_b2i: ld!(c"vkCmdCopyBufferToImage"),
            cmd_copy_i2b: ld!(c"vkCmdCopyImageToBuffer"),
            queue_submit: ld!(c"vkQueueSubmit"),
            queue_wait_idle: ld!(c"vkQueueWaitIdle"),
        }
    }

    fn find_mem(&self, bits: u32, props: u32) -> u32 {
        let count = usize_from_u32(self.mem_props.memoryTypeCount);
        for i in 0..count {
            if (bits & (1 << i)) != 0
                && (self.mem_props.memoryTypes[i].propertyFlags & props) == props
            {
                return i as u32;
            }
        }
        panic!("no matching memory type for bits=0x{bits:x} props=0x{props:x}");
    }

    fn create_dmabuf(&self, id: u64, width: u32, height: u32, drm_format: u32) -> ExportedDmabuf {
        let vk_fmt = if drm_format == vk::FRAMEGEN_SYS_DRM_FORMAT_ARGB8888 {
            vk::VK_FORMAT_B8G8R8A8_UNORM
        } else {
            vk::VK_FORMAT_R8G8B8A8_UNORM
        };
        let ext_mem = vk::VkExternalMemoryImageCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let linear_mod = vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_LINEAR;
        let mod_list = vk::VkImageDrmFormatModifierListCreateInfoEXT {
            sType: vk::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
            pNext: ptr::from_ref(&ext_mem).cast::<c_void>(),
            drmFormatModifierCount: 1,
            pDrmFormatModifiers: &raw const linear_mod,
        };
        let ici = vk::VkImageCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::from_ref(&mod_list).cast::<c_void>(),
            flags: 0,
            imageType: vk::VK_IMAGE_TYPE_2D,
            format: vk_fmt,
            extent: vk::VkExtent3D {
                width,
                height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: vk::VK_SAMPLE_COUNT_1_BIT,
            tiling: vk::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: vk::VkImage = vk_null();
        // SAFETY: `ici` and chained structs live for this call.
        let r = unsafe {
            self.create_image.expect("ci")(self.device, &raw const ici, ptr::null(), &raw mut image)
        };
        assert_eq!(r, vk::VK_SUCCESS);

        let mut req = vk::VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `image` is valid.
        unsafe { self.get_image_mem_req.expect("req")(self.device, image, &raw mut req) };

        let sub = vk::VkImageSubresource {
            aspectMask: vk::VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
            mipLevel: 0,
            arrayLayer: 0,
        };
        let mut layout = vk::VkSubresourceLayout {
            offset: 0,
            size: 0,
            rowPitch: 0,
            arrayPitch: 0,
            depthPitch: 0,
        };
        // SAFETY: `image` uses DRM format modifier tiling.
        unsafe {
            self.get_image_subresource_layout.expect("lay")(
                self.device,
                image,
                &raw const sub,
                &raw mut layout,
            );
        }

        let exp_alloc = vk::VkExportMemoryAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            handleTypes: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let ded = vk::VkMemoryDedicatedAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: ptr::from_ref(&exp_alloc).cast::<c_void>(),
            image,
            buffer: vk_null(),
        };
        let mem_idx = self.find_mem(req.memoryTypeBits, vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        let mai = vk::VkMemoryAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::from_ref(&ded).cast::<c_void>(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: vk::VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        let r = unsafe {
            self.allocate_memory.expect("am")(
                self.device,
                &raw const mai,
                ptr::null(),
                &raw mut memory,
            )
        };
        assert_eq!(r, vk::VK_SUCCESS);
        // SAFETY: binding memory to image.
        let r = unsafe { self.bind_image_memory.expect("bm")(self.device, image, memory, 0) };
        assert_eq!(r, vk::VK_SUCCESS);

        let fd_info = vk::VkMemoryGetFdInfoKHR {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            memory,
            handleType: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut raw_fd: i32 = -1;
        // SAFETY: exporting dma-buf fd.
        let r = unsafe {
            self.get_mem_fd.expect("gfd")(self.device, &raw const fd_info, &raw mut raw_fd)
        };
        assert_eq!(r, vk::VK_SUCCESS);
        assert!(raw_fd >= 0);
        // SAFETY: `raw_fd` is newly exported and owned by us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        ExportedDmabuf {
            id,
            fd,
            image,
            memory,
            width,
            height,
            stride: u32::try_from(layout.rowPitch).expect("stride"),
            drm_format,
        }
    }

    fn destroy_dmabuf(&self, d: ExportedDmabuf) {
        // SAFETY: image belongs to `self.device`.
        unsafe { self.destroy_image.expect("di")(self.device, d.image, ptr::null()) };
        // SAFETY: memory belongs to `self.device`.
        unsafe { self.free_memory.expect("fm")(self.device, d.memory, ptr::null()) };
        drop(d.fd);
    }

    fn upload_rgba(&self, target: &ExportedDmabuf, pixels: &[u8]) {
        self.transfer_pixels(target, Some(pixels), None);
    }

    fn download_rgba(&self, source: &ExportedDmabuf) -> Vec<u8> {
        let mut out = vec![0u8; usize_from_u32(source.width) * usize_from_u32(source.height) * 4];
        self.transfer_pixels(source, None, Some(&mut out));
        out
    }

    fn transfer_pixels(
        &self,
        img: &ExportedDmabuf,
        src_bytes: Option<&[u8]>,
        mut dst_bytes: Option<&mut [u8]>,
    ) {
        let byte_len = usize_from_u32(img.width) * usize_from_u32(img.height) * 4;
        let bci = vk::VkBufferCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: u64_from_usize(byte_len),
            usage: vk::VK_BUFFER_USAGE_TRANSFER_SRC_BIT | vk::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf: vk::VkBuffer = vk_null();
        // SAFETY: `bci` is valid.
        let r = unsafe {
            self.create_buffer.expect("cb")(self.device, &raw const bci, ptr::null(), &raw mut buf)
        };
        assert_eq!(r, vk::VK_SUCCESS);
        let mut req = vk::VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: `buf` is valid.
        unsafe { self.get_buf_mem_req.expect("breq")(self.device, buf, &raw mut req) };
        let mem_idx = self.find_mem(
            req.memoryTypeBits,
            vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        );
        let mai = vk::VkMemoryAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut mem: vk::VkDeviceMemory = vk_null();
        // SAFETY: `mai` is valid.
        let r = unsafe {
            self.allocate_memory.expect("am")(
                self.device,
                &raw const mai,
                ptr::null(),
                &raw mut mem,
            )
        };
        assert_eq!(r, vk::VK_SUCCESS);
        // SAFETY: binding memory to buffer.
        let r = unsafe { self.bind_buffer_memory.expect("bbm")(self.device, buf, mem, 0) };
        assert_eq!(r, vk::VK_SUCCESS);
        let mut mapped: *mut c_void = ptr::null_mut();
        // SAFETY: mapping host-visible buffer.
        let r = unsafe {
            self.map_memory.expect("mm")(
                self.device,
                mem,
                0,
                u64_from_usize(byte_len),
                0,
                &raw mut mapped,
            )
        };
        assert_eq!(r, vk::VK_SUCCESS);

        if let Some(src) = src_bytes {
            // SAFETY: `mapped` has `byte_len` bytes.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), mapped.cast::<u8>(), byte_len) };
        }

        let cbai = vk::VkCommandBufferAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.cmd_pool,
            level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd: vk::VkCommandBuffer = ptr::null_mut();
        // SAFETY: allocating one command buffer.
        let r = unsafe {
            self.alloc_cmd_bufs.expect("acb")(self.device, &raw const cbai, &raw mut cmd)
        };
        assert_eq!(r, vk::VK_SUCCESS);
        let bi = vk::VkCommandBufferBeginInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        assert_eq!(
            // SAFETY: beginning command buffer.
            unsafe { self.begin_cmd_buf.expect("bcb")(cmd, &raw const bi) },
            vk::VK_SUCCESS
        );

        let region = vk::VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            imageOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: vk::VkExtent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            },
        };

        let is_upload = src_bytes.is_some();
        let mid_layout = if is_upload {
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        } else {
            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        };
        let b1 = vk::VkImageMemoryBarrier {
            sType: vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: 0,
            dstAccessMask: if is_upload {
                vk::VK_ACCESS_TRANSFER_WRITE_BIT
            } else {
                vk::VK_ACCESS_TRANSFER_READ_BIT
            },
            oldLayout: if is_upload {
                vk::VK_IMAGE_LAYOUT_UNDEFINED
            } else {
                vk::VK_IMAGE_LAYOUT_GENERAL
            },
            newLayout: mid_layout,
            srcQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: img.image,
            subresourceRange: vk::VkImageSubresourceRange {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        // SAFETY: recording barrier.
        unsafe {
            self.cmd_barrier.expect("bar")(
                cmd,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const b1,
            );
        }

        if is_upload {
            // SAFETY: copying staging buffer into image.
            unsafe {
                self.cmd_copy_b2i.expect("b2i")(
                    cmd,
                    buf,
                    img.image,
                    mid_layout,
                    1,
                    &raw const region,
                );
            }
        } else {
            // SAFETY: copying image into staging buffer.
            unsafe {
                self.cmd_copy_i2b.expect("i2b")(
                    cmd,
                    img.image,
                    mid_layout,
                    buf,
                    1,
                    &raw const region,
                );
            }
        }

        let b2 = vk::VkImageMemoryBarrier {
            sType: vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: if is_upload {
                vk::VK_ACCESS_TRANSFER_WRITE_BIT
            } else {
                vk::VK_ACCESS_TRANSFER_READ_BIT
            },
            dstAccessMask: vk::VK_ACCESS_MEMORY_READ_BIT,
            oldLayout: mid_layout,
            newLayout: vk::VK_IMAGE_LAYOUT_GENERAL,
            srcQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: img.image,
            subresourceRange: b1.subresourceRange,
        };
        // SAFETY: recording post-transfer barrier.
        unsafe {
            self.cmd_barrier.expect("bar")(
                cmd,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const b2,
            );
        }
        assert_eq!(
            // SAFETY: ending command buffer.
            unsafe { self.end_cmd_buf.expect("ecb")(cmd) },
            vk::VK_SUCCESS
        );

        let si = vk::VkSubmitInfo {
            sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &raw const cmd,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: submitting staging transfer on test queue.
        let r = unsafe { self.queue_submit.expect("qs")(self.queue, 1, &raw const si, vk_null()) };
        assert_eq!(r, vk::VK_SUCCESS);
        assert_eq!(
            // SAFETY: waiting for test transfer to complete.
            unsafe { self.queue_wait_idle.expect("qwi")(self.queue) },
            vk::VK_SUCCESS
        );

        if let Some(dst) = dst_bytes.as_mut() {
            // SAFETY: transfer completed; `mapped` holds `byte_len` bytes.
            unsafe { ptr::copy_nonoverlapping(mapped.cast::<u8>(), dst.as_mut_ptr(), byte_len) };
        }

        // SAFETY: freeing temporary command buffer, unmapping and freeing staging buffer.
        unsafe { self.free_cmd_bufs.expect("fcb")(self.device, self.cmd_pool, 1, &raw const cmd) };
        // SAFETY: unmapping buffer memory.
        unsafe { self.unmap_memory.expect("um")(self.device, mem) };
        // SAFETY: destroying staging buffer.
        unsafe { self.destroy_buffer.expect("db")(self.device, buf, ptr::null()) };
        // SAFETY: freeing staging buffer memory.
        unsafe { self.free_memory.expect("fm")(self.device, mem, ptr::null()) };
    }
}

impl Drop for TestVk {
    fn drop(&mut self) {
        // SAFETY: waiting device idle before cleanup.
        let _r: vk::VkResult = unsafe { self.device_wait_idle.expect("dwi")(self.device) };
        // SAFETY: destroying test command pool.
        unsafe { self.destroy_cmd_pool.expect("dcp")(self.device, self.cmd_pool, ptr::null()) };
        // SAFETY: destroying test device.
        unsafe { self.destroy_device.expect("dd")(self.device, ptr::null()) };
        // SAFETY: destroying test instance.
        unsafe { self.destroy_instance.expect("di")(self.instance, ptr::null()) };
    }
}

fn wait_and_close_fence(fd: i32) {
    if fd < 0 {
        return;
    }
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: polling a valid sync_file fd with 2 s bounded timeout.
    let rc = unsafe { libc::poll(&raw mut pfd, 1, 2000) };
    // SAFETY: closing caller-owned exported fence fd.
    let _c: i32 = unsafe { libc::close(fd) };
    assert!(
        rc > 0,
        "sync_file fence fd {fd} did not signal within 2s (rc={rc})"
    );
}

/// Render a synthetic scene: textured dark background + bright textured 96x96 block at `box_x`
/// + static high-contrast HUD bar at top-left `(16..180, 16..48)`.
fn render_moving_scene(width: u32, height: u32, box_x: i32, with_hud_bar: bool) -> Vec<u8> {
    let mut buf = vec![0u8; usize_from_u32(width) * usize_from_u32(height) * 4];
    let box_y = (height.cast_signed() / 2) - 48;
    let box_sz = 96i32;

    for y in 0..height {
        for x in 0..width {
            let xi = x.cast_signed();
            let yi = y.cast_signed();
            // Subtle dark background gradient.
            let mut r = (24 + ((x * 20) / width.max(1))) as u8;
            let mut g = (28 + ((y * 20) / height.max(1))) as u8;
            let mut b = 36u8;

            // Bright textured moving square (rich interior detail for optical flow).
            if xi >= box_x && xi < box_x + box_sz && yi >= box_y && yi < box_y + box_sz {
                let lx = (xi - box_x) as u32;
                let ly = (yi - box_y) as u32;
                let checker = (((lx / 8) + (ly / 8)) & 1) == 0;
                r = if checker { 245 } else { 190 };
                g = if checker { 235 } else { 145 };
                b = if checker { 80 } else { 220 };
            }

            // Static high-contrast HUD bar at top-left (for `ui_mask` verification).
            if with_hud_bar && (16..180).contains(&x) && (16..48).contains(&y) {
                let stripe = ((x / 4) & 1) == 0;
                let v = if stripe { 250u8 } else { 12u8 };
                r = v;
                g = v;
                b = v;
            }

            let idx = (usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)) * 4;
            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = 255;
        }
    }
    buf
}

/// Render a completely different scene for hard scene-cut testing.
fn render_cut_scene(width: u32, height: u32) -> Vec<u8> {
    let mut buf = vec![0u8; usize_from_u32(width) * usize_from_u32(height) * 4];
    for y in 0..height {
        for x in 0..width {
            let idx = (usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)) * 4;
            let band = ((y / 16) & 1) == 0;
            buf[idx] = if band { 220 } else { 40 };
            buf[idx + 1] = if band { 60 } else { 200 };
            buf[idx + 2] = if band { 180 } else { 230 };
            buf[idx + 3] = 255;
        }
    }
    buf
}

fn region_mae(a: &[u8], b: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)) * 4;
            for c in 0..3 {
                sum += (f64::from(a[idx + c]) - f64::from(b[idx + c])).abs();
            }
            cnt += 3;
        }
    }
    sum / (cnt.max(1) as f64)
}

fn bright_box_centroid_x(pixels: &[u8], width: u32, height: u32) -> f64 {
    let y0 = (height / 2).saturating_sub(64);
    let y1 = ((height / 2) + 64).min(height);
    let mut wx = 0.0f64;
    let mut wsum = 0.0f64;
    for y in y0..y1 {
        for x in 0..width {
            let idx = (usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)) * 4;
            let luma = 0.2126 * f64::from(pixels[idx])
                + 0.7152 * f64::from(pixels[idx + 1])
                + 0.0722 * f64::from(pixels[idx + 2]);
            if luma > 120.0 {
                wx += f64::from(x) * luma;
                wsum += luma;
            }
        }
    }
    if wsum > 0.0 { wx / wsum } else { -1.0 }
}

fn psnr_from_mse(a: &[u8], b: &[u8], width: u32, y0: u32, y1: u32) -> f64 {
    let mut mse = 0.0f64;
    let mut cnt = 0u64;
    for y in y0..y1 {
        for x in 0..width {
            let idx = (usize_from_u32(y) * usize_from_u32(width) + usize_from_u32(x)) * 4;
            for c in 0..3 {
                let d = f64::from(a[idx + c]) - f64::from(b[idx + c]);
                mse += d * d;
            }
            cnt += 3;
        }
    }
    mse /= cnt.max(1) as f64;
    if mse <= 1e-6 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

#[test]
#[ignore = "requires host NVIDIA GPU; run via tools/gpu-run"]
fn test_a_ffx_optical_flow_ui_mask_sgsr1_hud_and_passthrough() {
    assert_eq!(nv_fg_abi_version(), vk::NV_FRAMEGEN_ABI_VERSION);
    let tvk = TestVk::new();
    let w = 512u32;
    let h = 512u32;
    let fmt = vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888;

    let inputs: Vec<ExportedDmabuf> = (0..2)
        .map(|i| tvk.create_dmabuf(100 + i, w, h, fmt))
        .collect();
    let ring: Vec<ExportedDmabuf> = (0..6)
        .map(|i| tvk.create_dmabuf(200 + i, w, h, fmt))
        .collect();
    let ring_descs: Vec<vk::nv_fg_dmabuf_t> = ring.iter().map(ExportedDmabuf::desc).collect();

    // 1. Passthrough when OFF.
    let off_cfg = vk::nv_fg_config_t {
        mode: vk::NV_FG_MODE_OFF,
        upscale: vk::NV_FG_UPSCALE_OFF,
        hud: vk::NV_FG_HUD_OFF,
        sharpness: 2.0,
        display_hz: 120.0,
        auto_bypass_pct: 95,
    };
    // SAFETY: valid config struct.
    let ctx = unsafe { nv_fg_create(&raw const off_cfg) };
    assert!(!ctx.is_null());
    // SAFETY: valid ctx and ring descriptors.
    let rc =
        unsafe { nv_fg_register_output_ring(ctx, ring_descs.as_ptr(), ring_descs.len() as u32) };
    assert_eq!(rc, 0);

    let in0 = inputs[0].desc();
    let mut res = zero_result();
    // SAFETY: valid ctx, input, out pointers.
    let rc =
        unsafe { nv_fg_process_frame(ctx, &raw const in0, -1, 1_000_000_000, 0, &raw mut res) };
    assert_eq!(rc, 0);
    assert_eq!(res.action, vk::NV_FG_ACTION_PASSTHROUGH);
    assert_eq!(res.bypass_reason, vk::NV_FG_BYPASS_OFF);

    // 2. MIT openfg FFX Optical Flow 2x + static UI mask verification.
    let flow_cfg = vk::nv_fg_config_t {
        mode: vk::NV_FG_MODE_OPTICAL_FLOW,
        upscale: vk::NV_FG_UPSCALE_OFF,
        hud: vk::NV_FG_HUD_OFF,
        sharpness: 2.0,
        display_hz: 120.0,
        auto_bypass_pct: 95,
    };
    // SAFETY: valid ctx and config.
    let rc = unsafe { nv_fg_set_config(ctx, &raw const flow_cfg) };
    assert_eq!(rc, 0);

    let mut t_ns = 2_000_000_000u64;
    let mut best_psnr_interp = 0.0f64;
    let mut best_psnr_hold = 0.0f64;
    let mut hud_mae = 999.0f64;
    let mut observed_centroid_err = 999.0f64;

    for frame in 0..6i32 {
        let bx = 48 + frame * 32;
        let pixels = render_moving_scene(w, h, bx, true);
        let in_slot = (frame as usize) % inputs.len();
        tvk.upload_rgba(&inputs[in_slot], &pixels);
        let in_desc = inputs[in_slot].desc();

        let mut fres = zero_result();
        // SAFETY: valid pointers.
        let rc =
            unsafe { nv_fg_process_frame(ctx, &raw const in_desc, -1, t_ns, 0, &raw mut fres) };
        assert_eq!(rc, 0);
        t_ns += 16_666_667;

        if frame == 0 {
            assert_eq!(fres.gen_count, 0);
            assert_eq!(fres.bypass_reason, vk::NV_FG_BYPASS_WARMUP);
            wait_and_close_fence(fres.real_fence);
        } else {
            assert_eq!(fres.action, vk::NV_FG_ACTION_INTERPOLATED);
            assert_eq!(fres.gen_count, 1);
            assert_eq!(fres.gen_delays_ns[0], 0);
            assert!(fres.real_delay_ns > 0);
            wait_and_close_fence(fres.gen_fences[0]);
            wait_and_close_fence(fres.real_fence);

            if frame == 4 {
                let gen_px = tvk.download_rgba(&ring[usize_from_u32(fres.gen_slots[0])]);
                let gt_mid = render_moving_scene(w, h, bx - 16, true);
                let hold_b = pixels;
                best_psnr_interp = psnr_from_mse(&gen_px, &gt_mid, w, 96, h);
                best_psnr_hold = psnr_from_mse(&hold_b, &gt_mid, w, 96, h);
                let interp_mae = region_mae(&gen_px, &gt_mid, w, 0, 96, w, h);
                let hold_mae = region_mae(&hold_b, &gt_mid, w, 0, 96, w, h);
                hud_mae = region_mae(&gen_px, &gt_mid, w, 20, 20, 176, 44);
                let expected_cx = f64::from(bx - 16) + 47.5;
                let got_cx = bright_box_centroid_x(&gen_px, w, h);
                observed_centroid_err = (got_cx - expected_cx).abs();
                println!(
                    "Test A [FFX OF 2x]: interp_PSNR={best_psnr_interp:.2} dB vs hold_PSNR={best_psnr_hold:.2} dB (interp_MAE={interp_mae:.2} vs hold_MAE={hold_mae:.2}), centroid_x={got_cx:.1} (expected {expected_cx:.1}, err={observed_centroid_err:.1} px), hud_MAE={hud_mae:.2}/255"
                );
            }
        }
    }

    assert!(
        best_psnr_interp > best_psnr_hold + 2.0,
        "FFX Optical Flow midpoint must beat static hold by >2 dB (interp={best_psnr_interp:.2}, hold={best_psnr_hold:.2})"
    );
    assert!(
        observed_centroid_err < 6.0,
        "FFX Optical Flow box centroid error too large: {observed_centroid_err:.1} px"
    );
    assert!(
        hud_mae < 4.0,
        "ui_mask must preserve static HUD unwarped (hud_MAE={hud_mae:.2})"
    );

    // 3. Hard scene cut test: switch abruptly to a completely different frame.
    let cut_px = render_cut_scene(w, h);
    tvk.upload_rgba(&inputs[0], &cut_px);
    let in_cut = inputs[0].desc();
    let mut cut_res = zero_result();
    // SAFETY: valid pointers.
    let rc = unsafe { nv_fg_process_frame(ctx, &raw const in_cut, -1, t_ns, 0, &raw mut cut_res) };
    assert_eq!(rc, 0);
    t_ns += 16_666_667;
    wait_and_close_fence(cut_res.gen_fences[0]);
    wait_and_close_fence(cut_res.real_fence);
    let cut_gen = tvk.download_rgba(&ring[usize_from_u32(cut_res.gen_slots[0])]);
    let cut_mae_vs_b = region_mae(&cut_gen, &cut_px, w, 0, 0, w, h);
    println!("Test A [Scene Cut]: generated vs Frame B MAE={cut_mae_vs_b:.2}/255");
    assert!(
        cut_mae_vs_b < 8.0,
        "hard scene cut must fall back cleanly to Frame B (MAE={cut_mae_vs_b:.2})"
    );

    // 4. SGSR 1 upscaling (256x256 -> 512x512) + HUD Compact + Toast.
    let small_in = tvk.create_dmabuf(300, 256, 256, fmt);
    let small_px = render_moving_scene(256, 256, 80, false);
    tvk.upload_rgba(&small_in, &small_px);

    let sgsr_hud_cfg = vk::nv_fg_config_t {
        mode: vk::NV_FG_MODE_OFF,
        upscale: vk::NV_FG_UPSCALE_SGSR1,
        hud: vk::NV_FG_HUD_COMPACT,
        sharpness: 2.0,
        display_hz: 120.0,
        auto_bypass_pct: 95,
    };
    // SAFETY: valid ctx and config.
    assert_eq!(unsafe { nv_fg_set_config(ctx, &raw const sgsr_hud_cfg) }, 0);
    // SAFETY: valid ctx and NUL-terminated toast text.
    let rc = unsafe { nv_fg_show_toast(ctx, c"Frame Gen: Optical Flow 2x".as_ptr(), 2500) };
    assert_eq!(rc, 0);

    let small_desc = small_in.desc();
    let mut hud_diff = 0.0f64;
    for _ in 0..5 {
        let mut sres = zero_result();
        // SAFETY: valid pointers.
        let rc =
            unsafe { nv_fg_process_frame(ctx, &raw const small_desc, -1, t_ns, 0, &raw mut sres) };
        assert_eq!(rc, 0);
        t_ns += 16_666_667;
        assert_eq!(sres.action, vk::NV_FG_ACTION_PROCESSED_ONLY);
        wait_and_close_fence(sres.real_fence);
        let out_px = tvk.download_rgba(&ring[usize_from_u32(sres.real_slot)]);
        // Top-right pill region vs clean background must differ (HUD/toast rendered).
        let bg_ref = render_moving_scene(w, h, 160, false);
        hud_diff = region_mae(&out_px, &bg_ref, w, w - 240, 44, w - 24, 80);
    }
    assert!(
        hud_diff > 5.0,
        "HUD/toast pill must be visible in top-right region (diff={hud_diff:.2})"
    );

    let mut stats = zero_stats();
    // SAFETY: valid pointers.
    assert_eq!(unsafe { nv_fg_get_stats(ctx, &raw mut stats) }, 0);
    println!(
        "Test A [Stats]: flow_gpu_us={:.1} us, upscale_gpu_us={:.1} us, real_frames={}, gen_frames={}, scene_cuts={}",
        stats.flow_gpu_us,
        stats.upscale_gpu_us,
        stats.real_frames,
        stats.generated_frames,
        stats.scene_cuts
    );
    assert!(stats.generated_frames >= 5);
    assert!(stats.scene_cuts >= 1, "SCD must record the hard scene cut");

    // SAFETY: destroying context before freeing dma-bufs.
    unsafe { nv_fg_destroy(ctx) };
    tvk.destroy_dmabuf(small_in);
    for d in inputs {
        tvk.destroy_dmabuf(d);
    }
    for d in ring {
        tvk.destroy_dmabuf(d);
    }
}

#[test]
#[ignore = "requires host NVIDIA RTX 40/50 GPU + libnvidia-present.so; run via tools/gpu-run"]
fn test_b_smooth_motion_windowless_ipc_e2e() {
    let tvk = TestVk::new();
    let fmt = vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888;
    let w = 512u32;
    let h = 512u32;

    let sock_dir = PathBuf::from("/tmp");
    let pid = std::process::id();
    let sock_path = sock_dir.join(format!("nvpresent-fg-e2e-{pid}.sock"));
    let missing_sock = sock_dir.join(format!("nvpresent-fg-missing-{pid}.sock"));

    // 1. Verify explicit SMOOTH_MOTION fails loudly (NO silent fallback) when daemon is absent.
    // SAFETY: single-threaded test setup.
    unsafe { std::env::set_var("NV_FRAMEGEN_SOCKET", &missing_sock) };
    let sm_cfg = vk::nv_fg_config_t {
        mode: vk::NV_FG_MODE_SMOOTH_MOTION,
        upscale: vk::NV_FG_UPSCALE_OFF,
        hud: vk::NV_FG_HUD_OFF,
        sharpness: 2.0,
        display_hz: 120.0,
        auto_bypass_pct: 95,
    };
    let in_probe = tvk.create_dmabuf(500, w, h, fmt);
    let ring_probe: Vec<ExportedDmabuf> = (0..6)
        .map(|i| tvk.create_dmabuf(600 + i, w, h, fmt))
        .collect();
    let ring_probe_descs: Vec<vk::nv_fg_dmabuf_t> =
        ring_probe.iter().map(ExportedDmabuf::desc).collect();

    // SAFETY: valid config.
    let fail_ctx = unsafe { nv_fg_create(&raw const sm_cfg) };
    assert!(!fail_ctx.is_null());
    // SAFETY: valid ring.
    let rc = unsafe {
        nv_fg_register_output_ring(
            fail_ctx,
            ring_probe_descs.as_ptr(),
            ring_probe_descs.len() as u32,
        )
    };
    assert_eq!(rc, 0);
    let in_p_desc = in_probe.desc();
    let mut fail_res = zero_result();
    // SAFETY: valid pointers.
    let fail_rc = unsafe {
        nv_fg_process_frame(
            fail_ctx,
            &raw const in_p_desc,
            -1,
            1_000_000_000,
            0,
            &raw mut fail_res,
        )
    };
    assert_eq!(
        fail_rc,
        -libc::ENODEV,
        "explicit SMOOTH_MOTION must fail loudly with -ENODEV when daemon is absent"
    );
    // SAFETY: destroying test context.
    unsafe { nv_fg_destroy(fail_ctx) };

    // 2. Launch windowless `nvpresent-daemon` with DISPLAY and WAYLAND_DISPLAY UNSET!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let daemon_bin = repo_root.join("target/release/nvpresent-daemon");
    assert!(
        daemon_bin.exists(),
        "build nvpresent-daemon first: {}",
        daemon_bin.display()
    );

    let mut daemon = Command::new(&daemon_bin)
        .arg("--socket")
        .arg(&sock_path)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn windowless nvpresent-daemon");

    let wait_deadline = Instant::now() + Duration::from_secs(3);
    while !sock_path.exists() && Instant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(sock_path.exists(), "nvpresent-daemon did not create socket");

    // SAFETY: single-threaded test setting socket env override.
    unsafe { std::env::set_var("NV_FRAMEGEN_SOCKET", &sock_path) };

    // 3. Feed 8 frames of +32 px/frame moving square -> verify +16 px neural midpoint!
    let inputs: Vec<ExportedDmabuf> = (0..2)
        .map(|i| tvk.create_dmabuf(700 + i, w, h, fmt))
        .collect();
    // SAFETY: valid config.
    let ctx = unsafe { nv_fg_create(&raw const sm_cfg) };
    assert!(!ctx.is_null());
    // SAFETY: valid ring.
    let rc = unsafe {
        nv_fg_register_output_ring(
            ctx,
            ring_probe_descs.as_ptr(),
            ring_probe_descs.len() as u32,
        )
    };
    assert_eq!(rc, 0);

    let mut t_ns = 1_000_000_000u64;
    let mut midpoint_hits = 0u32;
    for frame in 0..8i32 {
        let bx = 32 + frame * 32;
        let px = render_moving_scene(w, h, bx, false);
        let in_slot = (frame as usize) % inputs.len();
        tvk.upload_rgba(&inputs[in_slot], &px);
        let in_desc = inputs[in_slot].desc();

        let mut res = zero_result();
        // SAFETY: valid pointers.
        let rc = unsafe { nv_fg_process_frame(ctx, &raw const in_desc, -1, t_ns, 0, &raw mut res) };
        assert_eq!(rc, 0, "Smooth Motion frame {frame} failed");
        t_ns += 16_666_667;

        if res.gen_count > 0 {
            wait_and_close_fence(res.gen_fences[0]);
            wait_and_close_fence(res.real_fence);
            let gen_pixels = tvk.download_rgba(&ring_probe[usize_from_u32(res.gen_slots[0])]);
            let real_pixels = tvk.download_rgba(&ring_probe[usize_from_u32(res.real_slot)]);
            let gen_centroid = bright_box_centroid_x(&gen_pixels, w, h);
            let real_centroid = bright_box_centroid_x(&real_pixels, w, h);
            let exp_real = f64::from(bx) + 47.5;
            let exp_mid = f64::from(bx - 16) + 47.5;
            println!(
                "Test B [SM frame {frame}]: gen_cx={gen_centroid:.1} (expected {exp_mid:.1}), real_cx={real_centroid:.1} (expected {exp_real:.1})"
            );
            if (gen_centroid - exp_mid).abs() < 6.0 && (real_centroid - exp_real).abs() < 4.0 {
                midpoint_hits += 1;
            }
        } else {
            wait_and_close_fence(res.real_fence);
        }
    }
    assert!(
        midpoint_hits >= 3,
        "Smooth Motion must produce accurate +16 px neural midpoint frames (hits={midpoint_hits})"
    );

    let mut stats = zero_stats();
    // SAFETY: valid pointers.
    assert_eq!(unsafe { nv_fg_get_stats(ctx, &raw mut stats) }, 0);
    assert_eq!(stats.active_backend, vk::NV_FG_BACKEND_SMOOTH_MOTION);
    println!(
        "Test B [SM stats]: backend={}, flow_gpu_us={:.1} us, gen_frames={}",
        stats.active_backend, stats.flow_gpu_us, stats.generated_frames
    );

    // 4. Dynamic resize test (512x512 -> 640x360).
    let (rw, rh) = (640u32, 360u32);
    let in_rs = tvk.create_dmabuf(800, rw, rh, fmt);
    let ring_rs: Vec<ExportedDmabuf> = (0..6)
        .map(|i| tvk.create_dmabuf(810 + i, rw, rh, fmt))
        .collect();
    let ring_rs_descs: Vec<vk::nv_fg_dmabuf_t> = ring_rs.iter().map(ExportedDmabuf::desc).collect();
    // SAFETY: dynamic ring resize on live context.
    let rc = unsafe {
        nv_fg_register_output_ring(ctx, ring_rs_descs.as_ptr(), ring_rs_descs.len() as u32)
    };
    assert_eq!(rc, 0);
    let in_rs_desc = in_rs.desc();
    for frame in 0..4i32 {
        let px = render_moving_scene(rw, rh, 64 + frame * 32, false);
        tvk.upload_rgba(&in_rs, &px);
        let mut res = zero_result();
        // SAFETY: valid pointers.
        let rc =
            unsafe { nv_fg_process_frame(ctx, &raw const in_rs_desc, -1, t_ns, 0, &raw mut res) };
        assert_eq!(rc, 0);
        t_ns += 16_666_667;
        for f in res.gen_fences {
            wait_and_close_fence(f);
        }
        wait_and_close_fence(res.real_fence);
    }
    println!("Test B [Dynamic Resize 640x360]: PASS");

    // 5. Client disconnect + reconnect test.
    // SAFETY: destroying first client context.
    unsafe { nv_fg_destroy(ctx) };

    // SAFETY: creating second client context connecting to same live daemon.
    let ctx2 = unsafe { nv_fg_create(&raw const sm_cfg) };
    assert!(!ctx2.is_null());
    // SAFETY: registering ring on reconnected client.
    let rc = unsafe {
        nv_fg_register_output_ring(
            ctx2,
            ring_probe_descs.as_ptr(),
            ring_probe_descs.len() as u32,
        )
    };
    assert_eq!(rc, 0);
    let mut reconn_gens = 0u32;
    for frame in 0..5i32 {
        let px = render_moving_scene(w, h, 48 + frame * 32, false);
        let in_slot = (frame as usize) % inputs.len();
        tvk.upload_rgba(&inputs[in_slot], &px);
        let in_desc = inputs[in_slot].desc();
        let mut res = zero_result();
        // SAFETY: valid pointers.
        let rc =
            unsafe { nv_fg_process_frame(ctx2, &raw const in_desc, -1, t_ns, 0, &raw mut res) };
        assert_eq!(rc, 0);
        t_ns += 16_666_667;
        reconn_gens += res.gen_count;
        for f in res.gen_fences {
            wait_and_close_fence(f);
        }
        wait_and_close_fence(res.real_fence);
    }
    assert!(
        reconn_gens >= 2,
        "reconnected client must receive Smooth Motion frames"
    );
    println!("Test B [Reconnect]: PASS (generated {reconn_gens} frames)");

    // SAFETY: destroying second client context.
    unsafe { nv_fg_destroy(ctx2) };

    // 6. Clean SIGTERM shutdown & socket removal check.
    // SAFETY: sending SIGTERM to our own spawned daemon PID.
    let _k: i32 = unsafe { libc::kill(daemon.id().cast_signed(), libc::SIGTERM) };
    let exit_status = daemon.wait().expect("wait daemon");
    assert!(
        exit_status.success(),
        "nvpresent-daemon must exit cleanly on SIGTERM: {exit_status:?}"
    );
    assert!(
        !sock_path.exists(),
        "nvpresent-daemon must unlink socket on clean shutdown"
    );

    tvk.destroy_dmabuf(in_probe);
    tvk.destroy_dmabuf(in_rs);
    for d in inputs {
        tvk.destroy_dmabuf(d);
    }
    for d in ring_probe {
        tvk.destroy_dmabuf(d);
    }
    for d in ring_rs {
        tvk.destroy_dmabuf(d);
    }
}

#[test]
#[ignore = "requires host NVIDIA GPU; run via tools/gpu-run"]
fn test_c_staging_fallback_bgra_sgsr1_and_hud() {
    let tvk = TestVk::new();
    let in_w = 256u32;
    let in_h = 256u32;
    let out_w = 512u32;
    let out_h = 512u32;

    // Input is ABGR8888 (R8G8B8A8_UNORM); output ring is ARGB8888 (B8G8R8A8_UNORM), which
    // exercises the private OPTIMAL staging image + RGBA->BGRA blit fallback path.
    let input = tvk.create_dmabuf(900, in_w, in_h, vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888);
    let ring: Vec<ExportedDmabuf> = (0..6)
        .map(|i| tvk.create_dmabuf(910 + i, out_w, out_h, vk::FRAMEGEN_SYS_DRM_FORMAT_ARGB8888))
        .collect();
    let ring_descs: Vec<vk::nv_fg_dmabuf_t> = ring.iter().map(ExportedDmabuf::desc).collect();

    // Solid color (R=220, G=120, B=40, A=255) so channel swizzle is unmistakable.
    let mut solid_rgba = vec![0u8; usize_from_u32(in_w) * usize_from_u32(in_h) * 4];
    for px in solid_rgba.as_chunks_mut::<4>().0 {
        *px = [220, 120, 40, 255];
    }
    tvk.upload_rgba(&input, &solid_rgba);

    let cfg = vk::nv_fg_config_t {
        mode: vk::NV_FG_MODE_OFF,
        upscale: vk::NV_FG_UPSCALE_SGSR1,
        hud: vk::NV_FG_HUD_COMPACT,
        sharpness: 2.0,
        display_hz: 120.0,
        auto_bypass_pct: 95,
    };
    // SAFETY: valid config struct.
    let ctx = unsafe { nv_fg_create(&raw const cfg) };
    assert!(!ctx.is_null());
    // SAFETY: valid ctx and ring descriptors.
    let rc =
        unsafe { nv_fg_register_output_ring(ctx, ring_descs.as_ptr(), ring_descs.len() as u32) };
    assert_eq!(rc, 0);
    // SAFETY: valid ctx and NUL-terminated toast text.
    let toast_rc = unsafe { nv_fg_show_toast(ctx, c"Staging Fallback BGRA".as_ptr(), 2500) };
    assert_eq!(toast_rc, 0);

    let in_desc = input.desc();
    let mut res = zero_result();
    // SAFETY: valid pointers.
    let rc =
        unsafe { nv_fg_process_frame(ctx, &raw const in_desc, -1, 1_000_000_000, 0, &raw mut res) };
    assert_eq!(rc, 0);
    assert_eq!(res.action, vk::NV_FG_ACTION_PROCESSED_ONLY);
    wait_and_close_fence(res.real_fence);

    // Download raw BGRA bytes from the ARGB8888 output ring slot.
    let out_bgra = tvk.download_rgba(&ring[usize_from_u32(res.real_slot)]);
    // Center pixel away from HUD pill must preserve exact BGRA byte order (B=40, G=120, R=220).
    let center =
        (usize_from_u32(out_h / 2) * usize_from_u32(out_w) + usize_from_u32(out_w / 2)) * 4;
    let (b, g, r) = (out_bgra[center], out_bgra[center + 1], out_bgra[center + 2]);
    println!(
        "Test C [Staging Fallback BGRA]: center pixel B={b} G={g} R={r} (expected 40,120,220)"
    );
    assert!((i32::from(b) - 40).abs() <= 2, "blue channel mismatch: {b}");
    assert!(
        (i32::from(g) - 120).abs() <= 2,
        "green channel mismatch: {g}"
    );
    assert!((i32::from(r) - 220).abs() <= 2, "red channel mismatch: {r}");

    // Top-right HUD pill region must differ from solid background.
    let mut solid_bgra_ref = vec![0u8; usize_from_u32(out_w) * usize_from_u32(out_h) * 4];
    for px in solid_bgra_ref.as_chunks_mut::<4>().0 {
        *px = [40, 120, 220, 255];
    }
    let hud_diff = region_mae(
        &out_bgra,
        &solid_bgra_ref,
        out_w,
        out_w - 240,
        44,
        out_w - 24,
        80,
    );
    assert!(
        hud_diff > 5.0,
        "HUD pill must be visible in BGRA staging fallback (diff={hud_diff:.2})"
    );

    // SAFETY: destroying context before freeing dma-bufs.
    unsafe { nv_fg_destroy(ctx) };
    tvk.destroy_dmabuf(input);
    for d in ring {
        tvk.destroy_dmabuf(d);
    }
}

fn zero_result() -> vk::nv_fg_frame_result_t {
    vk::nv_fg_frame_result_t {
        status: -1,
        action: 0,
        gen_count: 0,
        gen_slots: [0; 3],
        gen_fences: [-1; 3],
        gen_delays_ns: [0; 3],
        real_slot: 0,
        real_fence: -1,
        real_delay_ns: 0,
        bypass_reason: 0,
    }
}

fn zero_stats() -> vk::nv_fg_stats_t {
    vk::nv_fg_stats_t {
        real_fps: 0.0,
        presented_fps: 0.0,
        flow_gpu_us: 0.0,
        upscale_gpu_us: 0.0,
        active_multiplier: 0,
        active_backend: 0,
        bypass_reason: 0,
        real_frames: 0,
        generated_frames: 0,
        scene_cuts: 0,
    }
}
