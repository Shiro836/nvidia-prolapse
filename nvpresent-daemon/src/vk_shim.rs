// SPDX-License-Identifier: MIT
//! Windowless Vulkan swapchain/surface/timing/Reflex shim sitting between `libnvidia-present.so`
//! and the real host NVIDIA Vulkan ICD (`libGLX_nvidia.so.0`).
//!
//! Enforces three hardware/library contracts:
//! 1. Dedicated graphics `VkQueue` (Queue 1) exclusively for shim acquire/present semaphore and
//!    copy/blit work — never shared with app/`libnvidia-present.so` Queue 0.
//! 2. `vkLatencySleepNV` signals `(signalSemaphore, value)` via real `vkSignalSemaphore` so
//!    Smooth Motion never deadlocks on Reflex sleep.
//! 3. Shim surface advertises `VK_PRESENT_MODE_MAILBOX_KHR` so `libnvidia-present.so` skips FIFO
//!    HW Flip Metering throttling (`hwcomposer` paces output).

#![cfg(not(target_os = "android"))]

use std::{
    collections::VecDeque,
    ffi::{CStr, c_char, c_void},
    os::fd::{FromRawFd, OwnedFd},
    ptr,
    sync::{Condvar, Mutex, OnceLock},
    time::{Duration, Instant},
};

use framegen_sys::{self as vk, VkHandle as _, vk_null};
use nv_framegen::os::ptr_to_fn;
use nv_rm_core::conv::{const_u32_from_usize, usize_from_u32};

/// Fake non-null `VkSurfaceKHR` handle owned by our windowless shim.
pub(crate) fn shim_surface_handle() -> vk::VkSurfaceKHR {
    ptr::without_provenance_mut(0x4e56_5053_5552_4601)
}
/// Fake non-null `VkSwapchainKHR` handle owned by our windowless shim.
fn shim_swapchain_handle() -> vk::VkSwapchainKHR {
    ptr::without_provenance_mut(0x4e56_5053_5743_4801)
}
/// Number of backing images in the shim swapchain (matches `libnvidia-present.so` `minImageCount=3`).
const SHIM_IMAGE_COUNT: usize = 3;
/// Bounded GPU wait timeout (2 seconds).
const SHIM_WAIT_NS: u64 = 2_000_000_000;

/// Vulkan loader structure types from `<vulkan/vk_layer.h>`.
pub(crate) const VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: u32 = 47;
pub(crate) const VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: u32 = 48;
pub(crate) const VK_LAYER_LINK_INFO: u32 = 0;

/// Matches `VkLayerInstanceLink` in `<vulkan/vk_layer.h>`.
#[repr(C)]
pub(crate) struct VkLayerInstanceLink {
    pub(crate) p_next: *mut VkLayerInstanceLink,
    pub(crate) pfn_next_gipa: vk::PFN_vkGetInstanceProcAddr,
    pub(crate) pfn_next_gpdpa: *const c_void,
}

/// Matches `VkLayerInstanceCreateInfo` in `<vulkan/vk_layer.h>`.
#[repr(C)]
pub(crate) struct VkLayerInstanceCreateInfo {
    pub(crate) s_type: vk::VkStructureType,
    pub(crate) p_next: *const c_void,
    pub(crate) function: u32,
    pub(crate) p_layer_info: *mut VkLayerInstanceLink,
}

/// Matches `VkLayerDeviceLink` in `<vulkan/vk_layer.h>`.
#[repr(C)]
pub(crate) struct VkLayerDeviceLink {
    pub(crate) p_next: *mut VkLayerDeviceLink,
    pub(crate) pfn_next_gipa: vk::PFN_vkGetInstanceProcAddr,
    pub(crate) pfn_next_gdpa: vk::PFN_vkGetDeviceProcAddr,
}

/// Matches `VkLayerDeviceCreateInfo` in `<vulkan/vk_layer.h>`.
#[repr(C)]
pub(crate) struct VkLayerDeviceCreateInfo {
    pub(crate) s_type: vk::VkStructureType,
    pub(crate) p_next: *const c_void,
    pub(crate) function: u32,
    pub(crate) p_layer_info: *mut VkLayerDeviceLink,
}

/// Destination dma-buf ring image registered with the shim for Queue-1 blitting.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutputRingTarget {
    pub(crate) image: vk::VkImage,
    pub(crate) format: vk::VkFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// One frame captured from `libnvidia-present.so`'s underlying `vkQueuePresentKHR`.
#[derive(Debug)]
pub(crate) struct CapturedPresent {
    pub(crate) ring_slot: u32,
    pub(crate) sync_fd: Option<OwnedFd>,
    pub(crate) present_id: u64,
    pub(crate) batch_count: u32,
}

/// Real NVIDIA ICD function pointers cached for shim internals.
#[derive(Clone, Copy)]
pub(crate) struct RealIcdFns {
    pub(crate) gdpa: vk::PFN_vkGetDeviceProcAddr,
    pub(crate) get_device_queue: vk::PFN_vkGetDeviceQueue,
    pub(crate) queue_submit: vk::PFN_vkQueueSubmit,
    pub(crate) queue_wait_idle: vk::PFN_vkQueueWaitIdle,
    pub(crate) create_image: vk::PFN_vkCreateImage,
    pub(crate) destroy_image: vk::PFN_vkDestroyImage,
    pub(crate) get_image_mem_req: vk::PFN_vkGetImageMemoryRequirements,
    pub(crate) allocate_memory: vk::PFN_vkAllocateMemory,
    pub(crate) free_memory: vk::PFN_vkFreeMemory,
    pub(crate) bind_image_memory: vk::PFN_vkBindImageMemory,
    pub(crate) create_cmd_pool: vk::PFN_vkCreateCommandPool,
    pub(crate) destroy_cmd_pool: vk::PFN_vkDestroyCommandPool,
    pub(crate) alloc_cmd_bufs: vk::PFN_vkAllocateCommandBuffers,
    pub(crate) reset_cmd_buf: vk::PFN_vkResetCommandBuffer,
    pub(crate) begin_cmd_buf: vk::PFN_vkBeginCommandBuffer,
    pub(crate) end_cmd_buf: vk::PFN_vkEndCommandBuffer,
    pub(crate) cmd_barrier: vk::PFN_vkCmdPipelineBarrier,
    pub(crate) cmd_copy: vk::PFN_vkCmdCopyImage,
    pub(crate) cmd_blit: vk::PFN_vkCmdBlitImage,
    pub(crate) create_fence: vk::PFN_vkCreateFence,
    pub(crate) destroy_fence: vk::PFN_vkDestroyFence,
    pub(crate) wait_fences: vk::PFN_vkWaitForFences,
    pub(crate) reset_fences: vk::PFN_vkResetFences,
    pub(crate) create_sem: vk::PFN_vkCreateSemaphore,
    pub(crate) destroy_sem: vk::PFN_vkDestroySemaphore,
    pub(crate) get_sem_fd: vk::PFN_vkGetSemaphoreFdKHR,
    pub(crate) signal_sem: vk::PFN_vkSignalSemaphore,
}

struct ShimImageSlot {
    image: vk::VkImage,
    memory: vk::VkDeviceMemory,
    cmd: vk::VkCommandBuffer,
    fence: vk::VkFence,
    in_flight: bool,
    export_sem: vk::VkSemaphore,
}

struct ShimSwapchainState {
    width: u32,
    height: u32,
    format: vk::VkFormat,
    cmd_pool: vk::VkCommandPool,
    slots: Vec<ShimImageSlot>,
    next_acquire: usize,
}

struct ShimGlobal {
    real_gipa: Mutex<Option<vk::PFN_vkGetInstanceProcAddr>>,
    real_instance: Mutex<vk::VkInstance>,
    real_phys: Mutex<vk::VkPhysicalDevice>,
    real_device: Mutex<vk::VkDevice>,
    real_fns: Mutex<Option<RealIcdFns>>,
    mem_props: Mutex<vk::VkPhysicalDeviceMemoryProperties>,
    gfx_qfam: Mutex<u32>,
    /// Dedicated Queue 1 used EXCLUSIVELY by the shim swapchain (never shared with Queue 0).
    shim_queue: Mutex<vk::VkQueue>,
    surface_extent: Mutex<(u32, u32)>,
    swapchain: Mutex<Option<ShimSwapchainState>>,
    output_ring: Mutex<Vec<OutputRingTarget>>,
    output_cursor: Mutex<usize>,
    captured: Mutex<VecDeque<CapturedPresent>>,
    captured_cv: Condvar,
    completed_present_id: Mutex<u64>,
    present_id_cv: Condvar,
}

// SAFETY: Every Vulkan handle inside `ShimGlobal` is protected by a dedicated `Mutex`.
unsafe impl Send for ShimGlobal {}
// SAFETY: Every field is synchronized via `Mutex` / `Condvar`.
unsafe impl Sync for ShimGlobal {}

static SHIM: OnceLock<ShimGlobal> = OnceLock::new();

fn shim() -> &'static ShimGlobal {
    SHIM.get_or_init(|| ShimGlobal {
        real_gipa: Mutex::new(None),
        real_instance: Mutex::new(ptr::null_mut()),
        real_phys: Mutex::new(ptr::null_mut()),
        real_device: Mutex::new(ptr::null_mut()),
        real_fns: Mutex::new(None),
        mem_props: Mutex::new(zeroed_mem_props()),
        gfx_qfam: Mutex::new(0),
        shim_queue: Mutex::new(ptr::null_mut()),
        surface_extent: Mutex::new((1280, 720)),
        swapchain: Mutex::new(None),
        output_ring: Mutex::new(Vec::new()),
        output_cursor: Mutex::new(0),
        captured: Mutex::new(VecDeque::new()),
        captured_cv: Condvar::new(),
        completed_present_id: Mutex::new(0),
        present_id_cv: Condvar::new(),
    })
}

/// Configure the shim's underlying real ICD `vkGetInstanceProcAddr` before creating the instance.
pub(crate) fn init_real_gipa(gipa: vk::PFN_vkGetInstanceProcAddr) {
    if let Ok(mut g) = shim().real_gipa.lock() {
        *g = Some(gipa);
    }
}

/// Update the virtual surface dimensions advertised by `vkGetPhysicalDeviceSurfaceCapabilities*`.
pub(crate) fn set_surface_extent(width: u32, height: u32) {
    if let Ok(mut e) = shim().surface_extent.lock() {
        *e = (width.max(4), height.max(4));
    }
}

/// Register the physical device's memory properties and graphics queue family before device creation.
pub(crate) fn set_phys_info(
    phys: vk::VkPhysicalDevice,
    gfx_qfam: u32,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
) {
    if let Ok(mut p) = shim().real_phys.lock() {
        *p = phys;
    }
    if let Ok(mut q) = shim().gfx_qfam.lock() {
        *q = gfx_qfam;
    }
    if let Ok(mut mp) = shim().mem_props.lock() {
        *mp = *mem_props;
    }
}

/// Install the client's imported output dma-buf ring targets used by Queue 1 in `shim_vkQueuePresentKHR`.
pub(crate) fn set_output_ring_targets(targets: Vec<OutputRingTarget>) {
    if let Ok(mut r) = shim().output_ring.lock() {
        *r = targets;
    }
    if let Ok(mut c) = shim().output_cursor.lock() {
        *c = 0;
    }
    drain_captured();
}

/// Drain any stale captured presents (called on reset or client disconnect).
pub(crate) fn drain_captured() {
    if let Ok(mut q) = shim().captured.lock() {
        q.clear();
    }
}

/// Wait for the next captured underlying present with a bounded timeout.
pub(crate) fn pop_captured(timeout: Duration) -> Option<CapturedPresent> {
    let deadline = Instant::now() + timeout;
    let Ok(mut guard) = shim().captured.lock() else {
        return None;
    };
    loop {
        if let Some(item) = guard.pop_front() {
            return Some(item);
        }
        let rem = deadline.checked_duration_since(Instant::now())?;
        let Ok((next, _)) = shim().captured_cv.wait_timeout(guard, rem) else {
            return None;
        };
        guard = next;
    }
}

/// Access the cached real ICD function table after device creation.
pub(crate) fn real_icd_fns() -> Option<RealIcdFns> {
    shim().real_fns.lock().ok().and_then(|g| *g)
}

/// Tear down shim-held device references before destroying the device.
pub(crate) fn clear_device_state() {
    if let Ok(mut r) = shim().output_ring.lock() {
        r.clear();
    }
    drain_captured();
    if let Ok(mut q) = shim().shim_queue.lock() {
        *q = ptr::null_mut();
    }
    if let Ok(mut f) = shim().real_fns.lock() {
        *f = None;
    }
    if let Ok(mut d) = shim().real_device.lock() {
        *d = ptr::null_mut();
    }
}

/// Resolve a real ICD instance function pointer.
fn real_gipa_call(instance: vk::VkInstance, name: &CStr) -> vk::PFN_vkVoidFunction {
    let f = shim().real_gipa.lock().ok().and_then(|g| *g).flatten()?;
    // SAFETY: `f` is the real NVIDIA ICD `vkGetInstanceProcAddr` and `name` is NUL-terminated.
    unsafe { f(instance, name.as_ptr()) }
}

/// Resolve a real ICD device function pointer.
fn real_gdpa_call(device: vk::VkDevice, name: &CStr) -> vk::PFN_vkVoidFunction {
    let f = shim()
        .real_fns
        .lock()
        .ok()
        .and_then(|g| g.and_then(|fns| fns.gdpa))?;
    // SAFETY: `f` is the real NVIDIA ICD `vkGetDeviceProcAddr` and `name` is NUL-terminated.
    unsafe { f(device, name.as_ptr()) }
}

fn raw_to_void_fn(raw: *const c_void) -> vk::PFN_vkVoidFunction {
    // SAFETY: `raw` is a non-null `extern "C" fn` pointer converted via the shared loader helper.
    unsafe { ptr_to_fn::<vk::PFN_vkVoidFunction>(raw) }
}

/// Shim `vkGetInstanceProcAddr` handed to `libnvidia-present.so` as its next layer.
pub(crate) unsafe extern "C" fn shim_vk_get_instance_proc_addr(
    instance: vk::VkInstance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    // SAFETY: Vulkan guarantees `p_name` is a NUL-terminated C string.
    let name = unsafe { CStr::from_ptr(p_name) };
    #[expect(
        clippy::as_conversions,
        reason = "function item pointer to *const c_void for Vulkan dispatch table"
    )]
    let matched: Option<*const c_void> = match name.to_bytes() {
        b"vkGetInstanceProcAddr" => Some(shim_vk_get_instance_proc_addr as *const c_void),
        b"vkGetDeviceProcAddr" => Some(shim_vk_get_device_proc_addr as *const c_void),
        b"vkCreateInstance" => Some(shim_vk_create_instance as *const c_void),
        b"vkCreateDevice" => Some(shim_vk_create_device as *const c_void),
        b"vkEnumerateDeviceExtensionProperties" => Some(shim_vk_enum_device_exts as *const c_void),
        b"vkDestroySurfaceKHR" => Some(shim_vk_destroy_surface as *const c_void),
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => {
            Some(shim_vk_get_surface_support as *const c_void)
        }
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => {
            Some(shim_vk_get_surface_caps as *const c_void)
        }
        b"vkGetPhysicalDeviceSurfaceCapabilities2KHR" => {
            Some(shim_vk_get_surface_caps2 as *const c_void)
        }
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => {
            Some(shim_vk_get_surface_formats as *const c_void)
        }
        b"vkGetPhysicalDeviceSurfaceFormats2KHR" => {
            Some(shim_vk_get_surface_formats2 as *const c_void)
        }
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => {
            Some(shim_vk_get_surface_present_modes as *const c_void)
        }
        _ => None,
    };
    if let Some(ptr) = matched {
        return raw_to_void_fn(ptr);
    }
    if let Some(dev_fn) = lookup_shim_device_fn(name) {
        return Some(dev_fn);
    }
    real_gipa_call(instance, name)
}

/// Shim `vkGetDeviceProcAddr` handed to `libnvidia-present.so` as its next layer.
pub(crate) unsafe extern "C" fn shim_vk_get_device_proc_addr(
    device: vk::VkDevice,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    // SAFETY: Vulkan guarantees `p_name` is a NUL-terminated C string.
    let name = unsafe { CStr::from_ptr(p_name) };
    if name.to_bytes() == b"vkGetDeviceProcAddr" {
        #[expect(
            clippy::as_conversions,
            reason = "function item pointer to *const c_void for Vulkan dispatch table"
        )]
        return raw_to_void_fn(shim_vk_get_device_proc_addr as *const c_void);
    }
    if let Some(dev_fn) = lookup_shim_device_fn(name) {
        return Some(dev_fn);
    }
    real_gdpa_call(device, name)
}

fn lookup_shim_device_fn(name: &CStr) -> vk::PFN_vkVoidFunction {
    #[expect(
        clippy::as_conversions,
        reason = "function item pointer to *const c_void for Vulkan dispatch table"
    )]
    let ptr: *const c_void = match name.to_bytes() {
        b"vkCreateSwapchainKHR" => shim_vk_create_swapchain as *const c_void,
        b"vkDestroySwapchainKHR" => shim_vk_destroy_swapchain as *const c_void,
        b"vkGetSwapchainImagesKHR" => shim_vk_get_swapchain_images as *const c_void,
        b"vkAcquireNextImageKHR" => shim_vk_acquire_next_image as *const c_void,
        b"vkAcquireNextImage2KHR" => shim_vk_acquire_next_image2 as *const c_void,
        b"vkQueuePresentKHR" => shim_vk_queue_present as *const c_void,
        b"vkGetSwapchainStatusKHR" => shim_vk_get_swapchain_status as *const c_void,
        b"vkWaitForPresentKHR" => shim_vk_wait_for_present as *const c_void,
        b"vkWaitForPresent2KHR" => shim_vk_wait_for_present2 as *const c_void,
        b"vkReleaseSwapchainImagesEXT" | b"vkReleaseSwapchainImagesKHR" => {
            shim_vk_release_swapchain_images as *const c_void
        }
        b"vkGetSwapchainTimingPropertiesEXT" => shim_vk_get_swapchain_timing as *const c_void,
        b"vkSetLatencySleepModeNV" => shim_vk_set_latency_sleep_mode as *const c_void,
        b"vkLatencySleepNV" => shim_vk_latency_sleep as *const c_void,
        b"vkSetLatencyMarkerNV" => shim_vk_set_latency_marker as *const c_void,
        b"vkGetLatencyTimingsNV" => shim_vk_get_latency_timings as *const c_void,
        _ => return None,
    };
    raw_to_void_fn(ptr)
}

/// Skip any `VK_STRUCTURE_TYPE_LOADER_*_CREATE_INFO` prefix nodes before forwarding to the real ICD.
unsafe fn strip_loader_pnext(mut p_next: *const c_void) -> *const c_void {
    while !p_next.is_null() {
        // SAFETY: `p_next` points to a valid `VkBaseInStructure` in a Vulkan `pNext` chain.
        let base = unsafe { &*p_next.cast::<vk::VkBaseInStructure>() };
        if base.sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO
            || base.sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
        {
            p_next = base.pNext.cast::<c_void>();
        } else {
            break;
        }
    }
    p_next
}

unsafe extern "C" fn shim_vk_create_instance(
    p_create_info: *const vk::VkInstanceCreateInfo,
    p_allocator: *const vk::VkAllocationCallbacks,
    p_instance: *mut vk::VkInstance,
) -> vk::VkResult {
    let Some(raw) = real_gipa_call(ptr::null_mut(), c"vkCreateInstance") else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    #[expect(clippy::as_conversions, reason = "PFN_vkVoidFunction -> *const c_void")]
    let raw_ptr = raw as *const c_void;
    // SAFETY: `vkCreateInstance` matches `vk::PFN_vkCreateInstance`.
    let real_create: vk::PFN_vkCreateInstance = unsafe { ptr_to_fn(raw_ptr) };
    let Some(f) = real_create else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: caller provides a valid `VkInstanceCreateInfo`.
    let mut ci = unsafe { *p_create_info };
    // SAFETY: walking the Vulkan `pNext` chain.
    ci.pNext = unsafe { strip_loader_pnext(ci.pNext) };
    // SAFETY: forwarding stripped create info to the real NVIDIA ICD.
    let res = unsafe { f(&raw const ci, p_allocator, p_instance) };
    if res == vk::VK_SUCCESS && !p_instance.is_null() {
        // SAFETY: `p_instance` was just written by `vkCreateInstance`.
        let inst = unsafe { *p_instance };
        if let Ok(mut g) = shim().real_instance.lock() {
            *g = inst;
        }
    }
    res
}

/// Extensions guaranteed to be advertised to `libnvidia-present.so` (WSI/timing/Reflex shimmed).
const SHIM_ADDED_EXTS: [&CStr; 8] = [
    c"VK_KHR_swapchain",
    c"VK_EXT_swapchain_maintenance1",
    c"VK_KHR_present_id",
    c"VK_KHR_present_id2",
    c"VK_KHR_present_wait",
    c"VK_KHR_present_wait2",
    c"VK_EXT_present_timing",
    c"VK_NV_low_latency2",
];

unsafe extern "C" fn shim_vk_enum_device_exts(
    phys: vk::VkPhysicalDevice,
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_props: *mut vk::VkExtensionProperties,
) -> vk::VkResult {
    let inst = shim()
        .real_instance
        .lock()
        .ok()
        .map_or(ptr::null_mut(), |g| *g);
    let Some(raw) = real_gipa_call(inst, c"vkEnumerateDeviceExtensionProperties") else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    #[expect(clippy::as_conversions, reason = "PFN_vkVoidFunction -> *const c_void")]
    let raw_ptr = raw as *const c_void;
    // SAFETY: `vkEnumerateDeviceExtensionProperties` matches its `PFN` type.
    let real_enum: vk::PFN_vkEnumerateDeviceExtensionProperties = unsafe { ptr_to_fn(raw_ptr) };
    let Some(f) = real_enum else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };

    let mut real_count = 0u32;
    // SAFETY: querying real ICD device extension count.
    let r = unsafe { f(phys, p_layer_name, &raw mut real_count, ptr::null_mut()) };
    if r != vk::VK_SUCCESS {
        return r;
    }
    let mut list = vec![zeroed_ext_prop(); usize_from_u32(real_count)];
    if real_count > 0 {
        // SAFETY: `list` has `real_count` entries.
        let r2 = unsafe { f(phys, p_layer_name, &raw mut real_count, list.as_mut_ptr()) };
        if r2 != vk::VK_SUCCESS && r2 != vk::VK_INCOMPLETE {
            return r2;
        }
        list.truncate(usize_from_u32(real_count));
    }

    // Ensure shimmed WSI/timing/Reflex extensions are visible even when calling the ICD directly.
    for ext_cstr in SHIM_ADDED_EXTS {
        let already = list.iter().any(|e| {
            // SAFETY: `extensionName` is NUL-terminated.
            let name = unsafe { CStr::from_ptr(e.extensionName.as_ptr()) };
            name == ext_cstr
        });
        if !already {
            let mut prop = zeroed_ext_prop();
            let bytes = ext_cstr.to_bytes_with_nul();
            for (dst, &b) in prop.extensionName.iter_mut().zip(bytes.iter()) {
                #[expect(
                    clippy::as_conversions,
                    clippy::cast_possible_wrap,
                    reason = "ASCII extension name byte to c_char"
                )]
                let ch = b as c_char;
                *dst = ch;
            }
            prop.specVersion = 1;
            list.push(prop);
        }
    }

    let total = u32::try_from(list.len()).unwrap_or(0);
    if p_props.is_null() {
        // SAFETY: caller provides a valid `p_count` pointer.
        unsafe { *p_count = total };
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides a valid `p_count` pointer.
    let cap = unsafe { *p_count };
    let to_copy = cap.min(total);
    // SAFETY: `p_props` has capacity for `cap >= to_copy` elements.
    unsafe {
        ptr::copy_nonoverlapping(list.as_ptr(), p_props, usize_from_u32(to_copy));
    }
    // SAFETY: update `*p_count` with written count.
    unsafe { *p_count = to_copy };
    if to_copy < total {
        vk::VK_INCOMPLETE
    } else {
        vk::VK_SUCCESS
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "device creation filters ICD extensions, reserves Queue 1, and populates real ICD dispatch table"
)]
unsafe extern "C" fn shim_vk_create_device(
    phys: vk::VkPhysicalDevice,
    p_create_info: *const vk::VkDeviceCreateInfo,
    p_allocator: *const vk::VkAllocationCallbacks,
    p_device: *mut vk::VkDevice,
) -> vk::VkResult {
    let inst = shim()
        .real_instance
        .lock()
        .ok()
        .map_or(ptr::null_mut(), |g| *g);
    let Some(raw_cd) = real_gipa_call(inst, c"vkCreateDevice") else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    #[expect(clippy::as_conversions, reason = "PFN_vkVoidFunction -> *const c_void")]
    let raw_cd_ptr = raw_cd as *const c_void;
    // SAFETY: matches `PFN_vkCreateDevice`.
    let real_cd: vk::PFN_vkCreateDevice = unsafe { ptr_to_fn(raw_cd_ptr) };
    let Some(f_cd) = real_cd else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };

    // Query real ICD's actual supported device extensions so we only pass extensions the ICD owns.
    let mut real_ext_names: Vec<Vec<u8>> = Vec::new();
    if let Some(raw_en) = real_gipa_call(inst, c"vkEnumerateDeviceExtensionProperties") {
        #[expect(clippy::as_conversions, reason = "PFN_vkVoidFunction -> *const c_void")]
        let raw_en_ptr = raw_en as *const c_void;
        // SAFETY: matches `PFN_vkEnumerateDeviceExtensionProperties`.
        let f_en: vk::PFN_vkEnumerateDeviceExtensionProperties = unsafe { ptr_to_fn(raw_en_ptr) };
        if let Some(en) = f_en {
            let mut cnt = 0u32;
            // SAFETY: querying ICD extension count.
            if unsafe { en(phys, ptr::null(), &raw mut cnt, ptr::null_mut()) } == vk::VK_SUCCESS {
                let mut props = vec![zeroed_ext_prop(); usize_from_u32(cnt)];
                // SAFETY: `props` has `cnt` entries.
                if unsafe { en(phys, ptr::null(), &raw mut cnt, props.as_mut_ptr()) }
                    == vk::VK_SUCCESS
                {
                    for p in &props {
                        // SAFETY: `extensionName` is NUL-terminated.
                        let bytes = unsafe { CStr::from_ptr(p.extensionName.as_ptr()) }
                            .to_bytes()
                            .to_vec();
                        real_ext_names.push(bytes);
                    }
                }
            }
        }
    }

    // SAFETY: caller provides a valid `VkDeviceCreateInfo`.
    let orig = unsafe { &*p_create_info };
    let mut filtered_list: Vec<*const c_char> = Vec::new();
    if orig.enabledExtensionCount > 0 && !orig.ppEnabledExtensionNames.is_null() {
        // SAFETY: `ppEnabledExtensionNames` has `enabledExtensionCount` entries.
        let slice = unsafe {
            core::slice::from_raw_parts(
                orig.ppEnabledExtensionNames,
                usize_from_u32(orig.enabledExtensionCount),
            )
        };
        for &ext_ptr in slice {
            if ext_ptr.is_null() {
                continue;
            }
            // SAFETY: each extension entry is a NUL-terminated C string.
            let bytes = unsafe { CStr::from_ptr(ext_ptr) }.to_bytes();
            let supported = real_ext_names.iter().any(|e| e.as_slice() == bytes);
            let dup = filtered_list.iter().any(|&prev| {
                // SAFETY: `prev` is a previously validated extension C string.
                unsafe { CStr::from_ptr(prev) }.to_bytes() == bytes
            });
            if supported && !dup {
                filtered_list.push(ext_ptr);
            }
        }
    }

    // Ensure graphics queue family requests at least 2 queues (Queue 0 = app/nvp, Queue 1 = shim).
    let gfx_qfam = shim().gfx_qfam.lock().ok().map_or(0, |g| *g);
    let priorities = [1.0f32; 8];
    let mut qcis: Vec<vk::VkDeviceQueueCreateInfo> = Vec::new();
    if orig.queueCreateInfoCount > 0 && !orig.pQueueCreateInfos.is_null() {
        // SAFETY: `pQueueCreateInfos` has `queueCreateInfoCount` entries.
        let slice = unsafe {
            core::slice::from_raw_parts(
                orig.pQueueCreateInfos,
                usize_from_u32(orig.queueCreateInfoCount),
            )
        };
        for qci in slice {
            let mut copy = *qci;
            if copy.queueFamilyIndex == gfx_qfam && copy.queueCount < 2 {
                copy.queueCount = 2;
                copy.pQueuePriorities = priorities.as_ptr();
            }
            qcis.push(copy);
        }
    }

    let mut ci = *orig;
    // SAFETY: walking `pNext` to strip loader-only nodes.
    ci.pNext = unsafe { strip_loader_pnext(orig.pNext) };
    ci.queueCreateInfoCount = u32::try_from(qcis.len()).unwrap_or(0);
    ci.pQueueCreateInfos = qcis.as_ptr();
    ci.enabledExtensionCount = u32::try_from(filtered_list.len()).unwrap_or(0);
    ci.ppEnabledExtensionNames = filtered_list.as_ptr();

    // SAFETY: forwarding sanitized `VkDeviceCreateInfo` to the real NVIDIA ICD.
    let res = unsafe { f_cd(phys, &raw const ci, p_allocator, p_device) };
    if res != vk::VK_SUCCESS || p_device.is_null() {
        return res;
    }

    // SAFETY: `p_device` was just populated by `vkCreateDevice`.
    let dev = unsafe { *p_device };
    if let Ok(mut g) = shim().real_device.lock() {
        *g = dev;
    }

    // Populate real ICD device function pointers and grab dedicated Queue 1.
    let Some(raw_dev_proc) = real_gipa_call(inst, c"vkGetDeviceProcAddr") else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    #[expect(
        clippy::as_conversions,
        reason = "PFN_vkVoidFunction -> *const c_void for ptr_to_fn"
    )]
    let raw_dev_proc_ptr = raw_dev_proc as *const c_void;
    // SAFETY: matches `PFN_vkGetDeviceProcAddr`.
    let real_gdpa: vk::PFN_vkGetDeviceProcAddr = unsafe { ptr_to_fn(raw_dev_proc_ptr) };
    let load_d = |sym: &CStr| -> *const c_void {
        let Some(gdpa_f) = real_gdpa else {
            return ptr::null();
        };
        // SAFETY: `gdpa_f` is real ICD `vkGetDeviceProcAddr`.
        unsafe { gdpa_f(dev, sym.as_ptr()) }.map_or(ptr::null(), |f| {
            #[expect(
                clippy::as_conversions,
                reason = "PFN_vkVoidFunction -> *const c_void for ptr_to_fn"
            )]
            let p = f as *const c_void;
            p
        })
    };
    macro_rules! load_opt {
        ($sym:literal) => {{
            let p = load_d($sym);
            if p.is_null() {
                None
            } else {
                // SAFETY: symbol literal matches the target `vk::PFN_vk*` field type.
                unsafe { ptr_to_fn(p) }
            }
        }};
    }

    let fns = RealIcdFns {
        gdpa: real_gdpa,
        get_device_queue: load_opt!(c"vkGetDeviceQueue"),
        queue_submit: load_opt!(c"vkQueueSubmit"),
        queue_wait_idle: load_opt!(c"vkQueueWaitIdle"),
        create_image: load_opt!(c"vkCreateImage"),
        destroy_image: load_opt!(c"vkDestroyImage"),
        get_image_mem_req: load_opt!(c"vkGetImageMemoryRequirements"),
        allocate_memory: load_opt!(c"vkAllocateMemory"),
        free_memory: load_opt!(c"vkFreeMemory"),
        bind_image_memory: load_opt!(c"vkBindImageMemory"),
        create_cmd_pool: load_opt!(c"vkCreateCommandPool"),
        destroy_cmd_pool: load_opt!(c"vkDestroyCommandPool"),
        alloc_cmd_bufs: load_opt!(c"vkAllocateCommandBuffers"),
        reset_cmd_buf: load_opt!(c"vkResetCommandBuffer"),
        begin_cmd_buf: load_opt!(c"vkBeginCommandBuffer"),
        end_cmd_buf: load_opt!(c"vkEndCommandBuffer"),
        cmd_barrier: load_opt!(c"vkCmdPipelineBarrier"),
        cmd_copy: load_opt!(c"vkCmdCopyImage"),
        cmd_blit: load_opt!(c"vkCmdBlitImage"),
        create_fence: load_opt!(c"vkCreateFence"),
        destroy_fence: load_opt!(c"vkDestroyFence"),
        wait_fences: load_opt!(c"vkWaitForFences"),
        reset_fences: load_opt!(c"vkResetFences"),
        create_sem: load_opt!(c"vkCreateSemaphore"),
        destroy_sem: load_opt!(c"vkDestroySemaphore"),
        get_sem_fd: load_opt!(c"vkGetSemaphoreFdKHR"),
        signal_sem: load_opt!(c"vkSignalSemaphore").or_else(|| load_opt!(c"vkSignalSemaphoreKHR")),
    };

    // Grab dedicated Queue 1 for shim swapchain semaphore/blit operations (Invariant #1).
    let mut q1: vk::VkQueue = ptr::null_mut();
    if let Some(get_q) = fns.get_device_queue {
        // SAFETY: graphics queue family was created with `queueCount >= 2`.
        unsafe { get_q(dev, gfx_qfam, 1, &raw mut q1) };
    }
    if let Ok(mut sq) = shim().shim_queue.lock() {
        *sq = q1;
    }
    if let Ok(mut rf) = shim().real_fns.lock() {
        *rf = Some(fns);
    }

    vk::VK_SUCCESS
}

// --- Surface shim callbacks ---

unsafe extern "C" fn shim_vk_destroy_surface(
    _instance: vk::VkInstance,
    _surface: vk::VkSurfaceKHR,
    _p_allocator: *const vk::VkAllocationCallbacks,
) {
}

unsafe extern "C" fn shim_vk_get_surface_support(
    _phys: vk::VkPhysicalDevice,
    _qfam: u32,
    _surface: vk::VkSurfaceKHR,
    p_supported: *mut vk::VkBool32,
) -> vk::VkResult {
    if !p_supported.is_null() {
        // SAFETY: caller provides a valid out-pointer.
        unsafe { *p_supported = vk::VK_TRUE };
    }
    vk::VK_SUCCESS
}

fn fill_surface_caps(caps: &mut vk::VkSurfaceCapabilitiesKHR) {
    let (w, h) = shim()
        .surface_extent
        .lock()
        .ok()
        .map_or((1280, 720), |g| *g);
    caps.minImageCount = 2;
    caps.maxImageCount = 8;
    caps.currentExtent = vk::VkExtent2D {
        width: w,
        height: h,
    };
    caps.minImageExtent = vk::VkExtent2D {
        width: 4,
        height: 4,
    };
    caps.maxImageExtent = vk::VkExtent2D {
        width: 16384,
        height: 16384,
    };
    caps.maxImageArrayLayers = 1;
    caps.supportedTransforms = vk::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    caps.currentTransform = vk::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    caps.supportedCompositeAlpha = vk::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    caps.supportedUsageFlags = vk::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
        | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | vk::VK_IMAGE_USAGE_STORAGE_BIT
        | vk::VK_IMAGE_USAGE_SAMPLED_BIT;
}

unsafe extern "C" fn shim_vk_get_surface_caps(
    _phys: vk::VkPhysicalDevice,
    _surface: vk::VkSurfaceKHR,
    p_caps: *mut vk::VkSurfaceCapabilitiesKHR,
) -> vk::VkResult {
    if !p_caps.is_null() {
        // SAFETY: caller provides a valid writable `VkSurfaceCapabilitiesKHR`.
        fill_surface_caps(unsafe { &mut *p_caps });
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_get_surface_caps2(
    _phys: vk::VkPhysicalDevice,
    _p_info: *const vk::VkPhysicalDeviceSurfaceInfo2KHR,
    p_caps2: *mut vk::VkSurfaceCapabilities2KHR,
) -> vk::VkResult {
    if !p_caps2.is_null() {
        // SAFETY: caller provides a valid writable `VkSurfaceCapabilities2KHR`.
        let caps2 = unsafe { &mut *p_caps2 };
        fill_surface_caps(&mut caps2.surfaceCapabilities);
    }
    vk::VK_SUCCESS
}

const SHIM_FORMATS: [vk::VkSurfaceFormatKHR; 2] = [
    vk::VkSurfaceFormatKHR {
        format: vk::VK_FORMAT_R8G8B8A8_UNORM,
        colorSpace: vk::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
    },
    vk::VkSurfaceFormatKHR {
        format: vk::VK_FORMAT_B8G8R8A8_UNORM,
        colorSpace: vk::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
    },
];

unsafe extern "C" fn shim_vk_get_surface_formats(
    _phys: vk::VkPhysicalDevice,
    _surface: vk::VkSurfaceKHR,
    p_count: *mut u32,
    p_formats: *mut vk::VkSurfaceFormatKHR,
) -> vk::VkResult {
    let total = const_u32_from_usize(SHIM_FORMATS.len());
    if p_formats.is_null() {
        // SAFETY: caller provides valid `p_count`.
        unsafe { *p_count = total };
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides valid `p_count`.
    let cap = unsafe { *p_count };
    let n = cap.min(total);
    // SAFETY: `p_formats` has space for `cap >= n` entries.
    unsafe { ptr::copy_nonoverlapping(SHIM_FORMATS.as_ptr(), p_formats, usize_from_u32(n)) };
    // SAFETY: write output count.
    unsafe { *p_count = n };
    if n < total {
        vk::VK_INCOMPLETE
    } else {
        vk::VK_SUCCESS
    }
}

unsafe extern "C" fn shim_vk_get_surface_formats2(
    _phys: vk::VkPhysicalDevice,
    _p_info: *const vk::VkPhysicalDeviceSurfaceInfo2KHR,
    p_count: *mut u32,
    p_formats: *mut vk::VkSurfaceFormat2KHR,
) -> vk::VkResult {
    let total = const_u32_from_usize(SHIM_FORMATS.len());
    if p_formats.is_null() {
        // SAFETY: caller provides valid `p_count`.
        unsafe { *p_count = total };
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides valid `p_count`.
    let cap = unsafe { *p_count };
    let n = cap.min(total);
    for (i, &fmt) in SHIM_FORMATS.iter().take(usize_from_u32(n)).enumerate() {
        // SAFETY: `i < n <= cap` inside caller array.
        let slot = unsafe { p_formats.add(i) };
        // SAFETY: `slot` points to a valid writable `VkSurfaceFormat2KHR`.
        let dst = unsafe { &mut *slot };
        dst.sType = vk::VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        dst.pNext = ptr::null_mut();
        dst.surfaceFormat = fmt;
    }
    // SAFETY: write output count.
    unsafe { *p_count = n };
    if n < total {
        vk::VK_INCOMPLETE
    } else {
        vk::VK_SUCCESS
    }
}

const SHIM_PRESENT_MODES: [vk::VkPresentModeKHR; 2] = [
    vk::VK_PRESENT_MODE_MAILBOX_KHR,
    vk::VK_PRESENT_MODE_FIFO_KHR,
];

unsafe extern "C" fn shim_vk_get_surface_present_modes(
    _phys: vk::VkPhysicalDevice,
    _surface: vk::VkSurfaceKHR,
    p_count: *mut u32,
    p_modes: *mut vk::VkPresentModeKHR,
) -> vk::VkResult {
    let total = const_u32_from_usize(SHIM_PRESENT_MODES.len());
    if p_modes.is_null() {
        // SAFETY: caller provides valid `p_count`.
        unsafe { *p_count = total };
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides valid `p_count`.
    let cap = unsafe { *p_count };
    let n = cap.min(total);
    // SAFETY: `p_modes` has space for `cap >= n` entries.
    unsafe { ptr::copy_nonoverlapping(SHIM_PRESENT_MODES.as_ptr(), p_modes, usize_from_u32(n)) };
    // SAFETY: write output count.
    unsafe { *p_count = n };
    if n < total {
        vk::VK_INCOMPLETE
    } else {
        vk::VK_SUCCESS
    }
}

// --- Swapchain shim callbacks (backing real swapchain beneath libnvidia-present.so) ---

fn find_mem_type(type_bits: u32, props: u32) -> Option<u32> {
    let mp = shim().mem_props.lock().ok()?;
    let count = usize_from_u32(mp.memoryTypeCount).min(mp.memoryTypes.len());
    for (idx, mt) in mp.memoryTypes.iter().take(count).enumerate() {
        let i = u32::try_from(idx).unwrap_or(0);
        if (type_bits & (1u32 << i)) != 0 && (mt.propertyFlags & props) == props {
            return Some(i);
        }
    }
    None
}

fn destroy_swapchain_state(dev: vk::VkDevice, fns: &RealIcdFns, sc: &mut ShimSwapchainState) {
    if let Ok(sq) = shim().shim_queue.lock()
        && !sq.is_null()
        && let Some(wait_q) = fns.queue_wait_idle
    {
        // SAFETY: waiting for dedicated Queue 1 to finish before destroying shim swapchain images.
        let _res: vk::VkResult = unsafe { wait_q(*sq) };
    }
    for slot in &mut sc.slots {
        if !slot.export_sem.is_vk_null()
            && let Some(f) = fns.destroy_sem
        {
            // SAFETY: semaphore belongs to `dev` and Queue 1 is idle.
            unsafe { f(dev, slot.export_sem, ptr::null()) };
        }
        if !slot.fence.is_vk_null()
            && let Some(f) = fns.destroy_fence
        {
            // SAFETY: fence belongs to `dev`.
            unsafe { f(dev, slot.fence, ptr::null()) };
        }
        if !slot.image.is_vk_null()
            && let Some(f) = fns.destroy_image
        {
            // SAFETY: image belongs to `dev`.
            unsafe { f(dev, slot.image, ptr::null()) };
        }
        if !slot.memory.is_vk_null()
            && let Some(f) = fns.free_memory
        {
            // SAFETY: memory belongs to `dev`.
            unsafe { f(dev, slot.memory, ptr::null()) };
        }
    }
    if !sc.cmd_pool.is_vk_null()
        && let Some(f) = fns.destroy_cmd_pool
    {
        // SAFETY: command pool belongs to `dev`.
        unsafe { f(dev, sc.cmd_pool, ptr::null()) };
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "creates shim swapchain backing images, memory, command buffers, fences, and export semaphores"
)]
unsafe extern "C" fn shim_vk_create_swapchain(
    device: vk::VkDevice,
    p_create_info: *const vk::VkSwapchainCreateInfoKHR,
    _p_allocator: *const vk::VkAllocationCallbacks,
    p_swapchain: *mut vk::VkSwapchainKHR,
) -> vk::VkResult {
    let Some(fns) = real_icd_fns() else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: caller provides a valid `VkSwapchainCreateInfoKHR`.
    let ci = unsafe { &*p_create_info };
    let count = usize_from_u32(ci.minImageCount).clamp(SHIM_IMAGE_COUNT, 8);
    let gfx_qfam = shim().gfx_qfam.lock().ok().map_or(0, |g| *g);

    let cpci = vk::VkCommandPoolCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: gfx_qfam,
    };
    let mut cmd_pool: vk::VkCommandPool = vk_null();
    let Some(create_cp) = fns.create_cmd_pool else {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: `cpci` is valid.
    if unsafe { create_cp(device, &raw const cpci, ptr::null(), &raw mut cmd_pool) }
        != vk::VK_SUCCESS
    {
        return vk::VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    let mut slots = Vec::with_capacity(count);
    let usage = ci.imageUsage
        | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | vk::VK_IMAGE_USAGE_STORAGE_BIT;

    for _ in 0..count {
        let ici = vk::VkImageCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            imageType: vk::VK_IMAGE_TYPE_2D,
            format: ci.imageFormat,
            extent: vk::VkExtent3D {
                width: ci.imageExtent.width,
                height: ci.imageExtent.height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: vk::VK_SAMPLE_COUNT_1_BIT,
            tiling: vk::VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: vk::VkImage = vk_null();
        let Some(create_img) = fns.create_image else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `ici` is valid.
        if unsafe { create_img(device, &raw const ici, ptr::null(), &raw mut image) }
            != vk::VK_SUCCESS
        {
            return vk::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        let mut req = vk::VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        if let Some(get_req) = fns.get_image_mem_req {
            // SAFETY: `image` is valid.
            unsafe { get_req(device, image, &raw mut req) };
        }
        let Some(mem_idx) =
            find_mem_type(req.memoryTypeBits, vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                .or_else(|| find_mem_type(req.memoryTypeBits, 0))
        else {
            return vk::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        };
        let mai = vk::VkMemoryAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: vk::VkDeviceMemory = vk_null();
        let Some(alloc_m) = fns.allocate_memory else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `mai` is valid.
        if unsafe { alloc_m(device, &raw const mai, ptr::null(), &raw mut memory) }
            != vk::VK_SUCCESS
        {
            return vk::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        let Some(bind_m) = fns.bind_image_memory else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `image` and `memory` are valid.
        if unsafe { bind_m(device, image, memory, 0) } != vk::VK_SUCCESS {
            return vk::VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        let cbai = vk::VkCommandBufferAllocateInfo {
            sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: cmd_pool,
            level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd: vk::VkCommandBuffer = ptr::null_mut();
        let Some(alloc_cb) = fns.alloc_cmd_bufs else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `cbai` is valid.
        if unsafe { alloc_cb(device, &raw const cbai, &raw mut cmd) } != vk::VK_SUCCESS {
            return vk::VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        let fci = vk::VkFenceCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut fence: vk::VkFence = vk_null();
        let Some(create_f) = fns.create_fence else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `fci` is valid.
        if unsafe { create_f(device, &raw const fci, ptr::null(), &raw mut fence) }
            != vk::VK_SUCCESS
        {
            return vk::VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        let exp = vk::VkExportSemaphoreCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let sci = vk::VkSemaphoreCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: ptr::from_ref(&exp).cast::<c_void>(),
            flags: 0,
        };
        let mut export_sem: vk::VkSemaphore = vk_null();
        let Some(create_s) = fns.create_sem else {
            return vk::VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `sci` and `exp` live for the call.
        if unsafe { create_s(device, &raw const sci, ptr::null(), &raw mut export_sem) }
            != vk::VK_SUCCESS
        {
            return vk::VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        slots.push(ShimImageSlot {
            image,
            memory,
            cmd,
            fence,
            in_flight: false,
            export_sem,
        });
    }

    let new_sc = ShimSwapchainState {
        width: ci.imageExtent.width,
        height: ci.imageExtent.height,
        format: ci.imageFormat,
        cmd_pool,
        slots,
        next_acquire: 0,
    };

    if let Ok(mut guard) = shim().swapchain.lock()
        && let Some(mut old) = guard.replace(new_sc)
    {
        destroy_swapchain_state(device, &fns, &mut old);
    }
    if !p_swapchain.is_null() {
        // SAFETY: caller provides a valid out-pointer.
        unsafe { *p_swapchain = shim_swapchain_handle() };
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_destroy_swapchain(
    device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    _p_allocator: *const vk::VkAllocationCallbacks,
) {
    if let Some(fns) = real_icd_fns()
        && let Ok(mut guard) = shim().swapchain.lock()
        && let Some(mut old) = guard.take()
    {
        destroy_swapchain_state(device, &fns, &mut old);
    }
}

unsafe extern "C" fn shim_vk_get_swapchain_images(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    p_count: *mut u32,
    p_images: *mut vk::VkImage,
) -> vk::VkResult {
    let Ok(guard) = shim().swapchain.lock() else {
        return vk::VK_ERROR_DEVICE_LOST;
    };
    let Some(sc) = guard.as_ref() else {
        return vk::VK_ERROR_OUT_OF_DATE_KHR;
    };
    let total = u32::try_from(sc.slots.len()).unwrap_or(0);
    if p_images.is_null() {
        // SAFETY: caller provides valid `p_count`.
        unsafe { *p_count = total };
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides valid `p_count`.
    let cap = unsafe { *p_count };
    let n = cap.min(total);
    for (i, slot) in sc.slots.iter().take(usize_from_u32(n)).enumerate() {
        // SAFETY: `i < n <= cap` inside caller array.
        let dst = unsafe { p_images.add(i) };
        // SAFETY: `dst` is writable inside caller's `p_images` array.
        unsafe { dst.write(slot.image) };
    }
    // SAFETY: update `*p_count`.
    unsafe { *p_count = n };
    if n < total {
        vk::VK_INCOMPLETE
    } else {
        vk::VK_SUCCESS
    }
}

fn acquire_impl(
    device: vk::VkDevice,
    semaphore: vk::VkSemaphore,
    fence: vk::VkFence,
    p_image_index: *mut u32,
) -> vk::VkResult {
    let Some(fns) = real_icd_fns() else {
        return vk::VK_ERROR_DEVICE_LOST;
    };
    let Ok(mut sc_guard) = shim().swapchain.lock() else {
        return vk::VK_ERROR_DEVICE_LOST;
    };
    let Some(sc) = sc_guard.as_mut() else {
        return vk::VK_ERROR_OUT_OF_DATE_KHR;
    };
    let idx = sc.next_acquire % sc.slots.len();
    sc.next_acquire = sc.next_acquire.wrapping_add(1);
    let slot = &mut sc.slots[idx];

    if slot.in_flight {
        if let Some(wf) = fns.wait_fences {
            // SAFETY: `slot.fence` is a valid in-flight fence on `device`.
            let r = unsafe { wf(device, 1, &raw const slot.fence, vk::VK_TRUE, SHIM_WAIT_NS) };
            if r != vk::VK_SUCCESS {
                return r;
            }
        }
        if let Some(rf) = fns.reset_fences {
            // SAFETY: fence just completed.
            let _res: vk::VkResult = unsafe { rf(device, 1, &raw const slot.fence) };
        }
        slot.in_flight = false;
    }

    // Signal `nvp`'s acquire semaphore/fence on dedicated Queue 1 (Invariant #1).
    if !semaphore.is_vk_null() || !fence.is_vk_null() {
        let Ok(sq) = shim().shim_queue.lock() else {
            return vk::VK_ERROR_DEVICE_LOST;
        };
        if !sq.is_null()
            && let Some(submit) = fns.queue_submit
        {
            let si = vk::VkSubmitInfo {
                sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 0,
                pCommandBuffers: ptr::null(),
                signalSemaphoreCount: u32::from(!semaphore.is_vk_null()),
                pSignalSemaphores: if semaphore.is_vk_null() {
                    ptr::null()
                } else {
                    &raw const semaphore
                },
            };
            // SAFETY: submitting 0-cmdbuf signal on dedicated Queue 1 under `shim_queue` mutex.
            let r = unsafe { submit(*sq, 1, &raw const si, fence) };
            if r != vk::VK_SUCCESS {
                return r;
            }
        }
    }

    if !p_image_index.is_null() {
        // SAFETY: caller provides a valid out-pointer.
        unsafe { *p_image_index = u32::try_from(idx).unwrap_or(0) };
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_acquire_next_image(
    device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    _timeout: u64,
    semaphore: vk::VkSemaphore,
    fence: vk::VkFence,
    p_image_index: *mut u32,
) -> vk::VkResult {
    acquire_impl(device, semaphore, fence, p_image_index)
}

unsafe extern "C" fn shim_vk_acquire_next_image2(
    device: vk::VkDevice,
    p_acquire_info: *const vk::VkAcquireNextImageInfoKHR,
    p_image_index: *mut u32,
) -> vk::VkResult {
    if p_acquire_info.is_null() {
        return vk::VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller provides a valid `VkAcquireNextImageInfoKHR`.
    let info = unsafe { &*p_acquire_info };
    acquire_impl(device, info.semaphore, info.fence, p_image_index)
}

/// Extract `(present_id, num_frames_per_batch)` from `VkPresentInfoKHR::pNext`.
unsafe fn parse_present_pnext(mut p_next: *const c_void) -> (u64, u32) {
    let mut present_id = 0u64;
    let mut batch = 0u32;
    while !p_next.is_null() {
        // SAFETY: walking a valid Vulkan `pNext` chain.
        let base = unsafe { &*p_next.cast::<vk::VkBaseInStructure>() };
        if base.sType == vk::VK_STRUCTURE_TYPE_PRESENT_ID_KHR {
            // SAFETY: `sType` identifies `VkPresentIdKHR`.
            let pid = unsafe { &*p_next.cast::<vk::VkPresentIdKHR>() };
            if pid.swapchainCount > 0 && !pid.pPresentIds.is_null() {
                // SAFETY: `pPresentIds` has at least 1 entry.
                present_id = unsafe { *pid.pPresentIds };
            }
        } else if base.sType == vk::VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR {
            // SAFETY: `sType` identifies `VkPresentId2KHR`.
            let pid2 = unsafe { &*p_next.cast::<vk::VkPresentId2KHR>() };
            if pid2.swapchainCount > 0 && !pid2.pPresentIds.is_null() {
                // SAFETY: `pPresentIds` has at least 1 entry.
                present_id = unsafe { *pid2.pPresentIds };
            }
        } else if base.sType == vk::VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV {
            // SAFETY: `sType` identifies `VkSetPresentConfigNV`.
            let cfg = unsafe { &*p_next.cast::<vk::VkSetPresentConfigNV>() };
            batch = cfg.numFramesPerBatch;
        }
        p_next = base.pNext.cast::<c_void>();
    }
    (present_id, batch)
}

#[expect(
    clippy::too_many_lines,
    reason = "handles Queue-1 blit to client dma-buf output ring, SYNC_FD export, and present-id capture"
)]
unsafe extern "C" fn shim_vk_queue_present(
    _queue: vk::VkQueue,
    p_present_info: *const vk::VkPresentInfoKHR,
) -> vk::VkResult {
    let Some(fns) = real_icd_fns() else {
        return vk::VK_ERROR_DEVICE_LOST;
    };
    let dev = shim()
        .real_device
        .lock()
        .ok()
        .map_or(ptr::null_mut(), |g| *g);
    if dev.is_null() || p_present_info.is_null() {
        return vk::VK_ERROR_DEVICE_LOST;
    }

    // SAFETY: caller provides a valid `VkPresentInfoKHR`.
    let info = unsafe { &*p_present_info };
    // SAFETY: inspecting chained `VkPresentId*` and `VkSetPresentConfigNV`.
    let (present_id, batch_count) = unsafe { parse_present_pnext(info.pNext) };
    let img_idx = if info.swapchainCount > 0 && !info.pImageIndices.is_null() {
        // SAFETY: `pImageIndices` has at least 1 entry.
        usize_from_u32(unsafe { *info.pImageIndices })
    } else {
        0
    };

    // Allocate the next client output ring target.
    let target_opt = {
        let ring = shim().output_ring.lock().ok();
        let cursor = shim().output_cursor.lock().ok();
        match (ring, cursor) {
            (Some(r), Some(mut c)) if !r.is_empty() => {
                let slot_idx = *c % r.len();
                *c = c.wrapping_add(1);
                Some((u32::try_from(slot_idx).unwrap_or(0), r[slot_idx]))
            }
            _ => None,
        }
    };

    let mut captured_item = None;

    if let Ok(mut sc_guard) = shim().swapchain.lock()
        && let Some(sc) = sc_guard.as_mut()
        && img_idx < sc.slots.len()
    {
        let (sc_w, sc_h, sc_fmt) = (sc.width, sc.height, sc.format);
        let slot = &mut sc.slots[img_idx];
        let cmd = slot.cmd;

        if let Some((ring_slot, target)) = target_opt {
            // Record blit from `shim_images[img_idx]` -> client output ring dma-buf.
            if let Some(reset_cb) = fns.reset_cmd_buf {
                // SAFETY: `slot` fence was waited in `acquire_impl`.
                let _res: vk::VkResult = unsafe { reset_cb(cmd, 0) };
            }
            let bi = vk::VkCommandBufferBeginInfo {
                sType: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            if let Some(begin_cb) = fns.begin_cmd_buf {
                // SAFETY: `cmd` is reset.
                let _res: vk::VkResult = unsafe { begin_cb(cmd, &raw const bi) };
            }

            record_img_barrier(
                &fns,
                cmd,
                slot.image,
                vk::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_ACCESS_MEMORY_WRITE_BIT,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );
            record_img_barrier(
                &fns,
                cmd,
                target.image,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
            );

            if sc_fmt == target.format && sc_w == target.width && sc_h == target.height {
                let region = vk::VkImageCopy {
                    srcSubresource: vk::VkImageSubresourceLayers {
                        aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    srcOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
                    dstSubresource: vk::VkImageSubresourceLayers {
                        aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    dstOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
                    extent: vk::VkExtent3D {
                        width: sc_w,
                        height: sc_h,
                        depth: 1,
                    },
                };
                if let Some(copy_f) = fns.cmd_copy {
                    // SAFETY: both images are in transfer layouts.
                    unsafe {
                        copy_f(
                            cmd,
                            slot.image,
                            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            target.image,
                            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1,
                            &raw const region,
                        );
                    }
                }
            } else {
                let region = vk::VkImageBlit {
                    srcSubresource: vk::VkImageSubresourceLayers {
                        aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    srcOffsets: [
                        vk::VkOffset3D { x: 0, y: 0, z: 0 },
                        vk::VkOffset3D {
                            x: i32::try_from(sc_w).unwrap_or(1),
                            y: i32::try_from(sc_h).unwrap_or(1),
                            z: 1,
                        },
                    ],
                    dstSubresource: vk::VkImageSubresourceLayers {
                        aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    dstOffsets: [
                        vk::VkOffset3D { x: 0, y: 0, z: 0 },
                        vk::VkOffset3D {
                            x: i32::try_from(target.width).unwrap_or(1),
                            y: i32::try_from(target.height).unwrap_or(1),
                            z: 1,
                        },
                    ],
                };
                if let Some(blit_f) = fns.cmd_blit {
                    // SAFETY: both images are in transfer layouts; handles RGBA<->BGRA swizzle cleanly.
                    unsafe {
                        blit_f(
                            cmd,
                            slot.image,
                            vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            target.image,
                            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1,
                            &raw const region,
                            vk::VK_FILTER_LINEAR,
                        );
                    }
                }
            }

            record_img_barrier(
                &fns,
                cmd,
                target.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_ACCESS_TRANSFER_WRITE_BIT,
                vk::VK_ACCESS_MEMORY_READ_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            );
            record_img_barrier(
                &fns,
                cmd,
                slot.image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                vk::VK_ACCESS_TRANSFER_READ_BIT,
                vk::VK_ACCESS_MEMORY_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            );
            if let Some(end_cb) = fns.end_cmd_buf {
                // SAFETY: finished recording `cmd`.
                let _res: vk::VkResult = unsafe { end_cb(cmd) };
            }

            // Submit on dedicated Queue 1 waiting on `nvp`'s present wait semaphores (Invariant #1).
            let wait_count = info.waitSemaphoreCount;
            let wait_stages =
                vec![vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; usize_from_u32(wait_count)];
            let si = vk::VkSubmitInfo {
                sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: wait_count,
                pWaitSemaphores: if wait_count > 0 {
                    info.pWaitSemaphores
                } else {
                    ptr::null()
                },
                pWaitDstStageMask: if wait_count > 0 {
                    wait_stages.as_ptr()
                } else {
                    ptr::null()
                },
                commandBufferCount: 1,
                pCommandBuffers: &raw const cmd,
                signalSemaphoreCount: 1,
                pSignalSemaphores: &raw const slot.export_sem,
            };

            let mut submitted = false;
            if let Ok(sq) = shim().shim_queue.lock()
                && !sq.is_null()
                && let Some(submit) = fns.queue_submit
            {
                // SAFETY: submitting blit on dedicated Queue 1 under `shim_queue` mutex.
                if unsafe { submit(*sq, 1, &raw const si, slot.fence) } == vk::VK_SUCCESS {
                    slot.in_flight = true;
                    submitted = true;
                }
            }

            let mut sync_fd = None;
            if submitted && let Some(get_fd) = fns.get_sem_fd {
                let fd_info = vk::VkSemaphoreGetFdInfoKHR {
                    sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
                    pNext: ptr::null(),
                    semaphore: slot.export_sem,
                    handleType: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                };
                let mut raw_fd: i32 = -1;
                // SAFETY: `slot.export_sem` was just signaled on Queue 1.
                if unsafe { get_fd(dev, &raw const fd_info, &raw mut raw_fd) } == vk::VK_SUCCESS
                    && raw_fd >= 0
                {
                    // SAFETY: `raw_fd` is a newly exported sync_file descriptor.
                    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                    // SAFETY: mark descriptor FD_CLOEXEC per RUST.md §13.
                    let _rc: i32 = unsafe { libc::fcntl(raw_fd, libc::F_SETFD, libc::FD_CLOEXEC) };
                    sync_fd = Some(owned);
                }
            }

            captured_item = Some(CapturedPresent {
                ring_slot,
                sync_fd,
                present_id,
                batch_count,
            });
        } else if info.waitSemaphoreCount > 0 {
            // Drain wait semaphores on Queue 1 even if no output ring is attached.
            let wait_stages = vec![
                vk::VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                usize_from_u32(info.waitSemaphoreCount)
            ];
            let si = vk::VkSubmitInfo {
                sType: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: info.waitSemaphoreCount,
                pWaitSemaphores: info.pWaitSemaphores,
                pWaitDstStageMask: wait_stages.as_ptr(),
                commandBufferCount: 0,
                pCommandBuffers: ptr::null(),
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };
            if let Ok(sq) = shim().shim_queue.lock()
                && !sq.is_null()
                && let Some(submit) = fns.queue_submit
            {
                // SAFETY: draining wait semaphores on dedicated Queue 1.
                let _res: vk::VkResult = unsafe { submit(*sq, 1, &raw const si, vk_null()) };
            }
        }
    }

    if let Some(item) = captured_item
        && let Ok(mut q) = shim().captured.lock()
    {
        q.push_back(item);
        shim().captured_cv.notify_all();
    }

    if present_id > 0
        && let Ok(mut cid) = shim().completed_present_id.lock()
        && present_id > *cid
    {
        *cid = present_id;
        shim().present_id_cv.notify_all();
    }

    if !info.pResults.is_null() {
        for i in 0..usize_from_u32(info.swapchainCount) {
            // SAFETY: `i < swapchainCount` inside caller's `pResults`.
            let dst = unsafe { info.pResults.add(i) };
            // SAFETY: `dst` is writable inside caller's `pResults`.
            unsafe { dst.write(vk::VK_SUCCESS) };
        }
    }

    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_get_swapchain_status(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
) -> vk::VkResult {
    vk::VK_SUCCESS
}

fn wait_present_id(present_id: u64, timeout_ns: u64) -> vk::VkResult {
    if present_id == 0 {
        return vk::VK_SUCCESS;
    }
    let timeout = Duration::from_nanos(timeout_ns.min(SHIM_WAIT_NS));
    let deadline = Instant::now() + timeout;
    let Ok(mut g) = shim().completed_present_id.lock() else {
        return vk::VK_ERROR_DEVICE_LOST;
    };
    while *g < present_id {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return vk::VK_TIMEOUT;
        };
        let Ok((next, _)) = shim().present_id_cv.wait_timeout(g, rem) else {
            return vk::VK_ERROR_DEVICE_LOST;
        };
        g = next;
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_wait_for_present(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    present_id: u64,
    timeout: u64,
) -> vk::VkResult {
    wait_present_id(present_id, timeout)
}

unsafe extern "C" fn shim_vk_wait_for_present2(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    p_info: *const vk::VkPresentWait2InfoKHR,
) -> vk::VkResult {
    if p_info.is_null() {
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides a valid `VkPresentWait2InfoKHR`.
    let info = unsafe { &*p_info };
    wait_present_id(info.presentId, info.timeout)
}

unsafe extern "C" fn shim_vk_release_swapchain_images(
    _device: vk::VkDevice,
    _p_info: *const vk::VkReleaseSwapchainImagesInfoEXT,
) -> vk::VkResult {
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_get_swapchain_timing(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    p_props: *mut vk::VkSwapchainTimingPropertiesEXT,
    p_counter: *mut u64,
) -> vk::VkResult {
    if !p_props.is_null() {
        // SAFETY: caller provides a valid writable `VkSwapchainTimingPropertiesEXT`.
        let props = unsafe { &mut *p_props };
        props.refreshDuration = 4_166_667; // 240 Hz nominal
        props.refreshInterval = 4_166_667;
    }
    if !p_counter.is_null() {
        // SAFETY: caller provides a valid counter out-pointer.
        unsafe { *p_counter = 1 };
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_set_latency_sleep_mode(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    _p_info: *const vk::VkLatencySleepModeInfoNV,
) -> vk::VkResult {
    vk::VK_SUCCESS
}

/// CRITICAL Invariant #2: signal `(signalSemaphore, value)` via real `vkSignalSemaphore` so
/// Smooth Motion never deadlocks on Reflex sleep.
unsafe extern "C" fn shim_vk_latency_sleep(
    device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    p_sleep_info: *const vk::VkLatencySleepInfoNV,
) -> vk::VkResult {
    if p_sleep_info.is_null() {
        return vk::VK_SUCCESS;
    }
    // SAFETY: caller provides a valid `VkLatencySleepInfoNV`.
    let info = unsafe { &*p_sleep_info };
    if !info.signalSemaphore.is_vk_null()
        && let Some(fns) = real_icd_fns()
        && let Some(sig) = fns.signal_sem
    {
        let si = vk::VkSemaphoreSignalInfo {
            sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            pNext: ptr::null(),
            semaphore: info.signalSemaphore,
            value: info.value,
        };
        // SAFETY: signaling the Reflex timeline semaphore on the real NVIDIA ICD.
        return unsafe { sig(device, &raw const si) };
    }
    vk::VK_SUCCESS
}

unsafe extern "C" fn shim_vk_set_latency_marker(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    _p_info: *const vk::VkSetLatencyMarkerInfoNV,
) {
}

unsafe extern "C" fn shim_vk_get_latency_timings(
    _device: vk::VkDevice,
    _swapchain: vk::VkSwapchainKHR,
    p_info: *mut vk::VkGetLatencyMarkerInfoNV,
) {
    if !p_info.is_null() {
        // SAFETY: caller provides a valid writable `VkGetLatencyMarkerInfoNV`.
        unsafe { (*p_info).timingCount = 0 };
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct wrapper for VkImageMemoryBarrier on Queue 1"
)]
fn record_img_barrier(
    fns: &RealIcdFns,
    cmd: vk::VkCommandBuffer,
    image: vk::VkImage,
    old_layout: vk::VkImageLayout,
    new_layout: vk::VkImageLayout,
    src_access: u32,
    dst_access: u32,
    src_stage: u32,
    dst_stage: u32,
) {
    let barrier = vk::VkImageMemoryBarrier {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: vk::FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: vk::VkImageSubresourceRange {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    if let Some(f) = fns.cmd_barrier {
        // SAFETY: `cmd` is recording on Queue 1.
        unsafe {
            f(
                cmd,
                src_stage,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &raw const barrier,
            );
        }
    }
}

fn zeroed_mem_props() -> vk::VkPhysicalDeviceMemoryProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid.
    unsafe { core::mem::zeroed() }
}

fn zeroed_ext_prop() -> vk::VkExtensionProperties {
    // SAFETY: Vulkan C struct where all-zeroes is valid.
    unsafe { core::mem::zeroed() }
}
