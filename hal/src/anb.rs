// SPDX-License-Identifier: MIT
//! `VK_ANDROID_native_buffer` (spec version 8) over dma-buf / DRM-modifier / `sync_fd` support.
//!
//! Mirrors Mesa `vk_android.c` semantics (gralloc usage mapping, `AcquireImageANDROID` fd
//! ownership, release fence export and fence pooling) against minigbm's `cros_gralloc_handle`.
//! Per-device tracked ANB images and pooled export fences live under `DeviceState::mutable`.

use std::{
    ffi::{c_int, c_void},
    sync::Arc,
};

use hal_logic::anb::{
    anb_format_matches_fourcc, fourcc_to_string, pick_memory_type, swapchain_gralloc_usage,
    swapchain_gralloc_usage2, validate_cros_handle_header, validate_cros_handle_magic,
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C constants and structs imported from hal-sys"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::usize_from_u32;

use crate::{
    ahb::{self, WrapperKind},
    astc,
    chain::{ChainStorage, chain_find, chain_replace},
    diag::{guard_vk, guard_void, log_err, log_trace, log_warn, vkr},
    gputime,
    nd::{nd_is_null, nd_null, nd_to_u64},
    os::{
        OwnedFd, close_raw_fd, const_c_int, dup_fd_cloexec, errno_desc, lseek_dmabuf_size,
        poll_fd_in,
    },
    state::{AnbImage, DeviceState, device_get, queue_device},
};

fn anb_device(device: VkDevice, fn_name: &str) -> Option<Arc<DeviceState>> {
    let Some(d) = device_get(device) else {
        log_err!("{fn_name}({device:p}): not a device created through this HAL");
        return None;
    };
    if !d.anb_enabled {
        log_err!("{fn_name}({device:p}): VK_ANDROID_native_buffer was not enabled on this device");
        return None;
    }
    Some(d)
}

/// `vkGetSwapchainGrallocUsageANDROID` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_swapchain_gralloc_usage_android(
    device: VkDevice,
    format: VkFormat,
    image_usage: VkImageUsageFlags,
    gralloc_usage: *mut c_int,
) -> VkResult {
    guard_vk("vkGetSwapchainGrallocUsageANDROID", || {
        if anb_device(device, "vkGetSwapchainGrallocUsageANDROID").is_none() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        match swapchain_gralloc_usage(format, image_usage) {
            Ok(u) => {
                if !gralloc_usage.is_null() {
                    // SAFETY: caller guarantees `gralloc_usage` is writable.
                    unsafe { *gralloc_usage = u };
                }
                log_trace!(
                    "vkGetSwapchainGrallocUsageANDROID(format {format}, usage 0x{image_usage:x}) \
                     -> 0x{u:x}"
                );
                VK_SUCCESS
            }
            Err(e) => {
                log_err!("vkGetSwapchainGrallocUsageANDROID: {e} -> VK_ERROR_FORMAT_NOT_SUPPORTED");
                VK_ERROR_FORMAT_NOT_SUPPORTED
            }
        }
    })
}

/// `vkGetSwapchainGrallocUsage2ANDROID` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_swapchain_gralloc_usage2_android(
    device: VkDevice,
    format: VkFormat,
    image_usage: VkImageUsageFlags,
    swapchain_usage: VkSwapchainImageUsageFlagsANDROID,
    consumer: *mut u64,
    producer: *mut u64,
) -> VkResult {
    guard_vk("vkGetSwapchainGrallocUsage2ANDROID", || {
        if anb_device(device, "vkGetSwapchainGrallocUsage2ANDROID").is_none() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        match swapchain_gralloc_usage2(format, image_usage, swapchain_usage) {
            Ok((c, p)) => {
                if !consumer.is_null() {
                    // SAFETY: caller guarantees `consumer` is writable.
                    unsafe { *consumer = c };
                }
                if !producer.is_null() {
                    // SAFETY: caller guarantees `producer` is writable.
                    unsafe { *producer = p };
                }
                log_trace!(
                    "vkGetSwapchainGrallocUsage2ANDROID(format {format}, usage 0x{image_usage:x}) \
                     -> consumer 0x{c:x} producer 0x{p:x}"
                );
                VK_SUCCESS
            }
            Err(e) => {
                log_err!(
                    "vkGetSwapchainGrallocUsage2ANDROID: {e} -> VK_ERROR_FORMAT_NOT_SUPPORTED"
                );
                VK_ERROR_FORMAT_NOT_SUPPORTED
            }
        }
    })
}

/// Validate that a `native_handle_t` is a minigbm `cros_gralloc_handle` and return a reference to
/// it.
///
/// # Safety
/// If `h` is non-null, it must point to a readable `native_handle_t` (and, when its header matches
/// `cros_gralloc_handle`, the full `cros_gralloc_handle` struct).
pub(crate) unsafe fn cros_handle<'a>(
    h: *const native_handle_t,
    who: &str,
) -> Result<&'a cros_gralloc_handle, VkResult> {
    if h.is_null() {
        log_err!("{who}: the buffer handle is NULL -> VK_ERROR_INVALID_EXTERNAL_HANDLE");
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    // SAFETY: caller guarantees `h` points to a readable `native_handle_t`.
    let hdr = unsafe { &*h };
    if let Err(e) = validate_cros_handle_header(hdr.version, hdr.numFds, hdr.numInts) {
        log_err!(
            "{who}: handle {h:p} is {e}. Remedy: the guest must run minigbm gralloc \
             (ro.hardware.gralloc=minigbm_gbm_mesa) -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    // SAFETY: header version/fd/int counts match `cros_gralloc_handle` (`sizeof == 152` asserted in `hal-sys`).
    let g = unsafe { &*h.cast::<cros_gralloc_handle>() };
    if let Err(e) = validate_cros_handle_magic(g.magic) {
        log_err!(
            "{who}: handle {h:p} {e}. Remedy: the guest must run minigbm gralloc -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE"
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    Ok(g)
}

/// Ask the ICD whether it can import a dma-buf with `modifier` for an image of `ci` and `usage`.
///
/// # Safety
/// `ci` and its `pNext` chain must be valid Vulkan structures.
pub(crate) unsafe fn modifier_usage_ok(
    d: &DeviceState,
    ci: &VkImageCreateInfo,
    modifier: u64,
    usage: VkImageUsageFlags,
) -> VkResult {
    let Some(gpdifp2) = d.inst.GetPhysicalDeviceImageFormatProperties2 else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let mut fmt_list_copy: VkImageFormatListCreateInfo;
    let mut mod_info = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        pNext: std::ptr::null(),
        drmFormatModifier: modifier,
        sharingMode: ci.sharingMode,
        queueFamilyIndexCount: if ci.sharingMode == VK_SHARING_MODE_CONCURRENT {
            ci.queueFamilyIndexCount
        } else {
            0
        },
        pQueueFamilyIndices: if ci.sharingMode == VK_SHARING_MODE_CONCURRENT {
            ci.pQueueFamilyIndices
        } else {
            std::ptr::null()
        },
    };
    // SAFETY: `ci.pNext` is a valid Vulkan `pNext` chain.
    if let Some(fl_ptr) = unsafe {
        chain_find::<VkImageFormatListCreateInfo>(
            ci.pNext,
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        )
    } {
        // SAFETY: matched `VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO`.
        fmt_list_copy = unsafe { *fl_ptr };
        fmt_list_copy.pNext = std::ptr::null();
        mod_info.pNext = (&raw const fmt_list_copy).cast();
    }
    let ext = VkPhysicalDeviceExternalImageFormatInfo {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        pNext: (&raw const mod_info).cast(),
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let info = VkPhysicalDeviceImageFormatInfo2 {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        pNext: (&raw const ext).cast(),
        format: ci.format,
        type_: ci.imageType,
        tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        usage,
        flags: ci.flags,
    };
    let mut eprops = VkExternalImageFormatProperties {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
        pNext: std::ptr::null_mut(),
        externalMemoryProperties: VkExternalMemoryProperties {
            externalMemoryFeatures: 0,
            exportFromImportedHandleTypes: 0,
            compatibleHandleTypes: 0,
        },
    };
    let mut props = VkImageFormatProperties2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        pNext: (&raw mut eprops).cast(),
        imageFormatProperties: VkImageFormatProperties {
            maxExtent: VkExtent3D {
                width: 0,
                height: 0,
                depth: 0,
            },
            maxMipLevels: 0,
            maxArrayLayers: 0,
            sampleCounts: 0,
            maxResourceSize: 0,
        },
    };
    // SAFETY: `info` and `props` chains live on the stack for the duration of the call.
    let mut r = unsafe { gpdifp2(d.physical_device, &raw const info, &raw mut props) };
    if r == VK_SUCCESS
        && (eprops.externalMemoryProperties.externalMemoryFeatures
            & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)
            == 0
    {
        r = VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    r
}

/// Core ANB import: create an explicit-modifier ICD image for `nb`, import the gralloc dma-buf as
/// dedicated memory, and bind it. Caller owns the returned `(VkImage, VkDeviceMemory)`.
///
/// # Safety
/// `ci`, `nb`, and `alloc` must be valid Vulkan pointers for the call duration.
#[expect(
    clippy::too_many_lines,
    reason = "linear ANB dma-buf validation, image creation, memory import, and bind sequence"
)]
pub(crate) unsafe fn anb_import(
    d: &DeviceState,
    ci: &VkImageCreateInfo,
    nb: &VkNativeBufferANDROID,
    alloc: *const VkAllocationCallbacks,
    who: &str,
) -> Result<(VkImage, VkDeviceMemory), VkResult> {
    let device = d.handle;
    // SAFETY: `nb.handle` is a `buffer_handle_t` (`*const native_handle_t`) from Android loader.
    let g = unsafe { cros_handle(nb.handle, who) }?;
    let fcc = fourcc_to_string(g.format);
    let modifier = g.format_modifier;
    let stride = g.strides[0];
    let offset = g.offsets[0];
    let g_format = g.format;
    let g_width = g.width;
    let g_height = g.height;
    let g_num_planes = g.num_planes;
    let g_droid_format = g.droid_format;
    let g_usage = g.usage;
    let g_fd0 = g.fds[0];
    let facts = format!(
        "fourcc {fcc} (0x{g_format:08x}), modifier 0x{modifier:016x}, plane0 stride {stride} B offset \
         {offset}, {g_width}x{g_height}, planes {g_num_planes}, droid_format {g_droid_format}, \
         usage 0x{g_usage:x}, VkFormat {}, extent {}x{}",
        ci.format, ci.extent.width, ci.extent.height
    );

    if g.num_planes != 1 || g.fds[0] < 0 {
        log_err!(
            "{who}: only single-plane buffers are implemented ({}); {facts} -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED",
            if g.fds[0] < 0 {
                "fds[0] < 0"
            } else {
                "multi-planar"
            }
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    if modifier == HAL_SYS_DRM_FORMAT_MOD_INVALID {
        log_err!(
            "{who}: the buffer carries DRM_FORMAT_MOD_INVALID (implicit layout), which cannot be \
             imported with an explicit modifier; {facts} -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    if !anb_format_matches_fourcc(ci.format, g.format) {
        log_err!(
            "{who}: VkFormat {} does not match the gralloc buffer's DRM format; {facts} -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.format
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    if ci.imageType != VK_IMAGE_TYPE_2D
        || ci.mipLevels != 1
        || ci.arrayLayers != 1
        || ci.extent.depth != 1
        || ci.extent.width > g.width
        || ci.extent.height > g.height
    {
        log_err!(
            "{who}: image (type {}, {} mips, {} layers, {}x{}x{}) does not fit the buffer; \
             {facts} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            ci.imageType,
            ci.mipLevels,
            ci.arrayLayers,
            ci.extent.width,
            ci.extent.height,
            ci.extent.depth
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }

    // Rebuild pNext keeping only VkImageFormatListCreateInfo and VkImageStencilUsageCreateInfo.
    let mut fmt_list: VkImageFormatListCreateInfo;
    let mut stencil: VkImageStencilUsageCreateInfo;
    let mut kept: *const c_void = std::ptr::null();
    let mut cur = ci.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID
            | HAL_SYS_VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID => {}
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO => {
                // SAFETY: matched `VkImageFormatListCreateInfo`.
                fmt_list = unsafe { *cur.cast::<VkImageFormatListCreateInfo>() };
                fmt_list.pNext = kept;
                kept = (&raw const fmt_list).cast();
            }
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {
                // SAFETY: matched `VkImageStencilUsageCreateInfo`.
                stencil = unsafe { *cur.cast::<VkImageStencilUsageCreateInfo>() };
                stencil.pNext = kept;
                kept = (&raw const stencil).cast();
            }
            other => {
                log_err!(
                    "{who}: unsupported structure (sType {other}) chained next to \
                     VkNativeBufferANDROID -> VK_ERROR_FEATURE_NOT_PRESENT"
                );
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
        }
        cur = s.pNext.cast();
    }

    let plane = VkSubresourceLayout {
        offset: u64::from(offset),
        size: 0,
        rowPitch: u64::from(stride),
        arrayPitch: 0,
        depthPitch: 0,
    };
    let drm = VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: kept,
        drmFormatModifier: modifier,
        drmFormatModifierPlaneCount: 1,
        pPlaneLayouts: &raw const plane,
    };
    let ext = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const drm).cast(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut ici = *ci;
    ici.pNext = (&raw const ext).cast();
    ici.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

    // SAFETY: `ici` and its stack-allocated `pNext` chain are valid.
    let mut r = unsafe { modifier_usage_ok(d, &ici, modifier, ici.usage) };
    if r != VK_SUCCESS
        && modifier == HAL_SYS_DRM_FORMAT_MOD_LINEAR
        && (ici.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0
    {
        let stripped = ici.usage & !VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        // SAFETY: `ici` is valid.
        if unsafe { modifier_usage_ok(d, &ici, modifier, stripped) } == VK_SUCCESS {
            log_warn!(
                "{who}: the ICD rejects INPUT_ATTACHMENT usage on a LINEAR dma-buf and accepts \
                 the rest; importing without VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT (usage \
                 0x{:x} -> 0x{stripped:x})",
                ici.usage
            );
            ici.usage = stripped;
            r = VK_SUCCESS;
        }
    }
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkGetPhysicalDeviceImageFormatProperties2(DRM modifier, DMA_BUF import, \
             usage 0x{:x}, flags 0x{:x}) -> {}; {facts}",
            ici.usage,
            ici.flags,
            vkr(r)
        );
        return Err(r);
    }

    let Some(create_img) = d.CreateImage else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(destroy_img) = d.DestroyImage else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(get_fd_props) = d.GetMemoryFdPropertiesKHR else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(get_reqs2) = d.anb_GetImageMemoryRequirements2 else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(alloc_mem) = d.AllocateMemory else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(free_mem) = d.FreeMemory else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let Some(bind2) = d.anb_BindImageMemory2 else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };

    let mut img: VkImage = nd_null();
    // SAFETY: `ici` and its stack `pNext` chain stay live across `vkCreateImage`.
    let r = unsafe { create_img(device, &raw const ici, alloc, &raw mut img) };
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkCreateImage(DRM modifier explicit) -> {}; {facts}",
            vkr(r)
        );
        return Err(r);
    }

    let cleanup = |img: VkImage, mem: VkDeviceMemory| {
        // SAFETY: destroying objects we just created on error.
        unsafe { destroy_img(device, img, alloc) };
        if !nd_is_null(mem) {
            // SAFETY: freeing memory we just allocated on error.
            unsafe { free_mem(device, mem, alloc) };
        }
    };

    let dup_fd = match dup_fd_cloexec(g_fd0) {
        Ok(fd) => fd,
        Err(e) => {
            log_err!("{who}: dup of dma-buf fd {g_fd0} failed: {}", errno_desc(e));
            cleanup(img, nd_null());
            return Err(if e == const_c_int(EMFILE) {
                VK_ERROR_TOO_MANY_OBJECTS
            } else {
                VK_ERROR_OUT_OF_HOST_MEMORY
            });
        }
    };

    let buf_size = match lseek_dmabuf_size(dup_fd.as_raw()) {
        Ok(sz) => sz,
        Err(e) => {
            log_err!(
                "{who}: lseek on dma-buf fd {g_fd0} failed ({}); its size cannot be checked; {facts}",
                errno_desc(e)
            );
            cleanup(img, nd_null());
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
    };

    let mut fdp = VkMemoryFdPropertiesKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
        pNext: std::ptr::null_mut(),
        memoryTypeBits: 0,
    };
    // SAFETY: `dup_fd` is a valid open dma-buf descriptor.
    let r = unsafe {
        get_fd_props(
            device,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            dup_fd.as_raw(),
            &raw mut fdp,
        )
    };
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkGetMemoryFdPropertiesKHR(DMA_BUF) -> {}; {facts}",
            vkr(r)
        );
        cleanup(img, nd_null());
        return Err(r);
    }

    let mut dreq = VkMemoryDedicatedRequirements {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        pNext: std::ptr::null_mut(),
        prefersDedicatedAllocation: 0,
        requiresDedicatedAllocation: 0,
    };
    let mut mreq = VkMemoryRequirements2 {
        sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        pNext: (&raw mut dreq).cast(),
        memoryRequirements: VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        },
    };
    let mri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: std::ptr::null(),
        image: img,
    };
    // SAFETY: `mri` and `mreq` are stack-allocated and valid.
    unsafe { get_reqs2(device, &raw const mri, &raw mut mreq) };
    let need = mreq.memoryRequirements.size;
    if buf_size < need {
        log_err!(
            "{who}: dma-buf is {buf_size} bytes but the image needs {need}; {facts} -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE"
        );
        cleanup(img, nd_null());
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }

    let allowed_bits = fdp.memoryTypeBits & mreq.memoryRequirements.memoryTypeBits;
    let Some(mem_type) = pick_memory_type(allowed_bits, &d.mem_props) else {
        log_err!(
            "{who}: no memory type is allowed both by the dma-buf (0x{:x}) and by the image \
             (0x{:x}); {facts} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            fdp.memoryTypeBits,
            mreq.memoryRequirements.memoryTypeBits
        );
        cleanup(img, nd_null());
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    };

    let ded = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: std::ptr::null(),
        image: img,
        buffer: nd_null(),
    };
    let imp = VkImportMemoryFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        pNext: (&raw const ded).cast(),
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        fd: dup_fd.as_raw(),
    };
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const imp).cast(),
        allocationSize: need,
        memoryTypeIndex: mem_type,
    };
    let mut mem: VkDeviceMemory = nd_null();
    // SAFETY: `mai` chain is valid; on `VK_SUCCESS` the ICD takes ownership of `imp.fd`.
    let r = unsafe { alloc_mem(device, &raw const mai, alloc, &raw mut mem) };
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkAllocateMemory(import DMA_BUF, dedicated, {need} bytes, type {mem_type}) \
             -> {}; {facts}",
            vkr(r)
        );
        cleanup(img, nd_null());
        return Err(r);
    }
    // Successful import transfers fd ownership to the ICD.
    let _: c_int = dup_fd.into_raw();

    let bind = VkBindImageMemoryInfo {
        sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        pNext: std::ptr::null(),
        image: img,
        memory: mem,
        memoryOffset: 0,
    };
    // SAFETY: binding the newly created image to its dedicated imported memory.
    let r = unsafe { bind2(device, 1, &raw const bind) };
    if r != VK_SUCCESS {
        log_err!("{who}: ICD vkBindImageMemory2 -> {}; {facts}", vkr(r));
        cleanup(img, mem);
        return Err(r);
    }
    log_trace!(
        "{who}: image 0x{:x} <- dma-buf {buf_size} B, memory type {mem_type}, {need} B dedicated; \
         {facts}",
        nd_to_u64(img)
    );
    Ok((img, mem))
}

/// `vkCreateImage` intercept.
pub(crate) unsafe extern "C" fn nvhal_create_image(
    device: VkDevice,
    ci_ptr: *const VkImageCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_image: *mut VkImage,
) -> VkResult {
    guard_vk("vkCreateImage", || {
        // SAFETY: `create_image_inner` validates `device`, `ci_ptr`, and `p_image`.
        unsafe { create_image_inner(device, ci_ptr, alloc, p_image) }
    })
}

unsafe fn create_image_inner(
    device: VkDevice,
    ci_ptr: *const VkImageCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_image: *mut VkImage,
) -> VkResult {
    let Some(d) = device_get(device) else {
        log_err!("vkCreateImage({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if ci_ptr.is_null() || p_image.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller guarantees `ci_ptr` is valid.
    let ci = unsafe { &*ci_ptr };
    // SAFETY: `ci.pNext` is a valid Vulkan `pNext` chain.
    let nb_ptr = unsafe {
        chain_find::<VkNativeBufferANDROID>(
            ci.pNext,
            HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
        )
    };
    // SAFETY: `ci.pNext` is a valid Vulkan `pNext` chain.
    let sc_ptr = unsafe {
        chain_find::<VkImageSwapchainCreateInfoKHR>(
            ci.pNext,
            VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR,
        )
    };
    if let Some(sc_p) = sc_ptr
        && nb_ptr.is_none()
    {
        // SAFETY: matched `VkImageSwapchainCreateInfoKHR`.
        let sc = unsafe { &*sc_p };
        if !nd_is_null(sc.swapchain) {
            // SAFETY: `sc` and `ci` are valid.
            return unsafe { ahb::sc_create_image(&d, ci, sc, alloc, p_image) };
        }
        // swapchain == VK_NULL_HANDLE: strip the struct so the ICD never sees VK_KHR_swapchain.
        let mut storage = ChainStorage::<1024>::new();
        let mut t = *ci;
        // SAFETY: `sc_p` is in `ci.pNext` and `storage` outlives the recursive call.
        let Some(new_next) = (unsafe {
            chain_replace(
                ci.pNext,
                sc_p.cast(),
                std::ptr::null(),
                None,
                &mut storage,
                "vkCreateImage",
            )
        }) else {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        };
        t.pNext = new_next;
        // SAFETY: `t` has the null swapchain node removed; no cycle possible.
        return unsafe { create_image_inner(device, &raw const t, alloc, p_image) };
    }
    let Some(nb_p) = nb_ptr else {
        // SAFETY: `ci` and `p_image` are valid.
        if let Some(r) = unsafe { ahb::ahb_create_image(&d, ci, alloc, p_image) } {
            return r;
        }
        // SAFETY: `ci` and `p_image` are valid.
        if let Some(r) = unsafe { astc::create_image(&d, ci, alloc, p_image) } {
            return r;
        }
        let Some(create_img) = d.CreateImage else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding unmodified `vkCreateImage` to the ICD.
        let r = unsafe { create_img(device, ci_ptr, alloc, p_image) };
        if r == VK_SUCCESS {
            // SAFETY: ICD wrote `*p_image`.
            let img = unsafe { *p_image };
            if ahb::is_wrapper_handle(nd_to_u64(img)) {
                log_err!(
                    "vkCreateImage: the ICD returned VkImage 0x{:x}, which equals a live wrapper \
                     handle; translation is now ambiguous",
                    nd_to_u64(img)
                );
            }
        }
        return r;
    };

    if !d.anb_enabled {
        log_err!(
            "vkCreateImage: VkNativeBufferANDROID chained, but VK_ANDROID_native_buffer is not \
             enabled on this device -> VK_ERROR_EXTENSION_NOT_PRESENT"
        );
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    // SAFETY: `nb_p` is valid in `ci.pNext`.
    let nb = unsafe { &*nb_p };
    // SAFETY: `ci`, `nb`, and `alloc` are valid.
    let (img, mem) = match unsafe { anb_import(&d, ci, nb, alloc, "vkCreateImage(ANB)") } {
        Ok(pair) => pair,
        Err(r) => return r,
    };
    d.mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .anb_images
        .push(AnbImage {
            image: img,
            memory: mem,
        });
    // SAFETY: caller guarantees `p_image` is writable.
    unsafe { *p_image = img };
    VK_SUCCESS
}

/// `vkDestroyImage` intercept.
pub(crate) unsafe extern "C" fn nvhal_destroy_image(
    device: VkDevice,
    image: VkImage,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyImage", || {
        let Some(d) = device_get(device) else {
            log_err!("vkDestroyImage({device:p}): not a device created through this HAL");
            return;
        };
        // SAFETY: `alloc` is valid for the duration of the call.
        if unsafe { ahb::ahb_destroy_image(&d, image, alloc) } {
            return;
        }
        // SAFETY: `alloc` is valid for the duration of the call.
        if unsafe { astc::destroy_image(&d, image, alloc) } {
            return;
        }
        let mut mem: VkDeviceMemory = nd_null();
        if !nd_is_null(image) {
            let mut m = d
                .mutable
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let target = nd_to_u64(image);
            if let Some(pos) = m
                .anb_images
                .iter()
                .position(|e| nd_to_u64(e.image) == target)
            {
                mem = m.anb_images.swap_remove(pos).memory;
            }
        }
        if let Some(destroy_img) = d.DestroyImage {
            // SAFETY: forwarding `vkDestroyImage` to the ICD.
            unsafe { destroy_img(device, image, alloc) };
        }
        if !nd_is_null(mem)
            && let Some(free_mem) = d.FreeMemory
        {
            // SAFETY: freeing dedicated ANB memory owned by this image.
            unsafe { free_mem(device, mem, alloc) };
        }
    });
}

#[expect(
    clippy::too_many_lines,
    reason = "validates swapchain wrapper binds, translates AHB wrappers, and expands ASTC binds in one pass"
)]
unsafe fn bind2_impl(
    device: VkDevice,
    n: u32,
    infos_ptr: *const VkBindImageMemoryInfo,
    khr: bool,
) -> VkResult {
    const WHO: &str = "vkBindImageMemory2(swapchain image)";
    let Some(d) = device_get(device) else {
        log_err!("vkBindImageMemory2({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let n_usize = usize_from_u32(n);
    let infos = if n_usize == 0 || infos_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `infos_ptr` has `n` valid entries.
        unsafe { std::slice::from_raw_parts(infos_ptr, n_usize) }
    };

    let mut nsc = 0usize;
    for (i, info) in infos.iter().enumerate() {
        // SAFETY: `info.pNext` is a valid Vulkan chain.
        let nb = unsafe {
            chain_find::<VkNativeBufferANDROID>(
                info.pNext,
                HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
            )
        };
        // SAFETY: `info.pNext` is a valid Vulkan chain.
        let sci = unsafe {
            chain_find::<VkBindImageMemorySwapchainInfoKHR>(
                info.pNext,
                VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR,
            )
        };
        let kind = ahb::image_wrapper_kind(info.image);
        if kind != WrapperKind::Swapchain {
            if nb.is_some() {
                log_err!(
                    "vkBindImageMemory2: pBindInfos[{i}] chains VkNativeBufferANDROID for image \
                     0x{:x}, which was not created with VkImageSwapchainCreateInfoKHR ({}); only \
                     such an image can be bound to swapchain memory -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                    nd_to_u64(info.image),
                    if kind == WrapperKind::Ahb {
                        "it is an AHB image"
                    } else {
                        "it is a plain ICD image"
                    }
                );
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            if let Some(sci_p) = sci {
                // SAFETY: matched `VkBindImageMemorySwapchainInfoKHR`.
                let image_index = unsafe { (*sci_p).imageIndex };
                log_err!(
                    "vkBindImageMemory2: pBindInfos[{i}] chains VkBindImageMemorySwapchainInfoKHR \
                     (imageIndex {image_index}) for image 0x{:x}, which was not created with \
                     VkImageSwapchainCreateInfoKHR -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                    nd_to_u64(info.image)
                );
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            continue;
        }
        if nb.is_none() || sci.is_none() || !nd_is_null(info.memory) {
            log_err!(
                "vkBindImageMemory2: pBindInfos[{i}]: image 0x{:x} was created with \
                 VkImageSwapchainCreateInfoKHR and can only be bound to swapchain memory: \
                 VkBindImageMemorySwapchainInfoKHR {}, VkNativeBufferANDROID {} (the Android \
                 loader adds it), memory 0x{:x} (must be VK_NULL_HANDLE) -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE",
                nd_to_u64(info.image),
                if sci.is_some() { "chained" } else { "MISSING" },
                if nb.is_some() { "chained" } else { "MISSING" },
                nd_to_u64(info.memory)
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        let mut cur = info.pNext;
        while !cur.is_null() {
            // SAFETY: `cur` walks `info.pNext`.
            let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
            match s.sType {
                HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID
                | VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR
                | VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR => {}
                VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO => {
                    // SAFETY: matched `VkBindImageMemoryDeviceGroupInfo`.
                    let g = unsafe { &*cur.cast::<VkBindImageMemoryDeviceGroupInfo>() };
                    let first_zero = if g.deviceIndexCount == 0 {
                        true
                    } else if g.pDeviceIndices.is_null() {
                        false
                    } else {
                        // SAFETY: `deviceIndexCount >= 1` and `pDeviceIndices` is non-null.
                        unsafe { *g.pDeviceIndices == 0 }
                    };
                    let trivial = g.splitInstanceBindRegionCount == 0
                        && g.deviceIndexCount <= 1
                        && first_zero;
                    if !trivial {
                        log_err!(
                            "vkBindImageMemory2: pBindInfos[{i}]: \
                             VkBindImageMemoryDeviceGroupInfo ({} device indices, {} \
                             split-instance regions) on a swapchain-bound image is not \
                             implemented -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                            g.deviceIndexCount,
                            g.splitInstanceBindRegionCount
                        );
                        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
                    }
                }
                other => {
                    log_err!(
                        "vkBindImageMemory2: pBindInfos[{i}]: structure sType {other} chained to \
                         the bind of a swapchain-bound image is not implemented -> \
                         VK_ERROR_INVALID_EXTERNAL_HANDLE"
                    );
                    return VK_ERROR_INVALID_EXTERNAL_HANDLE;
                }
            }
            cur = s.pNext.cast();
        }
        nsc += 1;
    }

    // Realise swapchain wrapper binds.
    let mut r = VK_SUCCESS;
    if nsc > 0 {
        for info in infos {
            if ahb::image_wrapper_kind(info.image) != WrapperKind::Swapchain {
                continue;
            }
            // SAFETY: validated above that `VkNativeBufferANDROID` is present in `info.pNext`.
            let Some(nb_p) = (unsafe {
                chain_find::<VkNativeBufferANDROID>(
                    info.pNext,
                    HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
                )
            }) else {
                continue;
            };
            // SAFETY: `nb_p` is valid per `chain_find` above.
            let nb_ref = unsafe { &*nb_p };
            // SAFETY: `nb_ref` points to a valid `VkNativeBufferANDROID` in `info.pNext`.
            let ri = unsafe { ahb::sc_bind(&d, info.image, nb_ref, WHO) };
            let mut cur = info.pNext;
            while !cur.is_null() {
                // SAFETY: `cur` walks `info.pNext`.
                let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
                if s.sType == VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR {
                    // SAFETY: matched `VkBindMemoryStatusKHR`; spec defines `pResult` as writable out pointer.
                    let status = unsafe { &*cur.cast::<VkBindMemoryStatusKHR>() };
                    if !status.pResult.is_null() {
                        // SAFETY: caller guarantees `status.pResult` is writable.
                        unsafe { *status.pResult = ri };
                    }
                }
                cur = s.pNext.cast();
            }
            if ri != VK_SUCCESS && r == VK_SUCCESS {
                r = ri;
            }
        }
    }
    if r != VK_SUCCESS {
        return r;
    }
    if nsc == n_usize {
        return VK_SUCCESS;
    }

    // Forward remaining binds after translating AHB wrappers and expanding ASTC block images.
    let rest_owned: Vec<VkBindImageMemoryInfo>;
    let rest: &[VkBindImageMemoryInfo] = if nsc > 0 {
        rest_owned = infos
            .iter()
            .copied()
            .filter(|info| ahb::image_wrapper_kind(info.image) != WrapperKind::Swapchain)
            .collect();
        &rest_owned
    } else {
        infos
    };

    let translated = match ahb::translate_binds(rest) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let after_ahb = translated.as_deref().unwrap_or(rest);
    let expanded = astc::expand_binds(after_ahb);
    let final_binds = expanded.as_deref().unwrap_or(after_ahb);

    let f = if khr {
        d.BindImageMemory2KHR
    } else {
        d.BindImageMemory2
    };
    let Some(bind_fn) = f else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let count = u32::try_from(final_binds.len()).unwrap_or(u32::MAX);
    // SAFETY: `final_binds` stays live for the ICD `vkBindImageMemory2` call.
    unsafe { bind_fn(device, count, final_binds.as_ptr()) }
}

/// `vkBindImageMemory2` intercept.
pub(crate) unsafe extern "C" fn nvhal_bind_image_memory2(
    device: VkDevice,
    n: u32,
    infos: *const VkBindImageMemoryInfo,
) -> VkResult {
    guard_vk("vkBindImageMemory2", || {
        // SAFETY: caller passes a valid `VkBindImageMemoryInfo` array of length `n`.
        unsafe { bind2_impl(device, n, infos, false) }
    })
}

/// `vkBindImageMemory2KHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_bind_image_memory2_khr(
    device: VkDevice,
    n: u32,
    infos: *const VkBindImageMemoryInfo,
) -> VkResult {
    guard_vk("vkBindImageMemory2KHR", || {
        // SAFETY: caller passes a valid `VkBindImageMemoryInfo` array of length `n`.
        unsafe { bind2_impl(device, n, infos, true) }
    })
}

/// `vkAcquireImageANDROID` intercept.
#[expect(
    clippy::too_many_lines,
    reason = "handles fd ownership transfer across optional fence/semaphore wait workarounds and imports"
)]
pub(crate) unsafe extern "C" fn nvhal_acquire_image_android(
    device: VkDevice,
    _image: VkImage,
    mut native_fence_fd: c_int,
    semaphore: VkSemaphore,
    fence: VkFence,
) -> VkResult {
    guard_vk("vkAcquireImageANDROID", || {
        // The HAL owns `native_fence_fd` on every path, including failure.
        let Some(d) = anb_device(device, "vkAcquireImageANDROID") else {
            close_raw_fd(native_fence_fd);
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if native_fence_fd >= 0
            && ((!nd_is_null(fence) && d.acquire_wait_fence)
                || (!nd_is_null(semaphore) && d.acquire_wait_semaphore))
        {
            let res = poll_fd_in(native_fence_fd, -1, true);
            close_raw_fd(native_fence_fd);
            if let Err((rc, revents, err)) = res {
                log_err!(
                    "vkAcquireImageANDROID: waiting for native fence fd {native_fence_fd} failed: \
                     poll -> {rc}, revents 0x{revents:x}, {}",
                    if rc < 0 {
                        errno_desc(err).to_string()
                    } else {
                        String::from("not a pollable fd")
                    }
                );
                return VK_ERROR_DEVICE_LOST;
            }
            native_fence_fd = -1;
        }

        let mut sem_fd: Option<OwnedFd> = None;
        let mut fence_fd: Option<OwnedFd> = None;
        if let Some(owned) = OwnedFd::from_raw(native_fence_fd) {
            if !nd_is_null(semaphore) && !nd_is_null(fence) {
                match dup_fd_cloexec(owned.as_raw()) {
                    Ok(dup) => {
                        sem_fd = Some(owned);
                        fence_fd = Some(dup);
                    }
                    Err(e) => {
                        log_err!(
                            "vkAcquireImageANDROID: dup of fence fd {} failed: {}",
                            owned.as_raw(),
                            errno_desc(e)
                        );
                        return if e == const_c_int(EMFILE) {
                            VK_ERROR_TOO_MANY_OBJECTS
                        } else {
                            VK_ERROR_OUT_OF_HOST_MEMORY
                        };
                    }
                }
            } else if !nd_is_null(semaphore) {
                sem_fd = Some(owned);
            } else if !nd_is_null(fence) {
                fence_fd = Some(owned);
            }
            // Otherwise `owned` drops and closes `native_fence_fd`.
        }

        let mut r = VK_SUCCESS;
        if !nd_is_null(semaphore) {
            let Some(import_sem) = d.ImportSemaphoreFdKHR else {
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            let raw_fd = sem_fd.as_ref().map_or(-1, OwnedFd::as_raw);
            let info = VkImportSemaphoreFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                pNext: std::ptr::null(),
                semaphore,
                flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                fd: raw_fd,
            };
            // SAFETY: `info` is stack-allocated; on `VK_SUCCESS` the ICD takes ownership of `raw_fd`.
            r = unsafe { import_sem(device, &raw const info) };
            if r == VK_SUCCESS {
                if let Some(owned) = sem_fd.take() {
                    let _: c_int = owned.into_raw();
                }
            } else {
                log_err!(
                    "vkAcquireImageANDROID: ICD vkImportSemaphoreFdKHR(SYNC_FD, TEMPORARY, fd \
                     {raw_fd}) -> {}",
                    vkr(r)
                );
            }
        }
        if r == VK_SUCCESS && !nd_is_null(fence) {
            let Some(import_fence) = d.ImportFenceFdKHR else {
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            let raw_fd = fence_fd.as_ref().map_or(-1, OwnedFd::as_raw);
            let info = VkImportFenceFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
                pNext: std::ptr::null(),
                fence,
                flags: VK_FENCE_IMPORT_TEMPORARY_BIT,
                handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
                fd: raw_fd,
            };
            // SAFETY: `info` is stack-allocated; on `VK_SUCCESS` the ICD takes ownership of `raw_fd`.
            r = unsafe { import_fence(device, &raw const info) };
            if r == VK_SUCCESS {
                if let Some(owned) = fence_fd.take() {
                    let _: c_int = owned.into_raw();
                }
            } else {
                log_err!(
                    "vkAcquireImageANDROID: ICD vkImportFenceFdKHR(SYNC_FD, TEMPORARY, fd \
                     {raw_fd}) -> {}",
                    vkr(r)
                );
            }
        }
        r
    })
}

unsafe fn fence_pool_get(d: &DeviceState) -> Result<VkFence, VkResult> {
    let pooled = d
        .mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .fence_pool
        .pop();
    if let Some(f) = pooled {
        let Some(get_status) = d.GetFenceStatus else {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        };
        // SAFETY: `f` is a valid pooled fence on `d.handle`.
        let s = unsafe { get_status(d.handle, f) };
        if s == VK_SUCCESS {
            let Some(reset_fn) = d.ResetFences else {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            };
            // SAFETY: resetting a signalled pooled fence before reuse.
            let r = unsafe { reset_fn(d.handle, 1, &raw const f) };
            if r != VK_SUCCESS {
                log_err!(
                    "vkQueueSignalReleaseImageANDROID: ICD vkResetFences -> {}",
                    vkr(r)
                );
                if let Some(df) = d.DestroyFence {
                    // SAFETY: destroying unusable fence.
                    unsafe { df(d.handle, f, std::ptr::null()) };
                }
                return Err(r);
            }
        } else if s != VK_NOT_READY {
            log_err!(
                "vkQueueSignalReleaseImageANDROID: ICD vkGetFenceStatus(pooled fence) -> {}",
                vkr(s)
            );
            return Err(s);
        }
        return Ok(f);
    }

    let Some(create_fence) = d.CreateFence else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let exp = VkExportFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
        pNext: std::ptr::null(),
        handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    let fci = VkFenceCreateInfo {
        sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        pNext: (&raw const exp).cast(),
        flags: 0,
    };
    let mut f: VkFence = nd_null();
    // SAFETY: `fci` chain is valid on the stack.
    let r = unsafe { create_fence(d.handle, &raw const fci, std::ptr::null(), &raw mut f) };
    if r != VK_SUCCESS {
        log_err!(
            "vkQueueSignalReleaseImageANDROID: ICD vkCreateFence(export SYNC_FD) -> {}",
            vkr(r)
        );
        return Err(r);
    }
    log_trace!(
        "vkQueueSignalReleaseImageANDROID: new export fence 0x{:x} on device {:p}",
        nd_to_u64(f),
        d.handle
    );
    Ok(f)
}

fn fence_pool_put(d: &DeviceState, f: VkFence) {
    d.mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .fence_pool
        .push(f);
}

/// `vkQueueSignalReleaseImageANDROID` intercept.
pub(crate) unsafe extern "C" fn nvhal_queue_signal_release_image_android(
    queue: VkQueue,
    wait_count: u32,
    p_wait: *const VkSemaphore,
    _image: VkImage,
    p_native_fence_fd: *mut c_int,
) -> VkResult {
    guard_vk("vkQueueSignalReleaseImageANDROID", || {
        if !p_native_fence_fd.is_null() {
            // A failing call must not hand the loader an fd.
            // SAFETY: caller guarantees `p_native_fence_fd` is writable.
            unsafe { *p_native_fence_fd = -1 };
        }
        let Some(d) = queue_device(queue) else {
            log_err!(
                "vkQueueSignalReleaseImageANDROID({queue:p}): queue was not obtained through this \
                 HAL's vkGetDeviceQueue"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if let Some(ref gt) = d.gt {
            gputime::frame(gt);
        }
        if !d.anb_enabled {
            log_err!(
                "vkQueueSignalReleaseImageANDROID: VK_ANDROID_native_buffer not enabled on device \
                 {:p}",
                d.handle
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let Some(submit_fn) = d.QueueSubmit else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(get_fd_fn) = d.GetFenceFdKHR else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };

        let wc = usize_from_u32(wait_count);
        let stages_small = [VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; 16];
        let stages_heap: Vec<VkPipelineStageFlags>;
        let stages_ptr = if wc <= 16 {
            stages_small.as_ptr()
        } else {
            stages_heap = vec![VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; wc];
            stages_heap.as_ptr()
        };

        // SAFETY: `d` is a valid device with ANB entry points loaded.
        let f = match unsafe { fence_pool_get(&d) } {
            Ok(f) => f,
            Err(r) => return r,
        };
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: std::ptr::null(),
            waitSemaphoreCount: wait_count,
            pWaitSemaphores: p_wait,
            pWaitDstStageMask: stages_ptr,
            commandBufferCount: 0,
            pCommandBuffers: std::ptr::null(),
            signalSemaphoreCount: 0,
            pSignalSemaphores: std::ptr::null(),
        };
        // SAFETY: submitting wait semaphores and signalling exportable fence `f`.
        let r = unsafe { submit_fn(queue, 1, &raw const si, f) };
        if r != VK_SUCCESS {
            log_err!(
                "vkQueueSignalReleaseImageANDROID: ICD vkQueueSubmit({wait_count} wait \
                 semaphore(s), export fence) -> {}",
                vkr(r)
            );
            fence_pool_put(&d, f);
            return r;
        }

        let gi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: std::ptr::null(),
            fence: f,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut fd: c_int = -1;
        // SAFETY: exporting SYNC_FD from the submitted fence `f`.
        let r = unsafe { get_fd_fn(d.handle, &raw const gi, &raw mut fd) };
        if r != VK_SUCCESS {
            log_err!(
                "vkQueueSignalReleaseImageANDROID: ICD vkGetFenceFdKHR(SYNC_FD) -> {}. The ICD \
                 cannot export the release fence; no fallback",
                vkr(r)
            );
            if let Some(wait_fn) = d.WaitForFences
                && let Some(reset_fn) = d.ResetFences
            {
                // SAFETY: wait out pending signal before returning fence to pool.
                let w = unsafe { wait_fn(d.handle, 1, &raw const f, VK_TRUE, u64::MAX) };
                // SAFETY: reset after wait succeeded.
                if w == VK_SUCCESS && unsafe { reset_fn(d.handle, 1, &raw const f) } == VK_SUCCESS {
                    fence_pool_put(&d, f);
                } else {
                    log_err!(
                        "vkQueueSignalReleaseImageANDROID: release fence 0x{:x} lost (wait {})",
                        nd_to_u64(f),
                        vkr(w)
                    );
                }
            }
            return r;
        }
        fence_pool_put(&d, f);
        if p_native_fence_fd.is_null() {
            close_raw_fd(fd);
        } else {
            // SAFETY: caller guarantees `p_native_fence_fd` is writable.
            unsafe { *p_native_fence_fd = fd };
        }
        VK_SUCCESS
    })
}

/// Tear down any leaked ANB image memories and pooled export fences before `vkDestroyDevice`.
///
/// # Safety
/// Must be called from `nvhal_destroy_device` while `d.handle` is still valid.
pub(crate) unsafe fn device_teardown(d: &DeviceState, alloc: *const VkAllocationCallbacks) {
    let (anb_images, fence_pool) = {
        let mut m = d
            .mutable
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            std::mem::take(&mut m.anb_images),
            std::mem::take(&mut m.fence_pool),
        )
    };
    if !anb_images.is_empty() {
        log_err!(
            "vkDestroyDevice: {} VK_ANDROID_native_buffer image(s) were not destroyed; freeing \
             their imported memory",
            anb_images.len()
        );
    }
    if let Some(free_mem) = d.FreeMemory {
        for entry in anb_images {
            // SAFETY: freeing remaining ANB dedicated memories before destroying the device.
            unsafe { free_mem(d.handle, entry.memory, alloc) };
        }
    }
    if let Some(destroy_fence) = d.DestroyFence {
        for f in fence_pool {
            // SAFETY: destroying pooled export fences before destroying the device.
            unsafe { destroy_fence(d.handle, f, std::ptr::null()) };
        }
    }
}
