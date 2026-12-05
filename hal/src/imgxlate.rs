// SPDX-License-Identifier: MIT
//! `VkImage` translation for AHB and swapchain-bound wrapper images, ASTC/ETC2 transfer/barrier
//! dispatch hooks, command-buffer/pool cleanup, and loader-owned private-data storage.
//!
//! Every `VkImage`-carrying command in `vk.xml` is listed via `xl_entry!` below and checked at
//! build time by `hal/tools/vkimage-coverage.py`. On the common path (no live wrappers and no
//! emulated compressed images), command-buffer calls extract the ICD function pointer from the
//! per-thread TLS cache with zero allocations and zero locks.

use std::ffi::c_void;

use hal_logic::{
    ahb::{is_loader_owned_object_type, plane_aspect_for_modifier},
    ext::InterceptKind,
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C typedefs vary across host (363) and Android NDK (335) headers"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::usize_from_u32;

use crate::{
    ahb, astc,
    chain::ChainStorage,
    diag::{guard_vk, guard_void, log_err, log_trace, log_warn},
    nd::{nd_is_null, nd_to_u64, u64_to_nd},
    os::erase_vk_proc,
    state::{
        DeviceState, InterceptEntry, LoaderPdEntry, cmd_device, cmd_fast_extract, cmd_forget_list,
        cmd_forget_pool, device_get, pool_forget, queue_device,
    },
};

// ---- Helpers ----

#[inline]
fn xl1(img: &mut VkImage, bad: &mut bool, what: Option<&str>) -> bool {
    if ahb::no_wrappers() || nd_is_null(*img) {
        return false;
    }
    let (real, hit) = ahb::image_xl(*img, what);
    if hit {
        if nd_is_null(real) {
            *bad = true;
        }
        *img = real;
    }
    hit
}

fn translate_slice<T: Copy>(
    src: &[T],
    get_img: impl Fn(&T) -> VkImage,
    set_img: impl Fn(&mut T, VkImage),
    bad: &mut bool,
    what: Option<&str>,
) -> Option<Vec<T>> {
    if src.is_empty() || ahb::no_wrappers() {
        return None;
    }
    let mut out: Option<Vec<T>> = None;
    for (i, item) in src.iter().enumerate() {
        let mut img = get_img(item);
        if !xl1(&mut img, bad, what) {
            continue;
        }
        let v = out.get_or_insert_with(|| src.to_vec());
        set_img(&mut v[i], img);
    }
    out
}

// ---- Command buffer / pool lifetime ----

unsafe extern "C" fn xl_free_command_buffers(
    device: VkDevice,
    pool: VkCommandPool,
    n: u32,
    cb: *const VkCommandBuffer,
) {
    guard_void("vkFreeCommandBuffers", || {
        let Some(d) = device_get(device) else {
            log_err!("vkFreeCommandBuffers({device:p}): not a device created through this HAL");
            return;
        };
        if n > 0 && !cb.is_null() {
            // SAFETY: caller guarantees `cb` has `n` entries.
            let slice = unsafe { std::slice::from_raw_parts(cb, usize_from_u32(n)) };
            cmd_forget_list(slice);
        }
        if let Some(f) = d.xl.FreeCommandBuffers {
            // SAFETY: forwarding `vkFreeCommandBuffers` to the ICD.
            unsafe { f(device, pool, n, cb) };
        }
    });
}

unsafe extern "C" fn xl_destroy_command_pool(
    device: VkDevice,
    pool: VkCommandPool,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyCommandPool", || {
        let Some(d) = device_get(device) else {
            log_err!("vkDestroyCommandPool({device:p}): not a device created through this HAL");
            return;
        };
        if !nd_is_null(pool) {
            cmd_forget_pool(pool);
            pool_forget(pool);
        }
        if let Some(f) = d.xl.DestroyCommandPool {
            // SAFETY: forwarding `vkDestroyCommandPool` to the ICD.
            unsafe { f(device, pool, alloc) };
        }
    });
}

// ---- Device-level image queries ----

unsafe extern "C" fn xl_get_image_memory_requirements(
    device: VkDevice,
    image: VkImage,
    r: *mut VkMemoryRequirements,
) {
    guard_void("vkGetImageMemoryRequirements", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageMemoryRequirements({device:p}): not a device created through this HAL"
            );
            return;
        };
        if r.is_null() {
            return;
        }
        if !astc::no_astc() {
            let mut a2 = VkMemoryRequirements2 {
                sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                pNext: std::ptr::null_mut(),
                memoryRequirements: VkMemoryRequirements {
                    size: 0,
                    alignment: 0,
                    memoryTypeBits: 0,
                },
            };
            if astc::image_requirements(image, &mut a2) {
                // SAFETY: caller guarantees `r` is writable.
                unsafe { *r = a2.memoryRequirements };
                return;
            }
        }
        let mut bad = false;
        let mut img = image;
        if xl1(&mut img, &mut bad, None) && bad {
            let mut r2 = VkMemoryRequirements2 {
                sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                pNext: std::ptr::null_mut(),
                memoryRequirements: VkMemoryRequirements {
                    size: 0,
                    alignment: 0,
                    memoryTypeBits: 0,
                },
            };
            // SAFETY: `d` and `r2` are valid.
            unsafe { ahb::image_requirements(&d, image, &mut r2) };
            // SAFETY: caller guarantees `r` is writable.
            unsafe { *r = r2.memoryRequirements };
            return;
        }
        if let Some(f) = d.xl.GetImageMemoryRequirements {
            // SAFETY: forwarding to ICD.
            unsafe { f(device, img, r) };
        }
    });
}

unsafe fn image_reqs2_impl(
    device: VkDevice,
    info_ptr: *const VkImageMemoryRequirementsInfo2,
    r_ptr: *mut VkMemoryRequirements2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetImageMemoryRequirements2({device:p}): not a device created through this HAL"
        );
        return;
    };
    let f = if khr {
        d.xl.GetImageMemoryRequirements2KHR
    } else {
        d.xl.GetImageMemoryRequirements2
    };
    let Some(get_fn) = f else {
        return;
    };
    if info_ptr.is_null() || r_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` and `r_ptr` are valid.
    let info = unsafe { &*info_ptr };
    // SAFETY: `r_ptr` is valid mutable `VkMemoryRequirements2`.
    if astc::image_requirements(info.image, unsafe { &mut *r_ptr }) {
        return;
    }
    let mut t = *info;
    let mut bad = false;
    if !xl1(&mut t.image, &mut bad, None) {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, r_ptr) };
    } else if bad {
        // SAFETY: `r_ptr` is non-null and writable per Vulkan spec.
        let r_ref = unsafe { &mut *r_ptr };
        // SAFETY: `d` is valid and `info.image` is a wrapper image handle.
        unsafe { ahb::image_requirements(&d, info.image, r_ref) };
    } else {
        // SAFETY: forwarding translated `t` to ICD.
        unsafe { get_fn(device, &raw const t, r_ptr) };
    }
}

unsafe extern "C" fn xl_get_image_memory_requirements2(
    device: VkDevice,
    i: *const VkImageMemoryRequirementsInfo2,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetImageMemoryRequirements2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            image_reqs2_impl(device, i, r, false);
        }
    });
}

unsafe extern "C" fn xl_get_image_memory_requirements2_khr(
    device: VkDevice,
    i: *const VkImageMemoryRequirementsInfo2,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetImageMemoryRequirements2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            image_reqs2_impl(device, i, r, true);
        }
    });
}

unsafe extern "C" fn xl_get_image_sparse_memory_requirements(
    device: VkDevice,
    mut image: VkImage,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements,
) {
    guard_void("vkGetImageSparseMemoryRequirements", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageSparseMemoryRequirements({device:p}): not a device created through \
                 this HAL"
            );
            return;
        };
        let mut bad = false;
        if xl1(&mut image, &mut bad, None) && bad {
            if !n.is_null() {
                // SAFETY: caller guarantees `n` is writable.
                unsafe { *n = 0 };
            }
            return;
        }
        if let Some(f) = d.xl.GetImageSparseMemoryRequirements {
            // SAFETY: forwarding to ICD.
            unsafe { f(device, image, n, r) };
        }
    });
}

#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan vkGetImageSparseMemoryRequirements2 parameter names"
)]
unsafe fn sparse_reqs2_impl(
    device: VkDevice,
    info_ptr: *const VkImageSparseMemoryRequirementsInfo2,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetImageSparseMemoryRequirements2({device:p}): not a device created through this HAL"
        );
        return;
    };
    let f = if khr {
        d.xl.GetImageSparseMemoryRequirements2KHR
    } else {
        d.xl.GetImageSparseMemoryRequirements2
    };
    let Some(get_fn) = f else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    if !xl1(&mut t.image, &mut bad, None) {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, n, r) };
    } else if bad {
        if !n.is_null() {
            // SAFETY: caller guarantees `n` is writable.
            unsafe { *n = 0 };
        }
    } else {
        // SAFETY: forwarding translated `t` to ICD.
        unsafe { get_fn(device, &raw const t, n, r) };
    }
}

unsafe extern "C" fn xl_get_image_sparse_memory_requirements2(
    device: VkDevice,
    i: *const VkImageSparseMemoryRequirementsInfo2,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
) {
    guard_void("vkGetImageSparseMemoryRequirements2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            sparse_reqs2_impl(device, i, n, r, false);
        }
    });
}

unsafe extern "C" fn xl_get_image_sparse_memory_requirements2_khr(
    device: VkDevice,
    i: *const VkImageSparseMemoryRequirementsInfo2,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
) {
    guard_void("vkGetImageSparseMemoryRequirements2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            sparse_reqs2_impl(device, i, n, r, true);
        }
    });
}

unsafe extern "C" fn xl_get_image_subresource_layout(
    device: VkDevice,
    mut image: VkImage,
    sub: *const VkImageSubresource,
    l: *mut VkSubresourceLayout,
) {
    guard_void("vkGetImageSubresourceLayout", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageSubresourceLayout({device:p}): not a device created through this HAL"
            );
            return;
        };
        let Some(f) = d.xl.GetImageSubresourceLayout else {
            return;
        };
        let mut bad = false;
        if !xl1(&mut image, &mut bad, Some("vkGetImageSubresourceLayout")) {
            // SAFETY: forwarding to ICD.
            unsafe { f(device, image, sub, l) };
        } else if bad {
            if !l.is_null() {
                // SAFETY: `VkSubresourceLayout` is a POD C struct zero-initialisable with zeros.
                let zeroed: VkSubresourceLayout = unsafe { std::mem::zeroed() };
                // SAFETY: zeroing caller's output layout on unrealised wrapper.
                unsafe { *l = zeroed };
            }
        } else if !sub.is_null() {
            // SAFETY: caller guarantees `sub` is valid.
            let mut s = unsafe { *sub };
            s.aspectMask = plane_aspect_for_modifier(s.aspectMask);
            // SAFETY: forwarding translated subresource layout query.
            unsafe { f(device, image, &raw const s, l) };
        }
    });
}

unsafe fn subres2_impl(
    device: VkDevice,
    mut image: VkImage,
    sub: *const VkImageSubresource2,
    l: *mut VkSubresourceLayout2,
    f: PFN_vkGetImageSubresourceLayout2,
) {
    let Some(get_fn) = f else {
        return;
    };
    let mut bad = false;
    if !xl1(&mut image, &mut bad, Some("vkGetImageSubresourceLayout2")) {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, image, sub, l) };
    } else if bad {
        if !l.is_null() {
            // SAFETY: `VkSubresourceLayout` is a POD C struct zero-initialisable with zeros.
            let zeroed: VkSubresourceLayout = unsafe { std::mem::zeroed() };
            // SAFETY: zeroing `subresourceLayout` on unrealised wrapper.
            unsafe { (*l).subresourceLayout = zeroed };
        }
    } else if !sub.is_null() {
        // SAFETY: caller guarantees `sub` is valid.
        let mut s = unsafe { *sub };
        s.imageSubresource.aspectMask = plane_aspect_for_modifier(s.imageSubresource.aspectMask);
        // SAFETY: forwarding translated subresource layout query.
        unsafe { get_fn(device, image, &raw const s, l) };
    }
}

unsafe extern "C" fn xl_get_image_subresource_layout2(
    device: VkDevice,
    image: VkImage,
    s: *const VkImageSubresource2,
    l: *mut VkSubresourceLayout2,
) {
    guard_void("vkGetImageSubresourceLayout2", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageSubresourceLayout2({device:p}): not a device created through this HAL"
            );
            return;
        };
        // SAFETY: forwarding through `subres2_impl`.
        unsafe { subres2_impl(device, image, s, l, d.xl.GetImageSubresourceLayout2) };
    });
}

unsafe extern "C" fn xl_get_image_subresource_layout2_khr(
    device: VkDevice,
    image: VkImage,
    s: *const VkImageSubresource2,
    l: *mut VkSubresourceLayout2,
) {
    guard_void("vkGetImageSubresourceLayout2KHR", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageSubresourceLayout2KHR({device:p}): not a device created through this HAL"
            );
            return;
        };
        // SAFETY: forwarding through `subres2_impl`.
        unsafe { subres2_impl(device, image, s, l, d.xl.GetImageSubresourceLayout2KHR) };
    });
}

unsafe extern "C" fn xl_get_image_subresource_layout2_ext(
    device: VkDevice,
    image: VkImage,
    s: *const VkImageSubresource2,
    l: *mut VkSubresourceLayout2,
) {
    guard_void("vkGetImageSubresourceLayout2EXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageSubresourceLayout2EXT({device:p}): not a device created through this HAL"
            );
            return;
        };
        // SAFETY: forwarding through `subres2_impl`.
        unsafe { subres2_impl(device, image, s, l, d.xl.GetImageSubresourceLayout2EXT) };
    });
}

unsafe extern "C" fn xl_get_image_drm_format_modifier_properties_ext(
    device: VkDevice,
    mut image: VkImage,
    p: *mut VkImageDrmFormatModifierPropertiesEXT,
) -> VkResult {
    guard_vk("vkGetImageDrmFormatModifierPropertiesEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageDrmFormatModifierPropertiesEXT({device:p}): not a device created \
                 through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let mut bad = false;
        if xl1(
            &mut image,
            &mut bad,
            Some("vkGetImageDrmFormatModifierPropertiesEXT"),
        ) && bad
        {
            return VK_ERROR_UNKNOWN;
        }
        let Some(f) = d.xl.GetImageDrmFormatModifierPropertiesEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding to ICD.
        unsafe { f(device, image, p) }
    })
}

unsafe extern "C" fn xl_create_image_view(
    device: VkDevice,
    ci_ptr: *const VkImageViewCreateInfo,
    alloc: *const VkAllocationCallbacks,
    view: *mut VkImageView,
) -> VkResult {
    guard_vk("vkCreateImageView", || {
        let Some(d) = device_get(device) else {
            log_err!("vkCreateImageView({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if ci_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `ci_ptr` is valid.
        let ci = unsafe { &*ci_ptr };
        // SAFETY: `d`, `ci`, `alloc`, and `view` are valid.
        if let Some(ar) = unsafe { astc::create_image_view(&d, device, ci, alloc, view) } {
            return ar;
        }
        let Some(f) = d.xl.CreateImageView else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let mut t = *ci;
        let mut bad = false;
        if !xl1(&mut t.image, &mut bad, Some("vkCreateImageView")) {
            // SAFETY: forwarding unmodified `vkCreateImageView` to ICD.
            return unsafe { f(device, ci_ptr, alloc, view) };
        }
        if bad {
            return VK_ERROR_UNKNOWN;
        }
        if t.format == VK_FORMAT_UNDEFINED {
            t.format = ahb::image_real_format(ci.image);
        }
        // SAFETY: forwarding translated `VkImageViewCreateInfo` to ICD.
        unsafe { f(device, &raw const t, alloc, view) }
    })
}

unsafe extern "C" fn xl_get_image_opaque_capture_descriptor_data_ext(
    device: VkDevice,
    info_ptr: *const VkImageCaptureDescriptorDataInfoEXT,
    data: *mut c_void,
) -> VkResult {
    guard_vk("vkGetImageOpaqueCaptureDescriptorDataEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageOpaqueCaptureDescriptorDataEXT({device:p}): not a device created \
                 through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.xl.GetImageOpaqueCaptureDescriptorDataEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if info_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info_ptr` is valid.
        let mut t = unsafe { *info_ptr };
        let mut bad = false;
        if !xl1(
            &mut t.image,
            &mut bad,
            Some("vkGetImageOpaqueCaptureDescriptorDataEXT"),
        ) {
            // SAFETY: forwarding to ICD.
            return unsafe { f(device, info_ptr, data) };
        }
        if bad {
            return VK_ERROR_UNKNOWN;
        }
        // SAFETY: forwarding translated info to ICD.
        unsafe { f(device, &raw const t, data) }
    })
}

// ---- Host image copy (1.4 / EXT) ----

unsafe extern "C" fn xl_copy_image_to_image(
    device: VkDevice,
    info: *const VkCopyImageToImageInfo,
) -> VkResult {
    guard_vk("vkCopyImageToImage", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_i2i(device, info, false) }
    })
}

unsafe extern "C" fn xl_copy_image_to_image_ext(
    device: VkDevice,
    info: *const VkCopyImageToImageInfo,
) -> VkResult {
    guard_vk("vkCopyImageToImageEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_i2i(device, info, true) }
    })
}

unsafe fn host_copy_i2i(
    device: VkDevice,
    info_ptr: *const VkCopyImageToImageInfo,
    ext: bool,
) -> VkResult {
    let who = if ext {
        "vkCopyImageToImageEXT"
    } else {
        "vkCopyImageToImage"
    };
    let Some(d) = device_get(device) else {
        log_err!("{who}({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let Some(f) = (if ext {
        d.xl.CopyImageToImageEXT
    } else {
        d.xl.CopyImageToImage
    }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if info_ptr.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if astc::refuse(info.srcImage, who) || astc::refuse(info.dstImage, who) {
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    let mut t = *info;
    let mut bad = false;
    let mut hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    hit |= xl1(&mut t.dstImage, &mut bad, Some(who));
    if bad {
        return VK_ERROR_UNKNOWN;
    }
    // SAFETY: forwarding to ICD.
    unsafe { f(device, if hit { &raw const t } else { info_ptr }) }
}

unsafe extern "C" fn xl_copy_image_to_memory(
    device: VkDevice,
    info: *const VkCopyImageToMemoryInfo,
) -> VkResult {
    guard_vk("vkCopyImageToMemory", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_i2m(device, info, false) }
    })
}

unsafe extern "C" fn xl_copy_image_to_memory_ext(
    device: VkDevice,
    info: *const VkCopyImageToMemoryInfo,
) -> VkResult {
    guard_vk("vkCopyImageToMemoryEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_i2m(device, info, true) }
    })
}

unsafe fn host_copy_i2m(
    device: VkDevice,
    info_ptr: *const VkCopyImageToMemoryInfo,
    ext: bool,
) -> VkResult {
    let who = if ext {
        "vkCopyImageToMemoryEXT"
    } else {
        "vkCopyImageToMemory"
    };
    let Some(d) = device_get(device) else {
        log_err!("{who}({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let Some(f) = (if ext {
        d.xl.CopyImageToMemoryEXT
    } else {
        d.xl.CopyImageToMemory
    }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if info_ptr.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if astc::refuse(info.srcImage, who) {
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    let mut t = *info;
    let mut bad = false;
    let hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    if bad {
        return VK_ERROR_UNKNOWN;
    }
    // SAFETY: forwarding to ICD.
    unsafe { f(device, if hit { &raw const t } else { info_ptr }) }
}

unsafe extern "C" fn xl_copy_memory_to_image(
    device: VkDevice,
    info: *const VkCopyMemoryToImageInfo,
) -> VkResult {
    guard_vk("vkCopyMemoryToImage", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_m2i(device, info, false) }
    })
}

unsafe extern "C" fn xl_copy_memory_to_image_ext(
    device: VkDevice,
    info: *const VkCopyMemoryToImageInfo,
) -> VkResult {
    guard_vk("vkCopyMemoryToImageEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { host_copy_m2i(device, info, true) }
    })
}

unsafe fn host_copy_m2i(
    device: VkDevice,
    info_ptr: *const VkCopyMemoryToImageInfo,
    ext: bool,
) -> VkResult {
    let who = if ext {
        "vkCopyMemoryToImageEXT"
    } else {
        "vkCopyMemoryToImage"
    };
    let Some(d) = device_get(device) else {
        log_err!("{who}({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let Some(f) = (if ext {
        d.xl.CopyMemoryToImageEXT
    } else {
        d.xl.CopyMemoryToImage
    }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if info_ptr.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if astc::refuse(info.dstImage, who) {
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    let mut t = *info;
    let mut bad = false;
    let hit = xl1(&mut t.dstImage, &mut bad, Some(who));
    if bad {
        return VK_ERROR_UNKNOWN;
    }
    // SAFETY: forwarding to ICD.
    unsafe { f(device, if hit { &raw const t } else { info_ptr }) }
}

unsafe fn transition_impl(
    device: VkDevice,
    n: u32,
    tr_ptr: *const VkHostImageLayoutTransitionInfo,
    ext: bool,
) -> VkResult {
    let who = if ext {
        "vkTransitionImageLayoutEXT"
    } else {
        "vkTransitionImageLayout"
    };
    let Some(d) = device_get(device) else {
        log_err!("{who}({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let Some(f) = (if ext {
        d.xl.TransitionImageLayoutEXT
    } else {
        d.xl.TransitionImageLayout
    }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let count = usize_from_u32(n);
    let tr = if count == 0 || tr_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `tr_ptr` has `n` entries.
        unsafe { std::slice::from_raw_parts(tr_ptr, count) }
    };
    for item in tr {
        if astc::refuse(item.image, "vkTransitionImageLayout") {
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    let mut bad = false;
    let owned = translate_slice(
        tr,
        |x| x.image,
        |x, img| x.image = img,
        &mut bad,
        Some("vkTransitionImageLayout"),
    );
    if bad {
        return VK_ERROR_UNKNOWN;
    }
    let ptr = owned.as_ref().map_or(tr_ptr, Vec::as_ptr);
    // SAFETY: forwarding to ICD.
    unsafe { f(device, n, ptr) }
}

unsafe extern "C" fn xl_transition_image_layout(
    device: VkDevice,
    n: u32,
    t: *const VkHostImageLayoutTransitionInfo,
) -> VkResult {
    guard_vk("vkTransitionImageLayout", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { transition_impl(device, n, t, false) }
    })
}

unsafe extern "C" fn xl_transition_image_layout_ext(
    device: VkDevice,
    n: u32,
    t: *const VkHostImageLayoutTransitionInfo,
) -> VkResult {
    guard_vk("vkTransitionImageLayoutEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { transition_impl(device, n, t, true) }
    })
}

// ---- Object-handle commands & loader private data ----

fn image_obj(t: VkObjectType, h: u64) -> bool {
    t == VK_OBJECT_TYPE_IMAGE && ahb::is_wrapper_handle(h)
}

fn real_handle(h: u64) -> (u64, bool) {
    let (r, hit) = ahb::image_xl(u64_to_nd(h), None);
    let unreal = hit && nd_is_null(r);
    (nd_to_u64(r), unreal)
}

unsafe extern "C" fn xl_set_debug_utils_object_name_ext(
    device: VkDevice,
    info_ptr: *const VkDebugUtilsObjectNameInfoEXT,
) -> VkResult {
    guard_vk("vkSetDebugUtilsObjectNameEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkSetDebugUtilsObjectNameEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.xl.SetDebugUtilsObjectNameEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if info_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info_ptr` is valid.
        let info = unsafe { &*info_ptr };
        if ahb::no_wrappers() || !image_obj(info.objectType, info.objectHandle) {
            // SAFETY: forwarding to ICD.
            return unsafe { f(device, info_ptr) };
        }
        // SAFETY: `info.pObjectName` is null or a NUL-terminated C string.
        let stored = unsafe { ahb::set_object_name(info.objectHandle, info.pObjectName, false) };
        if stored {
            let (real_h, unreal) = real_handle(info.objectHandle);
            if !unreal {
                let mut t = *info;
                t.objectHandle = real_h;
                // SAFETY: forwarding translated debug name to ICD.
                return unsafe { f(device, &raw const t) };
            }
        }
        VK_SUCCESS
    })
}

unsafe extern "C" fn xl_set_debug_utils_object_tag_ext(
    device: VkDevice,
    info_ptr: *const VkDebugUtilsObjectTagInfoEXT,
) -> VkResult {
    guard_vk("vkSetDebugUtilsObjectTagEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkSetDebugUtilsObjectTagEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.xl.SetDebugUtilsObjectTagEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if info_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info_ptr` is valid.
        let info = unsafe { &*info_ptr };
        if ahb::no_wrappers() || !image_obj(info.objectType, info.objectHandle) {
            // SAFETY: forwarding to ICD.
            return unsafe { f(device, info_ptr) };
        }
        let (real_h, unreal) = real_handle(info.objectHandle);
        if unreal {
            log_warn!(
                "vkSetDebugUtilsObjectTagEXT: AHB image without memory yet; the tag is not kept"
            );
            return VK_SUCCESS;
        }
        let mut t = *info;
        t.objectHandle = real_h;
        // SAFETY: forwarding translated debug tag to ICD.
        unsafe { f(device, &raw const t) }
    })
}

unsafe extern "C" fn xl_debug_marker_set_object_name_ext(
    device: VkDevice,
    info_ptr: *const VkDebugMarkerObjectNameInfoEXT,
) -> VkResult {
    guard_vk("vkDebugMarkerSetObjectNameEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkDebugMarkerSetObjectNameEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.xl.DebugMarkerSetObjectNameEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if info_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info_ptr` is valid.
        let info = unsafe { &*info_ptr };
        if ahb::no_wrappers()
            || info.objectType != VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_EXT
            || !ahb::is_wrapper_handle(info.object)
        {
            // SAFETY: forwarding to ICD.
            return unsafe { f(device, info_ptr) };
        }
        let (real_h, unreal) = real_handle(info.object);
        if unreal {
            // SAFETY: `info.pObjectName` is null or NUL-terminated.
            let _: bool = unsafe { ahb::set_object_name(info.object, info.pObjectName, true) };
            return VK_SUCCESS;
        }
        let mut t = *info;
        t.object = real_h;
        // SAFETY: forwarding translated object name to ICD.
        unsafe { f(device, &raw const t) }
    })
}

unsafe extern "C" fn xl_debug_marker_set_object_tag_ext(
    device: VkDevice,
    info_ptr: *const VkDebugMarkerObjectTagInfoEXT,
) -> VkResult {
    guard_vk("vkDebugMarkerSetObjectTagEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkDebugMarkerSetObjectTagEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.xl.DebugMarkerSetObjectTagEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if info_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info_ptr` is valid.
        let info = unsafe { &*info_ptr };
        if ahb::no_wrappers()
            || info.objectType != VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_EXT
            || !ahb::is_wrapper_handle(info.object)
        {
            // SAFETY: forwarding to ICD.
            return unsafe { f(device, info_ptr) };
        }
        let (real_h, unreal) = real_handle(info.object);
        if unreal {
            log_warn!(
                "vkDebugMarkerSetObjectTagEXT: AHB image without memory yet; the tag is not kept"
            );
            return VK_SUCCESS;
        }
        let mut t = *info;
        t.object = real_h;
        // SAFETY: forwarding translated object tag to ICD.
        unsafe { f(device, &raw const t) }
    })
}

fn loader_pd_set(
    d: &DeviceState,
    obj_type: VkObjectType,
    handle: u64,
    slot: VkPrivateDataSlot,
    data: u64,
) -> VkResult {
    let sl = nd_to_u64(slot);
    let mut m = d
        .mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = m
        .loader_pd
        .iter_mut()
        .find(|e| e.obj_type == obj_type && e.handle == handle && e.slot == sl)
    {
        entry.data = data;
    } else {
        m.loader_pd.push(LoaderPdEntry {
            obj_type,
            handle,
            slot: sl,
            data,
        });
    }
    log_trace!(
        "vkSetPrivateData: loader object 0x{handle:x} (object type {obj_type}) slot 0x{sl:x} = \
         0x{data:x} (kept by the HAL)"
    );
    VK_SUCCESS
}

fn loader_pd_get(
    d: &DeviceState,
    obj_type: VkObjectType,
    handle: u64,
    slot: VkPrivateDataSlot,
) -> u64 {
    let sl = nd_to_u64(slot);
    d.mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .loader_pd
        .iter()
        .find(|e| e.obj_type == obj_type && e.handle == handle && e.slot == sl)
        .map_or(0, |e| e.data)
}

fn loader_pd_forget_slot(d: &DeviceState, slot: VkPrivateDataSlot) {
    let sl = nd_to_u64(slot);
    d.mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .loader_pd
        .retain(|e| e.slot != sl);
}

/// Drop all loader-object private data on `vkDestroyDevice`.
pub(crate) fn loader_pd_teardown(d: &DeviceState) {
    d.mutable
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .loader_pd
        .clear();
}

unsafe fn set_pd_impl(
    device: VkDevice,
    obj_type: VkObjectType,
    h: u64,
    slot: VkPrivateDataSlot,
    data: u64,
    ext: bool,
) -> VkResult {
    let Some(d) = device_get(device) else {
        log_err!("vkSetPrivateData({device:p}): not a device created through this HAL");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if is_loader_owned_object_type(obj_type) {
        return loader_pd_set(&d, obj_type, h, slot, data);
    }
    let Some(f) = (if ext {
        d.xl.SetPrivateDataEXT
    } else {
        d.xl.SetPrivateData
    }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if ahb::no_wrappers() || !image_obj(obj_type, h) {
        // SAFETY: forwarding to ICD.
        return unsafe { f(device, obj_type, h, slot, data) };
    }
    let _: bool = ahb::set_private_data(h, slot, data);
    let (real_h, unreal) = real_handle(h);
    if unreal {
        VK_SUCCESS
    } else {
        // SAFETY: forwarding translated private data to ICD.
        unsafe { f(device, obj_type, real_h, slot, data) }
    }
}

unsafe extern "C" fn xl_set_private_data(
    device: VkDevice,
    t: VkObjectType,
    h: u64,
    s: VkPrivateDataSlot,
    v: u64,
) -> VkResult {
    guard_vk("vkSetPrivateData", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { set_pd_impl(device, t, h, s, v, false) }
    })
}

unsafe extern "C" fn xl_set_private_data_ext(
    device: VkDevice,
    t: VkObjectType,
    h: u64,
    s: VkPrivateDataSlot,
    v: u64,
) -> VkResult {
    guard_vk("vkSetPrivateDataEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe { set_pd_impl(device, t, h, s, v, true) }
    })
}

unsafe fn get_pd_impl(
    device: VkDevice,
    obj_type: VkObjectType,
    h: u64,
    slot: VkPrivateDataSlot,
    data: *mut u64,
    ext: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!("vkGetPrivateData({device:p}): not a device created through this HAL");
        return;
    };
    if data.is_null() {
        return;
    }
    if is_loader_owned_object_type(obj_type) {
        // SAFETY: caller guarantees `data` is writable.
        unsafe { *data = loader_pd_get(&d, obj_type, h, slot) };
        return;
    }
    let Some(f) = (if ext {
        d.xl.GetPrivateDataEXT
    } else {
        d.xl.GetPrivateData
    }) else {
        return;
    };
    if ahb::no_wrappers() || !image_obj(obj_type, h) {
        // SAFETY: forwarding to ICD.
        unsafe { f(device, obj_type, h, slot, data) };
        return;
    }
    let (real_h, unreal) = real_handle(h);
    if unreal {
        let v = ahb::get_private_data(h, slot).unwrap_or(0);
        // SAFETY: caller guarantees `data` is writable.
        unsafe { *data = v };
    } else {
        // SAFETY: forwarding translated handle to ICD.
        unsafe { f(device, obj_type, real_h, slot, data) };
    }
}

unsafe extern "C" fn xl_get_private_data(
    device: VkDevice,
    t: VkObjectType,
    h: u64,
    s: VkPrivateDataSlot,
    v: *mut u64,
) {
    guard_void("vkGetPrivateData", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            get_pd_impl(device, t, h, s, v, false);
        }
    });
}

unsafe extern "C" fn xl_get_private_data_ext(
    device: VkDevice,
    t: VkObjectType,
    h: u64,
    s: VkPrivateDataSlot,
    v: *mut u64,
) {
    guard_void("vkGetPrivateDataEXT", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            get_pd_impl(device, t, h, s, v, true);
        }
    });
}

unsafe extern "C" fn xl_destroy_private_data_slot(
    device: VkDevice,
    slot: VkPrivateDataSlot,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyPrivateDataSlot", || {
        let Some(d) = device_get(device) else {
            log_err!("vkDestroyPrivateDataSlot({device:p}): not a device created through this HAL");
            return;
        };
        if !nd_is_null(slot) {
            loader_pd_forget_slot(&d, slot);
        }
        if let Some(f) = d.xl.DestroyPrivateDataSlot {
            // SAFETY: forwarding to ICD.
            unsafe { f(device, slot, alloc) };
        }
    });
}

unsafe extern "C" fn xl_destroy_private_data_slot_ext(
    device: VkDevice,
    slot: VkPrivateDataSlot,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyPrivateDataSlotEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkDestroyPrivateDataSlotEXT({device:p}): not a device created through this HAL"
            );
            return;
        };
        if !nd_is_null(slot) {
            loader_pd_forget_slot(&d, slot);
        }
        if let Some(f) = d.xl.DestroyPrivateDataSlotEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(device, slot, alloc) };
        }
    });
}

// ---- Create-info queries ----

unsafe fn dev_image_reqs_impl(
    device: VkDevice,
    info_ptr: *const VkDeviceImageMemoryRequirements,
    r_ptr: *mut VkMemoryRequirements2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetDeviceImageMemoryRequirements({device:p}): not a device created through this HAL"
        );
        return;
    };
    if info_ptr.is_null() || r_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` and `r_ptr` are valid.
    let info = unsafe { &*info_ptr };
    if !info.pCreateInfo.is_null() {
        // SAFETY: `info.pCreateInfo` is non-null and valid per Vulkan spec.
        let ci_ref = unsafe { &*info.pCreateInfo };
        // SAFETY: `r_ptr` is non-null and writable per Vulkan spec.
        let r_ref = unsafe { &mut *r_ptr };
        // SAFETY: `d`, `ci_ref`, and `r_ref` are valid.
        if unsafe { astc::ci_requirements(&d, ci_ref, r_ref, khr) } {
            return;
        }
        // SAFETY: `pCreateInfo` is valid.
        if d.ahb_enabled && unsafe { ahb::ci_is_ahb(info.pCreateInfo) } {
            // SAFETY: `d`, `ci_ref`, and `r_ref` are valid.
            unsafe { ahb::ci_requirements(&d, ci_ref, r_ref) };
            return;
        }
    }
    let f = if khr {
        d.xl.GetDeviceImageMemoryRequirementsKHR
    } else {
        d.xl.GetDeviceImageMemoryRequirements
    };
    if let Some(get_fn) = f {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, r_ptr) };
    }
}

unsafe extern "C" fn xl_get_device_image_memory_requirements(
    device: VkDevice,
    i: *const VkDeviceImageMemoryRequirements,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetDeviceImageMemoryRequirements", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_image_reqs_impl(device, i, r, false);
        }
    });
}

unsafe extern "C" fn xl_get_device_image_memory_requirements_khr(
    device: VkDevice,
    i: *const VkDeviceImageMemoryRequirements,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetDeviceImageMemoryRequirementsKHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_image_reqs_impl(device, i, r, true);
        }
    });
}

unsafe fn dev_sparse_reqs_impl(
    device: VkDevice,
    info_ptr: *const VkDeviceImageMemoryRequirements,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetDeviceImageSparseMemoryRequirements({device:p}): not a device created through \
             this HAL"
        );
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if !info.pCreateInfo.is_null() {
        // SAFETY: `info.pCreateInfo` is non-null and valid per Vulkan spec.
        let ci_ref = unsafe { &*info.pCreateInfo };
        if astc::ci_refused(&d, ci_ref, "vkGetDeviceImageSparseMemoryRequirements") {
            if !n.is_null() {
                // SAFETY: caller guarantees `n` is writable.
                unsafe { *n = 0 };
            }
            return;
        }
        // SAFETY: `pCreateInfo` is valid.
        if d.ahb_enabled && unsafe { ahb::ci_is_ahb(info.pCreateInfo) } {
            if !n.is_null() {
                // SAFETY: caller guarantees `n` is writable.
                unsafe { *n = 0 };
            }
            return;
        }
    }
    let f = if khr {
        d.xl.GetDeviceImageSparseMemoryRequirementsKHR
    } else {
        d.xl.GetDeviceImageSparseMemoryRequirements
    };
    if let Some(get_fn) = f {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, n, r) };
    }
}

unsafe extern "C" fn xl_get_device_image_sparse_memory_requirements(
    device: VkDevice,
    i: *const VkDeviceImageMemoryRequirements,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
) {
    guard_void("vkGetDeviceImageSparseMemoryRequirements", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_sparse_reqs_impl(device, i, n, r, false);
        }
    });
}

unsafe extern "C" fn xl_get_device_image_sparse_memory_requirements_khr(
    device: VkDevice,
    i: *const VkDeviceImageMemoryRequirements,
    n: *mut u32,
    r: *mut VkSparseImageMemoryRequirements2,
) {
    guard_void("vkGetDeviceImageSparseMemoryRequirementsKHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_sparse_reqs_impl(device, i, n, r, true);
        }
    });
}

unsafe fn dev_subres_impl(
    device: VkDevice,
    info_ptr: *const VkDeviceImageSubresourceInfo,
    l: *mut VkSubresourceLayout2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetDeviceImageSubresourceLayout({device:p}): not a device created through this HAL"
        );
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if !info.pCreateInfo.is_null() {
        // SAFETY: `info.pCreateInfo` is non-null and valid per Vulkan spec.
        let ci_ref = unsafe { &*info.pCreateInfo };
        if astc::ci_refused(&d, ci_ref, "vkGetDeviceImageSubresourceLayout") {
            if !l.is_null() {
                // SAFETY: `VkSubresourceLayout` is a POD C struct zero-initialisable with zeros.
                let zeroed: VkSubresourceLayout = unsafe { std::mem::zeroed() };
                // SAFETY: zeroing `subresourceLayout`.
                unsafe { (*l).subresourceLayout = zeroed };
            }
            return;
        }
        // SAFETY: `pCreateInfo` is valid.
        if d.ahb_enabled && unsafe { ahb::ci_is_ahb(info.pCreateInfo) } {
            log_err!(
                "vkGetDeviceImageSubresourceLayout: an AHB image's layout is the buffer's \
                 (stride/offset come with the buffer); there is no layout before the buffer is \
                 known: zero layout returned"
            );
            if !l.is_null() {
                // SAFETY: `VkSubresourceLayout` is a POD C struct zero-initialisable with zeros.
                let zeroed: VkSubresourceLayout = unsafe { std::mem::zeroed() };
                // SAFETY: zeroing `subresourceLayout`.
                unsafe { (*l).subresourceLayout = zeroed };
            }
            return;
        }
    }
    let f = if khr {
        d.xl.GetDeviceImageSubresourceLayoutKHR
    } else {
        d.xl.GetDeviceImageSubresourceLayout
    };
    if let Some(get_fn) = f {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, l) };
    }
}

unsafe extern "C" fn xl_get_device_image_subresource_layout(
    device: VkDevice,
    i: *const VkDeviceImageSubresourceInfo,
    l: *mut VkSubresourceLayout2,
) {
    guard_void("vkGetDeviceImageSubresourceLayout", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_subres_impl(device, i, l, false);
        }
    });
}

unsafe extern "C" fn xl_get_device_image_subresource_layout_khr(
    device: VkDevice,
    i: *const VkDeviceImageSubresourceInfo,
    l: *mut VkSubresourceLayout2,
) {
    guard_void("vkGetDeviceImageSubresourceLayoutKHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_subres_impl(device, i, l, true);
        }
    });
}

unsafe fn dev_buffer_reqs_impl(
    device: VkDevice,
    info_ptr: *const VkDeviceBufferMemoryRequirements,
    r: *mut VkMemoryRequirements2,
    khr: bool,
) {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkGetDeviceBufferMemoryRequirements({device:p}): not a device created through this HAL"
        );
        return;
    };
    let f = if khr {
        d.xl.GetDeviceBufferMemoryRequirementsKHR
    } else {
        d.xl.GetDeviceBufferMemoryRequirements
    };
    let Some(get_fn) = f else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    // SAFETY: `info.pCreateInfo` is valid or null.
    if !d.ahb_enabled || !unsafe { ahb::buffer_ci_is_ahb(info.pCreateInfo) } {
        // SAFETY: forwarding to ICD.
        unsafe { get_fn(device, info_ptr, r) };
        return;
    }
    // SAFETY: `pCreateInfo` is non-null (verified by `buffer_ci_is_ahb`).
    let orig_ci = unsafe { &*info.pCreateInfo };
    let mut ci = *orig_ci;
    let mut ext_node = VkExternalMemoryBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        pNext: std::ptr::null(),
        handleTypes: 0,
    };
    let mut storage = ChainStorage::<1024>::new();
    // SAFETY: `ci`, `ext_node`, and `storage` live across `get_fn`.
    if unsafe { ahb::buffer_ci_translate(orig_ci, &mut ci, &mut ext_node, &mut storage) }
        != VK_SUCCESS
    {
        if !r.is_null() {
            // SAFETY: `VkMemoryRequirements` is a POD C struct zero-initialisable with zeros.
            let zeroed: VkMemoryRequirements = unsafe { std::mem::zeroed() };
            // SAFETY: zeroing `memoryRequirements`.
            unsafe { (*r).memoryRequirements = zeroed };
        }
        return;
    }
    let mut t = *info;
    t.pCreateInfo = &raw const ci;
    // SAFETY: `t` and its chain storage live across `get_fn`.
    unsafe { get_fn(device, &raw const t, r) };
}

unsafe extern "C" fn xl_get_device_buffer_memory_requirements(
    device: VkDevice,
    i: *const VkDeviceBufferMemoryRequirements,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetDeviceBufferMemoryRequirements", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_buffer_reqs_impl(device, i, r, false);
        }
    });
}

unsafe extern "C" fn xl_get_device_buffer_memory_requirements_khr(
    device: VkDevice,
    i: *const VkDeviceBufferMemoryRequirements,
    r: *mut VkMemoryRequirements2,
) {
    guard_void("vkGetDeviceBufferMemoryRequirementsKHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            dev_buffer_reqs_impl(device, i, r, true);
        }
    });
}

// ---- Transfer / clear commands ----

fn lookup_cmd_dev(cb: VkCommandBuffer, fn_name: &str) -> Option<std::sync::Arc<DeviceState>> {
    let d = cmd_device(cb);
    if d.is_none() {
        log_err!("{fn_name}({cb:p}): command buffer was not allocated through this HAL; dropped");
    }
    d
}

unsafe extern "C" fn xl_cmd_blit_image(
    cb: VkCommandBuffer,
    mut src: VkImage,
    src_l: VkImageLayout,
    mut dst: VkImage,
    dst_l: VkImageLayout,
    n: u32,
    r: *const VkImageBlit,
    f: VkFilter,
) {
    guard_void("vkCmdBlitImage", || {
        if ahb::no_wrappers()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdBlitImage)
        {
            // SAFETY: fast-path direct forward when no wrappers exist.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r, f) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdBlitImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut src, &mut bad, Some("vkCmdBlitImage"));
        xl1(&mut dst, &mut bad, Some("vkCmdBlitImage"));
        if !bad && let Some(func) = d.xl.CmdBlitImage {
            // SAFETY: forwarding translated `vkCmdBlitImage` to ICD.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r, f) };
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_image(
    cb: VkCommandBuffer,
    mut src: VkImage,
    src_l: VkImageLayout,
    mut dst: VkImage,
    dst_l: VkImageLayout,
    n: u32,
    r: *const VkImageCopy,
) {
    guard_void("vkCmdCopyImage", || {
        if ahb::no_wrappers()
            && astc::no_astc()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdCopyImage)
        {
            // SAFETY: fast-path direct forward when neither wrappers nor ASTC images exist.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut src, &mut bad, Some("vkCmdCopyImage"));
        xl1(&mut dst, &mut bad, Some("vkCmdCopyImage"));
        if bad {
            return;
        }
        // SAFETY: caller passes valid Vulkan copy regions for this command.
        if unsafe { astc::cmd_copy_image(&d, cb, src, src_l, dst, dst_l, n, r) } {
            return;
        }
        if let Some(func) = d.xl.CmdCopyImage {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r) };
        }
    });
}

unsafe extern "C" fn xl_cmd_resolve_image(
    cb: VkCommandBuffer,
    mut src: VkImage,
    src_l: VkImageLayout,
    mut dst: VkImage,
    dst_l: VkImageLayout,
    n: u32,
    r: *const VkImageResolve,
) {
    guard_void("vkCmdResolveImage", || {
        if ahb::no_wrappers()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdResolveImage)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdResolveImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut src, &mut bad, Some("vkCmdResolveImage"));
        xl1(&mut dst, &mut bad, Some("vkCmdResolveImage"));
        if !bad && let Some(func) = d.xl.CmdResolveImage {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, src, src_l, dst, dst_l, n, r) };
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_buffer_to_image(
    cb: VkCommandBuffer,
    src: VkBuffer,
    mut dst: VkImage,
    dst_l: VkImageLayout,
    n: u32,
    r: *const VkBufferImageCopy,
) {
    guard_void("vkCmdCopyBufferToImage", || {
        if ahb::no_wrappers()
            && astc::no_astc()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdCopyBufferToImage)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, src, dst, dst_l, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyBufferToImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut dst, &mut bad, Some("vkCmdCopyBufferToImage"));
        if bad {
            return;
        }
        // SAFETY: caller passes valid Vulkan copy regions for this command.
        if unsafe { astc::cmd_copy_buffer_to_image(&d, cb, src, dst, dst_l, n, r) } {
            return;
        }
        if let Some(func) = d.xl.CmdCopyBufferToImage {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, src, dst, dst_l, n, r) };
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_image_to_buffer(
    cb: VkCommandBuffer,
    mut src: VkImage,
    src_l: VkImageLayout,
    dst: VkBuffer,
    n: u32,
    r: *const VkBufferImageCopy,
) {
    guard_void("vkCmdCopyImageToBuffer", || {
        if ahb::no_wrappers()
            && astc::no_astc()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdCopyImageToBuffer)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, src, src_l, dst, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyImageToBuffer") else {
            return;
        };
        let mut bad = false;
        xl1(&mut src, &mut bad, Some("vkCmdCopyImageToBuffer"));
        if bad {
            return;
        }
        // SAFETY: caller passes valid Vulkan copy regions for this command.
        if unsafe { astc::cmd_copy_image_to_buffer(&d, cb, src, src_l, dst, n, r) } {
            return;
        }
        if let Some(func) = d.xl.CmdCopyImageToBuffer {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, src, src_l, dst, n, r) };
        }
    });
}

#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan vkCmdClearColorImage parameter names"
)]
unsafe extern "C" fn xl_cmd_clear_color_image(
    cb: VkCommandBuffer,
    mut img: VkImage,
    l: VkImageLayout,
    c: *const VkClearColorValue,
    n: u32,
    r: *const VkImageSubresourceRange,
) {
    guard_void("vkCmdClearColorImage", || {
        if ahb::no_wrappers()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdClearColorImage)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, img, l, c, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdClearColorImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut img, &mut bad, Some("vkCmdClearColorImage"));
        if !bad && let Some(func) = d.xl.CmdClearColorImage {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, img, l, c, n, r) };
        }
    });
}

#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan vkCmdClearDepthStencilImage parameter names"
)]
unsafe extern "C" fn xl_cmd_clear_depth_stencil_image(
    cb: VkCommandBuffer,
    mut img: VkImage,
    l: VkImageLayout,
    c: *const VkClearDepthStencilValue,
    n: u32,
    r: *const VkImageSubresourceRange,
) {
    guard_void("vkCmdClearDepthStencilImage", || {
        if ahb::no_wrappers()
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdClearDepthStencilImage)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, img, l, c, n, r) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdClearDepthStencilImage") else {
            return;
        };
        let mut bad = false;
        xl1(&mut img, &mut bad, Some("vkCmdClearDepthStencilImage"));
        if !bad && let Some(func) = d.xl.CmdClearDepthStencilImage {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, img, l, c, n, r) };
        }
    });
}

#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan vkCmdCopyMemoryToImageIndirectNV parameter names"
)]
unsafe extern "C" fn xl_cmd_copy_memory_to_image_indirect_nv(
    cb: VkCommandBuffer,
    a: VkDeviceAddress,
    n: u32,
    stride: u32,
    mut dst: VkImage,
    l: VkImageLayout,
    s: *const VkImageSubresourceLayers,
) {
    guard_void("vkCmdCopyMemoryToImageIndirectNV", || {
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyMemoryToImageIndirectNV") else {
            return;
        };
        let mut bad = false;
        xl1(&mut dst, &mut bad, Some("vkCmdCopyMemoryToImageIndirectNV"));
        if !bad
            && !astc::refuse(dst, "vkCmdCopyMemoryToImageIndirectNV")
            && let Some(func) = d.xl.CmdCopyMemoryToImageIndirectNV
        {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, a, n, stride, dst, l, s) };
        }
    });
}

// ---- *2 transfer commands ----

unsafe fn cmd_blit2_impl(cb: VkCommandBuffer, info_ptr: *const VkBlitImageInfo2, khr: bool) {
    let who = if khr {
        "vkCmdBlitImage2KHR"
    } else {
        "vkCmdBlitImage2"
    };
    if ahb::no_wrappers()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdBlitImage2KHR
            } else {
                d.xl.CmdBlitImage2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdBlitImage2KHR
    } else {
        d.xl.CmdBlitImage2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    let mut hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    hit |= xl1(&mut t.dstImage, &mut bad, Some(who));
    if !bad {
        // SAFETY: forwarding to ICD.
        unsafe { func(cb, if hit { &raw const t } else { info_ptr }) };
    }
}

unsafe extern "C" fn xl_cmd_blit_image2(cb: VkCommandBuffer, info: *const VkBlitImageInfo2) {
    guard_void("vkCmdBlitImage2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_blit2_impl(cb, info, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_blit_image2_khr(cb: VkCommandBuffer, info: *const VkBlitImageInfo2) {
    guard_void("vkCmdBlitImage2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_blit2_impl(cb, info, true);
        }
    });
}

unsafe fn cmd_copy2_impl(cb: VkCommandBuffer, info_ptr: *const VkCopyImageInfo2, khr: bool) {
    let who = if khr {
        "vkCmdCopyImage2KHR"
    } else {
        "vkCmdCopyImage2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdCopyImage2KHR
            } else {
                d.xl.CmdCopyImage2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdCopyImage2KHR
    } else {
        d.xl.CmdCopyImage2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    let mut hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    hit |= xl1(&mut t.dstImage, &mut bad, Some(who));
    let eff = if hit {
        &t
    } else {
        // SAFETY: `info_ptr` was checked non-null and is valid per Vulkan spec.
        unsafe { &*info_ptr }
    };
    if bad {
        return;
    }
    // SAFETY: caller passes valid Vulkan copy regions for this command.

    if unsafe { astc::cmd_copy_image2(&d, cb, eff) } {
        return;
    }
    // SAFETY: forwarding to ICD.
    unsafe { func(cb, &raw const *eff) };
}

unsafe extern "C" fn xl_cmd_copy_image2(cb: VkCommandBuffer, info: *const VkCopyImageInfo2) {
    guard_void("vkCmdCopyImage2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_copy2_impl(cb, info, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_image2_khr(cb: VkCommandBuffer, info: *const VkCopyImageInfo2) {
    guard_void("vkCmdCopyImage2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_copy2_impl(cb, info, true);
        }
    });
}

unsafe fn cmd_resolve2_impl(cb: VkCommandBuffer, info_ptr: *const VkResolveImageInfo2, khr: bool) {
    let who = if khr {
        "vkCmdResolveImage2KHR"
    } else {
        "vkCmdResolveImage2"
    };
    if ahb::no_wrappers()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdResolveImage2KHR
            } else {
                d.xl.CmdResolveImage2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdResolveImage2KHR
    } else {
        d.xl.CmdResolveImage2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    let mut hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    hit |= xl1(&mut t.dstImage, &mut bad, Some(who));
    if !bad {
        // SAFETY: forwarding to ICD.
        unsafe { func(cb, if hit { &raw const t } else { info_ptr }) };
    }
}

unsafe extern "C" fn xl_cmd_resolve_image2(cb: VkCommandBuffer, info: *const VkResolveImageInfo2) {
    guard_void("vkCmdResolveImage2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_resolve2_impl(cb, info, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_resolve_image2_khr(
    cb: VkCommandBuffer,
    info: *const VkResolveImageInfo2,
) {
    guard_void("vkCmdResolveImage2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_resolve2_impl(cb, info, true);
        }
    });
}

unsafe fn cmd_buf2img2_impl(
    cb: VkCommandBuffer,
    info_ptr: *const VkCopyBufferToImageInfo2,
    khr: bool,
) {
    let who = if khr {
        "vkCmdCopyBufferToImage2KHR"
    } else {
        "vkCmdCopyBufferToImage2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdCopyBufferToImage2KHR
            } else {
                d.xl.CmdCopyBufferToImage2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdCopyBufferToImage2KHR
    } else {
        d.xl.CmdCopyBufferToImage2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    let hit = xl1(&mut t.dstImage, &mut bad, Some(who));
    let eff = if hit {
        &t
    } else {
        // SAFETY: `info_ptr` was checked non-null and is valid per Vulkan spec.
        unsafe { &*info_ptr }
    };
    if bad {
        return;
    }
    // SAFETY: caller passes valid Vulkan copy regions for this command.

    if unsafe { astc::cmd_copy_buffer_to_image2(&d, cb, eff) } {
        return;
    }
    // SAFETY: forwarding to ICD.
    unsafe { func(cb, &raw const *eff) };
}

unsafe extern "C" fn xl_cmd_copy_buffer_to_image2(
    cb: VkCommandBuffer,
    info: *const VkCopyBufferToImageInfo2,
) {
    guard_void("vkCmdCopyBufferToImage2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_buf2img2_impl(cb, info, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_buffer_to_image2_khr(
    cb: VkCommandBuffer,
    info: *const VkCopyBufferToImageInfo2,
) {
    guard_void("vkCmdCopyBufferToImage2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_buf2img2_impl(cb, info, true);
        }
    });
}

unsafe fn cmd_img2buf2_impl(
    cb: VkCommandBuffer,
    info_ptr: *const VkCopyImageToBufferInfo2,
    khr: bool,
) {
    let who = if khr {
        "vkCmdCopyImageToBuffer2KHR"
    } else {
        "vkCmdCopyImageToBuffer2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdCopyImageToBuffer2KHR
            } else {
                d.xl.CmdCopyImageToBuffer2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdCopyImageToBuffer2KHR
    } else {
        d.xl.CmdCopyImageToBuffer2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let mut t = unsafe { *info_ptr };
    let mut bad = false;
    let hit = xl1(&mut t.srcImage, &mut bad, Some(who));
    let eff = if hit {
        &t
    } else {
        // SAFETY: `info_ptr` was checked non-null and is valid per Vulkan spec.
        unsafe { &*info_ptr }
    };
    if bad {
        return;
    }
    // SAFETY: caller passes valid Vulkan copy regions for this command.

    if unsafe { astc::cmd_copy_image_to_buffer2(&d, cb, eff) } {
        return;
    }
    // SAFETY: forwarding to ICD.
    unsafe { func(cb, &raw const *eff) };
}

unsafe extern "C" fn xl_cmd_copy_image_to_buffer2(
    cb: VkCommandBuffer,
    info: *const VkCopyImageToBufferInfo2,
) {
    guard_void("vkCmdCopyImageToBuffer2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_img2buf2_impl(cb, info, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_image_to_buffer2_khr(
    cb: VkCommandBuffer,
    info: *const VkCopyImageToBufferInfo2,
) {
    guard_void("vkCmdCopyImageToBuffer2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_img2buf2_impl(cb, info, true);
        }
    });
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn xl_cmd_copy_memory_to_image_khr(
    cb: VkCommandBuffer,
    i: *const VkCopyDeviceMemoryImageInfoKHR,
) {
    guard_void("vkCmdCopyMemoryToImageKHR", || {
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyMemoryToImageKHR") else {
            return;
        };
        let Some(func) = d.xl.CmdCopyMemoryToImageKHR else {
            return;
        };
        if i.is_null() {
            return;
        }
        // SAFETY: caller guarantees `i` is valid.
        let mut t = unsafe { *i };
        let orig_img = t.image;
        let mut bad = false;
        let hit = xl1(&mut t.image, &mut bad, Some("vkCmdCopyMemoryToImageKHR"));
        if !bad && !astc::refuse(orig_img, "vkCmdCopyMemoryToImageKHR") {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, if hit { &raw const t } else { i }) };
        }
    });
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn xl_cmd_copy_image_to_memory_khr(
    cb: VkCommandBuffer,
    i: *const VkCopyDeviceMemoryImageInfoKHR,
) {
    guard_void("vkCmdCopyImageToMemoryKHR", || {
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyImageToMemoryKHR") else {
            return;
        };
        let Some(func) = d.xl.CmdCopyImageToMemoryKHR else {
            return;
        };
        if i.is_null() {
            return;
        }
        // SAFETY: caller guarantees `i` is valid.
        let mut t = unsafe { *i };
        let orig_img = t.image;
        let mut bad = false;
        let hit = xl1(&mut t.image, &mut bad, Some("vkCmdCopyImageToMemoryKHR"));
        if !bad && !astc::refuse(orig_img, "vkCmdCopyImageToMemoryKHR") {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, if hit { &raw const t } else { i }) };
        }
    });
}

unsafe extern "C" fn xl_cmd_copy_memory_to_image_indirect_khr(
    cb: VkCommandBuffer,
    i: *const VkCopyMemoryToImageIndirectInfoKHR,
) {
    guard_void("vkCmdCopyMemoryToImageIndirectKHR", || {
        let Some(d) = lookup_cmd_dev(cb, "vkCmdCopyMemoryToImageIndirectKHR") else {
            return;
        };
        let Some(func) = d.xl.CmdCopyMemoryToImageIndirectKHR else {
            return;
        };
        if i.is_null() {
            return;
        }
        // SAFETY: caller guarantees `i` is valid.
        let mut t = unsafe { *i };
        let orig_img = t.dstImage;
        let mut bad = false;
        let hit = xl1(
            &mut t.dstImage,
            &mut bad,
            Some("vkCmdCopyMemoryToImageIndirectKHR"),
        );
        if !bad && !astc::refuse(orig_img, "vkCmdCopyMemoryToImageIndirectKHR") {
            // SAFETY: forwarding to ICD.
            unsafe { func(cb, if hit { &raw const t } else { i }) };
        }
    });
}

// ---- Barriers ----

unsafe extern "C" fn xl_cmd_pipeline_barrier(
    cb: VkCommandBuffer,
    src: VkPipelineStageFlags,
    dst: VkPipelineStageFlags,
    dep: VkDependencyFlags,
    nm: u32,
    m: *const VkMemoryBarrier,
    nb: u32,
    b: *const VkBufferMemoryBarrier,
    ni: u32,
    im: *const VkImageMemoryBarrier,
) {
    guard_void("vkCmdPipelineBarrier", || {
        if (ni == 0 || (ahb::no_wrappers() && astc::no_astc()))
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdPipelineBarrier)
        {
            // SAFETY: fast-path direct forward with zero locks/allocs.
            unsafe { func(cb, src, dst, dep, nm, m, nb, b, ni, im) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdPipelineBarrier") else {
            return;
        };
        let Some(func) = d.xl.CmdPipelineBarrier else {
            return;
        };
        let slice = if ni == 0 || im.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `im` has `ni` entries.
            unsafe { std::slice::from_raw_parts(im, usize_from_u32(ni)) }
        };
        let mut bad = false;
        let xl_vec = translate_slice(
            slice,
            |x| x.image,
            |x, img| x.image = img,
            &mut bad,
            Some("vkCmdPipelineBarrier"),
        );
        let after_xl = xl_vec.as_deref().unwrap_or(slice);
        let astc_vec = astc::expand_barriers(after_xl);
        let final_slice = astc_vec.as_deref().unwrap_or(after_xl);
        if !bad {
            let na = u32::try_from(final_slice.len()).unwrap_or(u32::MAX);
            let ptr = if na == 0 {
                std::ptr::null()
            } else {
                final_slice.as_ptr()
            };
            // SAFETY: forwarding barriers to ICD.
            unsafe { func(cb, src, dst, dep, nm, m, nb, b, na, ptr) };
        }
    });
}

unsafe extern "C" fn xl_cmd_wait_events(
    cb: VkCommandBuffer,
    ne: u32,
    ev: *const VkEvent,
    src: VkPipelineStageFlags,
    dst: VkPipelineStageFlags,
    nm: u32,
    m: *const VkMemoryBarrier,
    nb: u32,
    b: *const VkBufferMemoryBarrier,
    ni: u32,
    im: *const VkImageMemoryBarrier,
) {
    guard_void("vkCmdWaitEvents", || {
        if (ni == 0 || (ahb::no_wrappers() && astc::no_astc()))
            && let Some(Some(func)) = cmd_fast_extract(cb, |d| d.xl.CmdWaitEvents)
        {
            // SAFETY: fast-path direct forward.
            unsafe { func(cb, ne, ev, src, dst, nm, m, nb, b, ni, im) };
            return;
        }
        let Some(d) = lookup_cmd_dev(cb, "vkCmdWaitEvents") else {
            return;
        };
        let Some(func) = d.xl.CmdWaitEvents else {
            return;
        };
        let slice = if ni == 0 || im.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `im` has `ni` entries.
            unsafe { std::slice::from_raw_parts(im, usize_from_u32(ni)) }
        };
        let mut bad = false;
        let xl_vec = translate_slice(
            slice,
            |x| x.image,
            |x, img| x.image = img,
            &mut bad,
            Some("vkCmdWaitEvents"),
        );
        let after_xl = xl_vec.as_deref().unwrap_or(slice);
        let astc_vec = astc::expand_barriers(after_xl);
        let final_slice = astc_vec.as_deref().unwrap_or(after_xl);
        if !bad {
            let na = u32::try_from(final_slice.len()).unwrap_or(u32::MAX);
            let ptr = if na == 0 {
                std::ptr::null()
            } else {
                final_slice.as_ptr()
            };
            // SAFETY: forwarding barriers to ICD.
            unsafe { func(cb, ne, ev, src, dst, nm, m, nb, b, na, ptr) };
        }
    });
}

/// Owned backing storage for a rewritten `VkDependencyInfo`.
struct RewrittenDep {
    info: VkDependencyInfo,
    _barriers: Option<Vec<VkImageMemoryBarrier2>>,
}

unsafe fn rewrite_dep(info: &VkDependencyInfo, bad: &mut bool, what: &str) -> RewrittenDep {
    let slice = if info.imageMemoryBarrierCount == 0 || info.pImageMemoryBarriers.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `pImageMemoryBarriers` has `imageMemoryBarrierCount` entries.
        unsafe {
            std::slice::from_raw_parts(
                info.pImageMemoryBarriers,
                usize_from_u32(info.imageMemoryBarrierCount),
            )
        }
    };
    let xl_vec = translate_slice(slice, |x| x.image, |x, img| x.image = img, bad, Some(what));
    let after_xl = xl_vec.as_deref().unwrap_or(slice);
    let astc_vec = astc::expand_barriers2(after_xl);
    let final_owned = astc_vec.or(xl_vec);
    let mut copy = *info;
    if let Some(ref v) = final_owned {
        copy.imageMemoryBarrierCount = u32::try_from(v.len()).unwrap_or(u32::MAX);
        copy.pImageMemoryBarriers = if v.is_empty() {
            std::ptr::null()
        } else {
            v.as_ptr()
        };
    }
    RewrittenDep {
        info: copy,
        _barriers: final_owned,
    }
}

unsafe fn cmd_barrier2_impl(cb: VkCommandBuffer, info_ptr: *const VkDependencyInfo, khr: bool) {
    let who = if khr {
        "vkCmdPipelineBarrier2KHR"
    } else {
        "vkCmdPipelineBarrier2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdPipelineBarrier2KHR
            } else {
                d.xl.CmdPipelineBarrier2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdPipelineBarrier2KHR
    } else {
        d.xl.CmdPipelineBarrier2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    let mut bad = false;
    // SAFETY: `info_ptr` is non-null and valid per Vulkan spec.
    let info_ref = unsafe { &*info_ptr };
    // SAFETY: `info_ref` contains valid barrier pointers for `who`.
    let rew = unsafe { rewrite_dep(info_ref, &mut bad, who) };
    if !bad {
        // SAFETY: `rew._barriers` stays live across `func`.
        unsafe { func(cb, &raw const rew.info) };
    }
}

unsafe extern "C" fn xl_cmd_pipeline_barrier2(cb: VkCommandBuffer, i: *const VkDependencyInfo) {
    guard_void("vkCmdPipelineBarrier2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_barrier2_impl(cb, i, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_pipeline_barrier2_khr(cb: VkCommandBuffer, i: *const VkDependencyInfo) {
    guard_void("vkCmdPipelineBarrier2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            cmd_barrier2_impl(cb, i, true);
        }
    });
}

unsafe fn set_event2_impl(
    cb: VkCommandBuffer,
    ev: VkEvent,
    info_ptr: *const VkDependencyInfo,
    khr: bool,
) {
    let who = if khr {
        "vkCmdSetEvent2KHR"
    } else {
        "vkCmdSetEvent2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdSetEvent2KHR
            } else {
                d.xl.CmdSetEvent2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, ev, info_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdSetEvent2KHR
    } else {
        d.xl.CmdSetEvent2
    }) else {
        return;
    };
    if info_ptr.is_null() {
        return;
    }
    let mut bad = false;
    // SAFETY: `info_ptr` is non-null and valid per Vulkan spec.
    let info_ref = unsafe { &*info_ptr };
    // SAFETY: `info_ref` contains valid barrier pointers for `vkCmdSetEvent2`.
    let rew = unsafe { rewrite_dep(info_ref, &mut bad, "vkCmdSetEvent2") };
    if !bad {
        // SAFETY: `rew._barriers` stays live across `func`.
        unsafe { func(cb, ev, &raw const rew.info) };
    }
}

unsafe extern "C" fn xl_cmd_set_event2(
    cb: VkCommandBuffer,
    e: VkEvent,
    i: *const VkDependencyInfo,
) {
    guard_void("vkCmdSetEvent2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            set_event2_impl(cb, e, i, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_set_event2_khr(
    cb: VkCommandBuffer,
    e: VkEvent,
    i: *const VkDependencyInfo,
) {
    guard_void("vkCmdSetEvent2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            set_event2_impl(cb, e, i, true);
        }
    });
}

unsafe fn wait_events2_impl(
    cb: VkCommandBuffer,
    n: u32,
    ev: *const VkEvent,
    deps_ptr: *const VkDependencyInfo,
    khr: bool,
) {
    let who = if khr {
        "vkCmdWaitEvents2KHR"
    } else {
        "vkCmdWaitEvents2"
    };
    if ahb::no_wrappers()
        && astc::no_astc()
        && let Some(Some(func)) = cmd_fast_extract(cb, |d| {
            if khr {
                d.xl.CmdWaitEvents2KHR
            } else {
                d.xl.CmdWaitEvents2
            }
        })
    {
        // SAFETY: fast-path direct forward.
        unsafe { func(cb, n, ev, deps_ptr) };
        return;
    }
    let Some(d) = lookup_cmd_dev(cb, who) else {
        return;
    };
    let Some(func) = (if khr {
        d.xl.CmdWaitEvents2KHR
    } else {
        d.xl.CmdWaitEvents2
    }) else {
        return;
    };
    if n == 0 || deps_ptr.is_null() {
        // SAFETY: forwarding empty wait to ICD.
        unsafe { func(cb, n, ev, deps_ptr) };
        return;
    }
    // SAFETY: caller guarantees `deps_ptr` has `n` entries.
    let deps = unsafe { std::slice::from_raw_parts(deps_ptr, usize_from_u32(n)) };
    let mut bad = false;
    let mut rewritten: Vec<RewrittenDep> = Vec::with_capacity(deps.len());
    for dep in deps {
        // SAFETY: `dep` is valid.
        rewritten.push(unsafe { rewrite_dep(dep, &mut bad, "vkCmdWaitEvents2") });
        if bad {
            return;
        }
    }
    let infos: Vec<VkDependencyInfo> = rewritten.iter().map(|r| r.info).collect();
    // SAFETY: `rewritten` keeps every barrier array live across `func`.
    unsafe { func(cb, n, ev, infos.as_ptr()) };
}

unsafe extern "C" fn xl_cmd_wait_events2(
    cb: VkCommandBuffer,
    n: u32,
    e: *const VkEvent,
    d2: *const VkDependencyInfo,
) {
    guard_void("vkCmdWaitEvents2", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            wait_events2_impl(cb, n, e, d2, false);
        }
    });
}

unsafe extern "C" fn xl_cmd_wait_events2_khr(
    cb: VkCommandBuffer,
    n: u32,
    e: *const VkEvent,
    d2: *const VkDependencyInfo,
) {
    guard_void("vkCmdWaitEvents2KHR", || {
        // SAFETY: caller passes valid Vulkan pointers per spec for this entry point.
        unsafe {
            wait_events2_impl(cb, n, e, d2, true);
        }
    });
}

// ---- Sparse binding ----

unsafe fn bind_sparse_wrappers(
    d: &DeviceState,
    queue: VkQueue,
    bi: &[VkBindSparseInfo],
    fence: VkFence,
) -> VkResult {
    let Some(func) = d.xl.QueueBindSparse else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let n = u32::try_from(bi.len()).unwrap_or(u32::MAX);
    if ahb::no_wrappers() {
        // SAFETY: forwarding unmodified sparse binds to ICD.
        return unsafe { func(queue, n, bi.as_ptr(), fence) };
    }
    let mut owned_opaque: Vec<Vec<VkSparseImageOpaqueMemoryBindInfo>> = Vec::new();
    let mut owned_image: Vec<Vec<VkSparseImageMemoryBindInfo>> = Vec::new();
    let mut copy: Option<Vec<VkBindSparseInfo>> = None;
    let mut bad = false;

    for (i, item) in bi.iter().enumerate() {
        let opaque_slice = if item.imageOpaqueBindCount == 0 || item.pImageOpaqueBinds.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `pImageOpaqueBinds` has `imageOpaqueBindCount` entries.
            unsafe {
                std::slice::from_raw_parts(
                    item.pImageOpaqueBinds,
                    usize_from_u32(item.imageOpaqueBindCount),
                )
            }
        };
        let img_slice = if item.imageBindCount == 0 || item.pImageBinds.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `pImageBinds` has `imageBindCount` entries.
            unsafe {
                std::slice::from_raw_parts(item.pImageBinds, usize_from_u32(item.imageBindCount))
            }
        };
        let o_xl = translate_slice(
            opaque_slice,
            |x| x.image,
            |x, img| x.image = img,
            &mut bad,
            Some("vkQueueBindSparse"),
        );
        let m_xl = translate_slice(
            img_slice,
            |x| x.image,
            |x, img| x.image = img,
            &mut bad,
            Some("vkQueueBindSparse"),
        );
        if bad {
            return VK_ERROR_UNKNOWN;
        }
        if o_xl.is_none() && m_xl.is_none() {
            continue;
        }
        let c = copy.get_or_insert_with(|| bi.to_vec());
        if let Some(v) = o_xl {
            let ptr = v.as_ptr();
            owned_opaque.push(v);
            c[i].pImageOpaqueBinds = ptr;
        }
        if let Some(v) = m_xl {
            let ptr = v.as_ptr();
            owned_image.push(v);
            c[i].pImageBinds = ptr;
        }
    }
    let ptr = copy.as_ref().map_or(bi.as_ptr(), Vec::as_ptr);
    // SAFETY: `owned_opaque`, `owned_image`, and `copy` stay live across `func`.
    unsafe { func(queue, n, ptr, fence) }
}

unsafe extern "C" fn xl_queue_bind_sparse(
    queue: VkQueue,
    n: u32,
    bi_ptr: *const VkBindSparseInfo,
    fence: VkFence,
) -> VkResult {
    guard_vk("vkQueueBindSparse", || {
        let Some(d) = queue_device(queue) else {
            log_err!("vkQueueBindSparse({queue:p}): queue was not obtained through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let bi = if n == 0 || bi_ptr.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `bi_ptr` has `n` entries.
            unsafe { std::slice::from_raw_parts(bi_ptr, usize_from_u32(n)) }
        };
        // SAFETY: `bi` elements are valid for `astc::expand_bind_sparse`.
        let astc_res = match unsafe { astc::expand_bind_sparse(bi) } {
            Ok(v) => v,
            Err(r) => return r,
        };
        let eff = astc_res.as_ref().map_or(bi, |s| s.infos.as_slice());
        // SAFETY: `astc_res` keeps all expanded sub-arrays live across `bind_sparse_wrappers`.
        unsafe { bind_sparse_wrappers(&d, queue, eff, fence) }
    })
}

// ---- Descriptor heap (VK_EXT_descriptor_heap, host headers only) ----

#[cfg(not(target_os = "android"))]
fn image_descriptor_type(t: VkDescriptorType) -> bool {
    t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        || t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        || t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
        || t == VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM
        || t == VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn xl_write_resource_descriptors_ext(
    device: VkDevice,
    n: u32,
    res_ptr: *const VkResourceDescriptorInfoEXT,
    dst: *const VkHostAddressRangeEXT,
) -> VkResult {
    guard_vk("vkWriteResourceDescriptorsEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkWriteResourceDescriptorsEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(func) = d.xl.WriteResourceDescriptorsEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let count = usize_from_u32(n);
        let res = if count == 0 || res_ptr.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `res_ptr` has `n` entries.
            unsafe { std::slice::from_raw_parts(res_ptr, count) }
        };
        if !astc::no_astc() {
            for item in res {
                if image_descriptor_type(item.type_) {
                    // SAFETY: `item.type_` selects the `pImage` union arm per Vulkan spec.
                    let img_desc = unsafe { item.data.pImage };
                    if !img_desc.is_null() {
                        // SAFETY: `img_desc` is non-null.
                        let view_ci = unsafe { (*img_desc).pView };
                        if !view_ci.is_null()
                            && astc::refuse(
                                // SAFETY: `view_ci` is non-null.
                                unsafe { (*view_ci).image },
                                "vkWriteResourceDescriptorsEXT",
                            )
                        {
                            return VK_ERROR_FORMAT_NOT_SUPPORTED;
                        }
                    }
                }
            }
        }
        if ahb::no_wrappers() {
            // SAFETY: forwarding to ICD.
            return unsafe { func(device, n, res_ptr, dst) };
        }
        let mut copy: Option<Vec<VkResourceDescriptorInfoEXT>> = None;
        let mut owned_di: Vec<Box<(VkImageDescriptorInfoEXT, VkImageViewCreateInfo)>> = Vec::new();
        let mut bad = false;
        for (i, item) in res.iter().enumerate() {
            if !image_descriptor_type(item.type_) {
                continue;
            }
            // SAFETY: `item.type_` selects the `pImage` union arm.
            let img_desc = unsafe { item.data.pImage };
            if img_desc.is_null() {
                continue;
            }
            // SAFETY: `img_desc` is non-null.
            let view_ci = unsafe { (*img_desc).pView };
            if view_ci.is_null() {
                continue;
            }
            // SAFETY: `view_ci` is non-null.
            let orig_img = unsafe { (*view_ci).image };
            let mut xl_img = orig_img;
            if !xl1(&mut xl_img, &mut bad, Some("vkWriteResourceDescriptorsEXT")) {
                continue;
            }
            if bad {
                return VK_ERROR_UNKNOWN;
            }
            // SAFETY: `view_ci` and `img_desc` are valid.
            let mut vi = unsafe { *view_ci };
            vi.image = xl_img;
            if vi.format == VK_FORMAT_UNDEFINED {
                vi.format = ahb::image_real_format(orig_img);
            }
            // SAFETY: `img_desc` is valid.
            let di = unsafe { *img_desc };
            let mut boxed = Box::new((di, vi));
            boxed.0.pView = &raw const boxed.1;
            let di_ptr = &raw const boxed.0;
            owned_di.push(boxed);
            let c = copy.get_or_insert_with(|| res.to_vec());
            c[i].data.pImage = di_ptr;
        }
        let ptr = copy.as_ref().map_or(res_ptr, Vec::as_ptr);
        // SAFETY: `owned_di` and `copy` stay live across `func`.
        unsafe { func(device, n, ptr, dst) }
    })
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn xl_get_image_opaque_capture_data_ext(
    device: VkDevice,
    n: u32,
    imgs_ptr: *const VkImage,
    datas: *mut VkHostAddressRangeEXT,
) -> VkResult {
    guard_vk("vkGetImageOpaqueCaptureDataEXT", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetImageOpaqueCaptureDataEXT({device:p}): not a device created through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(func) = d.xl.GetImageOpaqueCaptureDataEXT else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let slice = if n == 0 || imgs_ptr.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `imgs_ptr` has `n` entries.
            unsafe { std::slice::from_raw_parts(imgs_ptr, usize_from_u32(n)) }
        };
        let mut bad = false;
        let owned = translate_slice(
            slice,
            |&x| x,
            |x, img| *x = img,
            &mut bad,
            Some("vkGetImageOpaqueCaptureDataEXT"),
        );
        if bad {
            return VK_ERROR_UNKNOWN;
        }
        let ptr = owned.as_ref().map_or(imgs_ptr, Vec::as_ptr);
        // SAFETY: forwarding to ICD.
        unsafe { func(device, n, ptr, datas) }
    })
}

// ---- Intercept table for lib.rs (scanned by tools/vkimage-coverage.py) ----

/// Look up an image-translating intercept by Vulkan command name.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive flat dispatch table of all VkImage-translating commands"
)]
pub(crate) fn find_xl_entry(name: &str) -> Option<InterceptEntry> {
    macro_rules! xl_entry {
        ($cmd:literal, $fn_ident:ident, $kind:expr, $ty:ty) => {
            if name == $cmd {
                let f: $ty = $fn_ident;
                // SAFETY: `$fn_ident` is a non-null `unsafe extern "C" fn` matching `$cmd`.
                let fn_ptr = unsafe { erase_vk_proc(f) };
                return Some(InterceptEntry {
                    fn_ptr,
                    kind: $kind,
                    needs: Some($cmd),
                });
            }
        };
    }

    xl_entry!(
        "vkGetImageMemoryRequirements",
        xl_get_image_memory_requirements,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, VkImage, *mut VkMemoryRequirements)
    );
    xl_entry!(
        "vkGetImageMemoryRequirements2",
        xl_get_image_memory_requirements2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageMemoryRequirementsInfo2,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetImageMemoryRequirements2KHR",
        xl_get_image_memory_requirements2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageMemoryRequirementsInfo2,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetImageSparseMemoryRequirements",
        xl_get_image_sparse_memory_requirements,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, VkImage, *mut u32, *mut VkSparseImageMemoryRequirements)
    );
    xl_entry!(
        "vkGetImageSparseMemoryRequirements2",
        xl_get_image_sparse_memory_requirements2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageSparseMemoryRequirementsInfo2,
            *mut u32,
            *mut VkSparseImageMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetImageSparseMemoryRequirements2KHR",
        xl_get_image_sparse_memory_requirements2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageSparseMemoryRequirementsInfo2,
            *mut u32,
            *mut VkSparseImageMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetImageSubresourceLayout",
        xl_get_image_subresource_layout,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *const VkImageSubresource,
            *mut VkSubresourceLayout,
        )
    );
    xl_entry!(
        "vkGetImageSubresourceLayout2",
        xl_get_image_subresource_layout2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *const VkImageSubresource2,
            *mut VkSubresourceLayout2,
        )
    );
    xl_entry!(
        "vkGetImageSubresourceLayout2KHR",
        xl_get_image_subresource_layout2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *const VkImageSubresource2,
            *mut VkSubresourceLayout2,
        )
    );
    xl_entry!(
        "vkGetImageSubresourceLayout2EXT",
        xl_get_image_subresource_layout2_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *const VkImageSubresource2,
            *mut VkSubresourceLayout2,
        )
    );
    xl_entry!(
        "vkGetImageDrmFormatModifierPropertiesEXT",
        xl_get_image_drm_format_modifier_properties_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *mut VkImageDrmFormatModifierPropertiesEXT,
        ) -> VkResult
    );
    xl_entry!(
        "vkCreateImageView",
        xl_create_image_view,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageViewCreateInfo,
            *const VkAllocationCallbacks,
            *mut VkImageView,
        ) -> VkResult
    );
    xl_entry!(
        "vkGetImageOpaqueCaptureDescriptorDataEXT",
        xl_get_image_opaque_capture_descriptor_data_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkImageCaptureDescriptorDataInfoEXT,
            *mut c_void,
        ) -> VkResult
    );
    xl_entry!(
        "vkCopyImageToImage",
        xl_copy_image_to_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyImageToImageInfo) -> VkResult
    );
    xl_entry!(
        "vkCopyImageToImageEXT",
        xl_copy_image_to_image_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyImageToImageInfo) -> VkResult
    );
    xl_entry!(
        "vkCopyImageToMemory",
        xl_copy_image_to_memory,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyImageToMemoryInfo) -> VkResult
    );
    xl_entry!(
        "vkCopyImageToMemoryEXT",
        xl_copy_image_to_memory_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyImageToMemoryInfo) -> VkResult
    );
    xl_entry!(
        "vkCopyMemoryToImage",
        xl_copy_memory_to_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyMemoryToImageInfo) -> VkResult
    );
    xl_entry!(
        "vkCopyMemoryToImageEXT",
        xl_copy_memory_to_image_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkCopyMemoryToImageInfo) -> VkResult
    );
    xl_entry!(
        "vkTransitionImageLayout",
        xl_transition_image_layout,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, u32, *const VkHostImageLayoutTransitionInfo) -> VkResult
    );
    xl_entry!(
        "vkTransitionImageLayoutEXT",
        xl_transition_image_layout_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, u32, *const VkHostImageLayoutTransitionInfo) -> VkResult
    );
    xl_entry!(
        "vkSetDebugUtilsObjectNameEXT",
        xl_set_debug_utils_object_name_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkDebugUtilsObjectNameInfoEXT) -> VkResult
    );
    xl_entry!(
        "vkSetDebugUtilsObjectTagEXT",
        xl_set_debug_utils_object_tag_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkDebugUtilsObjectTagInfoEXT) -> VkResult
    );
    xl_entry!(
        "vkDebugMarkerSetObjectNameEXT",
        xl_debug_marker_set_object_name_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkDebugMarkerObjectNameInfoEXT) -> VkResult
    );
    xl_entry!(
        "vkDebugMarkerSetObjectTagEXT",
        xl_debug_marker_set_object_tag_ext,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkDevice, *const VkDebugMarkerObjectTagInfoEXT) -> VkResult
    );
    xl_entry!(
        "vkSetPrivateData",
        xl_set_private_data,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkObjectType, u64, VkPrivateDataSlot, u64) -> VkResult
    );
    xl_entry!(
        "vkSetPrivateDataEXT",
        xl_set_private_data_ext,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkObjectType, u64, VkPrivateDataSlot, u64) -> VkResult
    );
    xl_entry!(
        "vkGetPrivateData",
        xl_get_private_data,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkObjectType, u64, VkPrivateDataSlot, *mut u64)
    );
    xl_entry!(
        "vkGetPrivateDataEXT",
        xl_get_private_data_ext,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkObjectType, u64, VkPrivateDataSlot, *mut u64)
    );
    xl_entry!(
        "vkDestroyPrivateDataSlot",
        xl_destroy_private_data_slot,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkPrivateDataSlot, *const VkAllocationCallbacks)
    );
    xl_entry!(
        "vkDestroyPrivateDataSlotEXT",
        xl_destroy_private_data_slot_ext,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkPrivateDataSlot, *const VkAllocationCallbacks)
    );
    xl_entry!(
        "vkGetDeviceImageMemoryRequirements",
        xl_get_device_image_memory_requirements,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageMemoryRequirements,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetDeviceImageMemoryRequirementsKHR",
        xl_get_device_image_memory_requirements_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageMemoryRequirements,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetDeviceImageSparseMemoryRequirements",
        xl_get_device_image_sparse_memory_requirements,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageMemoryRequirements,
            *mut u32,
            *mut VkSparseImageMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetDeviceImageSparseMemoryRequirementsKHR",
        xl_get_device_image_sparse_memory_requirements_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageMemoryRequirements,
            *mut u32,
            *mut VkSparseImageMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetDeviceImageSubresourceLayout",
        xl_get_device_image_subresource_layout,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageSubresourceInfo,
            *mut VkSubresourceLayout2,
        )
    );
    xl_entry!(
        "vkGetDeviceImageSubresourceLayoutKHR",
        xl_get_device_image_subresource_layout_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceImageSubresourceInfo,
            *mut VkSubresourceLayout2,
        )
    );
    xl_entry!(
        "vkGetDeviceBufferMemoryRequirements",
        xl_get_device_buffer_memory_requirements,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceBufferMemoryRequirements,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkGetDeviceBufferMemoryRequirementsKHR",
        xl_get_device_buffer_memory_requirements_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkDevice,
            *const VkDeviceBufferMemoryRequirements,
            *mut VkMemoryRequirements2,
        )
    );
    xl_entry!(
        "vkCmdBlitImage",
        xl_cmd_blit_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageBlit,
            VkFilter,
        )
    );
    xl_entry!(
        "vkCmdBlitImage2",
        xl_cmd_blit_image2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBlitImageInfo2)
    );
    xl_entry!(
        "vkCmdBlitImage2KHR",
        xl_cmd_blit_image2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBlitImageInfo2)
    );
    xl_entry!(
        "vkCmdCopyImage",
        xl_cmd_copy_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageCopy,
        )
    );
    xl_entry!(
        "vkCmdCopyImage2",
        xl_cmd_copy_image2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageInfo2)
    );
    xl_entry!(
        "vkCmdCopyImage2KHR",
        xl_cmd_copy_image2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageInfo2)
    );
    xl_entry!(
        "vkCmdResolveImage",
        xl_cmd_resolve_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkImage,
            VkImageLayout,
            u32,
            *const VkImageResolve,
        )
    );
    xl_entry!(
        "vkCmdResolveImage2",
        xl_cmd_resolve_image2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkResolveImageInfo2)
    );
    xl_entry!(
        "vkCmdResolveImage2KHR",
        xl_cmd_resolve_image2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkResolveImageInfo2)
    );
    xl_entry!(
        "vkCmdCopyBufferToImage",
        xl_cmd_copy_buffer_to_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkBuffer,
            VkImage,
            VkImageLayout,
            u32,
            *const VkBufferImageCopy,
        )
    );
    xl_entry!(
        "vkCmdCopyBufferToImage2",
        xl_cmd_copy_buffer_to_image2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2)
    );
    xl_entry!(
        "vkCmdCopyBufferToImage2KHR",
        xl_cmd_copy_buffer_to_image2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2)
    );
    xl_entry!(
        "vkCmdCopyImageToBuffer",
        xl_cmd_copy_image_to_buffer,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            VkBuffer,
            u32,
            *const VkBufferImageCopy,
        )
    );
    xl_entry!(
        "vkCmdCopyImageToBuffer2",
        xl_cmd_copy_image_to_buffer2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2)
    );
    xl_entry!(
        "vkCmdCopyImageToBuffer2KHR",
        xl_cmd_copy_image_to_buffer2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2)
    );
    xl_entry!(
        "vkCmdClearColorImage",
        xl_cmd_clear_color_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            *const VkClearColorValue,
            u32,
            *const VkImageSubresourceRange,
        )
    );
    xl_entry!(
        "vkCmdClearDepthStencilImage",
        xl_cmd_clear_depth_stencil_image,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkImage,
            VkImageLayout,
            *const VkClearDepthStencilValue,
            u32,
            *const VkImageSubresourceRange,
        )
    );
    xl_entry!(
        "vkCmdCopyMemoryToImageIndirectNV",
        xl_cmd_copy_memory_to_image_indirect_nv,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkDeviceAddress,
            u32,
            u32,
            VkImage,
            VkImageLayout,
            *const VkImageSubresourceLayers,
        )
    );
    xl_entry!(
        "vkCmdPipelineBarrier",
        xl_cmd_pipeline_barrier,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineStageFlags,
            VkPipelineStageFlags,
            VkDependencyFlags,
            u32,
            *const VkMemoryBarrier,
            u32,
            *const VkBufferMemoryBarrier,
            u32,
            *const VkImageMemoryBarrier,
        )
    );
    xl_entry!(
        "vkCmdPipelineBarrier2",
        xl_cmd_pipeline_barrier2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkCmdPipelineBarrier2KHR",
        xl_cmd_pipeline_barrier2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkCmdWaitEvents",
        xl_cmd_wait_events,
        InterceptKind::Wrap,
        unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            *const VkEvent,
            VkPipelineStageFlags,
            VkPipelineStageFlags,
            u32,
            *const VkMemoryBarrier,
            u32,
            *const VkBufferMemoryBarrier,
            u32,
            *const VkImageMemoryBarrier,
        )
    );
    xl_entry!(
        "vkCmdWaitEvents2",
        xl_cmd_wait_events2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, u32, *const VkEvent, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkCmdWaitEvents2KHR",
        xl_cmd_wait_events2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, u32, *const VkEvent, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkCmdSetEvent2",
        xl_cmd_set_event2,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, VkEvent, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkCmdSetEvent2KHR",
        xl_cmd_set_event2_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, VkEvent, *const VkDependencyInfo)
    );
    xl_entry!(
        "vkQueueBindSparse",
        xl_queue_bind_sparse,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkQueue, u32, *const VkBindSparseInfo, VkFence) -> VkResult
    );
    xl_entry!(
        "vkFreeCommandBuffers",
        xl_free_command_buffers,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer)
    );
    xl_entry!(
        "vkDestroyCommandPool",
        xl_destroy_command_pool,
        InterceptKind::Device,
        unsafe extern "C" fn(VkDevice, VkCommandPool, *const VkAllocationCallbacks)
    );
    xl_entry!(
        "vkCmdCopyMemoryToImageIndirectKHR",
        xl_cmd_copy_memory_to_image_indirect_khr,
        InterceptKind::Wrap,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCopyMemoryToImageIndirectInfoKHR)
    );
    #[cfg(not(target_os = "android"))]
    {
        xl_entry!(
            "vkCmdCopyMemoryToImageKHR",
            xl_cmd_copy_memory_to_image_khr,
            InterceptKind::Wrap,
            unsafe extern "C" fn(VkCommandBuffer, *const VkCopyDeviceMemoryImageInfoKHR)
        );
        xl_entry!(
            "vkCmdCopyImageToMemoryKHR",
            xl_cmd_copy_image_to_memory_khr,
            InterceptKind::Wrap,
            unsafe extern "C" fn(VkCommandBuffer, *const VkCopyDeviceMemoryImageInfoKHR)
        );
        xl_entry!(
            "vkWriteResourceDescriptorsEXT",
            xl_write_resource_descriptors_ext,
            InterceptKind::Wrap,
            unsafe extern "C" fn(
                VkDevice,
                u32,
                *const VkResourceDescriptorInfoEXT,
                *const VkHostAddressRangeEXT,
            ) -> VkResult
        );
        xl_entry!(
            "vkGetImageOpaqueCaptureDataEXT",
            xl_get_image_opaque_capture_data_ext,
            InterceptKind::Wrap,
            unsafe extern "C" fn(
                VkDevice,
                u32,
                *const VkImage,
                *mut VkHostAddressRangeEXT,
            ) -> VkResult
        );
    }
    None
}
