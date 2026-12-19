// SPDX-License-Identifier: MIT
//! Checked Vulkan 1.1 resource, dma-buf import, barrier, copy/blit, and `SYNC_FD` semaphore helpers.
//!
//! Every `unsafe` block wraps a single Vulkan/FFI call with explicit `// SAFETY:` invariants.

use std::{
    ffi::c_void,
    os::fd::{FromRawFd, IntoRawFd, OwnedFd},
    ptr,
};

use framegen_sys::{self as vk, VkHandle as _, vk_null};
use nv_rm_core::conv::{u64_from_usize, usize_from_u32};
use thiserror::Error;

use crate::{
    os::{OsError, dup_fd_cloexec},
    vk_loader::{DeviceFns, VkLoadError},
};

/// Bounded GPU fence wait timeout (2 seconds; RUST.md §7).
pub(crate) const FENCE_TIMEOUT_NS: u64 = 2_000_000_000;

/// Errors returned by the Vulkan compute engine.
#[derive(Debug, Error)]
pub(crate) enum VkError {
    /// Failed to load Vulkan loader or entry points.
    #[error("Vulkan loader error: {0}")]
    Load(#[from] VkLoadError),
    /// OS / fd helper failure.
    #[error("OS error: {0}")]
    Os(#[from] OsError),
    /// Vulkan call returned a non-success `VkResult`.
    #[error("{op} failed with VkResult({code})")]
    VkCall {
        /// Vulkan command name.
        op: &'static str,
        /// Raw `VkResult`.
        code: i32,
    },
    /// No suitable Vulkan physical device or graphics+compute queue family was found.
    #[error("no suitable Vulkan GPU or compute queue found")]
    NoDevice,
    /// Required Vulkan device feature is not supported by the physical device.
    #[error("Vulkan device lacks required feature: {0}")]
    MissingFeature(&'static str),
    /// Physical device lacks compute subgroup quad/arithmetic operations required by FFX Optical Flow.
    #[error(
        "Vulkan device lacks compute subgroup quad/arithmetic support (stages=0x{supported_stages:x}, ops=0x{supported_operations:x})"
    )]
    UnsupportedSubgroups {
        /// `VkPhysicalDeviceSubgroupProperties::supportedStages`.
        supported_stages: u32,
        /// `VkPhysicalDeviceSubgroupProperties::supportedOperations`.
        supported_operations: u32,
    },
    /// No matching Vulkan memory type index was available.
    #[error("no Vulkan memory type for bits=0x{bits:x} props=0x{props:x}")]
    NoMemoryType {
        /// Allowed memory type bitmask.
        bits: u32,
        /// Required property flags.
        props: u32,
    },
    /// Unsupported DRM fourcc pixel format.
    #[error("unsupported DRM fourcc format 0x{0:08x}")]
    UnsupportedFormat(u32),
    /// Output ring has not been registered yet or slot count is insufficient.
    #[error("output ring not registered or too small ({0} slots)")]
    NoOutputRing(usize),
    /// GPU fence timed out.
    #[error("Vulkan fence wait timed out after {FENCE_TIMEOUT_NS} ns")]
    FenceTimeout,
}

/// Convert a Vulkan return code to `Result<(), VkError>`.
pub(crate) fn check_vk(res: vk::VkResult, op: &'static str) -> Result<(), VkError> {
    if res == vk::VK_SUCCESS {
        Ok(())
    } else {
        Err(VkError::VkCall { op, code: res })
    }
}

/// Map a DRM fourcc format code to its matching Vulkan format (preserving R/B channel order).
pub(crate) fn drm_to_vk_format(drm_format: u32) -> Result<vk::VkFormat, VkError> {
    match drm_format {
        vk::FRAMEGEN_SYS_DRM_FORMAT_ABGR8888 | vk::FRAMEGEN_SYS_DRM_FORMAT_XBGR8888 => {
            Ok(vk::VK_FORMAT_R8G8B8A8_UNORM)
        }
        vk::FRAMEGEN_SYS_DRM_FORMAT_ARGB8888 | vk::FRAMEGEN_SYS_DRM_FORMAT_XRGB8888 => {
            Ok(vk::VK_FORMAT_B8G8R8A8_UNORM)
        }
        other => Err(VkError::UnsupportedFormat(other)),
    }
}

/// Find the first Vulkan memory type matching `type_bits` and `required_props`.
pub(crate) fn find_memory_type(
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required_props: u32,
) -> Result<u32, VkError> {
    let count = usize_from_u32(mem_props.memoryTypeCount).min(mem_props.memoryTypes.len());
    for (idx, mt) in mem_props.memoryTypes.iter().take(count).enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        if (type_bits & (1u32 << idx_u32)) != 0
            && (mt.propertyFlags & required_props) == required_props
        {
            return Ok(idx_u32);
        }
    }
    Err(VkError::NoMemoryType {
        bits: type_bits,
        props: required_props,
    })
}

/// Owned Vulkan 2D image + backing memory + view.
#[derive(Debug)]
pub(crate) struct ImageRes {
    pub(crate) image: vk::VkImage,
    pub(crate) memory: vk::VkDeviceMemory,
    pub(crate) view: vk::VkImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: vk::VkFormat,
    pub(crate) layers: u32,
}

impl ImageRes {
    pub(crate) fn destroy(&mut self, dev: vk::VkDevice, fns: &DeviceFns) {
        if !self.view.is_vk_null() {
            if let Some(f) = fns.destroy_image_view {
                // SAFETY: `self.view` belongs to `dev` and is destroyed once here.
                unsafe { f(dev, self.view, ptr::null()) };
            }
            self.view = vk_null();
        }
        if !self.image.is_vk_null() {
            if let Some(f) = fns.destroy_image {
                // SAFETY: `self.image` belongs to `dev` and is destroyed once here.
                unsafe { f(dev, self.image, ptr::null()) };
            }
            self.image = vk_null();
        }
        if !self.memory.is_vk_null() {
            if let Some(f) = fns.free_memory {
                // SAFETY: `self.memory` belongs to `dev` and is freed after its bound image.
                unsafe { f(dev, self.memory, ptr::null()) };
            }
            self.memory = vk_null();
        }
    }
}

/// Owned Vulkan buffer + host-visible memory + optional persistent mapped pointer.
#[derive(Debug)]
pub(crate) struct BufferRes {
    pub(crate) buffer: vk::VkBuffer,
    pub(crate) memory: vk::VkDeviceMemory,
    pub(crate) size: u64,
    pub(crate) mapped: *mut u8,
}

impl BufferRes {
    pub(crate) fn destroy(&mut self, dev: vk::VkDevice, fns: &DeviceFns) {
        if !self.mapped.is_null() && !self.memory.is_vk_null() {
            if let Some(f) = fns.unmap_memory {
                // SAFETY: `self.memory` is currently mapped.
                unsafe { f(dev, self.memory) };
            }
            self.mapped = ptr::null_mut();
        }
        if !self.buffer.is_vk_null() {
            if let Some(f) = fns.destroy_buffer {
                // SAFETY: `self.buffer` belongs to `dev` and is destroyed once here.
                unsafe { f(dev, self.buffer, ptr::null()) };
            }
            self.buffer = vk_null();
        }
        if !self.memory.is_vk_null() {
            if let Some(f) = fns.free_memory {
                // SAFETY: `self.memory` belongs to `dev` and is freed after its bound buffer.
                unsafe { f(dev, self.memory, ptr::null()) };
            }
            self.memory = vk_null();
        }
    }
}

/// Create a device-local optimal 2D (or 2D-array) image with an image view.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "mirrors VkImageCreateInfo extent/layers/format/usage plus allocation, bind, and view"
)]
pub(crate) fn create_optimal_image(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    layers: u32,
    format: vk::VkFormat,
    usage: u32,
) -> Result<ImageRes, VkError> {
    let ici = vk::VkImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: vk::VK_IMAGE_TYPE_2D,
        format,
        extent: vk::VkExtent3D {
            width,
            height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: layers,
        samples: vk::VK_SAMPLE_COUNT_1_BIT,
        tiling: vk::VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut image: vk::VkImage = vk_null();
    let create_img = fns.create_image.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `ici` is fully initialized and `image` is a valid out-pointer.
        unsafe { create_img(dev, &raw const ici, ptr::null(), &raw mut image) },
        "vkCreateImage",
    )?;

    let mut req = zeroed_mem_req();
    let get_req = fns.get_image_memory_requirements.ok_or(VkError::NoDevice)?;
    // SAFETY: `image` is a valid image on `dev`.
    unsafe { get_req(dev, image, &raw mut req) };

    let mem_idx = find_memory_type(
        mem_props,
        req.memoryTypeBits,
        vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )
    .or_else(|_| find_memory_type(mem_props, req.memoryTypeBits, 0))?;

    let mai = vk::VkMemoryAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };
    let mut memory: vk::VkDeviceMemory = vk_null();
    let alloc = fns.allocate_memory.ok_or(VkError::NoDevice)?;
    if let Err(e) = check_vk(
        // SAFETY: `mai` is valid and `memory` is an out-pointer.
        unsafe { alloc(dev, &raw const mai, ptr::null(), &raw mut memory) },
        "vkAllocateMemory",
    ) {
        let mut tmp = ImageRes {
            image,
            memory: vk_null(),
            view: vk_null(),
            width,
            height,
            format,
            layers,
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    let bind = fns.bind_image_memory.ok_or(VkError::NoDevice)?;
    // SAFETY: `image` and `memory` are valid and compatible.
    if let Err(e) = check_vk(unsafe { bind(dev, image, memory, 0) }, "vkBindImageMemory") {
        let mut tmp = ImageRes {
            image,
            memory,
            view: vk_null(),
            width,
            height,
            format,
            layers,
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    let view_type = if layers > 1 {
        vk::VK_IMAGE_VIEW_TYPE_2D_ARRAY
    } else {
        vk::VK_IMAGE_VIEW_TYPE_2D
    };
    let view = match create_image_view(dev, fns, image, format, view_type, 0, layers) {
        Ok(v) => v,
        Err(e) => {
            let mut tmp = ImageRes {
                image,
                memory,
                view: vk_null(),
                width,
                height,
                format,
                layers,
            };
            tmp.destroy(dev, fns);
            return Err(e);
        }
    };

    Ok(ImageRes {
        image,
        memory,
        view,
        width,
        height,
        format,
        layers,
    })
}

/// Create a 2D or 2D-array `VkImageView` for a sub-range of array layers.
pub(crate) fn create_image_view(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    image: vk::VkImage,
    format: vk::VkFormat,
    view_type: vk::VkImageViewType,
    base_layer: u32,
    layer_count: u32,
) -> Result<vk::VkImageView, VkError> {
    let vci = vk::VkImageViewCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        image,
        viewType: view_type,
        format,
        components: vk::VkComponentMapping {
            r: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            g: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            b: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
            a: vk::VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        subresourceRange: vk::VkImageSubresourceRange {
            aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: base_layer,
            layerCount: layer_count,
        },
    };
    let mut view: vk::VkImageView = vk_null();
    let create_view = fns.create_image_view.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `vci` references a live `image` on `dev`.
        unsafe { create_view(dev, &raw const vci, ptr::null(), &raw mut view) },
        "vkCreateImageView",
    )?;
    Ok(view)
}

/// Import an external `dma-buf` fd zero-copy using `VK_EXT_external_memory_dma_buf` and
/// `VK_EXT_image_drm_format_modifier` (borrows `prime_fd` and dups with `O_CLOEXEC`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "mirrors the exact fields of nv_fg_dmabuf_t plus sequential Vulkan dma-buf import steps"
)]
pub(crate) fn import_dmabuf_image(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    has_drm_modifier: bool,
    prime_fd: i32,
    width: u32,
    height: u32,
    stride: u32,
    offset: u32,
    drm_format: u32,
    modifier: u64,
    usage: u32,
) -> Result<ImageRes, VkError> {
    let format = drm_to_vk_format(drm_format)?;
    let dup_fd = dup_fd_cloexec(prime_fd)?;
    let use_modifier = has_drm_modifier && modifier != vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_INVALID;

    let plane_layout = vk::VkSubresourceLayout {
        offset: u64::from(offset),
        size: 0,
        rowPitch: u64::from(stride),
        arrayPitch: 0,
        depthPitch: 0,
    };
    let ext_mem = vk::VkExternalMemoryImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        handleTypes: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mod_info = vk::VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: ptr::from_ref(&ext_mem).cast::<c_void>(),
        drmFormatModifier: modifier,
        drmFormatModifierPlaneCount: 1,
        pPlaneLayouts: &raw const plane_layout,
    };
    let (tiling, p_next) = if use_modifier {
        (
            vk::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            ptr::from_ref(&mod_info).cast::<c_void>(),
        )
    } else {
        (
            if modifier == vk::FRAMEGEN_SYS_DRM_FORMAT_MOD_LINEAR {
                vk::VK_IMAGE_TILING_LINEAR
            } else {
                vk::VK_IMAGE_TILING_OPTIMAL
            },
            ptr::from_ref(&ext_mem).cast::<c_void>(),
        )
    };

    let ici = vk::VkImageCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: p_next,
        flags: 0,
        imageType: vk::VK_IMAGE_TYPE_2D,
        format,
        extent: vk::VkExtent3D {
            width,
            height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: vk::VK_SAMPLE_COUNT_1_BIT,
        tiling,
        usage,
        sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: vk::VK_IMAGE_LAYOUT_UNDEFINED,
    };

    let mut image: vk::VkImage = vk_null();
    let create_img = fns.create_image.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `ici` and its chained `pNext` structs live for this call.
        unsafe { create_img(dev, &raw const ici, ptr::null(), &raw mut image) },
        "vkCreateImage(dmabuf)",
    )?;

    let mut req = zeroed_mem_req();
    let get_req = fns.get_image_memory_requirements.ok_or(VkError::NoDevice)?;
    // SAFETY: `image` is a live image on `dev`.
    unsafe { get_req(dev, image, &raw mut req) };

    let mut type_bits = req.memoryTypeBits;
    if let Some(get_fd_props) = fns.get_memory_fd_properties_khr {
        let mut fd_props = vk::VkMemoryFdPropertiesKHR {
            sType: vk::VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            memoryTypeBits: 0,
        };
        // SAFETY: `dup_fd` is a valid open dma-buf fd; `fd_props` is a valid out-struct.
        let r = unsafe {
            get_fd_props(
                dev,
                vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                std::os::fd::AsRawFd::as_raw_fd(&dup_fd),
                &raw mut fd_props,
            )
        };
        if r == vk::VK_SUCCESS && (type_bits & fd_props.memoryTypeBits) != 0 {
            type_bits &= fd_props.memoryTypeBits;
        }
    }

    let mem_idx = find_memory_type(
        mem_props,
        type_bits,
        vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )
    .or_else(|_| find_memory_type(mem_props, type_bits, 0))?;

    // Vulkan takes ownership of the imported fd ONLY when `vkAllocateMemory` returns VK_SUCCESS.
    let raw_fd = dup_fd.into_raw_fd();
    let dedicated = vk::VkMemoryDedicatedAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: ptr::null(),
        image,
        buffer: vk_null(),
    };
    let import_info = vk::VkImportMemoryFdInfoKHR {
        sType: vk::VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        pNext: ptr::from_ref(&dedicated).cast::<c_void>(),
        handleType: vk::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        fd: raw_fd,
    };
    let mai = vk::VkMemoryAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::from_ref(&import_info).cast::<c_void>(),
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };

    let mut memory: vk::VkDeviceMemory = vk_null();
    let alloc = fns.allocate_memory.ok_or(VkError::NoDevice)?;
    // SAFETY: `mai` and chained structs are valid; Vulkan consumes `raw_fd` iff VK_SUCCESS.
    let alloc_res = unsafe { alloc(dev, &raw const mai, ptr::null(), &raw mut memory) };
    if alloc_res != vk::VK_SUCCESS {
        // SAFETY: `vkAllocateMemory` failed, so we still own `raw_fd` and must close it.
        let _closed = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut tmp = ImageRes {
            image,
            memory: vk_null(),
            view: vk_null(),
            width,
            height,
            format,
            layers: 1,
        };
        tmp.destroy(dev, fns);
        return Err(VkError::VkCall {
            op: "vkAllocateMemory(dmabuf)",
            code: alloc_res,
        });
    }

    let bind = fns.bind_image_memory.ok_or(VkError::NoDevice)?;
    if let Err(e) = check_vk(
        // SAFETY: `image` and `memory` are valid and compatible.
        unsafe { bind(dev, image, memory, 0) },
        "vkBindImageMemory(dmabuf)",
    ) {
        let mut tmp = ImageRes {
            image,
            memory,
            view: vk_null(),
            width,
            height,
            format,
            layers: 1,
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    Ok(ImageRes {
        image,
        memory,
        view: vk_null(),
        width,
        height,
        format,
        layers: 1,
    })
}

/// Usage flags for direct zero-copy compute writes into an imported output ring dma-buf.
pub(crate) const DIRECT_OUTPUT_USAGE: u32 = vk::VK_IMAGE_USAGE_STORAGE_BIT
    | vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT
    | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
    | vk::VK_IMAGE_USAGE_SAMPLED_BIT;

/// Fallback transfer-only usage flags when the ICD rejects `STORAGE_BIT` on external dma-bufs.
pub(crate) const TRANSFER_ONLY_OUTPUT_USAGE: u32 =
    vk::VK_IMAGE_USAGE_TRANSFER_DST_BIT | vk::VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

/// Result of attempting direct `STORAGE_BIT` import with fallback to transfer-only import.
#[derive(Debug)]
pub(crate) struct OutputImport<T, E> {
    pub(crate) res: T,
    pub(crate) direct_storage: bool,
    pub(crate) fallback_err: Option<E>,
}

/// Try importing with [`DIRECT_OUTPUT_USAGE`] first when `allow_direct` is true; on failure,
/// fall back to [`TRANSFER_ONLY_OUTPUT_USAGE`] and preserve the direct-path error for logging.
pub(crate) fn try_direct_then_transfer<T, E>(
    allow_direct: bool,
    mut import_fn: impl FnMut(u32) -> Result<T, E>,
) -> Result<OutputImport<T, E>, E> {
    let mut fallback_err = None;
    if allow_direct {
        match import_fn(DIRECT_OUTPUT_USAGE) {
            Ok(res) => {
                return Ok(OutputImport {
                    res,
                    direct_storage: true,
                    fallback_err: None,
                });
            }
            Err(err) => {
                fallback_err = Some(err);
            }
        }
    }
    let res = import_fn(TRANSFER_ONLY_OUTPUT_USAGE)?;
    Ok(OutputImport {
        res,
        direct_storage: false,
        fallback_err,
    })
}

/// Import an output ring dma-buf slot: tries direct `STORAGE_BIT` + `VkImageView` for
/// `R8G8B8A8_UNORM` (required by the `rgba8` SGSR 1 / HUD storage shaders), falling back to
/// transfer-only import + private `OPTIMAL` staging image when the ICD rejects external storage.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors nv_fg_dmabuf_t fields plus Vulkan device handles"
)]
pub(crate) fn import_output_dmabuf(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    has_drm_modifier: bool,
    prime_fd: i32,
    width: u32,
    height: u32,
    stride: u32,
    offset: u32,
    drm_format: u32,
    modifier: u64,
) -> Result<OutputImport<ImageRes, VkError>, VkError> {
    let vk_fmt = drm_to_vk_format(drm_format)?;
    // SGSR 1 and HUD overlay compute shaders bind `layout(..., rgba8) image2D`, which matches
    // `VK_FORMAT_R8G8B8A8_UNORM` without channel swizzle; `B8G8R8A8_UNORM` routes via `out_stage`.
    let allow_direct = vk_fmt == vk::VK_FORMAT_R8G8B8A8_UNORM;
    try_direct_then_transfer(allow_direct, |usage| {
        let mut res = import_dmabuf_image(
            dev,
            fns,
            mem_props,
            has_drm_modifier,
            prime_fd,
            width,
            height,
            stride,
            offset,
            drm_format,
            modifier,
            usage,
        )?;
        if (usage & vk::VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
            match create_image_view(
                dev,
                fns,
                res.image,
                res.format,
                vk::VK_IMAGE_VIEW_TYPE_2D,
                0,
                1,
            ) {
                Ok(view) => res.view = view,
                Err(err) => {
                    res.destroy(dev, fns);
                    return Err(err);
                }
            }
        }
        Ok(res)
    })
}

/// Create a host-visible coherent Vulkan buffer and persistently map it.
pub(crate) fn create_host_buffer(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    size: u64,
    usage: u32,
) -> Result<BufferRes, VkError> {
    let bci = vk::VkBufferCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size,
        usage,
        sharingMode: vk::VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut buffer: vk::VkBuffer = vk_null();
    let create_buf = fns.create_buffer.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `bci` is valid and `buffer` is an out-pointer.
        unsafe { create_buf(dev, &raw const bci, ptr::null(), &raw mut buffer) },
        "vkCreateBuffer",
    )?;

    let mut req = zeroed_mem_req();
    let get_req = fns
        .get_buffer_memory_requirements
        .ok_or(VkError::NoDevice)?;
    // SAFETY: `buffer` is valid on `dev`.
    unsafe { get_req(dev, buffer, &raw mut req) };

    let props = vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let mem_idx = find_memory_type(mem_props, req.memoryTypeBits, props)?;
    let mai = vk::VkMemoryAllocateInfo {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: req.size,
        memoryTypeIndex: mem_idx,
    };
    let mut memory: vk::VkDeviceMemory = vk_null();
    let alloc = fns.allocate_memory.ok_or(VkError::NoDevice)?;
    if let Err(e) = check_vk(
        // SAFETY: `mai` is valid and `memory` is an out-pointer.
        unsafe { alloc(dev, &raw const mai, ptr::null(), &raw mut memory) },
        "vkAllocateMemory(buf)",
    ) {
        let mut tmp = BufferRes {
            buffer,
            memory: vk_null(),
            size,
            mapped: ptr::null_mut(),
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    let bind = fns.bind_buffer_memory.ok_or(VkError::NoDevice)?;
    if let Err(e) = check_vk(
        // SAFETY: `buffer` and `memory` are valid and compatible.
        unsafe { bind(dev, buffer, memory, 0) },
        "vkBindBufferMemory",
    ) {
        let mut tmp = BufferRes {
            buffer,
            memory,
            size,
            mapped: ptr::null_mut(),
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    let mut mapped: *mut c_void = ptr::null_mut();
    let map = fns.map_memory.ok_or(VkError::NoDevice)?;
    if let Err(e) = check_vk(
        // SAFETY: `memory` is host-visible and `size <= req.size`.
        unsafe { map(dev, memory, 0, size, 0, &raw mut mapped) },
        "vkMapMemory",
    ) {
        let mut tmp = BufferRes {
            buffer,
            memory,
            size,
            mapped: ptr::null_mut(),
        };
        tmp.destroy(dev, fns);
        return Err(e);
    }

    Ok(BufferRes {
        buffer,
        memory,
        size,
        mapped: mapped.cast::<u8>(),
    })
}

/// Create a compute pipeline from embedded SPIR-V words and a pipeline layout.
pub(crate) fn create_compute_pipeline(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    layout: vk::VkPipelineLayout,
    spirv_words: &[u32],
) -> Result<vk::VkPipeline, VkError> {
    let smci = vk::VkShaderModuleCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        codeSize: size_of_val(spirv_words),
        pCode: spirv_words.as_ptr(),
    };
    let mut module: vk::VkShaderModule = vk_null();
    let create_sm = fns.create_shader_module.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `spirv_words` is aligned 32-bit valid SPIR-V.
        unsafe { create_sm(dev, &raw const smci, ptr::null(), &raw mut module) },
        "vkCreateShaderModule",
    )?;

    let cpci = vk::VkComputePipelineCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        stage: vk::VkPipelineShaderStageCreateInfo {
            sType: vk::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: ptr::null(),
        },
        layout,
        basePipelineHandle: vk_null(),
        basePipelineIndex: -1,
    };
    let mut pipeline: vk::VkPipeline = vk_null();
    let create_pipe = fns.create_compute_pipelines.ok_or(VkError::NoDevice)?;
    // SAFETY: `cpci` references live `module` and `layout`.
    let res = unsafe {
        create_pipe(
            dev,
            vk_null(),
            1,
            &raw const cpci,
            ptr::null(),
            &raw mut pipeline,
        )
    };

    if let Some(destroy_sm) = fns.destroy_shader_module {
        // SAFETY: `module` is no longer needed once pipeline creation returns.
        unsafe { destroy_sm(dev, module, ptr::null()) };
    }
    check_vk(res, "vkCreateComputePipelines")?;
    Ok(pipeline)
}

/// Record an image layout transition barrier across all layers of an image.
#[expect(
    clippy::too_many_arguments,
    reason = "direct wrapper for VkImageMemoryBarrier parameters"
)]
pub(crate) fn cmd_image_barrier(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    image: vk::VkImage,
    old_layout: vk::VkImageLayout,
    new_layout: vk::VkImageLayout,
    src_access: u32,
    dst_access: u32,
    src_stage: u32,
    dst_stage: u32,
    layers: u32,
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
            layerCount: layers,
        },
    };
    if let Some(f) = fns.cmd_pipeline_barrier {
        // SAFETY: `cmd` is recording and `barrier` lives for the call.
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

/// Record a global compute-to-compute memory barrier (`SHADER_WRITE -> SHADER_READ | SHADER_WRITE`).
pub(crate) fn cmd_compute_barrier(fns: &DeviceFns, cmd: vk::VkCommandBuffer) {
    let barrier = vk::VkMemoryBarrier {
        sType: vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: vk::VK_ACCESS_SHADER_WRITE_BIT,
        dstAccessMask: vk::VK_ACCESS_SHADER_READ_BIT | vk::VK_ACCESS_SHADER_WRITE_BIT,
    };
    if let Some(f) = fns.cmd_pipeline_barrier {
        // SAFETY: `cmd` is recording and `barrier` lives for the call.
        unsafe {
            f(
                cmd,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &raw const barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }
}

/// Copy or blit a 2D image region between two images (handles format swizzle e.g. RGBA<->BGRA
/// and extent scaling cleanly via `vkCmdBlitImage`, or exact `vkCmdCopyImage` when identical).
#[expect(
    clippy::too_many_arguments,
    reason = "source/destination image, format, extent, and layer indices"
)]
pub(crate) fn cmd_copy_or_blit(
    fns: &DeviceFns,
    cmd: vk::VkCommandBuffer,
    src_img: vk::VkImage,
    src_fmt: vk::VkFormat,
    src_w: u32,
    src_h: u32,
    src_layer: u32,
    dst_img: vk::VkImage,
    dst_fmt: vk::VkFormat,
    dst_w: u32,
    dst_h: u32,
    dst_layer: u32,
) {
    if src_fmt == dst_fmt && src_w == dst_w && src_h == dst_h {
        let region = vk::VkImageCopy {
            srcSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: src_layer,
                layerCount: 1,
            },
            srcOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: dst_layer,
                layerCount: 1,
            },
            dstOffset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: vk::VkExtent3D {
                width: src_w,
                height: src_h,
                depth: 1,
            },
        };
        if let Some(f) = fns.cmd_copy_image {
            // SAFETY: both images are valid and in TRANSFER_SRC/TRANSFER_DST optimal layouts.
            unsafe {
                f(
                    cmd,
                    src_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                );
            }
        }
    } else {
        let sw = i32::try_from(src_w).unwrap_or(1);
        let sh = i32::try_from(src_h).unwrap_or(1);
        let dw = i32::try_from(dst_w).unwrap_or(1);
        let dh = i32::try_from(dst_h).unwrap_or(1);
        let region = vk::VkImageBlit {
            srcSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: src_layer,
                layerCount: 1,
            },
            srcOffsets: [
                vk::VkOffset3D { x: 0, y: 0, z: 0 },
                vk::VkOffset3D { x: sw, y: sh, z: 1 },
            ],
            dstSubresource: vk::VkImageSubresourceLayers {
                aspectMask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: dst_layer,
                layerCount: 1,
            },
            dstOffsets: [
                vk::VkOffset3D { x: 0, y: 0, z: 0 },
                vk::VkOffset3D { x: dw, y: dh, z: 1 },
            ],
        };
        if let Some(f) = fns.cmd_blit_image {
            // SAFETY: both images are valid and in TRANSFER_SRC/TRANSFER_DST optimal layouts.
            unsafe {
                f(
                    cmd,
                    src_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const region,
                    vk::VK_FILTER_LINEAR,
                );
            }
        }
    }
}

/// Create a binary `VkSemaphore` (optionally exportable as `SYNC_FD`).
pub(crate) fn create_semaphore(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    export_sync_fd: bool,
) -> Result<vk::VkSemaphore, VkError> {
    let export_info = vk::VkExportSemaphoreCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        pNext: ptr::null(),
        handleTypes: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    let sci = vk::VkSemaphoreCreateInfo {
        sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        pNext: if export_sync_fd {
            ptr::from_ref(&export_info).cast::<c_void>()
        } else {
            ptr::null()
        },
        flags: 0,
    };
    let mut sem: vk::VkSemaphore = vk_null();
    let create = fns.create_semaphore.ok_or(VkError::NoDevice)?;
    check_vk(
        // SAFETY: `sci` and optional `export_info` live for the call.
        unsafe { create(dev, &raw const sci, ptr::null(), &raw mut sem) },
        "vkCreateSemaphore",
    )?;
    Ok(sem)
}

/// Import a dup'd `SYNC_FD` temporarily into `sem` for a single queue wait.
pub(crate) fn import_sync_fd(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    sem: vk::VkSemaphore,
    borrowed_fd: i32,
) -> Result<bool, VkError> {
    let Some(import_fn) = fns.import_semaphore_fd_khr else {
        return Ok(false);
    };
    let dup = dup_fd_cloexec(borrowed_fd)?;
    let raw = dup.into_raw_fd();
    let info = vk::VkImportSemaphoreFdInfoKHR {
        sType: vk::VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
        pNext: ptr::null(),
        semaphore: sem,
        flags: vk::VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
        handleType: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        fd: raw,
    };
    // SAFETY: Vulkan takes ownership of `raw` iff `vkImportSemaphoreFdKHR` returns VK_SUCCESS.
    let res = unsafe { import_fn(dev, &raw const info) };
    if res != vk::VK_SUCCESS {
        // SAFETY: import failed, so we reclaim and close `raw`.
        let _closed = unsafe { OwnedFd::from_raw_fd(raw) };
        return Err(VkError::VkCall {
            op: "vkImportSemaphoreFdKHR",
            code: res,
        });
    }
    Ok(true)
}

/// Export a signaled `SYNC_FD` semaphore into an `OwnedFd` (caller closes or passes to C).
pub(crate) fn export_sync_fd(
    dev: vk::VkDevice,
    fns: &DeviceFns,
    sem: vk::VkSemaphore,
) -> Result<Option<OwnedFd>, VkError> {
    let Some(get_fd) = fns.get_semaphore_fd_khr else {
        return Ok(None);
    };
    let info = vk::VkSemaphoreGetFdInfoKHR {
        sType: vk::VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        pNext: ptr::null(),
        semaphore: sem,
        handleType: vk::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    let mut raw_fd: i32 = -1;
    check_vk(
        // SAFETY: `sem` was created with `SYNC_FD` export enabled and just signaled by `vkQueueSubmit`.
        unsafe { get_fd(dev, &raw const info, &raw mut raw_fd) },
        "vkGetSemaphoreFdKHR",
    )?;
    if raw_fd < 0 {
        return Ok(None);
    }
    // SAFETY: `raw_fd` is a newly exported sync_file fd owned by us; set FD_CLOEXEC per RUST.md §13.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let _rc: i32 = set_cloexec(raw_fd);
    Ok(Some(owned))
}

fn set_cloexec(fd: i32) -> i32 {
    // SAFETY: `F_SETFD` with `FD_CLOEXEC` is a standard POSIX fcntl call.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) }
}

/// Align `value` up to a non-zero power-of-two or arbitrary alignment.
pub(crate) const fn align_up(value: u32, alignment: u32) -> u32 {
    if alignment <= 1 {
        value
    } else {
        value.div_ceil(alignment) * alignment
    }
}

/// Copy raw bytes into a mapped host-visible buffer at `offset`.
///
/// # Safety
/// `buf.mapped` must be non-null and `offset + bytes.len() <= buf.size`, with no concurrent GPU write.
pub(crate) unsafe fn write_mapped(buf: &BufferRes, offset: usize, bytes: &[u8]) {
    debug_assert!(u64_from_usize(offset + bytes.len()) <= buf.size);
    // SAFETY: caller guarantees `offset <= buf.size` inside the mapped buffer.
    let dst = unsafe { buf.mapped.add(offset) };
    // SAFETY: caller guarantees `offset + bytes.len() <= buf.size` and no concurrent GPU write.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
    }
}

/// Read one `u8` from a host-visible mapped buffer at `offset` after the GPU fence completed.
///
/// # Safety
/// `buf.mapped` must be non-null, `offset < buf.size`, and the GPU transfer writing it must have finished.
pub(crate) unsafe fn read_mapped_u8(buf: &BufferRes, offset: usize) -> u8 {
    debug_assert!(u64_from_usize(offset) < buf.size);
    // SAFETY: caller guarantees `offset < buf.size` inside the mapped buffer.
    let src = unsafe { buf.mapped.add(offset) };
    // SAFETY: caller guarantees the GPU write completed (fence waited) and `src` is valid.
    unsafe { ptr::read_volatile(src) }
}

fn zeroed_mem_req() -> vk::VkMemoryRequirements {
    vk::VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_storage_import_succeeds_without_fallback() {
        let mut seen = Vec::new();
        let out = try_direct_then_transfer(true, |usage| -> Result<u32, VkError> {
            seen.push(usage);
            Ok(usage)
        })
        .expect("direct import succeeds");
        assert!(out.direct_storage);
        assert!(out.fallback_err.is_none());
        assert_eq!(out.res, DIRECT_OUTPUT_USAGE);
        assert_eq!(seen, vec![DIRECT_OUTPUT_USAGE]);
    }

    #[test]
    fn direct_storage_rejection_falls_back_to_transfer_only() {
        let mut seen = Vec::new();
        let out = try_direct_then_transfer(true, |usage| -> Result<u32, VkError> {
            seen.push(usage);
            if (usage & vk::VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
                return Err(VkError::VkCall {
                    op: "vkCreateImage(dmabuf)",
                    code: vk::VK_ERROR_FORMAT_NOT_SUPPORTED,
                });
            }
            Ok(usage)
        })
        .expect("fallback succeeds");
        assert!(!out.direct_storage);
        assert!(matches!(
            out.fallback_err,
            Some(VkError::VkCall {
                code: vk::VK_ERROR_FORMAT_NOT_SUPPORTED,
                ..
            })
        ));
        assert_eq!(out.res, TRANSFER_ONLY_OUTPUT_USAGE);
        assert_eq!(seen, vec![DIRECT_OUTPUT_USAGE, TRANSFER_ONLY_OUTPUT_USAGE]);
    }

    #[test]
    fn non_rgba8_skips_direct_storage_attempt() {
        let mut seen = Vec::new();
        let out = try_direct_then_transfer(false, |usage| -> Result<u32, VkError> {
            seen.push(usage);
            Ok(usage)
        })
        .expect("transfer-only succeeds");
        assert!(!out.direct_storage);
        assert!(out.fallback_err.is_none());
        assert_eq!(seen, vec![TRANSFER_ONLY_OUTPUT_USAGE]);
    }
}
