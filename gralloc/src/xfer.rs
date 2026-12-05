// SPDX-License-Identifier: MIT
//! CPU lock/unlock of block-linear buffers via a GPU copy through a persistently mapped linear
//! system-memory staging buffer.
//!
//! Locking order (RUST.md §8):
//!   1. `GbmBo::tiled` (`Mutex<Option<TiledCache>>`)
//!   2. `XFER` (`Mutex<XferState>`) — serializes the process-wide single command buffer, fence,
//!      and Vulkan queue submission/wait (Vulkan requires external synchronization on the queue,
//!      command buffer, and fence; holding `XFER` across the bounded `vkWaitForFences` is required
//!      because the command buffer and fence cannot be reused until the copy finishes or times out).
//!
//! Never creates Rust references (`&T`/`&mut T`) into the persistently mapped staging memory
//! (RUST.md §3): `stg_ptr` stays a raw `*mut c_void` handed to C callers only.

use std::{
    ffi::{c_int, c_void},
    ptr,
    sync::{Mutex, atomic::Ordering},
};

use gralloc_logic::{
    flags::{MapFlags, MapFlagsMask, should_write_back},
    format::{PixelFormat, vk_result_name},
    layout::{TiledStagingLayout, validate_tiled_bo_layout},
    memory::{select_import_memory_type, select_staging_memory_type},
};
use gralloc_sys::{
    EBUSY, EINVAL, EIO, ENODEV, GRALLOC_SYS_VK_QUEUE_FAMILY_EXTERNAL,
    GRALLOC_SYS_VK_QUEUE_FAMILY_IGNORED, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS, VK_TRUE, VK_WHOLE_SIZE, VkBuffer,
    VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkDeviceMemory, VkExtent3D, VkExternalMemoryImageCreateInfo, VkFence, VkFenceCreateInfo,
    VkImage, VkImageCreateInfo, VkImageDrmFormatModifierExplicitCreateInfoEXT,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImportMemoryFdInfoKHR, VkMappedMemoryRange, VkMemoryAllocateInfo,
    VkMemoryDedicatedAllocateInfo, VkMemoryFdPropertiesKHR, VkMemoryRequirements, VkOffset3D,
    VkSubmitInfo, VkSubresourceLayout,
};
use nv_rm_core::conv::usize_from_u32;

use crate::{
    GbmBo,
    diag::{log_err, log_trace},
    os::{const_c_int, dup_fd_cloexec, errno_desc},
    process::ProcessBound,
    vk::{
        VkContext, vk_get, vk_get_existing, vk_null_buffer, vk_null_fence, vk_null_image,
        vk_null_memory, vk_null_pool,
    },
};

/// Bounded wait for a staging transfer copy (10 s; anything longer indicates a GPU hang).
const COPY_TIMEOUT_NS: u64 = 10_000_000_000;

/// Transfer direction between the imported block-linear image and the linear staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyDir {
    /// Read tiled `VkImage` into linear staging `VkBuffer` on `map`.
    ToStaging,
    /// Write linear staging `VkBuffer` back into tiled `VkImage` on `unmap`.
    ToImage,
}

impl CopyDir {
    const fn label(self) -> &'static str {
        match self {
            Self::ToStaging => "read-back",
            Self::ToImage => "write-back",
        }
    }
}

/// Process-wide transfer command buffer and fence.
struct XferContext {
    bound: ProcessBound,
    _pool: VkCommandPool,
    cb: VkCommandBuffer,
    fence: VkFence,
}

// SAFETY: `XferContext` is only accessed while holding the `XFER` mutex.
unsafe impl Send for XferContext {}

enum XferState {
    Uninit,
    Ready(XferContext),
    Failed(String),
}

static XFER: Mutex<XferState> = Mutex::new(XferState::Uninit);

/// Per-`GbmBo` cached imported `VkImage` and persistently mapped linear staging `VkBuffer`.
#[derive(Debug)]
pub(crate) struct TiledCache {
    img: VkImage,
    img_mem: VkDeviceMemory,
    stg: VkBuffer,
    stg_mem: VkDeviceMemory,
    stg_ptr: *mut c_void,
    stg_size_bytes: u64,
    stg_size_usize: usize,
    stg_coherent: bool,
    pub(crate) locked: bool,
}

// SAFETY: `TiledCache` is guarded by `GbmBo::tiled` (`Mutex`) and only mutated under lock;
// `stg_ptr` is never dereferenced in Rust.
unsafe impl Send for TiledCache {}

impl TiledCache {
    fn empty() -> Self {
        Self {
            img: vk_null_image(),
            img_mem: vk_null_memory(),
            stg: vk_null_buffer(),
            stg_mem: vk_null_memory(),
            stg_ptr: ptr::null_mut(),
            stg_size_bytes: 0,
            stg_size_usize: 0,
            stg_coherent: false,
            locked: false,
        }
    }

    /// Destroy all Vulkan resources in exact teardown order: buffer -> unmap -> free staging ->
    /// image -> free imported image memory.
    pub(crate) fn release(&mut self, vk: &VkContext) {
        if self.stg != vk_null_buffer() {
            // SAFETY: `self.stg` was created on `vk.device` and is owned exclusively here.
            unsafe { (vk.destroy_buffer)(vk.device, self.stg, ptr::null()) };
            self.stg = vk_null_buffer();
        }
        // Unmap before FreeMemory so no CPU mapping outlives its backing allocation.
        if !self.stg_ptr.is_null() {
            // SAFETY: `self.stg_mem` is mapped and owned exclusively here.
            unsafe { (vk.unmap_memory)(vk.device, self.stg_mem) };
            self.stg_ptr = ptr::null_mut();
        }
        if self.stg_mem != vk_null_memory() {
            // SAFETY: `self.stg_mem` was allocated on `vk.device` and unmapped above.
            unsafe { (vk.free_memory)(vk.device, self.stg_mem, ptr::null()) };
            self.stg_mem = vk_null_memory();
        }
        if self.img != vk_null_image() {
            // SAFETY: `self.img` was created on `vk.device` and is owned exclusively here.
            unsafe { (vk.destroy_image)(vk.device, self.img, ptr::null()) };
            self.img = vk_null_image();
        }
        if self.img_mem != vk_null_memory() {
            // SAFETY: `self.img_mem` was imported on `vk.device`; freeing drops the dma-buf ref.
            unsafe { (vk.free_memory)(vk.device, self.img_mem, ptr::null()) };
            self.img_mem = vk_null_memory();
        }
        self.locked = false;
    }
}

/// Ensure the process-wide transfer context is initialized and valid in the current process.
fn ensure_xfer_ready(state: &mut XferState, vk: &VkContext) -> Result<(), ()> {
    match state {
        XferState::Ready(ctx) => {
            if ctx.bound.is_current() {
                return Ok(());
            }
            let pid = ctx.bound.creator_pid();
            let msg =
                format!("transfer context opened by pid {pid} cannot be used in a forked child");
            log_err!("CPU lock of a block-linear buffer: copy context unusable: {msg}");
            *state = XferState::Failed(msg);
            return Err(());
        }
        XferState::Failed(msg) => {
            log_err!("CPU lock of a block-linear buffer: copy context unusable: {msg}");
            return Err(());
        }
        XferState::Uninit => {}
    }

    let bound = match ProcessBound::new() {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("pthread_atfork registration failed: errno {e}");
            log_err!("CPU lock of a block-linear buffer: {msg}");
            *state = XferState::Failed(msg);
            return Err(());
        }
    };

    let pci = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: vk.qf,
    };
    let mut pool = vk_null_pool();
    // SAFETY: `pci` and `pool` are valid pointers for `vkCreateCommandPool`.
    let mut r =
        unsafe { (vk.create_command_pool)(vk.device, &raw const pci, ptr::null(), &raw mut pool) };

    let mut cb: VkCommandBuffer = ptr::null_mut();
    if r == VK_SUCCESS {
        let cai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        // SAFETY: `pool` was created above and `cb` points to one writable handle slot.
        r = unsafe { (vk.allocate_command_buffers)(vk.device, &raw const cai, &raw mut cb) };
    }

    let mut fence = vk_null_fence();
    if r == VK_SUCCESS {
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        // SAFETY: `fci` and `fence` are valid pointers for `vkCreateFence`.
        r = unsafe { (vk.create_fence)(vk.device, &raw const fci, ptr::null(), &raw mut fence) };
    }

    if r != VK_SUCCESS {
        let msg = format!(
            "creating the copy command pool/buffer/fence: {} ({r})",
            vk_result_name(r)
        );
        log_err!("CPU lock of a block-linear buffer: {msg}");
        *state = XferState::Failed(msg);
        return Err(());
    }

    *state = XferState::Ready(XferContext {
        bound,
        _pool: pool,
        cb,
        fence,
    });
    Ok(())
}

/// Create the explicit-modifier `VkImage` handle for `bo` into `cache`.
fn create_imported_image_handle(
    vk: &VkContext,
    bo: &GbmBo,
    format: PixelFormat,
    cache: &mut TiledCache,
) -> Result<(), ()> {
    let bo_ptr = ptr::from_ref(bo);
    let plane = VkSubresourceLayout {
        offset: 0,
        size: 0,
        rowPitch: u64::from(bo.stride),
        arrayPitch: 0,
        depthPitch: 0,
    };
    let exp = VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: ptr::null(),
        drmFormatModifier: bo.modifier,
        drmFormatModifierPlaneCount: 1,
        pPlaneLayouts: &raw const plane,
    };
    let emi = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: (&raw const exp).cast::<c_void>(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: (&raw const emi).cast::<c_void>(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: format.vk_format(),
        extent: VkExtent3D {
            width: bo.width,
            height: bo.height,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        usage: VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };

    let mut img = vk_null_image();
    // SAFETY: `ici` and its `pNext` chain are live for `vkCreateImage`.
    let r = unsafe { (vk.create_image)(vk.device, &raw const ici, ptr::null(), &raw mut img) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p} {}x{} {} modifier 0x{:016x} stride {}: importing the dma-buf as an image: vkCreateImage: {} ({r})",
            bo.width,
            bo.height,
            format.name(),
            bo.modifier,
            bo.stride,
            vk_result_name(r)
        );
        return Err(());
    }
    cache.img = img;
    Ok(())
}

/// Import the dma-buf as an explicit-modifier `VkImage` into `cache`.
fn import_tiled_image(
    vk: &VkContext,
    bo: &GbmBo,
    format: PixelFormat,
    cache: &mut TiledCache,
) -> Result<(), ()> {
    create_imported_image_handle(vk, bo, format, cache)?;
    let bo_ptr = ptr::from_ref(bo);

    // SAFETY: `VkMemoryRequirements` is plain C data.
    let mut req: VkMemoryRequirements = unsafe { std::mem::zeroed() };
    // SAFETY: `cache.img` is a valid `VkImage` on `vk.device`.
    unsafe { (vk.get_image_mem_reqs)(vk.device, cache.img, &raw mut req) };

    let mut fdp = VkMemoryFdPropertiesKHR {
        sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
        pNext: ptr::null_mut(),
        memoryTypeBits: 0,
    };
    // SAFETY: `bo.fd` is a valid open dma-buf descriptor.
    let r = unsafe {
        (vk.get_memory_fd_props)(
            vk.device,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            bo.fd.as_raw(),
            &raw mut fdp,
        )
    };
    let mem_type = if r == VK_SUCCESS {
        select_import_memory_type(
            vk.mem_type_count_u32(),
            req.memoryTypeBits,
            fdp.memoryTypeBits,
        )
    } else {
        None
    };
    let Some(mem_type) = mem_type.filter(|_| req.size <= bo.size) else {
        log_err!(
            "lock bo {bo_ptr:p}: dma-buf import: vkGetMemoryFdPropertiesKHR {} ({r}), image types 0x{:x}, fd types 0x{:x}, image needs {} bytes, dma-buf has {}",
            vk_result_name(r),
            req.memoryTypeBits,
            fdp.memoryTypeBits,
            req.size,
            bo.size
        );
        return Err(());
    };

    let dupfd = match dup_fd_cloexec(bo.fd.as_raw()) {
        Ok(fd) => fd,
        Err(e) => {
            log_err!(
                "lock bo {bo_ptr:p}: dup(fd {}): {}",
                bo.fd.as_raw(),
                errno_desc(e)
            );
            return Err(());
        }
    };

    let imp = VkImportMemoryFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        pNext: ptr::null(),
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        fd: dupfd.as_raw(),
    };
    let ded = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: (&raw const imp).cast::<c_void>(),
        image: cache.img,
        buffer: vk_null_buffer(),
    };
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const ded).cast::<c_void>(),
        allocationSize: req.size,
        memoryTypeIndex: mem_type,
    };
    let mut img_mem = vk_null_memory();
    // SAFETY: `mai` chains `ded` -> `imp` with valid `dupfd`; Vulkan takes fd ownership only on VK_SUCCESS.
    let r =
        unsafe { (vk.allocate_memory)(vk.device, &raw const mai, ptr::null(), &raw mut img_mem) };
    if r != VK_SUCCESS {
        drop(dupfd);
        log_err!(
            "lock bo {bo_ptr:p}: dma-buf import: vkAllocateMemory: {} ({r})",
            vk_result_name(r)
        );
        return Err(());
    }
    // Vulkan took ownership of `dupfd` on success.
    let _: c_int = dupfd.into_raw();
    cache.img_mem = img_mem;

    // SAFETY: `cache.img` and `cache.img_mem` are valid, compatible handles on `vk.device`.
    let r = unsafe { (vk.bind_image_memory)(vk.device, cache.img, cache.img_mem, 0) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: vkBindImageMemory: {} ({r})",
            vk_result_name(r)
        );
        return Err(());
    }
    Ok(())
}

/// Allocate and persistently map the cached linear staging `VkBuffer` into `cache`.
fn create_staging_buffer(
    vk: &VkContext,
    bo: &GbmBo,
    format: PixelFormat,
    stg_layout: TiledStagingLayout,
    cache: &mut TiledCache,
) -> Result<(), ()> {
    let bo_ptr = ptr::from_ref(bo);
    cache.stg_size_bytes = stg_layout.staging_size_bytes;
    cache.stg_size_usize = stg_layout.staging_size_usize;
    let bci = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        size: cache.stg_size_bytes,
        usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
    };
    let mut stg = vk_null_buffer();
    // SAFETY: `bci` and `stg` are valid pointers for `vkCreateBuffer`.
    let r = unsafe { (vk.create_buffer)(vk.device, &raw const bci, ptr::null(), &raw mut stg) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: staging vkCreateBuffer({}): {} ({r})",
            cache.stg_size_bytes,
            vk_result_name(r)
        );
        return Err(());
    }
    cache.stg = stg;

    // SAFETY: `VkMemoryRequirements` is plain C data.
    let mut breq: VkMemoryRequirements = unsafe { std::mem::zeroed() };
    // SAFETY: `cache.stg` is a valid `VkBuffer` on `vk.device`.
    unsafe { (vk.get_buffer_mem_reqs)(vk.device, cache.stg, &raw mut breq) };

    let stg_sel = match select_staging_memory_type(vk.mem_type_flags(), breq.memoryTypeBits) {
        Ok(s) => s,
        Err(err) => {
            log_err!("lock bo {bo_ptr:p}: {err}");
            return Err(());
        }
    };
    cache.stg_coherent = stg_sel.coherent;

    let smai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: ptr::null(),
        allocationSize: breq.size,
        memoryTypeIndex: stg_sel.index,
    };
    let mut stg_mem = vk_null_memory();
    // SAFETY: `smai` and `stg_mem` are valid pointers for `vkAllocateMemory`.
    let r =
        unsafe { (vk.allocate_memory)(vk.device, &raw const smai, ptr::null(), &raw mut stg_mem) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: staging vkAllocateMemory({} bytes, type {}): {} ({r})",
            breq.size,
            stg_sel.index,
            vk_result_name(r)
        );
        return Err(());
    }
    cache.stg_mem = stg_mem;

    // SAFETY: `cache.stg` and `cache.stg_mem` are valid, compatible handles on `vk.device`.
    let mut r = unsafe { (vk.bind_buffer_memory)(vk.device, cache.stg, cache.stg_mem, 0) };
    let mut stg_ptr: *mut c_void = ptr::null_mut();
    if r == VK_SUCCESS {
        // SAFETY: `cache.stg_mem` is HOST_VISIBLE and not yet mapped.
        r = unsafe {
            (vk.map_memory)(
                vk.device,
                cache.stg_mem,
                0,
                VK_WHOLE_SIZE,
                0,
                &raw mut stg_ptr,
            )
        };
    }
    if r != VK_SUCCESS || stg_ptr.is_null() {
        log_err!(
            "lock bo {bo_ptr:p}: staging bind/map: {} ({r})",
            vk_result_name(r)
        );
        return Err(());
    }
    cache.stg_ptr = stg_ptr;

    log_trace!(
        "lock bo {bo_ptr:p}: block-linear {}x{} {} modifier 0x{:016x} imported; staging {} bytes, pitch {}, memtype {} (0x{:x})",
        bo.width,
        bo.height,
        format.name(),
        bo.modifier,
        cache.stg_size_bytes,
        bo.stride,
        stg_sel.index,
        vk.mem_type_flags()
            .get(usize_from_u32(stg_sel.index))
            .copied()
            .unwrap_or(0)
    );
    Ok(())
}

/// Import the dma-buf as an explicit-modifier `VkImage` and allocate a persistently mapped
/// cached linear staging `VkBuffer`.
fn setup_tiled_cache(
    vk: &VkContext,
    bo: &GbmBo,
    format: PixelFormat,
    stg_layout: TiledStagingLayout,
) -> Result<TiledCache, ()> {
    let mut cache = TiledCache::empty();
    if import_tiled_image(vk, bo, format, &mut cache).is_err()
        || create_staging_buffer(vk, bo, format, stg_layout, &mut cache).is_err()
    {
        cache.release(vk);
        return Err(());
    }
    Ok(cache)
}

#[derive(Clone, Copy)]
enum BarrierPhase {
    Acquire,
    Release,
}

/// Emit an external queue-family ownership acquire or release barrier on `image`.
fn cmd_external_image_barrier(
    vk: &VkContext,
    cb: VkCommandBuffer,
    image: VkImage,
    dir: CopyDir,
    phase: BarrierPhase,
) {
    let (lay, acc) = match dir {
        CopyDir::ToStaging => (
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_READ_BIT,
        ),
        CopyDir::ToImage => (
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT,
        ),
    };
    let (old_layout, new_layout, src_access, dst_access, src_qf, dst_qf, src_stage, dst_stage) =
        match phase {
            BarrierPhase::Acquire => (
                VK_IMAGE_LAYOUT_GENERAL,
                lay,
                0,
                acc,
                GRALLOC_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                vk.qf,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
            ),
            BarrierPhase::Release => (
                lay,
                VK_IMAGE_LAYOUT_GENERAL,
                acc,
                0,
                vk.qf,
                GRALLOC_SYS_VK_QUEUE_FAMILY_EXTERNAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            ),
        };
    let ib = VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: src_qf,
        dstQueueFamilyIndex: dst_qf,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    // SAFETY: `cb` is recording and `ib` points to one valid image barrier.
    unsafe {
        (vk.cmd_pipeline_barrier)(
            cb,
            src_stage,
            dst_stage,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &raw const ib,
        );
    }
}

/// Record barriers and the buffer<->image copy into `cb`.
fn record_tiled_copy(
    vk: &VkContext,
    cb: VkCommandBuffer,
    bo: &GbmBo,
    cache: &TiledCache,
    buffer_row_length: u32,
    dir: CopyDir,
) -> bool {
    let bo_ptr = ptr::from_ref(bo);
    // SAFETY: `XFER` serializes all uses of `cb`, and the previous submit waited on `fence`.
    let mut r = unsafe { (vk.reset_command_buffer)(cb, 0) };
    if r == VK_SUCCESS {
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `cb` was reset and `bi` is valid.
        r = unsafe { (vk.begin_command_buffer)(cb, &raw const bi) };
    }
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: recording the copy: {} ({r})",
            vk_result_name(r)
        );
        return false;
    }

    cmd_external_image_barrier(vk, cb, cache.img, dir, BarrierPhase::Acquire);

    let copy = VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: buffer_row_length,
        bufferImageHeight: bo.height,
        imageSubresource: VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        imageExtent: VkExtent3D {
            width: bo.width,
            height: bo.height,
            depth: 1,
        },
    };
    match dir {
        CopyDir::ToStaging => {
            // SAFETY: `cb` is recording; `cache.img` and `cache.stg` are valid and sized for `copy`.
            unsafe {
                (vk.cmd_copy_image_to_buffer)(
                    cb,
                    cache.img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    cache.stg,
                    1,
                    &raw const copy,
                );
            }
        }
        CopyDir::ToImage => {
            // SAFETY: `cb` is recording; `cache.stg` and `cache.img` are valid and sized for `copy`.
            unsafe {
                (vk.cmd_copy_buffer_to_image)(
                    cb,
                    cache.stg,
                    cache.img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const copy,
                );
            }
        }
    }

    cmd_external_image_barrier(vk, cb, cache.img, dir, BarrierPhase::Release);

    if matches!(dir, CopyDir::ToStaging) {
        let bb = VkBufferMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_HOST_READ_BIT,
            srcQueueFamilyIndex: GRALLOC_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: GRALLOC_SYS_VK_QUEUE_FAMILY_IGNORED,
            buffer: cache.stg,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        // SAFETY: `cb` is recording and `bb` is valid.
        unsafe {
            (vk.cmd_pipeline_barrier)(
                cb,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &raw const bb,
                0,
                ptr::null(),
            );
        }
    }

    // SAFETY: `cb` is in the recording state.
    let r = unsafe { (vk.end_command_buffer)(cb) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: submitting the {} copy: {} ({r})",
            dir.label(),
            vk_result_name(r)
        );
        return false;
    }
    true
}

/// Record, submit, and synchronously wait for one copy between the tiled image and staging buffer.
fn run_tiled_copy(
    vk: &VkContext,
    xfer_state: &mut XferState,
    bo: &GbmBo,
    cache: &TiledCache,
    buffer_row_length: u32,
    dir: CopyDir,
) -> bool {
    let bo_ptr = ptr::from_ref(bo);
    let (cb, fence) = match xfer_state {
        XferState::Ready(ctx) => (ctx.cb, ctx.fence),
        XferState::Uninit | XferState::Failed(_) => return false,
    };

    if !record_tiled_copy(vk, cb, bo, cache, buffer_row_length, dir) {
        return false;
    }

    let si = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: ptr::null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: ptr::null(),
        pWaitDstStageMask: ptr::null(),
        commandBufferCount: 1,
        pCommandBuffers: &raw const cb,
        signalSemaphoreCount: 0,
        pSignalSemaphores: ptr::null(),
    };
    // SAFETY: `XFER` serializes queue access; `si` and `fence` are valid and unsignaled.
    let r = unsafe { (vk.queue_submit)(vk.queue, 1, &raw const si, fence) };
    if r != VK_SUCCESS {
        log_err!(
            "lock bo {bo_ptr:p}: submitting the {} copy: {} ({r})",
            dir.label(),
            vk_result_name(r)
        );
        return false;
    }

    // Bounded wait: a timed-out or failed wait permanently poisons the copy context so the
    // still-in-flight command buffer is never reused.
    // SAFETY: `fence` is valid and signaled by the submit above.
    let r =
        unsafe { (vk.wait_for_fences)(vk.device, 1, &raw const fence, VK_TRUE, COPY_TIMEOUT_NS) };
    if r != VK_SUCCESS {
        let msg = format!(
            "the {} copy of bo {bo_ptr:p} ({}x{}) did not complete: vkWaitForFences {} ({r}); GPU hang or device loss",
            dir.label(),
            bo.width,
            bo.height,
            vk_result_name(r)
        );
        log_err!("{msg}");
        *xfer_state = XferState::Failed(msg);
        return false;
    }

    // SAFETY: `fence` completed above and is synchronized under `XFER`.
    let r = unsafe { (vk.reset_fences)(vk.device, 1, &raw const fence) };
    if r != VK_SUCCESS {
        let msg = format!("vkResetFences: {} ({r})", vk_result_name(r));
        log_err!("{msg}");
        *xfer_state = XferState::Failed(msg);
        return false;
    }
    true
}

/// Map a block-linear buffer for CPU access by copying it into its cached linear staging buffer.
pub(crate) fn map_tiled(bo: &GbmBo, flags: MapFlags) -> Result<(*mut c_void, usize), c_int> {
    let bo_ptr = ptr::from_ref(bo);
    let Ok(format) = PixelFormat::try_from(bo.drm_format) else {
        log_err!(
            "lock bo {bo_ptr:p} {}x{} fmt 0x{:08x} modifier 0x{:016x} stride {}: not a mappable block-linear buffer of this backend (format not whitelisted): EINVAL",
            bo.width,
            bo.height,
            bo.drm_format,
            bo.modifier,
            bo.stride
        );
        return Err(const_c_int(EINVAL));
    };
    let stg_layout = match validate_tiled_bo_layout(bo.width, bo.height, bo.stride, format) {
        Ok(l) => l,
        Err(err) => {
            log_err!(
                "lock bo {bo_ptr:p} {}x{} fmt 0x{:08x} modifier 0x{:016x} stride {}: {err}: EINVAL",
                bo.width,
                bo.height,
                bo.drm_format,
                bo.modifier,
                bo.stride
            );
            return Err(const_c_int(EINVAL));
        }
    };

    let Ok(vk) = vk_get(bo.rdev) else {
        log_err!(
            "lock bo {bo_ptr:p} (block-linear): needs the NVIDIA Vulkan ICD in this process for the staging copy and it is unavailable (above): ENODEV"
        );
        return Err(const_c_int(ENODEV));
    };

    let Ok(mut bo_tiled) = bo.tiled.lock() else {
        log_err!("lock bo {bo_ptr:p}: tiled state mutex poisoned: EIO");
        return Err(const_c_int(EIO));
    };
    if bo_tiled.as_ref().is_some_and(|c| c.locked) {
        log_err!(
            "lock bo {bo_ptr:p}: already CPU-locked in this process (map without unmap): EBUSY"
        );
        return Err(const_c_int(EBUSY));
    }

    let Ok(mut xfer_state) = XFER.lock() else {
        log_err!("lock bo {bo_ptr:p}: transfer mutex poisoned: EIO");
        return Err(const_c_int(EIO));
    };
    if ensure_xfer_ready(&mut xfer_state, vk).is_err() {
        return Err(const_c_int(EIO));
    }

    if bo_tiled.is_none() {
        let Ok(cache) = setup_tiled_cache(vk, bo, format, stg_layout) else {
            return Err(const_c_int(EIO));
        };
        *bo_tiled = Some(cache);
        // Release pairs with Acquire in `free` when checking whether Vulkan teardown is needed.
        bo.has_tiled.store(true, Ordering::Release);
    }

    let Some(cache) = bo_tiled.as_mut() else {
        return Err(const_c_int(EIO));
    };
    if !run_tiled_copy(
        vk,
        &mut xfer_state,
        bo,
        cache,
        stg_layout.buffer_row_length,
        CopyDir::ToStaging,
    ) {
        return Err(const_c_int(EIO));
    }

    if !cache.stg_coherent {
        let mr = VkMappedMemoryRange {
            sType: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            pNext: ptr::null(),
            memory: cache.stg_mem,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        // SAFETY: `cache.stg_mem` is mapped and owned by `cache`.
        let r = unsafe { (vk.invalidate_mapped_ranges)(vk.device, 1, &raw const mr) };
        if r != VK_SUCCESS {
            log_err!(
                "lock bo {bo_ptr:p}: vkInvalidateMappedMemoryRanges: {} ({r})",
                vk_result_name(r)
            );
            return Err(const_c_int(EIO));
        }
    }

    cache.locked = true;
    let ptr = cache.stg_ptr;
    let size = cache.stg_size_usize;
    log_trace!(
        "map bo {bo_ptr:p} (block-linear, {}{}) -> staging {ptr:p} ({size} bytes, pitch {})",
        if flags.has_read() { "R" } else { "" },
        if flags.has_write() { "W" } else { "" },
        bo.stride
    );
    Ok((ptr, size))
}

/// Unmap a block-linear staging copy, writing back to the tiled `VkImage` only if the mapping
/// had `WRITE` access (at `map` or widened before `unmap`).
pub(crate) fn unmap_tiled(
    bo: &GbmBo,
    map_addr: *mut c_void,
    map_flags: MapFlags,
    unmap_flags: MapFlagsMask,
) {
    let bo_ptr = ptr::from_ref(bo);
    let write = should_write_back(map_flags, unmap_flags);

    let Ok(mut bo_tiled) = bo.tiled.lock() else {
        log_err!("unlock bo {bo_ptr:p}: tiled state mutex poisoned");
        return;
    };

    if !write {
        let was_locked = bo_tiled.as_mut().is_some_and(|c| {
            let prev = c.locked;
            c.locked = false;
            prev
        });
        if !was_locked {
            log_err!(
                "unlock bo {bo_ptr:p} {}x{} (block-linear, read-only): it was not locked",
                bo.width,
                bo.height
            );
        }
        log_trace!(
            "unmap bo {bo_ptr:p} (block-linear, read-only, staging {map_addr:p}): no write-back"
        );
        return;
    }

    let Some(vk) = vk_get_existing() else {
        if let Some(c) = bo_tiled.as_mut() {
            c.locked = false;
        }
        log_err!(
            "unlock bo {bo_ptr:p} {}x{} (block-linear): the CPU's changes were NOT written back to the buffer (device unavailable or forked child)",
            bo.width,
            bo.height
        );
        return;
    };

    let Ok(mut xfer_state) = XFER.lock() else {
        if let Some(c) = bo_tiled.as_mut() {
            c.locked = false;
        }
        log_err!(
            "unlock bo {bo_ptr:p} {}x{} (block-linear): transfer mutex poisoned",
            bo.width,
            bo.height
        );
        return;
    };

    let format = PixelFormat::try_from(bo.drm_format).ok();
    let mut ok = bo_tiled.as_ref().is_some_and(|c| c.locked)
        && format.is_some()
        && matches!(*xfer_state, XferState::Ready(_));

    if ok && let (Some(cache), Some(fmt)) = (bo_tiled.as_ref(), format) {
        if !cache.stg_coherent {
            let mr = VkMappedMemoryRange {
                sType: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                pNext: ptr::null(),
                memory: cache.stg_mem,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            // SAFETY: `cache.stg_mem` is mapped and owned by `cache`.
            let r = unsafe { (vk.flush_mapped_ranges)(vk.device, 1, &raw const mr) };
            if r != VK_SUCCESS {
                log_err!(
                    "unlock bo {bo_ptr:p}: vkFlushMappedMemoryRanges: {} ({r})",
                    vk_result_name(r)
                );
                ok = false;
            }
        }
        if ok {
            let row_len = bo.stride / fmt.bpp();
            ok = run_tiled_copy(vk, &mut xfer_state, bo, cache, row_len, CopyDir::ToImage);
        }
    }

    let was_locked = bo_tiled.as_ref().is_some_and(|c| c.locked);
    if !ok {
        let reason = if !was_locked {
            "it was not locked"
        } else if let XferState::Failed(ref err) = *xfer_state {
            err.as_str()
        } else {
            "see above"
        };
        log_err!(
            "unlock bo {bo_ptr:p} {}x{} (block-linear): the CPU's changes were NOT written back to the buffer ({reason})",
            bo.width,
            bo.height
        );
    }
    if let Some(cache) = bo_tiled.as_mut() {
        cache.locked = false;
    }
    log_trace!(
        "unmap bo {bo_ptr:p} (block-linear, staging {map_addr:p}){}",
        if ok { ", written back" } else { "" }
    );
}

/// Release any cached Vulkan import/staging resources on a `GbmBo` being destroyed.
pub(crate) fn release_bo_tiled(bo: &mut GbmBo) {
    // Acquire pairs with Release in `map_tiled` after populating `bo.tiled`.
    if !bo.has_tiled.load(Ordering::Acquire) {
        return;
    }
    let bo_ptr = ptr::from_ref(bo);
    let Ok(Some(mut cache)) = bo.tiled.get_mut().map(Option::take) else {
        return;
    };
    if cache.locked {
        log_err!(
            "free bo {bo_ptr:p}: still CPU-locked (unmap never called); releasing the staging copy anyway, the CPU writes since the lock are lost"
        );
    }
    let Some(vk) = vk_get_existing() else {
        return;
    };
    if let Ok(_xfer_guard) = XFER.lock() {
        cache.release(vk);
    }
}
