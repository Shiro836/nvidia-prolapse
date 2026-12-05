// SPDX-License-Identifier: MIT
//! `VK_ANDROID_external_memory_android_hardware_buffer` (spec version 5) and swapchain-bound
//! (`VkImageSwapchainCreateInfoKHR`) deferred wrapper images over dma-buf + explicit DRM format
//! modifiers.
//!
//! Wrapper images and AHB-backed memory objects live in process-wide `RwLock<HashMap>` tables
//! with an atomic `WRAPPER_COUNT` fast path so hot image translators skip all map lookups when no
//! wrapper exists.

use std::{
    collections::HashMap,
    ffi::{CString, c_char, c_void},
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use hal_logic::{
    ahb::{
        CROS_MD_DATASPACE_OFFSET, ImageFormatPropsAccumulator, ahb_format_to_vk,
        dataspace_to_ycbcr, external_format_ok, fourcc_to_vk, is_yuv_vk_format,
        validate_yuv_plane_bounds, validate_yuv_plane_requirements, vk_to_ahb_format,
        vk_to_ahb_usage, ycbcr_identity, yuv_fourcc_to_vk,
    },
    anb::{anb_format_known, fourcc_to_string},
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan and Android hardware-buffer C constants/structs imported from hal-sys"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::{u64_from_usize, usize_from_u32};

use crate::{
    anb::{anb_import, cros_handle, modifier_usage_ok},
    astc,
    chain::{ChainStorage, chain_find, chain_replace},
    diag::{guard_vk, guard_void, log_err, log_trace, log_warn, tracing_enabled, vkr},
    gputime,
    nd::{nd_is_null, nd_null, nd_to_u64, u64_to_nd},
    os::{
        const_c_int, dup_fd_cloexec, errno_desc, fstat_dev_ino, lseek_dmabuf_size, mmap_read_i32,
    },
    state::{DeviceState, InstanceState, device_get, physdev_instance},
};

#[cfg(target_os = "android")]
use crate::os::DynLibrary;
#[cfg(not(target_os = "android"))]
use crate::os::dlsym_default_data;

// ---- AHardwareBuffer entry points ----

struct AhbRuntime {
    available: bool,
    fns: nvhal_ahb_fns,
    why: String,
}

// SAFETY: `nvhal_ahb_fns` contains plain C function pointers safe across threads.
unsafe impl Send for AhbRuntime {}

static AHB_RT: LazyLock<Mutex<AhbRuntime>> = LazyLock::new(|| {
    Mutex::new(AhbRuntime {
        available: false,
        fns: nvhal_ahb_fns {
            describe: None,
            get_native_handle: None,
            acquire: None,
            release: None,
            allocate: None,
        },
        why: String::from("not loaded"),
    })
});

static AHB_AVAILABLE: AtomicBool = AtomicBool::new(false);

/// True once the `AHardwareBuffer_*` entry points have been resolved.
#[inline]
pub(crate) fn is_available() -> bool {
    AHB_AVAILABLE.load(Ordering::Acquire)
}

fn ahb_fns() -> nvhal_ahb_fns {
    AHB_RT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .fns
}

/// Resolve `AHardwareBuffer_*` entry points (from `libnativewindow.so` on Android, or the test
/// table `nvhal_test_ahb_fns` on host). Called from `hal_open`.
pub(crate) fn load() {
    if is_available() {
        return;
    }
    let mut rt = AHB_RT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if rt.available {
        return;
    }
    #[cfg(target_os = "android")]
    {
        let dl = match DynLibrary::open(c"libnativewindow.so") {
            Ok(d) => d,
            Err(e) => {
                rt.why =
                    format!("dlopen(libnativewindow.so) in the HAL's linker namespace failed: {e}");
                return;
            }
        };
        // SAFETY: each symbol name matches the exact LLNDK `AHardwareBuffer_*` prototype in `nvhal_ahb.h`.
        let describe = unsafe { dl.resolve_fn(c"AHardwareBuffer_describe") };
        // SAFETY: see above.
        let get_native_handle = unsafe { dl.resolve_fn(c"AHardwareBuffer_getNativeHandle") };
        // SAFETY: see above.
        let acquire = unsafe { dl.resolve_fn(c"AHardwareBuffer_acquire") };
        // SAFETY: see above.
        let release = unsafe { dl.resolve_fn(c"AHardwareBuffer_release") };
        // SAFETY: see above.
        let allocate = unsafe { dl.resolve_fn(c"AHardwareBuffer_allocate") };
        let missing = if describe.is_none() {
            Some("AHardwareBuffer_describe")
        } else if get_native_handle.is_none() {
            Some("AHardwareBuffer_getNativeHandle")
        } else if acquire.is_none() {
            Some("AHardwareBuffer_acquire")
        } else if release.is_none() {
            Some("AHardwareBuffer_release")
        } else if allocate.is_none() {
            Some("AHardwareBuffer_allocate")
        } else {
            None
        };
        if let Some(name) = missing {
            rt.why =
                format!("libnativewindow.so has no {name} (LLNDK symbol expected since API 26)");
            return;
        }
        rt.fns = nvhal_ahb_fns {
            describe,
            get_native_handle,
            acquire,
            release,
            allocate,
        };
    }
    #[cfg(not(target_os = "android"))]
    {
        let sym = dlsym_default_data(c"nvhal_test_ahb_fns");
        if sym.is_null() {
            rt.why = String::from(
                "host build: the process exports no complete `struct nvhal_ahb_fns \
                 nvhal_test_ahb_fns` (only test/ahb-roundtrip provides one)",
            );
            return;
        }
        // SAFETY: the host test binary exports `struct nvhal_ahb_fns nvhal_test_ahb_fns` with this exact ABI.
        let tbl = unsafe { *sym.cast::<nvhal_ahb_fns>() };
        if tbl.describe.is_none()
            || tbl.get_native_handle.is_none()
            || tbl.acquire.is_none()
            || tbl.release.is_none()
            || tbl.allocate.is_none()
        {
            rt.why = String::from(
                "host build: the process exports no complete `struct nvhal_ahb_fns \
                 nvhal_test_ahb_fns` (only test/ahb-roundtrip provides one)",
            );
            return;
        }
        rt.fns = tbl;
    }
    rt.available = true;
    AHB_AVAILABLE.store(true, Ordering::Release);
    log_trace!(
        "AHardwareBuffer entry points loaded; VK_ANDROID_external_memory_android_hardware_buffer \
         offered"
    );
}

/// Report once per process why AHB is not offered.
pub(crate) fn report_unavailable() {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let why = AHB_RT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .why
        .clone();
    #[cfg(target_os = "android")]
    log_err!(
        "VK_ANDROID_external_memory_android_hardware_buffer is not offered: {why}. ANGLE then \
         cannot import GraphicBuffers (EGL_NATIVE_BUFFER_ANDROID) and HWUI's Vulkan renderer \
         cannot wrap window buffers. Remedy: libnativewindow.so (LLNDK) must be reachable from \
         the sphal namespace (reported once per process)"
    );
    #[cfg(not(target_os = "android"))]
    log_trace!("VK_ANDROID_external_memory_android_hardware_buffer not offered: {why}");
}

// ---- Buffer description ----

struct GBuf<'a> {
    desc: AHardwareBuffer_Desc,
    g: &'a cros_gralloc_handle,
    fd: std::ffi::c_int,
    size: u64,
    format: VkFormat,
    blob: bool,
    yuv: bool,
    planes: u32,
    strides: [u32; 2],
    offsets: [u32; 2],
    fcc: String,
}

impl GBuf<'_> {
    fn facts(&self) -> String {
        let g_format = self.g.format;
        let g_modifier = self.g.format_modifier;
        let g_stride0 = self.g.strides[0];
        let g_offset0 = self.g.offsets[0];
        let g_planes = self.g.num_planes;
        format!(
            "AHB {}x{} layers {} format 0x{:x} usage 0x{:x} stride {} px; handle fourcc {} \
             (0x{g_format:08x}) modifier 0x{g_modifier:016x} plane0 stride {g_stride0} B offset \
             {g_offset0}, planes {g_planes}, {} B dma-buf",
            self.desc.width,
            self.desc.height,
            self.desc.layers,
            self.desc.format,
            self.desc.usage,
            self.desc.stride,
            self.fcc,
            self.size
        )
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "validates AHardwareBuffer handle, dma-buf size, planar layout, and format mapping in one pass"
)]
unsafe fn gbuf_get<'a>(buf: *const AHardwareBuffer, who: &str) -> Result<GBuf<'a>, VkResult> {
    if buf.is_null() {
        log_err!("{who}: AHardwareBuffer is NULL -> VK_ERROR_INVALID_EXTERNAL_HANDLE");
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let fns = ahb_fns();
    let (Some(describe), Some(get_handle)) = (fns.describe, fns.get_native_handle) else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let mut desc = AHardwareBuffer_Desc {
        width: 0,
        height: 0,
        layers: 0,
        format: 0,
        usage: 0,
        stride: 0,
        rfu0: 0,
        rfu1: 0,
    };
    // SAFETY: `buf` is a live `AHardwareBuffer` pointer and `desc` is stack storage.
    unsafe { describe(buf, &raw mut desc) };
    // SAFETY: `buf` is a live `AHardwareBuffer` pointer.
    let raw_handle = unsafe { get_handle(buf) };
    // SAFETY: `raw_handle` comes from `AHardwareBuffer_getNativeHandle`.
    let g = unsafe { cros_handle(raw_handle, who) }?;
    let fcc = fourcc_to_string(g.format);
    let fd = g.fds[0];
    let size = match lseek_dmabuf_size(fd) {
        Ok(sz) => sz,
        Err(e) => {
            log_err!(
                "{who}: lseek on the buffer's dma-buf fd {fd} failed ({}); its size is unknown \
                 -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                errno_desc(e)
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
    };

    let mut b = GBuf {
        desc,
        g,
        fd,
        size,
        format: VK_FORMAT_UNDEFINED,
        blob: desc.format == AHARDWAREBUFFER_FORMAT_BLOB,
        yuv: false,
        planes: 0,
        strides: [0; 2],
        offsets: [0; 2],
        fcc,
    };
    if b.blob {
        return Ok(b);
    }
    if g.num_planes != 1 {
        let g_planes = g.num_planes;
        let g_modifier = g.format_modifier;
        let g_fd1 = g.fds[1];
        let yf = yuv_fourcc_to_vk(g.format);
        if yf == VK_FORMAT_UNDEFINED || g_planes != 2 {
            log_err!(
                "{who}: multi-planar buffer of DRM format {} with {g_planes} planes: only NV12 \
                 and P010 (2 planes) are implemented; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.fcc,
                b.facts()
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        if g_modifier != HAL_SYS_DRM_FORMAT_MOD_LINEAR {
            log_err!(
                "{who}: {} buffer with modifier 0x{g_modifier:016x}: multi-planar formats are \
                 imported LINEAR only (the driver lists only DRM_FORMAT_MOD_LINEAR for them); {} \
                 -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.fcc,
                b.facts()
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        let s0 = fstat_dev_ino(fd);
        let s1 = fstat_dev_ino(g_fd1);
        if g_fd1 < 0 || s0.is_none() || s0 != s1 {
            log_err!(
                "{who}: {} plane 1 fd {g_fd1} is not the plane 0 dma-buf (fd {fd}): planes in \
                 separate buffers (disjoint) are not implemented; {} -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.fcc,
                b.facts()
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        let strides = [g.strides[0], g.strides[1]];
        let offsets = [g.offsets[0], g.offsets[1]];
        if let Err((p, rows)) = validate_yuv_plane_bounds(desc.height, strides, offsets, size) {
            log_err!(
                "{who}: {} plane {p} (offset {}, stride {} B, {rows} rows) does not fit the \
                 {size} B dma-buf; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.fcc,
                offsets[p],
                strides[p],
                b.facts()
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        b.yuv = true;
        b.planes = 2;
        b.strides = strides;
        b.offsets = offsets;
        b.format = yf;
        return Ok(b);
    }

    if g.format_modifier == HAL_SYS_DRM_FORMAT_MOD_INVALID {
        log_err!(
            "{who}: the buffer carries DRM_FORMAT_MOD_INVALID (implicit layout), which cannot be \
             imported with an explicit modifier; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.facts()
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let fv = fourcc_to_vk(g.format);
    let av = ahb_format_to_vk(desc.format);
    if fv == VK_FORMAT_UNDEFINED {
        log_err!(
            "{who}: the buffer's DRM format has no Vulkan equivalent in this HAL (YUV and other \
             external-only formats are not implemented); {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.facts()
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    if av != VK_FORMAT_UNDEFINED && av != fv {
        log_err!(
            "{who}: the AHB format (VkFormat {av} by the equivalence table) disagrees with the \
             memory layout the gralloc chose (VkFormat {fv}); {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.facts()
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    b.format = fv;
    b.planes = 1;
    b.strides[0] = g.strides[0];
    b.offsets[0] = g.offsets[0];
    Ok(b)
}

// ---- Wrapper images & AHB-backed memory ----

/// Kind of HAL-owned deferred `VkImage` wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrapperKind {
    /// Regular ICD image (not a wrapper).
    None,
    /// `vkCreateImage` with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID`.
    Ahb,
    /// `vkCreateImage` with `VkImageSwapchainCreateInfoKHR { swapchain != NULL }`.
    Swapchain,
}

struct WrapperMutable {
    memory: VkDeviceMemory,
    modifier: u64,
    name: Option<CString>,
    name_marker: bool,
    pd: Vec<(u64, u64)>,
}

// SAFETY: `VkDeviceMemory` is an opaque Vulkan handle accessed only under `WrapperImage::lock`.
unsafe impl Send for WrapperMutable {}

struct WrapperImage {
    kind: WrapperKind,
    dev: Arc<DeviceState>,
    /// Realised ICD `VkImage` handle stored as `u64` (`0` = unrealised); written once under
    /// `lock`, read lock-free with `Acquire`.
    real: AtomicU64,
    swapchain: u64,
    /// App's `VkImageCreateInfo` with `pNext = NULL` and `pQueueFamilyIndices = NULL`.
    ci: VkImageCreateInfo,
    qfi: Vec<u32>,
    view_formats: Vec<VkFormat>,
    has_stencil_usage: bool,
    stencil_usage: VkImageUsageFlags,
    external_format: bool,
    /// Copy of swapchain `vkCreateImage`'s `VkAllocationCallbacks`, if provided.
    alloc_copy: Option<VkAllocationCallbacks>,
    lock: Mutex<WrapperMutable>,
}

// SAFETY: `VkImageCreateInfo` inside `WrapperImage` has null `pNext`/`pQueueFamilyIndices`;
// `VkAllocationCallbacks` is caller-provided C callbacks valid for the object lifetime per Vulkan spec.
unsafe impl Send for WrapperImage {}
// SAFETY: all mutable state is guarded by `lock` or `real: AtomicU64`.
unsafe impl Sync for WrapperImage {}

impl WrapperImage {
    fn real_image(&self) -> VkImage {
        u64_to_nd(self.real.load(Ordering::Acquire))
    }

    fn alloc_ptr(&self) -> *const VkAllocationCallbacks {
        self.alloc_copy
            .as_ref()
            .map_or(std::ptr::null(), |a| &raw const *a)
    }
}

struct AhbMem {
    dev: Arc<DeviceState>,
    buffer: *mut AHardwareBuffer,
    image: Mutex<Option<Arc<WrapperImage>>>,
}

// SAFETY: `AHardwareBuffer*` is a refcounted Android native handle safe to release on any thread.
unsafe impl Send for AhbMem {}
// SAFETY: `image` is `Mutex`-guarded and `buffer` is only passed to thread-safe `AHardwareBuffer_*` APIs.
unsafe impl Sync for AhbMem {}

static WRAPPERS: LazyLock<RwLock<HashMap<u64, Arc<WrapperImage>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static WRAPPER_COUNT: AtomicUsize = AtomicUsize::new(0);
static AHB_MEMS: LazyLock<RwLock<HashMap<u64, Arc<AhbMem>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Fast check: true when zero wrapper images exist in the process.
#[inline]
pub(crate) fn no_wrappers() -> bool {
    WRAPPER_COUNT.load(Ordering::Acquire) == 0
}

fn wrapper_get(image: VkImage) -> Option<Arc<WrapperImage>> {
    if nd_is_null(image) || no_wrappers() {
        return None;
    }
    WRAPPERS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&nd_to_u64(image))
        .cloned()
}

fn wrapper_get_u64(handle: u64) -> Option<Arc<WrapperImage>> {
    if handle == 0 || no_wrappers() {
        return None;
    }
    WRAPPERS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()
}

/// Register a newly constructed `WrapperImage` and return its canonical unique `VkImage` handle.
fn register_wrapper(w: Arc<WrapperImage>) -> VkImage {
    // Use the `Arc`'s own heap allocation address as the opaque handle key: canonical, non-zero,
    // and guaranteed not to collide with any live ICD heap-allocated handle.
    let key = u64_from_usize(Arc::as_ptr(&w).addr());
    WRAPPERS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, w);
    WRAPPER_COUNT.fetch_add(1, Ordering::Release);
    u64_to_nd(key)
}

/// Translate `image`: if it is a wrapper, return `(real_icd_image, true)` (logging if unrealised
/// and `what` is `Some`); otherwise return `(image, false)`.
pub(crate) fn image_xl(image: VkImage, what: Option<&str>) -> (VkImage, bool) {
    let Some(w) = wrapper_get(image) else {
        return (image, false);
    };
    let r = w.real_image();
    if nd_is_null(r)
        && let Some(who) = what
    {
        if w.kind == WrapperKind::Swapchain {
            log_err!(
                "{who}: swapchain-bound image 0x{:x} (VkImageSwapchainCreateInfoKHR) is not bound \
                 yet (it is realised by vkBindImageMemory2 with \
                 VkBindImageMemorySwapchainInfoKHR); the call is dropped",
                nd_to_u64(image)
            );
        } else {
            log_err!(
                "{who}: AHB image 0x{:x} has no memory yet (it is realised by vkAllocateMemory \
                 with VkImportAndroidHardwareBufferInfoANDROID / an AHB export); the call is dropped",
                nd_to_u64(image)
            );
        }
    }
    (r, true)
}

/// Kind of `image` (`None`, `Ahb`, or `Swapchain`).
pub(crate) fn image_wrapper_kind(image: VkImage) -> WrapperKind {
    wrapper_get(image).map_or(WrapperKind::None, |w| w.kind)
}

/// Realised or parsed `VkFormat` of a wrapper image (`VK_FORMAT_UNDEFINED` if not a wrapper).
pub(crate) fn image_real_format(image: VkImage) -> VkFormat {
    wrapper_get(image).map_or(VK_FORMAT_UNDEFINED, |w| w.ci.format)
}

/// True when `handle` is currently a live wrapper `VkImage`.
pub(crate) fn is_wrapper_handle(handle: u64) -> bool {
    wrapper_get_u64(handle).is_some()
}

// ---- Create-info parsing & ICD create-info builders ----

/// True when `ci` chains `VkExternalMemoryImageCreateInfo` with the AHB handle bit.
pub(crate) unsafe fn ci_is_ahb(ci: *const VkImageCreateInfo) -> bool {
    if ci.is_null() {
        return false;
    }
    // SAFETY: caller guarantees `ci` is valid.
    let p_next = unsafe { (*ci).pNext };
    // SAFETY: `p_next` is a valid Vulkan chain.
    unsafe {
        chain_find::<VkExternalMemoryImageCreateInfo>(
            p_next,
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        )
    }
    .is_some_and(|e| {
        // SAFETY: matched `VkExternalMemoryImageCreateInfo`.
        (unsafe { (*e).handleTypes }
            & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            != 0
    })
}

struct ParsedCi {
    ci: VkImageCreateInfo,
    qfi: Vec<u32>,
    view_formats: Vec<VkFormat>,
    has_stencil_usage: bool,
    stencil_usage: VkImageUsageFlags,
    external_format: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "walks the full VkImageCreateInfo pNext chain and validates every AHB constraint"
)]
unsafe fn parse_ahb_ci(ci: &VkImageCreateInfo, who: &str) -> Result<ParsedCi, VkResult> {
    let mut out = ParsedCi {
        ci: *ci,
        qfi: Vec::new(),
        view_formats: Vec::new(),
        has_stencil_usage: false,
        stencil_usage: 0,
        external_format: false,
    };
    out.ci.pNext = std::ptr::null();
    out.ci.pQueueFamilyIndices = std::ptr::null();

    let mut ext_format: VkFormat = VK_FORMAT_UNDEFINED;
    let mut cur = ci.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO => {
                // SAFETY: matched `VkExternalMemoryImageCreateInfo`.
                let e = unsafe { &*cur.cast::<VkExternalMemoryImageCreateInfo>() };
                if e.handleTypes
                    != VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
                {
                    log_err!(
                        "{who}: handleTypes 0x{:x} mixes the AHB handle type with others; only \
                         ANDROID_HARDWARE_BUFFER alone is implemented -> \
                         VK_ERROR_FEATURE_NOT_PRESENT",
                        e.handleTypes
                    );
                    return Err(VK_ERROR_FEATURE_NOT_PRESENT);
                }
            }
            VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                // SAFETY: matched `VkExternalFormatANDROID`.
                let x = unsafe { &*cur.cast::<VkExternalFormatANDROID>() };
                ext_format = u32::try_from(x.externalFormat).unwrap_or(u32::MAX);
            }
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO => {
                // SAFETY: matched `VkImageFormatListCreateInfo`.
                let l = unsafe { &*cur.cast::<VkImageFormatListCreateInfo>() };
                if l.viewFormatCount > 0 && !l.pViewFormats.is_null() {
                    let count = usize_from_u32(l.viewFormatCount);
                    // SAFETY: `pViewFormats` has `viewFormatCount` entries.
                    out.view_formats =
                        unsafe { std::slice::from_raw_parts(l.pViewFormats, count) }.to_vec();
                }
            }
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {
                // SAFETY: matched `VkImageStencilUsageCreateInfo`.
                let su = unsafe { &*cur.cast::<VkImageStencilUsageCreateInfo>() };
                out.has_stencil_usage = true;
                out.stencil_usage = su.stencilUsage;
            }
            VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_IMAGE_CREATE_INFO_NV => {}
            other => {
                log_err!(
                    "{who}: structure sType {other} chained to an AHB image is not implemented \
                     -> VK_ERROR_FEATURE_NOT_PRESENT"
                );
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
        }
        cur = s.pNext.cast();
    }

    if ext_format != VK_FORMAT_UNDEFINED {
        if ci.format != VK_FORMAT_UNDEFINED || !external_format_ok(ext_format) {
            log_err!(
                "{who}: VkExternalFormatANDROID.externalFormat {} with format {}: this HAL's \
                 external formats are the VkFormat of the buffer and require format UNDEFINED -> \
                 VK_ERROR_FORMAT_NOT_SUPPORTED",
                ext_format,
                ci.format
            );
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        out.ci.format = ext_format;
        out.external_format = true;
    }
    if !external_format_ok(out.ci.format) {
        log_err!(
            "{who}: VkFormat {} cannot back an AHB here (the gralloc allocates only \
             RGBA8/RGBX8/BGRA8/RGB565/RGB10A2/RGBA16F/R8, and NV12/P010 for import) -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED",
            out.ci.format
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    if ci.tiling != VK_IMAGE_TILING_OPTIMAL && ci.tiling != VK_IMAGE_TILING_LINEAR {
        log_err!(
            "{who}: tiling {} with the AHB handle type; the buffer's layout decides, request \
             OPTIMAL or LINEAR -> VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.tiling
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    let bad_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT
        | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
        | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT
        | VK_IMAGE_CREATE_DISJOINT_BIT;
    if ci.imageType != VK_IMAGE_TYPE_2D
        || ci.extent.depth != 1
        || ci.mipLevels != 1
        || ci.arrayLayers != 1
        || ci.samples != VK_SAMPLE_COUNT_1_BIT
        || (ci.flags & bad_flags) != 0
    {
        log_err!(
            "{who}: AHB image type {} {}x{}x{}, {} mips, {} layers, {} samples, flags 0x{:x}: \
             the gralloc allocates single-level, single-layer, single-sample 2D buffers and \
             sparse/disjoint AHB images are not implemented -> VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.imageType,
            ci.extent.width,
            ci.extent.height,
            ci.extent.depth,
            ci.mipLevels,
            ci.arrayLayers,
            ci.samples,
            ci.flags
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    if (ci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0 && out.view_formats.is_empty() {
        log_err!(
            "{who}: MUTABLE_FORMAT without a VkImageFormatListCreateInfo: the image is realised \
             with DRM-format-modifier tiling, which requires the list \
             (VUID-VkImageCreateInfo-tiling-02353). Remedy: chain the view formats -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED"
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    if ci.sharingMode == VK_SHARING_MODE_CONCURRENT
        && ci.queueFamilyIndexCount > 0
        && !ci.pQueueFamilyIndices.is_null()
    {
        let count = usize_from_u32(ci.queueFamilyIndexCount);
        // SAFETY: `pQueueFamilyIndices` has `queueFamilyIndexCount` entries.
        out.qfi = unsafe { std::slice::from_raw_parts(ci.pQueueFamilyIndices, count) }.to_vec();
    }
    Ok(out)
}

/// Execute `f` with a stack-built explicit-modifier or modifier-list `VkImageCreateInfo` derived
/// from `ci_base` / `qfi` / `view_formats` / `stencil_usage`.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows independent stack slices and plane metadata to construct a temporary pNext chain"
)]
fn with_icd_ci<R>(
    ci_base: &VkImageCreateInfo,
    qfi: &[u32],
    view_formats: &[VkFormat],
    has_stencil_usage: bool,
    stencil_usage: VkImageUsageFlags,
    modifier: u64,
    nplanes: u32,
    strides: &[u32; 2],
    offsets: &[u32; 2],
    mod_list: Option<&[u64]>,
    f: impl FnOnce(&mut VkImageCreateInfo) -> R,
) -> R {
    let mut chain: *const c_void = std::ptr::null();
    let fl = VkImageFormatListCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        pNext: chain,
        viewFormatCount: u32::try_from(view_formats.len()).unwrap_or(u32::MAX),
        pViewFormats: view_formats.as_ptr(),
    };
    if !view_formats.is_empty() {
        chain = (&raw const fl).cast();
    }
    let su = VkImageStencilUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
        pNext: chain,
        stencilUsage: stencil_usage,
    };
    if has_stencil_usage {
        chain = (&raw const su).cast();
    }
    let planes = [
        VkSubresourceLayout {
            offset: u64::from(offsets[0]),
            size: 0,
            rowPitch: u64::from(strides[0]),
            arrayPitch: 0,
            depthPitch: 0,
        },
        VkSubresourceLayout {
            offset: u64::from(offsets[1]),
            size: 0,
            rowPitch: u64::from(strides[1]),
            arrayPitch: 0,
            depthPitch: 0,
        },
    ];
    let ml = VkImageDrmFormatModifierListCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        pNext: chain,
        drmFormatModifierCount: mod_list.map_or(0, |m| u32::try_from(m.len()).unwrap_or(u32::MAX)),
        pDrmFormatModifiers: mod_list.map_or(std::ptr::null(), <[u64]>::as_ptr),
    };
    let ex = VkImageDrmFormatModifierExplicitCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        pNext: chain,
        drmFormatModifier: modifier,
        drmFormatModifierPlaneCount: nplanes,
        pPlaneLayouts: planes.as_ptr(),
    };
    if mod_list.is_some() {
        chain = (&raw const ml).cast();
    } else {
        chain = (&raw const ex).cast();
    }
    let em = VkExternalMemoryImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        pNext: chain,
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    let mut ci = *ci_base;
    ci.pNext = (&raw const em).cast();
    ci.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if !qfi.is_empty() {
        ci.pQueueFamilyIndices = qfi.as_ptr();
    }
    f(&mut ci)
}

fn with_sc_icd_ci<R>(w: &WrapperImage, f: impl FnOnce(&VkImageCreateInfo) -> R) -> R {
    let mut chain: *const c_void = std::ptr::null();
    let fl = VkImageFormatListCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        pNext: chain,
        viewFormatCount: u32::try_from(w.view_formats.len()).unwrap_or(u32::MAX),
        pViewFormats: w.view_formats.as_ptr(),
    };
    if !w.view_formats.is_empty() {
        chain = (&raw const fl).cast();
    }
    let su = VkImageStencilUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
        pNext: chain,
        stencilUsage: w.stencil_usage,
    };
    if w.has_stencil_usage {
        chain = (&raw const su).cast();
    }
    let mut ci = w.ci;
    ci.pNext = chain;
    if !w.qfi.is_empty() {
        ci.pQueueFamilyIndices = w.qfi.as_ptr();
    }
    f(&ci)
}

unsafe fn query_modifier_props(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    format: VkFormat,
) -> Vec<VkDrmFormatModifierProperties2EXT> {
    let Some(gpdfp2) = inst.GetPhysicalDeviceFormatProperties2 else {
        return Vec::new();
    };
    let mut ml = VkDrmFormatModifierPropertiesList2EXT {
        sType: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
        pNext: std::ptr::null_mut(),
        drmFormatModifierCount: 0,
        pDrmFormatModifierProperties: std::ptr::null_mut(),
    };
    let mut fp = VkFormatProperties2 {
        sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        pNext: (&raw mut ml).cast(),
        formatProperties: VkFormatProperties {
            linearTilingFeatures: 0,
            optimalTilingFeatures: 0,
            bufferFeatures: 0,
        },
    };
    // SAFETY: first call queries `drmFormatModifierCount`.
    unsafe { gpdfp2(pd, format, &raw mut fp) };
    let count = usize_from_u32(ml.drmFormatModifierCount.min(64));
    if count == 0 {
        return Vec::new();
    }
    let mut mp = vec![
        VkDrmFormatModifierProperties2EXT {
            drmFormatModifier: 0,
            drmFormatModifierPlaneCount: 0,
            drmFormatModifierTilingFeatures: 0,
        };
        count
    ];
    ml.drmFormatModifierCount = u32::try_from(count).unwrap_or(64);
    ml.pDrmFormatModifierProperties = mp.as_mut_ptr();
    // SAFETY: `mp` holds `count` writable elements.
    unsafe { gpdfp2(pd, format, &raw mut fp) };
    mp.truncate(usize_from_u32(ml.drmFormatModifierCount));
    mp
}

unsafe fn gralloc_modifiers(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    format: VkFormat,
    mut linear: bool,
) -> Vec<u64> {
    // SAFETY: `inst` and `pd` are valid.
    let mp = unsafe { query_modifier_props(inst, pd, format) };
    let is_yuv = is_yuv_vk_format(format);
    let need = if is_yuv {
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
    } else {
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
            | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
            | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT
            | if linear {
                0
            } else {
                VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT
            }
    };
    let planes: u32 = if is_yuv { 2 } else { 1 };
    if planes == 2 {
        linear = true;
    }
    let mut out = Vec::new();
    for m in mp {
        let lin = m.drmFormatModifier == HAL_SYS_DRM_FORMAT_MOD_LINEAR;
        if m.drmFormatModifier == HAL_SYS_DRM_FORMAT_MOD_INVALID
            || lin != linear
            || m.drmFormatModifierPlaneCount != planes
            || (m.drmFormatModifierTilingFeatures & need) != need
        {
            continue;
        }
        out.push(m.drmFormatModifier);
        if out.len() >= 32 {
            break;
        }
    }
    out
}

unsafe fn modifier_features(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    format: VkFormat,
    modifier: u64,
) -> VkFormatFeatureFlags2 {
    // SAFETY: `inst` and `pd` are valid.
    unsafe { query_modifier_props(inst, pd, format) }
        .into_iter()
        .find(|m| m.drmFormatModifier == modifier)
        .map_or(0, |m| m.drmFormatModifierTilingFeatures)
}

unsafe fn effective_usage(
    d: &DeviceState,
    ici: &VkImageCreateInfo,
    modifier: u64,
    usage: &mut VkImageUsageFlags,
    who: &str,
) -> VkResult {
    // SAFETY: `ici` is valid.
    let mut r = unsafe { modifier_usage_ok(d, ici, modifier, *usage) };
    if r != VK_SUCCESS
        && modifier == HAL_SYS_DRM_FORMAT_MOD_LINEAR
        && (*usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0
    {
        let stripped = *usage & !VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        // SAFETY: `ici` is valid.
        if unsafe { modifier_usage_ok(d, ici, modifier, stripped) } == VK_SUCCESS {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) || tracing_enabled() {
                log_warn!(
                    "{who}: the ICD rejects INPUT_ATTACHMENT usage on a LINEAR dma-buf and \
                     accepts the rest; the image is created without \
                     VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT (usage 0x{:x} -> 0x{stripped:x}){}",
                    *usage,
                    if tracing_enabled() {
                        ""
                    } else {
                        " (further occurrences only with NVHAL_TRACE)"
                    }
                );
            }
            *usage = stripped;
            r = VK_SUCCESS;
        }
    }
    r
}

// ---- Realisation ----

unsafe fn replay_object_state(w: &WrapperImage, m: &WrapperMutable, real: VkImage) {
    let d = &w.dev;
    if let Some(ref name) = m.name {
        if !m.name_marker
            && let Some(set_name) = d.xl.SetDebugUtilsObjectNameEXT
        {
            let ni = VkDebugUtilsObjectNameInfoEXT {
                sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                pNext: std::ptr::null(),
                objectType: VK_OBJECT_TYPE_IMAGE,
                objectHandle: nd_to_u64(real),
                pObjectName: name.as_ptr(),
            };
            // SAFETY: `ni` and `name` stay live for the ICD call.
            let _: VkResult = unsafe { set_name(d.handle, &raw const ni) };
        } else if m.name_marker
            && let Some(set_name) = d.xl.DebugMarkerSetObjectNameEXT
        {
            let ni = VkDebugMarkerObjectNameInfoEXT {
                sType: VK_STRUCTURE_TYPE_DEBUG_MARKER_OBJECT_NAME_INFO_EXT,
                pNext: std::ptr::null(),
                objectType: VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_EXT,
                object: nd_to_u64(real),
                pObjectName: name.as_ptr(),
            };
            // SAFETY: `ni` and `name` stay live for the ICD call.
            let _: VkResult = unsafe { set_name(d.handle, &raw const ni) };
        }
    }
    let sp = d.xl.SetPrivateData.or(d.xl.SetPrivateDataEXT);
    if let Some(set_pd) = sp {
        for &(slot, data) in &m.pd {
            // SAFETY: replaying app-supplied private data onto the realised ICD image.
            let _: VkResult = unsafe {
                set_pd(
                    d.handle,
                    VK_OBJECT_TYPE_IMAGE,
                    nd_to_u64(real),
                    u64_to_nd(slot),
                    data,
                )
            };
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "checks YCbCr modifier features and per-plane bind compatibility in one sequence"
)]
unsafe fn yuv_layout_bindable(
    d: &DeviceState,
    w: &WrapperImage,
    b: &GBuf<'_>,
    usage: VkImageUsageFlags,
    alloc: *const VkAllocationCallbacks,
    who: &str,
) -> VkResult {
    // SAFETY: `d.inst` and `d.physical_device` are valid.
    let mf = unsafe {
        modifier_features(
            &d.inst,
            d.physical_device,
            b.format,
            HAL_SYS_DRM_FORMAT_MOD_LINEAR,
        )
    };
    if (mf & VK_FORMAT_FEATURE_2_DISJOINT_BIT) == 0 {
        log_err!(
            "{who}: the ICD lists no DISJOINT feature for VkFormat {} LINEAR (features 0x{mf:x}), \
             so the per-plane requirements of this {} layout cannot be checked; {} -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.format,
            b.fcc,
            b.facts()
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    let (Some(create_img), Some(get_reqs2), Some(destroy_img)) = (
        d.CreateImage,
        d.anb_GetImageMemoryRequirements2,
        d.DestroyImage,
    ) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let zeros = [0u32; 2];
    let mut img: VkImage = nd_null();
    let r = with_icd_ci(
        &w.ci,
        &w.qfi,
        &w.view_formats,
        w.has_stencil_usage,
        w.stencil_usage,
        HAL_SYS_DRM_FORMAT_MOD_LINEAR,
        b.planes,
        &b.strides,
        &zeros,
        None,
        |ci| {
            ci.flags |= VK_IMAGE_CREATE_DISJOINT_BIT;
            ci.usage = usage;
            // SAFETY: `ci` and its stack `pNext` chain are live for `vkCreateImage`.
            unsafe { create_img(d.handle, &raw const *ci, alloc, &raw mut img) }
        },
    );
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkCreateImage(DISJOINT, LINEAR, strides {}/{} B) for the per-plane \
             requirements -> {}; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.strides[0],
            b.strides[1],
            vkr(r),
            b.facts()
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    let mut req_sizes = [0u64; 2];
    let mut req_aligns = [0u64; 2];
    for p in 0..2usize {
        let pi = VkImagePlaneMemoryRequirementsInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
            pNext: std::ptr::null(),
            planeAspect: if p == 0 {
                VK_IMAGE_ASPECT_PLANE_0_BIT
            } else {
                VK_IMAGE_ASPECT_PLANE_1_BIT
            },
        };
        let mi = VkImageMemoryRequirementsInfo2 {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            pNext: (&raw const pi).cast(),
            image: img,
        };
        let mut mr = VkMemoryRequirements2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            pNext: std::ptr::null_mut(),
            memoryRequirements: VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memoryTypeBits: 0,
            },
        };
        // SAFETY: `mi` and `mr` are valid stack structs.
        unsafe { get_reqs2(d.handle, &raw const mi, &raw mut mr) };
        req_sizes[p] = mr.memoryRequirements.size;
        req_aligns[p] = mr.memoryRequirements.alignment;
    }
    // SAFETY: destroying the temporary probe image.
    unsafe { destroy_img(d.handle, img, alloc) };

    if let Err((p, prev_end)) =
        validate_yuv_plane_requirements(b.offsets, req_sizes, req_aligns, b.size)
    {
        log_err!(
            "{who}: {} plane {p} at offset {}: the ICD binds it as {} B aligned to {} B (its \
             per-plane requirement for stride {} B), which needs the offset aligned, the range \
             inside the {} B dma-buf and after plane {}'s (ends at {prev_end}); otherwise this \
             driver samples zeros; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.fcc,
            b.offsets[p],
            req_sizes[p],
            req_aligns[p],
            b.strides[p],
            b.size,
            p.saturating_sub(1),
            b.facts()
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VK_SUCCESS
}

#[expect(
    clippy::too_many_lines,
    reason = "validates AHB match, YUV bindability, creates ICD image, and replays metadata"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "w/m/b/d mirror the AHB wrapper/mutable/buffer/device conventions"
)]
unsafe fn realise(
    w: &WrapperImage,
    m: &mut WrapperMutable,
    b: &GBuf<'_>,
    alloc: *const VkAllocationCallbacks,
    who: &str,
) -> Result<VkImage, VkResult> {
    let d = &w.dev;
    if b.blob
        || b.format != w.ci.format
        || w.ci.extent.width != b.desc.width
        || w.ci.extent.height != b.desc.height
        || b.desc.layers != w.ci.arrayLayers
    {
        log_err!(
            "{who}: the AHB does not match the image (VkFormat {}, {}x{}, {} layer(s); format by \
             the equivalence table, identical width/height/layers by \
             VUID-VkMemoryAllocateInfo-pNext-02388); {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            w.ci.format,
            w.ci.extent.width,
            w.ci.extent.height,
            w.ci.arrayLayers,
            b.facts()
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let Some(create_img) = d.CreateImage else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let mut img: VkImage = nd_null();
    let res = with_icd_ci(
        &w.ci,
        &w.qfi,
        &w.view_formats,
        w.has_stencil_usage,
        w.stencil_usage,
        b.g.format_modifier,
        b.planes,
        &b.strides,
        &b.offsets,
        None,
        |ci| {
            let mut usage = ci.usage;
            // SAFETY: `ci` is valid.
            let r = unsafe { effective_usage(d, ci, b.g.format_modifier, &mut usage, who) };
            ci.usage = usage;
            if r != VK_SUCCESS {
                log_err!(
                    "{who}: ICD vkGetPhysicalDeviceImageFormatProperties2(DRM modifier, DMA_BUF \
                     import, usage 0x{:x}, flags 0x{:x}) -> {}; {}",
                    ci.usage,
                    ci.flags,
                    vkr(r),
                    b.facts()
                );
                return Err(if r == VK_ERROR_FORMAT_NOT_SUPPORTED {
                    VK_ERROR_INVALID_EXTERNAL_HANDLE
                } else {
                    r
                });
            }
            if b.planes > 1 {
                // SAFETY: `d`, `w`, `b`, and `alloc` are valid.
                let yr = unsafe { yuv_layout_bindable(d, w, b, ci.usage, alloc, who) };
                if yr != VK_SUCCESS {
                    return Err(yr);
                }
            }
            // SAFETY: `ci` and its stack `pNext` chain are live for `vkCreateImage`.
            let r = unsafe { create_img(d.handle, &raw const *ci, alloc, &raw mut img) };
            if r != VK_SUCCESS {
                log_err!(
                    "{who}: ICD vkCreateImage(DRM modifier explicit, {} plane(s)) -> {}; {}",
                    b.planes,
                    vkr(r),
                    b.facts()
                );
                if b.planes > 1 {
                    log_err!(
                        "{who}: plane 1 offset {}, stride {} B",
                        b.offsets[1],
                        b.strides[1]
                    );
                }
                return Err(
                    if r == VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT {
                        VK_ERROR_INVALID_EXTERNAL_HANDLE
                    } else {
                        r
                    },
                );
            }
            Ok((img, ci.usage, ci.flags))
        },
    )?;
    let (img, eff_usage, eff_flags) = res;
    if is_wrapper_handle(nd_to_u64(img)) {
        log_err!(
            "{who}: the ICD returned VkImage 0x{:x}, which equals a live AHB wrapper handle; \
             translation is now ambiguous",
            nd_to_u64(img)
        );
    }
    m.modifier = b.g.format_modifier;
    log_trace!(
        "{who}: AHB image realised as ICD image 0x{:x} (usage 0x{eff_usage:x} flags \
         0x{eff_flags:x}); {}",
        nd_to_u64(img),
        b.facts()
    );
    Ok(img)
}

// ---- vkCreateImage / vkDestroyImage hooks ----

/// Handle AHB `vkCreateImage` (`Some(result)` when intercepted, `None` when not an AHB image).
///
/// # Safety
/// `ci`, `alloc`, and `p_image` must be valid Vulkan pointers.
pub(crate) unsafe fn ahb_create_image(
    d: &Arc<DeviceState>,
    ci: &VkImageCreateInfo,
    _alloc: *const VkAllocationCallbacks,
    p_image: *mut VkImage,
) -> Option<VkResult> {
    // SAFETY: `ci` is valid.
    let is_ahb = unsafe { ci_is_ahb(ci) };
    // SAFETY: `ci.pNext` is a valid Vulkan chain.
    let xf = unsafe {
        chain_find::<VkExternalFormatANDROID>(ci.pNext, VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID)
    };
    let has_ext_fmt = xf.is_some_and(|p| {
        // SAFETY: matched `VkExternalFormatANDROID`.
        unsafe { (*p).externalFormat != 0 }
    });
    if !is_ahb && !has_ext_fmt {
        return None;
    }
    if !d.ahb_enabled {
        log_err!(
            "vkCreateImage: the AHB handle type / VkExternalFormatANDROID is used, but \
             VK_ANDROID_external_memory_android_hardware_buffer is not enabled on this device -> \
             VK_ERROR_EXTENSION_NOT_PRESENT"
        );
        return Some(VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    if !is_ahb {
        let ext_val = xf.map_or(0, |p| {
            // SAFETY: matched `VkExternalFormatANDROID`.
            unsafe { (*p).externalFormat }
        });
        log_err!(
            "vkCreateImage: VkExternalFormatANDROID.externalFormat {ext_val} without the AHB \
             handle type in VkExternalMemoryImageCreateInfo -> VK_ERROR_FORMAT_NOT_SUPPORTED"
        );
        return Some(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    // SAFETY: `ci` is valid.
    let parsed = match unsafe { parse_ahb_ci(ci, "vkCreateImage(AHB)") } {
        Ok(p) => p,
        Err(r) => return Some(r),
    };
    let w = Arc::new(WrapperImage {
        kind: WrapperKind::Ahb,
        dev: Arc::clone(d),
        real: AtomicU64::new(0),
        swapchain: 0,
        ci: parsed.ci,
        qfi: parsed.qfi,
        view_formats: parsed.view_formats,
        has_stencil_usage: parsed.has_stencil_usage,
        stencil_usage: parsed.stencil_usage,
        external_format: parsed.external_format,
        alloc_copy: None,
        lock: Mutex::new(WrapperMutable {
            memory: nd_null(),
            modifier: 0,
            name: None,
            name_marker: false,
            pd: Vec::new(),
        }),
    });
    let handle = register_wrapper(Arc::clone(&w));
    log_trace!(
        "vkCreateImage(AHB): wrapper 0x{:x}, VkFormat {}{}, {}x{}, usage 0x{:x}, flags 0x{:x}, \
         tiling {}, {} view format(s); the ICD image is created when the buffer is known",
        nd_to_u64(handle),
        w.ci.format,
        if w.external_format {
            " (external format)"
        } else {
            ""
        },
        w.ci.extent.width,
        w.ci.extent.height,
        w.ci.usage,
        w.ci.flags,
        w.ci.tiling,
        w.view_formats.len()
    );
    // SAFETY: caller guarantees `p_image` is writable.
    unsafe { *p_image = handle };
    Some(VK_SUCCESS)
}

/// Handle `vkDestroyImage` if `image` is a wrapper (`true` when handled).
///
/// # Safety
/// `alloc` must be null or valid for the call duration.
pub(crate) unsafe fn ahb_destroy_image(
    d: &DeviceState,
    image: VkImage,
    alloc: *const VkAllocationCallbacks,
) -> bool {
    if nd_is_null(image) || no_wrappers() {
        return false;
    }
    let key = nd_to_u64(image);
    let removed = WRAPPERS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    let Some(w) = removed else {
        return false;
    };
    WRAPPER_COUNT.fetch_sub(1, Ordering::Release);
    let mem = w
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .memory;
    if w.kind == WrapperKind::Ahb
        && !nd_is_null(mem)
        && let Some(m) = AHB_MEMS
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&nd_to_u64(mem))
            .cloned()
    {
        let mut img_slot = m
            .image
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if img_slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &w)) {
            *img_slot = None;
        }
    }
    let real = w.real_image();
    if !nd_is_null(real)
        && let Some(destroy_img) = d.DestroyImage
    {
        // SAFETY: destroying the realised ICD image owned by `w`.
        unsafe { destroy_img(d.handle, real, alloc) };
    }
    if w.kind == WrapperKind::Swapchain
        && !nd_is_null(mem)
        && let Some(free_mem) = d.FreeMemory
    {
        // SAFETY: freeing HAL-owned swapchain imported memory.
        unsafe { free_mem(d.handle, mem, alloc) };
    }
    log_trace!(
        "vkDestroyImage({}): wrapper 0x{key:x} (ICD image 0x{:x}) destroyed",
        if w.kind == WrapperKind::Swapchain {
            "swapchain-bound"
        } else {
            "AHB"
        },
        nd_to_u64(real)
    );
    true
}

// ---- Swapchain-bound wrapper images ----

/// Create a swapchain-bound wrapper image (`VkImageSwapchainCreateInfoKHR`).
///
/// # Safety
/// `ci`, `sc`, `alloc`, and `p_image` must be valid Vulkan pointers.
#[expect(
    clippy::too_many_lines,
    reason = "validates VkImageSwapchainCreateInfoKHR and builds swapchain wrapper state"
)]
pub(crate) unsafe fn sc_create_image(
    d: &Arc<DeviceState>,
    ci: &VkImageCreateInfo,
    sc: &VkImageSwapchainCreateInfoKHR,
    alloc: *const VkAllocationCallbacks,
    p_image: *mut VkImage,
) -> VkResult {
    const WHO: &str = "vkCreateImage(VkImageSwapchainCreateInfoKHR)";
    let swapchain = nd_to_u64(sc.swapchain);
    if !d.anb_enabled {
        log_err!(
            "{WHO}: swapchain 0x{swapchain:x}: an image bound to swapchain memory is implemented \
             over VK_ANDROID_native_buffer, which is not enabled on this device -> \
             VK_ERROR_EXTENSION_NOT_PRESENT"
        );
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    let bad_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT
        | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
        | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT
        | VK_IMAGE_CREATE_DISJOINT_BIT;
    if !anb_format_known(ci.format)
        || ci.imageType != VK_IMAGE_TYPE_2D
        || ci.extent.depth != 1
        || ci.mipLevels != 1
        || ci.arrayLayers != 1
        || ci.samples != VK_SAMPLE_COUNT_1_BIT
        || (ci.flags & bad_flags) != 0
    {
        log_err!(
            "{WHO}: swapchain 0x{swapchain:x}, VkFormat {}, type {} {}x{}x{}, {} mips, {} layers, \
             {} samples, flags 0x{:x}: a swapchain image here is a single-level, single-layer, \
             single-sample 2D gralloc buffer of a mapped format, never sparse/disjoint -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.format,
            ci.imageType,
            ci.extent.width,
            ci.extent.height,
            ci.extent.depth,
            ci.mipLevels,
            ci.arrayLayers,
            ci.samples,
            ci.flags
        );
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }

    let mut clean_ci = *ci;
    clean_ci.pNext = std::ptr::null();
    clean_ci.pQueueFamilyIndices = std::ptr::null();
    let mut view_formats = Vec::new();
    let mut has_stencil_usage = false;
    let mut stencil_usage: VkImageUsageFlags = 0;

    let mut cur = ci.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR => {}
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO => {
                // SAFETY: matched `VkImageFormatListCreateInfo`.
                let l = unsafe { &*cur.cast::<VkImageFormatListCreateInfo>() };
                if l.viewFormatCount > 0 && view_formats.is_empty() && !l.pViewFormats.is_null() {
                    let count = usize_from_u32(l.viewFormatCount);
                    // SAFETY: `pViewFormats` has `viewFormatCount` entries.
                    view_formats =
                        unsafe { std::slice::from_raw_parts(l.pViewFormats, count) }.to_vec();
                }
            }
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {
                // SAFETY: matched `VkImageStencilUsageCreateInfo`.
                let su = unsafe { &*cur.cast::<VkImageStencilUsageCreateInfo>() };
                has_stencil_usage = true;
                stencil_usage = su.stencilUsage;
            }
            other => {
                log_err!(
                    "{WHO}: unsupported structure (sType {other}) chained next to \
                     VkImageSwapchainCreateInfoKHR -> VK_ERROR_FEATURE_NOT_PRESENT"
                );
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        cur = s.pNext.cast();
    }

    let qfi = if ci.sharingMode == VK_SHARING_MODE_CONCURRENT
        && ci.queueFamilyIndexCount > 0
        && !ci.pQueueFamilyIndices.is_null()
    {
        let count = usize_from_u32(ci.queueFamilyIndexCount);
        // SAFETY: `pQueueFamilyIndices` has `queueFamilyIndexCount` entries.
        unsafe { std::slice::from_raw_parts(ci.pQueueFamilyIndices, count) }.to_vec()
    } else {
        Vec::new()
    };

    let alloc_copy = if alloc.is_null() {
        None
    } else {
        // SAFETY: caller guarantees `alloc` points to valid `VkAllocationCallbacks`.
        Some(unsafe { *alloc })
    };

    let w = Arc::new(WrapperImage {
        kind: WrapperKind::Swapchain,
        dev: Arc::clone(d),
        real: AtomicU64::new(0),
        swapchain,
        ci: clean_ci,
        qfi,
        view_formats,
        has_stencil_usage,
        stencil_usage,
        external_format: false,
        alloc_copy,
        lock: Mutex::new(WrapperMutable {
            memory: nd_null(),
            modifier: 0,
            name: None,
            name_marker: false,
            pd: Vec::new(),
        }),
    });
    let handle = register_wrapper(Arc::clone(&w));
    log_trace!(
        "{WHO}: wrapper 0x{:x} for swapchain 0x{swapchain:x}, VkFormat {}, {}x{}, usage 0x{:x}, \
         flags 0x{:x}, tiling {}, sharing {} ({} families), {} view format(s); the ICD image is \
         created at the swapchain bind",
        nd_to_u64(handle),
        w.ci.format,
        w.ci.extent.width,
        w.ci.extent.height,
        w.ci.usage,
        w.ci.flags,
        w.ci.tiling,
        w.ci.sharingMode,
        w.ci.queueFamilyIndexCount,
        w.view_formats.len()
    );
    // SAFETY: caller guarantees `p_image` is writable.
    unsafe { *p_image = handle };
    VK_SUCCESS
}

/// Realise a swapchain-bound wrapper image on gralloc buffer `nb`.
///
/// # Safety
/// `nb` must point to a valid `VkNativeBufferANDROID` struct.
pub(crate) unsafe fn sc_bind(
    d: &Arc<DeviceState>,
    image: VkImage,
    nb: &VkNativeBufferANDROID,
    who: &str,
) -> VkResult {
    let Some(w) = wrapper_get(image) else {
        log_err!(
            "{who}: image 0x{:x} is not a swapchain-bound image of device {:p} -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE",
            nd_to_u64(image),
            d.handle
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    };
    if w.kind != WrapperKind::Swapchain || !Arc::ptr_eq(&w.dev, d) {
        log_err!(
            "{who}: image 0x{:x} is not a swapchain-bound image of device {:p} -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE",
            nd_to_u64(image),
            d.handle
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    let mut m = w
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !nd_is_null(w.real_image()) {
        log_err!(
            "{who}: image 0x{:x} (swapchain 0x{:x}) is already bound (ICD image 0x{:x}); an image \
             is bound once -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
            nd_to_u64(image),
            w.swapchain,
            nd_to_u64(w.real_image())
        );
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    let (img, mem) = match with_sc_icd_ci(&w, |ci| {
        // SAFETY: `ci` and `nb` are valid for the duration of `anb_import`.
        unsafe { anb_import(d, ci, nb, w.alloc_ptr(), who) }
    }) {
        Ok(pair) => pair,
        Err(r) => return r,
    };
    if is_wrapper_handle(nd_to_u64(img)) {
        log_err!(
            "{who}: the ICD returned VkImage 0x{:x}, which equals a live wrapper handle; \
             translation is now ambiguous",
            nd_to_u64(img)
        );
    }
    m.memory = mem;
    // SAFETY: `img` is a valid newly realised ICD image.
    unsafe { replay_object_state(&w, &m, img) };
    w.real.store(nd_to_u64(img), Ordering::Release);
    log_trace!(
        "{who}: image 0x{:x} (swapchain 0x{:x}) realised as ICD image 0x{:x} on gralloc handle \
         {:p}, imported memory 0x{:x}",
        nd_to_u64(image),
        w.swapchain,
        nd_to_u64(img),
        nb.handle,
        nd_to_u64(mem)
    );
    VK_SUCCESS
}

// ---- Memory allocation / free / export ----

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors VkMemoryAllocateInfo + dedicated image/buffer + extra pNext chain"
)]
unsafe fn import_dmabuf(
    d: &DeviceState,
    b: &GBuf<'_>,
    ded_image: VkImage,
    ded_buffer: VkBuffer,
    mem_type: u32,
    size: VkDeviceSize,
    extra: *const c_void,
    alloc: *const VkAllocationCallbacks,
    who: &str,
) -> Result<VkDeviceMemory, VkResult> {
    let Some(alloc_mem) = d.AllocateMemory else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let dup = match dup_fd_cloexec(b.fd) {
        Ok(f) => f,
        Err(e) => {
            log_err!(
                "{who}: dup of dma-buf fd {} failed: {}",
                b.fd,
                errno_desc(e)
            );
            return Err(if e == const_c_int(EMFILE) {
                VK_ERROR_TOO_MANY_OBJECTS
            } else {
                VK_ERROR_OUT_OF_HOST_MEMORY
            });
        }
    };
    let has_ded = !nd_is_null(ded_image) || !nd_is_null(ded_buffer);
    let ded = VkMemoryDedicatedAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        pNext: extra,
        image: ded_image,
        buffer: ded_buffer,
    };
    let imp = VkImportMemoryFdInfoKHR {
        sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        pNext: if has_ded {
            (&raw const ded).cast()
        } else {
            extra
        },
        handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        fd: dup.as_raw(),
    };
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: (&raw const imp).cast(),
        allocationSize: size,
        memoryTypeIndex: mem_type,
    };
    let mut out: VkDeviceMemory = nd_null();
    // SAFETY: `mai` chain is valid on the stack; on `VK_SUCCESS` the ICD owns `imp.fd`.
    let r = unsafe { alloc_mem(d.handle, &raw const mai, alloc, &raw mut out) };
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkAllocateMemory(import DMA_BUF{}, {size} B, type {mem_type}) -> {}; {}",
            if !nd_is_null(ded_image) {
                ", dedicated image"
            } else if !nd_is_null(ded_buffer) {
                ", dedicated buffer"
            } else {
                ""
            },
            vkr(r),
            b.facts()
        );
        return Err(r);
    }
    let _: std::ffi::c_int = dup.into_raw();
    Ok(out)
}

/// `vkAllocateMemory` intercept.
#[expect(
    clippy::too_many_lines,
    reason = "handles AHB import, AHB export, ASTC memory rewrite, and dedicated wrapper validation"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "local Vulkan handles mirror the C specification names"
)]
pub(crate) unsafe extern "C" fn nvhal_allocate_memory(
    device: VkDevice,
    ai_in: *const VkMemoryAllocateInfo,
    alloc: *const VkAllocationCallbacks,
    p_mem: *mut VkDeviceMemory,
) -> VkResult {
    guard_vk("vkAllocateMemory", || {
        let Some(d) = device_get(device) else {
            log_err!("vkAllocateMemory({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if ai_in.is_null() || p_mem.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let Some(alloc_mem) = d.AllocateMemory else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: caller guarantees `ai_in` is valid.
        let mut remapped_ai = unsafe { *ai_in };
        let ai: &VkMemoryAllocateInfo = if gputime::exp_mem_remap(&d, &mut remapped_ai) {
            &remapped_ai
        } else {
            // SAFETY: caller guarantees `ai_in` is valid.
            unsafe { &*ai_in }
        };

        let mut imp_ptr: Option<*const VkImportAndroidHardwareBufferInfoANDROID> = None;
        let mut exp_ptr: Option<*const VkExportMemoryAllocateInfo> = None;
        let mut ded_ptr: Option<*const VkMemoryDedicatedAllocateInfo> = None;
        let mut dednv_ptr: Option<*const VkDedicatedAllocationMemoryAllocateInfoNV> = None;

        let mut cur = ai.pNext;
        while !cur.is_null() {
            // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
            let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
            match s.sType {
                VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID => {
                    imp_ptr = Some(cur.cast());
                }
                VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO => {
                    exp_ptr = Some(cur.cast());
                }
                VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO => {
                    ded_ptr = Some(cur.cast());
                }
                VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_MEMORY_ALLOCATE_INFO_NV => {
                    dednv_ptr = Some(cur.cast());
                }
                _ => {}
            }
            cur = s.pNext.cast();
        }

        let exp_ahb = exp_ptr.is_some_and(|p| {
            // SAFETY: matched `VkExportMemoryAllocateInfo`.
            (unsafe { (*p).handleTypes }
                & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
                != 0
        });

        if (ded_ptr.is_some() || dednv_ptr.is_some()) && imp_ptr.is_none() && !exp_ahb {
            let mut storage = ChainStorage::<1024>::new();
            let mut rewritten = *ai;
            // SAFETY: `ai` and `storage` are valid.
            match unsafe { astc::rewrite_alloc_info(ai, &mut rewritten, &mut storage) } {
                astc::AllocRewrite::Error => return VK_ERROR_OUT_OF_HOST_MEMORY,
                astc::AllocRewrite::Rewritten => {
                    // SAFETY: `rewritten` and `storage` stay live for the ICD call.
                    return unsafe { alloc_mem(device, &raw const rewritten, alloc, p_mem) };
                }
                astc::AllocRewrite::Unchanged => {}
            }
        }

        let mut w = ded_ptr.and_then(|p| {
            // SAFETY: matched `VkMemoryDedicatedAllocateInfo`.
            wrapper_get(unsafe { (*p).image })
        });
        if w.is_none() {
            w = dednv_ptr.and_then(|p| {
                // SAFETY: matched `VkDedicatedAllocationMemoryAllocateInfoNV`.
                wrapper_get(unsafe { (*p).image })
            });
        }
        if imp_ptr.is_none() && !exp_ahb && w.is_none() {
            // SAFETY: forwarding non-AHB allocation directly to the ICD.
            return unsafe { alloc_mem(device, &raw const *ai, alloc, p_mem) };
        }
        if (imp_ptr.is_some() || exp_ahb) && !d.ahb_enabled {
            log_err!(
                "vkAllocateMemory: an AHB import/export, but \
                 VK_ANDROID_external_memory_android_hardware_buffer is not enabled on this device \
                 -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        if let Some(ref w_arc) = w
            && w_arc.kind == WrapperKind::Swapchain
        {
            log_err!(
                "vkAllocateMemory: dedicated allocation for swapchain-bound image \
                 (VkImageSwapchainCreateInfoKHR), which gets its memory from the swapchain \
                 (vkBindImageMemory2 + VkBindImageMemorySwapchainInfoKHR) -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE"
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }

        let who = if imp_ptr.is_some() {
            "vkAllocateMemory(AHB import)"
        } else if exp_ahb {
            "vkAllocateMemory(AHB export)"
        } else {
            "vkAllocateMemory"
        };
        if imp_ptr.is_none() && !exp_ahb {
            log_err!(
                "{who}: dedicated allocation for AHB image without \
                 VkImportAndroidHardwareBufferInfoANDROID or an AHB export: an AHB image can only \
                 be bound to its buffer's memory -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        if imp_ptr.is_some() && exp_ahb {
            log_err!(
                "{who}: importing and exporting an AHB in one allocation -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE"
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        if let Some(ep) = exp_ptr
            && exp_ahb
        {
            // SAFETY: matched `VkExportMemoryAllocateInfo`.
            let htypes = unsafe { (*ep).handleTypes };
            if (htypes & !VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) != 0 {
                log_err!(
                    "{who}: export handleTypes 0x{htypes:x} mix AHB with other types; not \
                     implemented -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
                );
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
        }

        let ded_buffer: VkBuffer = if let Some(dp) = ded_ptr {
            // SAFETY: matched `VkMemoryDedicatedAllocateInfo`.
            unsafe { (*dp).buffer }
        } else if let Some(dp) = dednv_ptr {
            // SAFETY: matched `VkDedicatedAllocationMemoryAllocateInfoNV`.
            unsafe { (*dp).buffer }
        } else {
            nd_null()
        };

        // Rebuild optional carry-along structs.
        let mut flags_s: VkMemoryAllocateFlagsInfo;
        let mut prio_s: VkMemoryPriorityAllocateInfoEXT;
        let mut cap_s: VkMemoryOpaqueCaptureAddressAllocateInfo;
        let mut extra: *const c_void = std::ptr::null();
        let mut cur = ai.pNext;
        while !cur.is_null() {
            // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
            let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
            match s.sType {
                VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID
                | VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO
                | VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO
                | VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_MEMORY_ALLOCATE_INFO_NV => {}
                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO => {
                    // SAFETY: matched `VkMemoryAllocateFlagsInfo`.
                    flags_s = unsafe { *cur.cast::<VkMemoryAllocateFlagsInfo>() };
                    flags_s.pNext = extra;
                    extra = (&raw const flags_s).cast();
                }
                VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT => {
                    // SAFETY: matched `VkMemoryPriorityAllocateInfoEXT`.
                    prio_s = unsafe { *cur.cast::<VkMemoryPriorityAllocateInfoEXT>() };
                    prio_s.pNext = extra;
                    extra = (&raw const prio_s).cast();
                }
                VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO => {
                    // SAFETY: matched `VkMemoryOpaqueCaptureAddressAllocateInfo`.
                    cap_s = unsafe { *cur.cast::<VkMemoryOpaqueCaptureAddressAllocateInfo>() };
                    cap_s.pNext = extra;
                    extra = (&raw const cap_s).cast();
                }
                other => {
                    log_err!(
                        "{who}: structure sType {other} next to the AHB import/export is not \
                         implemented -> VK_ERROR_INVALID_EXTERNAL_HANDLE"
                    );
                    return VK_ERROR_INVALID_EXTERNAL_HANDLE;
                }
            }
            cur = s.pNext.cast();
        }

        let fns = ahb_fns();
        let (Some(ahb_alloc), Some(ahb_acquire), Some(ahb_release)) =
            (fns.allocate, fns.acquire, fns.release)
        else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };

        let mut buf: *mut AHardwareBuffer = std::ptr::null_mut();
        let owned: bool;
        if exp_ahb {
            let Some(ref w_arc) = w else {
                log_err!(
                    "{who}: exporting an AHB without a dedicated AHB image (a BLOB for a \
                     VkBuffer, or no dedicated object) is not implemented -> \
                     VK_ERROR_OUT_OF_DEVICE_MEMORY"
                );
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            };
            let ahb_fmt = vk_to_ahb_format(w_arc.ci.format);
            if ahb_fmt == 0 {
                log_err!(
                    "{who}: exporting an AHB for VkFormat {} (YUV): allocating NV12/P010 from \
                     Vulkan is not implemented -> VK_ERROR_OUT_OF_DEVICE_MEMORY",
                    w_arc.ci.format
                );
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            let desc = AHardwareBuffer_Desc {
                width: w_arc.ci.extent.width,
                height: w_arc.ci.extent.height,
                layers: w_arc.ci.arrayLayers,
                format: ahb_fmt,
                usage: vk_to_ahb_usage(w_arc.ci.flags, w_arc.ci.usage),
                stride: 0,
                rfu0: 0,
                rfu1: 0,
            };
            // SAFETY: `desc` is valid and `buf` is writable out storage.
            let rc = unsafe { ahb_alloc(&raw const desc, &raw mut buf) };
            if rc != 0 || buf.is_null() {
                log_err!(
                    "{who}: AHardwareBuffer_allocate({}x{}, {} layer(s), format 0x{:x}, usage \
                     0x{:x}) -> {rc} -> VK_ERROR_OUT_OF_DEVICE_MEMORY",
                    desc.width,
                    desc.height,
                    desc.layers,
                    desc.format,
                    desc.usage
                );
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            owned = true;
        } else {
            // SAFETY: `imp_ptr` is `Some` when `!exp_ahb`.
            buf = unsafe { (*imp_ptr.expect("imp_ptr present")).buffer };
            owned = false;
        }

        let release_if_owned = |owned: bool, buf: *mut AHardwareBuffer| {
            if owned && !buf.is_null() {
                // SAFETY: releasing the reference allocated above on error.
                unsafe { ahb_release(buf) };
            }
        };

        // SAFETY: `buf` is a live `AHardwareBuffer` pointer.
        let b = match unsafe { gbuf_get(buf, who) } {
            Ok(b) => b,
            Err(r) => {
                release_if_owned(owned, buf);
                return r;
            }
        };
        if imp_ptr.is_some() && ai.allocationSize != b.size {
            log_err!(
                "{who}: allocationSize {}, but vkGetAndroidHardwareBufferPropertiesANDROID \
                 reports {} for this buffer (VUID-VkMemoryAllocateInfo-allocationSize-02383) -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE",
                ai.allocationSize,
                b.size
            );
            release_if_owned(owned, buf);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }

        let Some(get_fd_props) = d.GetMemoryFdPropertiesKHR else {
            release_if_owned(owned, buf);
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let mut fdp = VkMemoryFdPropertiesKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: std::ptr::null_mut(),
            memoryTypeBits: 0,
        };
        // SAFETY: `b.fd` is a valid open dma-buf descriptor.
        let r = unsafe {
            get_fd_props(
                d.handle,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                b.fd,
                &raw mut fdp,
            )
        };
        if r != VK_SUCCESS {
            log_err!(
                "{who}: ICD vkGetMemoryFdPropertiesKHR(DMA_BUF) -> {}; {}",
                vkr(r),
                b.facts()
            );
            release_if_owned(owned, buf);
            return r;
        }

        let mem: VkDeviceMemory;
        if let Some(ref w_arc) = w {
            let Some(get_reqs2) = d.anb_GetImageMemoryRequirements2 else {
                release_if_owned(owned, buf);
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            let Some(destroy_img) = d.DestroyImage else {
                release_if_owned(owned, buf);
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            let mut m = w_arc
                .lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !nd_is_null(w_arc.real_image()) {
                log_err!("{who}: AHB image already has memory -> VK_ERROR_INVALID_EXTERNAL_HANDLE");
                release_if_owned(owned, buf);
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            // SAFETY: `w_arc`, `b`, and `alloc` are valid.
            let real = match unsafe { realise(w_arc, &mut m, &b, alloc, who) } {
                Ok(img) => img,
                Err(r) => {
                    release_if_owned(owned, buf);
                    return r;
                }
            };
            let mut mr = VkMemoryRequirements2 {
                sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                pNext: std::ptr::null_mut(),
                memoryRequirements: VkMemoryRequirements {
                    size: 0,
                    alignment: 0,
                    memoryTypeBits: 0,
                },
            };
            let mri = VkImageMemoryRequirementsInfo2 {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
                pNext: std::ptr::null(),
                image: real,
            };
            // SAFETY: `mri` and `mr` are valid stack structs.
            unsafe { get_reqs2(d.handle, &raw const mri, &raw mut mr) };
            let bits = fdp.memoryTypeBits & mr.memoryRequirements.memoryTypeBits;
            let type_bit = 1u32.checked_shl(ai.memoryTypeIndex).unwrap_or(0);
            let imp_res = if b.size < mr.memoryRequirements.size || (bits & type_bit) == 0 {
                log_err!(
                    "{who}: the image needs {} B in memory types 0x{:x}, the dma-buf has {} B in \
                     types 0x{:x}, the app asked for type {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                    mr.memoryRequirements.size,
                    mr.memoryRequirements.memoryTypeBits,
                    b.size,
                    fdp.memoryTypeBits,
                    ai.memoryTypeIndex
                );
                Err(VK_ERROR_INVALID_EXTERNAL_HANDLE)
            } else {
                // SAFETY: `b`, `real`, `extra`, and `alloc` are valid.
                unsafe {
                    import_dmabuf(
                        &d,
                        &b,
                        real,
                        nd_null(),
                        ai.memoryTypeIndex,
                        mr.memoryRequirements.size,
                        extra,
                        alloc,
                        who,
                    )
                }
            };
            match imp_res {
                Ok(imported) => {
                    m.memory = imported;
                    // SAFETY: `real` is valid and newly created.
                    unsafe { replay_object_state(w_arc, &m, real) };
                    w_arc.real.store(nd_to_u64(real), Ordering::Release);
                    mem = imported;
                }
                Err(r) => {
                    // SAFETY: destroying the ICD image we just created on import failure.
                    unsafe { destroy_img(d.handle, real, alloc) };
                    release_if_owned(owned, buf);
                    return r;
                }
            }
        } else {
            if !b.blob {
                log_err!(
                    "{who}: an image-format AHB (format 0x{:x}) imported without \
                     VkMemoryDedicatedAllocateInfo.image: the spec requires the dedicated image \
                     for non-BLOB buffers (VUID-VkMemoryAllocateInfo-pNext-02384) -> \
                     VK_ERROR_INVALID_EXTERNAL_HANDLE",
                    b.desc.format
                );
                release_if_owned(owned, buf);
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            let type_bit = 1u32.checked_shl(ai.memoryTypeIndex).unwrap_or(0);
            if (fdp.memoryTypeBits & type_bit) == 0 {
                log_err!(
                    "{who}: memory type {} is not allowed for this dma-buf (types 0x{:x}) -> \
                     VK_ERROR_INVALID_EXTERNAL_HANDLE",
                    ai.memoryTypeIndex,
                    fdp.memoryTypeBits
                );
                release_if_owned(owned, buf);
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            // SAFETY: `b`, `ded_buffer`, `extra`, and `alloc` are valid.
            mem = match unsafe {
                import_dmabuf(
                    &d,
                    &b,
                    nd_null(),
                    ded_buffer,
                    ai.memoryTypeIndex,
                    ai.allocationSize,
                    extra,
                    alloc,
                    who,
                )
            } {
                Ok(m) => m,
                Err(r) => {
                    release_if_owned(owned, buf);
                    return r;
                }
            };
        }

        if !owned {
            // SAFETY: holding a reference on the imported AHB for the lifetime of `mem`.
            unsafe { ahb_acquire(buf) };
        }
        let rec = Arc::new(AhbMem {
            dev: Arc::clone(&d),
            buffer: buf,
            image: Mutex::new(w.clone()),
        });
        AHB_MEMS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(nd_to_u64(mem), rec);

        log_trace!(
            "{who}: memory 0x{:x} <- {}, type {} (dma-buf types 0x{:x}), AHB {buf:p}; {}",
            nd_to_u64(mem),
            if w.is_some() {
                "dedicated ICD image of the AHB image"
            } else if !nd_is_null(ded_buffer) {
                "dedicated buffer"
            } else {
                "plain BLOB import"
            },
            ai.memoryTypeIndex,
            fdp.memoryTypeBits,
            b.facts()
        );
        // SAFETY: caller guarantees `p_mem` is writable.
        unsafe { *p_mem = mem };
        VK_SUCCESS
    })
}

/// `vkFreeMemory` intercept.
pub(crate) unsafe extern "C" fn nvhal_free_memory(
    device: VkDevice,
    memory: VkDeviceMemory,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkFreeMemory", || {
        let Some(d) = device_get(device) else {
            log_err!("vkFreeMemory({device:p}): not a device created through this HAL");
            return;
        };
        let rec = if nd_is_null(memory) {
            None
        } else {
            AHB_MEMS
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&nd_to_u64(memory))
        };
        if let Some(free_mem) = d.FreeMemory {
            // SAFETY: forwarding `vkFreeMemory` to the ICD.
            unsafe { free_mem(device, memory, alloc) };
        }
        if let Some(m) = rec {
            if let Some(w) = m
                .image
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                w.lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .memory = nd_null();
            }
            if let Some(release) = ahb_fns().release {
                // SAFETY: releasing the AHB reference owned by `m`.
                unsafe { release(m.buffer) };
            }
            log_trace!(
                "vkFreeMemory: AHB memory 0x{:x} freed, AHB {:p} released",
                nd_to_u64(memory),
                m.buffer
            );
        }
    });
}

/// `vkGetMemoryAndroidHardwareBufferANDROID` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_memory_ahb_android(
    device: VkDevice,
    info: *const VkMemoryGetAndroidHardwareBufferInfoANDROID,
    p_buffer: *mut *mut AHardwareBuffer,
) -> VkResult {
    guard_vk("vkGetMemoryAndroidHardwareBufferANDROID", || {
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetMemoryAndroidHardwareBufferANDROID({device:p}): not a device created \
                 through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if !d.ahb_enabled {
            log_err!(
                "vkGetMemoryAndroidHardwareBufferANDROID({device:p}): the extension is not \
                 enabled on this device"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if info.is_null() || p_buffer.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `info` is valid.
        let mem = unsafe { (*info).memory };
        let rec = AHB_MEMS
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&nd_to_u64(mem))
            .cloned();
        let Some(m) = rec else {
            log_err!(
                "vkGetMemoryAndroidHardwareBufferANDROID: memory 0x{:x} was not imported from or \
                 exported as an AHB -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                nd_to_u64(mem)
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        if let Some(acquire) = ahb_fns().acquire {
            // Spec: returns a new reference in addition to the memory's own reference.
            // SAFETY: `m.buffer` is a live `AHardwareBuffer`.
            unsafe { acquire(m.buffer) };
        }
        // SAFETY: caller guarantees `p_buffer` is writable.
        unsafe { *p_buffer = m.buffer };
        VK_SUCCESS
    })
}

// ---- Bind translation ----

/// Translate wrapper images in `infos` to their realised ICD images. Returns `Ok(None)` when no
/// entry needed rewriting.
pub(crate) fn translate_binds(
    infos: &[VkBindImageMemoryInfo],
) -> Result<Option<Vec<VkBindImageMemoryInfo>>, VkResult> {
    if no_wrappers() {
        return Ok(None);
    }
    let mut out: Option<Vec<VkBindImageMemoryInfo>> = None;
    for (i, info) in infos.iter().enumerate() {
        let Some(w) = wrapper_get(info.image) else {
            continue;
        };
        if w.kind == WrapperKind::Swapchain {
            log_err!(
                "vkBindImageMemory: image 0x{:x} was created with VkImageSwapchainCreateInfoKHR; \
                 it can only be bound with vkBindImageMemory2 + VkBindImageMemorySwapchainInfoKHR \
                 (memory 0x{:x} given) -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                nd_to_u64(info.image),
                nd_to_u64(info.memory)
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        let real = w.real_image();
        let expected_mem = w
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .memory;
        if nd_is_null(real)
            || nd_to_u64(expected_mem) != nd_to_u64(info.memory)
            || info.memoryOffset != 0
        {
            log_err!(
                "vkBindImageMemory: AHB image 0x{:x} bound to memory 0x{:x} offset {}, but it can \
                 only be bound at offset 0 to the memory its buffer was imported into (0x{:x}) -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE",
                nd_to_u64(info.image),
                nd_to_u64(info.memory),
                info.memoryOffset,
                nd_to_u64(expected_mem)
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        let vec = out.get_or_insert_with(|| infos.to_vec());
        vec[i].image = real;
    }
    Ok(out)
}

/// `vkBindImageMemory` intercept.
pub(crate) unsafe extern "C" fn nvhal_bind_image_memory(
    device: VkDevice,
    image: VkImage,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
) -> VkResult {
    guard_vk("vkBindImageMemory", || {
        let Some(d) = device_get(device) else {
            log_err!("vkBindImageMemory({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if let Some(r) = astc::bind1(&d, image, memory, offset) {
            return r;
        }
        let bi = VkBindImageMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            pNext: std::ptr::null(),
            image,
            memory,
            memoryOffset: offset,
        };
        let target_image = match translate_binds(&[bi]) {
            Ok(Some(v)) => v[0].image,
            Ok(None) => image,
            Err(r) => return r,
        };
        let Some(bind_fn) = d.xl.BindImageMemory else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding `vkBindImageMemory` with translated image handle.
        unsafe { bind_fn(device, target_image, memory, offset) }
    })
}

// ---- Properties & format queries ----

unsafe fn ahb_format_props(
    d: &DeviceState,
    b: &GBuf<'_>,
    who: &str,
) -> Result<(VkFormat, u64, VkFormatFeatureFlags2), VkResult> {
    if b.blob {
        log_err!(
            "{who}: a BLOB buffer has no image format (format properties chained) -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE"
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let g_modifier = b.g.format_modifier;
    // SAFETY: `d.inst` and `d.physical_device` are valid.
    let f = unsafe { modifier_features(&d.inst, d.physical_device, b.format, g_modifier) };
    if f == 0 {
        log_err!(
            "{who}: the ICD lists modifier 0x{g_modifier:016x} for no use of VkFormat {}; {} -> \
             VK_ERROR_INVALID_EXTERNAL_HANDLE",
            b.format,
            b.facts()
        );
        return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let fmt = if b.yuv {
        let chroma = VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT
            | VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT;
        if (f & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) == 0 || (f & chroma) == 0 {
            log_err!(
                "{who}: the ICD's LINEAR features for VkFormat {} are 0x{f:x}, without \
                 SAMPLED_IMAGE or a chroma-sample location; {} -> VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.format,
                b.facts()
            );
            return Err(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        }
        VK_FORMAT_UNDEFINED
    } else {
        b.format
    };
    let ext = u64::from(b.format);
    Ok((fmt, ext, f))
}

fn yuv_suggest(b: &GBuf<'_>, who: &str) -> (VkSamplerYcbcrModelConversion, VkSamplerYcbcrRange) {
    let g = b.g;
    let fd = if g.num_planes < DRV_MAX_FDS {
        g.fds[usize_from_u32(g.num_planes)]
    } else {
        -1
    };
    let mut ds: i32 = 0;
    let min_size = u64_from_usize(CROS_MD_DATASPACE_OFFSET + 4);
    let reserved_size = g.reserved_region_size;
    if fd >= 0
        && reserved_size >= min_size
        && let Ok(map_len) = usize::try_from(reserved_size)
    {
        match mmap_read_i32(fd, map_len, CROS_MD_DATASPACE_OFFSET) {
            Ok(v) => ds = v,
            Err(e) => {
                log_warn!(
                    "{who}: mmap of the gralloc metadata region (fd {fd}, {reserved_size} B) \
                     failed ({}); suggesting BT.709 narrow",
                    errno_desc(e)
                );
                return (
                    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                    VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
                );
            }
        }
    }
    let (model, range) = dataspace_to_ycbcr(ds);
    log_trace!(
        "{who}: dataspace 0x{:x} -> suggested model {model} range {range}",
        ds.cast_unsigned()
    );
    (model, range)
}

#[inline]
fn ahb_bit(v: impl Into<u64>) -> u64 {
    v.into()
}

/// `vkGetAndroidHardwareBufferPropertiesANDROID` intercept.
#[expect(
    clippy::too_many_lines,
    reason = "populates allocationSize, memoryTypeBits, format properties, and YCbCr metadata in one pass"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "local Vulkan handles mirror the C specification names"
)]
pub(crate) unsafe extern "C" fn nvhal_get_ahb_properties_android(
    device: VkDevice,
    buffer: *const AHardwareBuffer,
    p_ptr: *mut VkAndroidHardwareBufferPropertiesANDROID,
) -> VkResult {
    guard_vk("vkGetAndroidHardwareBufferPropertiesANDROID", || {
        const WHO: &str = "vkGetAndroidHardwareBufferPropertiesANDROID";
        let Some(d) = device_get(device) else {
            log_err!("{WHO}({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if !d.ahb_enabled {
            log_err!("{WHO}({device:p}): the extension is not enabled on this device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if p_ptr.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `buffer` is supplied by the Vulkan caller.
        let b = match unsafe { gbuf_get(buffer, WHO) } {
            Ok(b) => b,
            Err(r) => return r,
        };
        let gpu_usage_mask = ahb_bit(AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE)
            | ahb_bit(AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER)
            | ahb_bit(AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER);
        if (b.desc.usage & gpu_usage_mask) == 0 {
            log_err!(
                "{WHO}: the buffer has no AHARDWAREBUFFER_USAGE_GPU_* usage \
                 (VUID-vkGetAndroidHardwareBufferPropertiesANDROID-buffer-01884); {} -> \
                 VK_ERROR_INVALID_EXTERNAL_HANDLE",
                b.facts()
            );
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        let Some(get_fd_props) = d.GetMemoryFdPropertiesKHR else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let mut fdp = VkMemoryFdPropertiesKHR {
            sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            pNext: std::ptr::null_mut(),
            memoryTypeBits: 0,
        };
        // SAFETY: `b.fd` is a valid dma-buf descriptor.
        let r = unsafe {
            get_fd_props(
                device,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                b.fd,
                &raw mut fdp,
            )
        };
        if r != VK_SUCCESS {
            log_err!(
                "{WHO}: ICD vkGetMemoryFdPropertiesKHR(DMA_BUF) -> {}; {}",
                vkr(r),
                b.facts()
            );
            return if r == VK_ERROR_OUT_OF_HOST_MEMORY {
                r
            } else {
                VK_ERROR_INVALID_EXTERNAL_HANDLE
            };
        }

        let mut fmt: VkFormat = VK_FORMAT_UNDEFINED;
        let mut ext: u64 = 0;
        let mut feat: VkFormatFeatureFlags2 = 0;
        let mut fmt_done = false;

        // SAFETY: caller guarantees `p_ptr` points to a valid mutable `VkAndroidHardwareBufferPropertiesANDROID`.
        let p = unsafe { &mut *p_ptr };
        let mut cur = p.pNext.cast::<VkBaseOutStructure>();
        while !cur.is_null() {
            // SAFETY: `cur` walks a valid mutable `pNext` chain.
            let s = unsafe { &mut *cur };
            if (s.sType == VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID
                || s.sType == VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID)
                && !fmt_done
            {
                // SAFETY: `d` and `b` are valid.
                let (rf, re, rfeat) = match unsafe { ahb_format_props(&d, &b, WHO) } {
                    Ok(v) => v,
                    Err(e) => return e,
                };
                fmt = rf;
                ext = re;
                feat = rfeat;
                fmt_done = true;
            }
            match s.sType {
                VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID => {
                    // SAFETY: matched `VkAndroidHardwareBufferFormatPropertiesANDROID`.
                    let f = unsafe {
                        &mut *cur.cast::<VkAndroidHardwareBufferFormatPropertiesANDROID>()
                    };
                    let (comp, mut model, mut range, xo, yo) = ycbcr_identity();
                    if b.yuv {
                        let (ym, yr) = yuv_suggest(&b, WHO);
                        model = ym;
                        range = yr;
                    }
                    f.format = fmt;
                    f.externalFormat = ext;
                    f.formatFeatures = u32::try_from(feat & 0x7fff_ffff).unwrap_or(0);
                    f.samplerYcbcrConversionComponents = comp;
                    f.suggestedYcbcrModel = model;
                    f.suggestedYcbcrRange = range;
                    f.suggestedXChromaOffset = xo;
                    f.suggestedYChromaOffset = yo;
                }
                VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID => {
                    // SAFETY: matched `VkAndroidHardwareBufferFormatProperties2ANDROID`.
                    let f = unsafe {
                        &mut *cur.cast::<VkAndroidHardwareBufferFormatProperties2ANDROID>()
                    };
                    let (comp, mut model, mut range, xo, yo) = ycbcr_identity();
                    if b.yuv {
                        let (ym, yr) = yuv_suggest(&b, WHO);
                        model = ym;
                        range = yr;
                    }
                    f.format = fmt;
                    f.externalFormat = ext;
                    f.formatFeatures = feat;
                    f.samplerYcbcrConversionComponents = comp;
                    f.suggestedYcbcrModel = model;
                    f.suggestedYcbcrRange = range;
                    f.suggestedXChromaOffset = xo;
                    f.suggestedYChromaOffset = yo;
                }
                VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_RESOLVE_PROPERTIES_ANDROID => {
                    // SAFETY: matched `VkAndroidHardwareBufferFormatResolvePropertiesANDROID`.
                    let f = unsafe {
                        &mut *cur.cast::<VkAndroidHardwareBufferFormatResolvePropertiesANDROID>()
                    };
                    f.colorAttachmentFormat = VK_FORMAT_UNDEFINED;
                }
                _ => {}
            }
            cur = s.pNext;
        }

        p.allocationSize = b.size;
        p.memoryTypeBits = fdp.memoryTypeBits;
        log_trace!(
            "{WHO}: allocationSize {}, memoryTypeBits 0x{:x}, VkFormat {fmt}, externalFormat \
             {ext}, features2 0x{feat:x}; {}",
            b.size,
            fdp.memoryTypeBits,
            b.facts()
        );
        VK_SUCCESS
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "handles AHB usage chain unlinking, ASTC interception, and DMA_BUF modifier intersection"
)]
unsafe fn gpdifp2_impl(
    pd: VkPhysicalDevice,
    info_ptr: *const VkPhysicalDeviceImageFormatInfo2,
    p_ptr: *mut VkImageFormatProperties2,
    khr: bool,
) -> VkResult {
    const WHO: &str = "vkGetPhysicalDeviceImageFormatProperties2(AHB)";
    let Some(inst) = physdev_instance(pd) else {
        log_err!(
            "vkGetPhysicalDeviceImageFormatProperties2({pd:p}): physical device was not \
             enumerated through this HAL"
        );
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let f = if khr {
        inst.GPDIFP2_khr
    } else {
        inst.GPDIFP2_core
    };
    let Some(gpdifp2) = f else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if info_ptr.is_null() || p_ptr.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    // SAFETY: `info.pNext` is a valid Vulkan chain.
    let ei_ptr = unsafe {
        chain_find::<VkPhysicalDeviceExternalImageFormatInfo>(
            info.pNext,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        )
    };
    let is_ahb = ei_ptr.is_some_and(|e| {
        // SAFETY: matched `VkPhysicalDeviceExternalImageFormatInfo`.
        unsafe {
            (*e).handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
        }
    });

    // Unlink VkAndroidHardwareBufferUsageANDROID from `p->pNext` before calling ICD.
    let mut prev: *mut VkBaseOutStructure = p_ptr.cast();
    let mut us: *mut VkBaseOutStructure = std::ptr::null_mut();
    // SAFETY: `p_ptr` heads a valid mutable `pNext` chain.
    let mut cur = unsafe { (*prev).pNext };
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid mutable `pNext` chain.
        let s = unsafe { &mut *cur };
        if s.sType == VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID {
            us = cur;
            break;
        }
        prev = cur;
        cur = s.pNext;
    }
    if !us.is_null() {
        // SAFETY: `us` is a valid node in the caller's mutable `pNext` chain.
        let us_next = unsafe { (*us).pNext };
        // SAFETY: unlinking `us` from `prev` temporarily before calling the ICD.
        unsafe { (*prev).pNext = us_next };
    }

    let r: VkResult;
    if !is_ahb {
        // SAFETY: `inst`, `pd`, `info`, and `p_ptr` are valid.
        if let Some(astc_r) = unsafe { astc::gpdifp2(&inst, pd, info, p_ptr, gpdifp2) } {
            r = astc_r;
        } else {
            // SAFETY: forwarding unmodified non-AHB query to the ICD.
            r = unsafe { gpdifp2(pd, info_ptr, p_ptr) };
        }
    } else if !is_available() {
        report_unavailable();
        r = VK_ERROR_FORMAT_NOT_SUPPORTED;
    } else {
        // SAFETY: `info.pNext` is a valid Vulkan chain.
        let has_mi = unsafe {
            chain_find::<VkPhysicalDeviceImageDrmFormatModifierInfoEXT>(
                info.pNext,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            )
        }
        .is_some();
        let bad_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT
            | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
            | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT
            | VK_IMAGE_CREATE_DISJOINT_BIT;
        let mods = if has_mi
            || (info.tiling != VK_IMAGE_TILING_OPTIMAL && info.tiling != VK_IMAGE_TILING_LINEAR)
        {
            log_trace!(
                "{WHO}: tiling {}: the buffer's layout decides an AHB image's tiling; only \
                 OPTIMAL/LINEAR are answered -> VK_ERROR_FORMAT_NOT_SUPPORTED",
                info.tiling
            );
            Vec::new()
        } else if vk_to_ahb_format(info.format) == 0 {
            log_trace!(
                "{WHO}: VkFormat {} has no AHB format the gralloc allocates -> \
                 VK_ERROR_FORMAT_NOT_SUPPORTED",
                info.format
            );
            Vec::new()
        } else if info.type_ != VK_IMAGE_TYPE_2D || (info.flags & bad_flags) != 0 {
            log_trace!(
                "{WHO}: type {} flags 0x{:x} not implemented for AHB images -> \
                 VK_ERROR_FORMAT_NOT_SUPPORTED",
                info.type_,
                info.flags
            );
            Vec::new()
        } else {
            // SAFETY: `inst` and `pd` are valid.
            let m = unsafe {
                gralloc_modifiers(
                    &inst,
                    pd,
                    info.format,
                    info.tiling == VK_IMAGE_TILING_LINEAR,
                )
            };
            if m.is_empty() {
                log_trace!(
                    "{WHO}: the ICD lists no {} modifier the gralloc would pick for VkFormat {} \
                     -> VK_ERROR_FORMAT_NOT_SUPPORTED",
                    if info.tiling == VK_IMAGE_TILING_LINEAR {
                        "LINEAR"
                    } else {
                        "block-linear"
                    },
                    info.format
                );
            }
            m
        };

        let mut acc = ImageFormatPropsAccumulator::new();
        let mut res = if mods.is_empty() {
            VK_ERROR_FORMAT_NOT_SUPPORTED
        } else {
            VK_SUCCESS
        };
        let mut storage = ChainStorage::<1024>::new();
        for &m in &mods {
            if res != VK_SUCCESS {
                break;
            }
            let mut dm = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
                pNext: std::ptr::null(),
                drmFormatModifier: m,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: std::ptr::null(),
            };
            let de = VkPhysicalDeviceExternalImageFormatInfo {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
                pNext: (&raw const dm).cast(),
                handleType: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let mut q = *info;
            q.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
            let drop_node = ei_ptr.map_or(std::ptr::null(), <*const _>::cast);
            // SAFETY: `de -> dm` and `storage` outlive `gpdifp2`.
            let Some(new_next) = (unsafe {
                chain_replace(
                    info.pNext,
                    drop_node,
                    (&raw const de).cast(),
                    Some(&mut dm.pNext),
                    &mut storage,
                    WHO,
                )
            }) else {
                res = VK_ERROR_FORMAT_NOT_SUPPORTED;
                break;
            };
            q.pNext = new_next;
            // SAFETY: `q` and `p_ptr` are valid.
            res = unsafe { gpdifp2(pd, &raw const q, p_ptr) };
            if res == VK_ERROR_FORMAT_NOT_SUPPORTED
                && m == HAL_SYS_DRM_FORMAT_MOD_LINEAR
                && (q.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0
            {
                q.usage &= !VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
                // SAFETY: `q` and `p_ptr` are valid.
                res = unsafe { gpdifp2(pd, &raw const q, p_ptr) };
            }
            if res != VK_SUCCESS {
                log_trace!(
                    "{WHO}: VkFormat {} usage 0x{:x} flags 0x{:x}: modifier 0x{m:016x} -> {}",
                    info.format,
                    info.usage,
                    info.flags,
                    vkr(res)
                );
                break;
            }
            // SAFETY: `gpdifp2` wrote `(*p_ptr).imageFormatProperties`.
            acc.intersect(unsafe { &(*p_ptr).imageFormatProperties });
        }

        // SAFETY: `p_ptr` is valid for writes.
        let p = unsafe { &mut *p_ptr };
        if res == VK_SUCCESS {
            let final_props = acc.finish_ahb();
            p.imageFormatProperties = final_props;
            // SAFETY: `p.pNext` is a valid mutable chain.
            if let Some(ep_ptr) = unsafe {
                crate::chain::chain_find_mut::<VkExternalImageFormatProperties>(
                    p.pNext,
                    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
                )
            } {
                // SAFETY: matched `VkExternalImageFormatProperties`.
                unsafe {
                    (*ep_ptr).externalMemoryProperties = VkExternalMemoryProperties {
                        externalMemoryFeatures: VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT
                            | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
                            | VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT,
                        exportFromImportedHandleTypes:
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
                        compatibleHandleTypes:
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID,
                    };
                }
            }
            log_trace!(
                "{WHO}: VkFormat {} tiling {} usage 0x{:x} flags 0x{:x}: supported over {} \
                 modifier(s), max {}x{}",
                info.format,
                info.tiling,
                info.usage,
                info.flags,
                mods.len(),
                final_props.maxExtent.width,
                final_props.maxExtent.height
            );
        } else {
            p.imageFormatProperties = VkImageFormatProperties {
                maxExtent: VkExtent3D {
                    width: 0,
                    height: 0,
                    depth: 0,
                },
                maxMipLevels: 0,
                maxArrayLayers: 0,
                sampleCounts: 0,
                maxResourceSize: 0,
            };
        }
        r = res;
    }

    if !us.is_null() {
        // SAFETY: relinking `us` back into the caller's mutable `pNext` chain.
        unsafe { (*prev).pNext = us };
        let usage_val = if r == VK_SUCCESS {
            vk_to_ahb_usage(info.flags, info.usage)
        } else {
            0
        };
        // SAFETY: `us` was matched as `VkAndroidHardwareBufferUsageANDROID` by `sType`.
        unsafe {
            (*us.cast::<VkAndroidHardwareBufferUsageANDROID>()).androidHardwareBufferUsage =
                usage_val;
        }
    }
    r
}

/// `vkGetPhysicalDeviceImageFormatProperties2` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_image_format_properties2(
    pd: VkPhysicalDevice,
    i: *const VkPhysicalDeviceImageFormatInfo2,
    p: *mut VkImageFormatProperties2,
) -> VkResult {
    guard_vk("vkGetPhysicalDeviceImageFormatProperties2", || {
        // SAFETY: caller passes valid `VkPhysicalDeviceImageFormatInfo2` and output struct.
        unsafe { gpdifp2_impl(pd, i, p, false) }
    })
}

/// `vkGetPhysicalDeviceImageFormatProperties2KHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_image_format_properties2_khr(
    pd: VkPhysicalDevice,
    i: *const VkPhysicalDeviceImageFormatInfo2,
    p: *mut VkImageFormatProperties2,
) -> VkResult {
    guard_vk("vkGetPhysicalDeviceImageFormatProperties2KHR", || {
        // SAFETY: caller passes valid `VkPhysicalDeviceImageFormatInfo2` and output struct.
        unsafe { gpdifp2_impl(pd, i, p, true) }
    })
}

unsafe fn gpdebp_impl(
    pd: VkPhysicalDevice,
    info_ptr: *const VkPhysicalDeviceExternalBufferInfo,
    p_ptr: *mut VkExternalBufferProperties,
    khr: bool,
) {
    let Some(inst) = physdev_instance(pd) else {
        log_err!(
            "vkGetPhysicalDeviceExternalBufferProperties({pd:p}): physical device was not \
             enumerated through this HAL"
        );
        if !p_ptr.is_null() {
            // SAFETY: caller guarantees `p_ptr` is writable.
            unsafe {
                (*p_ptr).externalMemoryProperties = VkExternalMemoryProperties {
                    externalMemoryFeatures: 0,
                    exportFromImportedHandleTypes: 0,
                    compatibleHandleTypes: 0,
                };
            }
        }
        return;
    };
    let f = if khr {
        inst.GPDEBP_khr
    } else {
        inst.GPDEBP_core
    };
    let Some(gpdebp) = f else {
        return;
    };
    if info_ptr.is_null() || p_ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info_ptr` is valid.
    let info = unsafe { &*info_ptr };
    if info.handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID {
        // SAFETY: forwarding non-AHB external buffer query directly to ICD.
        unsafe { gpdebp(pd, info_ptr, p_ptr) };
        return;
    }
    let mut q = *info;
    q.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    // SAFETY: querying ICD with `DMA_BUF` handle type.
    unsafe { gpdebp(pd, &raw const q, p_ptr) };
    // SAFETY: `p_ptr` is writable.
    let e = unsafe { &mut (*p_ptr).externalMemoryProperties };
    let imp = is_available()
        && (e.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
    e.externalMemoryFeatures = if imp {
        VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
    } else {
        0
    };
    e.compatibleHandleTypes = if imp {
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
    } else {
        0
    };
    e.exportFromImportedHandleTypes = if imp {
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID
    } else {
        0
    };
    log_trace!(
        "vkGetPhysicalDeviceExternalBufferProperties(AHB, usage 0x{:x}) -> features 0x{:x} \
         (from the ICD's DMA_BUF answer)",
        info.usage,
        e.externalMemoryFeatures
    );
}

/// `vkGetPhysicalDeviceExternalBufferProperties` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_external_buffer_properties(
    pd: VkPhysicalDevice,
    i: *const VkPhysicalDeviceExternalBufferInfo,
    p: *mut VkExternalBufferProperties,
) {
    guard_void("vkGetPhysicalDeviceExternalBufferProperties", || {
        // SAFETY: caller passes valid external-buffer query pointers.
        unsafe { gpdebp_impl(pd, i, p, false) };
    });
}

/// `vkGetPhysicalDeviceExternalBufferPropertiesKHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_external_buffer_properties_khr(
    pd: VkPhysicalDevice,
    i: *const VkPhysicalDeviceExternalBufferInfo,
    p: *mut VkExternalBufferProperties,
) {
    guard_void("vkGetPhysicalDeviceExternalBufferPropertiesKHR", || {
        // SAFETY: caller passes valid external-buffer query pointers.
        unsafe { gpdebp_impl(pd, i, p, true) };
    });
}

// ---- Buffers & YCbCr conversions ----

/// True when `ci` chains `VkExternalMemoryBufferCreateInfo` with the AHB handle bit.
pub(crate) unsafe fn buffer_ci_is_ahb(ci: *const VkBufferCreateInfo) -> bool {
    if ci.is_null() {
        return false;
    }
    // SAFETY: caller guarantees `ci` is valid.
    let p_next = unsafe { (*ci).pNext };
    // SAFETY: `p_next` is a valid Vulkan chain.
    unsafe {
        chain_find::<VkExternalMemoryBufferCreateInfo>(
            p_next,
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        )
    }
    .is_some_and(|e| {
        // SAFETY: matched `VkExternalMemoryBufferCreateInfo`.
        (unsafe { (*e).handleTypes }
            & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            != 0
    })
}

/// Rewrite an AHB `VkBufferCreateInfo` to `DMA_BUF` into `(out_ci, ext_node, storage)`.
///
/// # Safety
/// `ci` must be a valid AHB `VkBufferCreateInfo`; `ext_node` and `storage` must outlive `out_ci`.
pub(crate) unsafe fn buffer_ci_translate<const N: usize>(
    ci: &VkBufferCreateInfo,
    out_ci: &mut VkBufferCreateInfo,
    ext_node: &mut VkExternalMemoryBufferCreateInfo,
    storage: &mut ChainStorage<N>,
) -> VkResult {
    // SAFETY: `ci.pNext` is a valid Vulkan chain.
    let Some(e_ptr) = (unsafe {
        chain_find::<VkExternalMemoryBufferCreateInfo>(
            ci.pNext,
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        )
    }) else {
        return VK_ERROR_FEATURE_NOT_PRESENT;
    };
    // SAFETY: matched `VkExternalMemoryBufferCreateInfo`.
    let e = unsafe { *e_ptr };
    *ext_node = e;
    ext_node.handleTypes = (e.handleTypes
        & !VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
        | VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    *out_ci = *ci;
    // SAFETY: `ext_node` and `storage` outlive `out_ci.pNext`.
    let Some(new_next) = (unsafe {
        chain_replace(
            ci.pNext,
            e_ptr.cast(),
            (&raw const *ext_node).cast(),
            Some(&mut ext_node.pNext),
            storage,
            "vkCreateBuffer(AHB)",
        )
    }) else {
        return VK_ERROR_FEATURE_NOT_PRESENT;
    };
    out_ci.pNext = new_next;
    VK_SUCCESS
}

/// `vkCreateBuffer` intercept.
pub(crate) unsafe extern "C" fn nvhal_create_buffer(
    device: VkDevice,
    ci_ptr: *const VkBufferCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_buffer: *mut VkBuffer,
) -> VkResult {
    guard_vk("vkCreateBuffer", || {
        let Some(d) = device_get(device) else {
            log_err!("vkCreateBuffer({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(create_buf) = d.xl.CreateBuffer else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `ci_ptr` is supplied by the Vulkan caller.
        if !unsafe { buffer_ci_is_ahb(ci_ptr) } {
            // SAFETY: forwarding non-AHB buffer creation to the ICD.
            return unsafe { create_buf(device, ci_ptr, alloc, p_buffer) };
        }
        // SAFETY: `ci_ptr` is non-null (verified by `buffer_ci_is_ahb`).
        let ci = unsafe { &*ci_ptr };
        let mut t = *ci;
        let mut ext_node = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: 0,
        };
        let mut storage = ChainStorage::<1024>::new();
        // SAFETY: `t`, `ext_node`, and `storage` live on the stack across `create_buf`.
        let r = unsafe { buffer_ci_translate(ci, &mut t, &mut ext_node, &mut storage) };
        if r != VK_SUCCESS {
            return r;
        }
        // SAFETY: `t` and its chain storage are live for the ICD call.
        let r = unsafe { create_buf(device, &raw const t, alloc, p_buffer) };
        log_trace!(
            "vkCreateBuffer(AHB handle type -> DMA_BUF, {} B, usage 0x{:x}) -> {}",
            ci.size,
            ci.usage,
            vkr(r)
        );
        r
    })
}

unsafe fn create_ycbcr_impl(
    device: VkDevice,
    ci_ptr: *const VkSamplerYcbcrConversionCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkSamplerYcbcrConversion,
    khr: bool,
) -> VkResult {
    let Some(d) = device_get(device) else {
        log_err!(
            "vkCreateSamplerYcbcrConversion({device:p}): not a device created through this HAL"
        );
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let f = if khr {
        d.xl.CreateSamplerYcbcrConversionKHR
    } else {
        d.xl.CreateSamplerYcbcrConversion
    };
    let Some(create_fn) = f else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if ci_ptr.is_null() {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    // SAFETY: caller guarantees `ci_ptr` is valid.
    let ci = unsafe { &*ci_ptr };
    // SAFETY: `ci.pNext` is a valid Vulkan chain.
    let Some(xf_ptr) = (unsafe {
        chain_find::<VkExternalFormatANDROID>(ci.pNext, VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID)
    }) else {
        // SAFETY: forwarding unmodified YCbCr conversion creation to the ICD.
        return unsafe { create_fn(device, ci_ptr, alloc, out) };
    };
    // SAFETY: matched `VkExternalFormatANDROID`.
    let ext_fmt_u64 = unsafe { (*xf_ptr).externalFormat };
    let mut t = *ci;
    if ext_fmt_u64 != 0 {
        let ext_vk = u32::try_from(ext_fmt_u64).unwrap_or(u32::MAX);
        if ci.format != VK_FORMAT_UNDEFINED || !external_format_ok(ext_vk) {
            log_err!(
                "vkCreateSamplerYcbcrConversion: externalFormat {ext_fmt_u64} with format {} is \
                 not an external format of this HAL -> VK_ERROR_OUT_OF_HOST_MEMORY",
                ci.format
            );
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        t.format = ext_vk;
    }
    let mut storage = ChainStorage::<1024>::new();
    // SAFETY: `xf_ptr` is in `ci.pNext` and `storage` outlives `create_fn`.
    let Some(new_next) = (unsafe {
        chain_replace(
            ci.pNext,
            xf_ptr.cast(),
            std::ptr::null(),
            None,
            &mut storage,
            "vkCreateSamplerYcbcrConversion",
        )
    }) else {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    };
    t.pNext = new_next;
    // SAFETY: `t` and `storage` are live for the ICD call.
    let r = unsafe { create_fn(device, &raw const t, alloc, out) };
    log_trace!(
        "vkCreateSamplerYcbcrConversion: VkExternalFormatANDROID({ext_fmt_u64}) -> format {} -> {}",
        t.format,
        vkr(r)
    );
    r
}

/// `vkCreateSamplerYcbcrConversion` intercept.
pub(crate) unsafe extern "C" fn nvhal_create_sampler_ycbcr_conversion(
    device: VkDevice,
    ci: *const VkSamplerYcbcrConversionCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkSamplerYcbcrConversion,
) -> VkResult {
    guard_vk("vkCreateSamplerYcbcrConversion", || {
        // SAFETY: caller passes valid YCbCr create info and output pointer.
        unsafe { create_ycbcr_impl(device, ci, alloc, out, false) }
    })
}

/// `vkCreateSamplerYcbcrConversionKHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_create_sampler_ycbcr_conversion_khr(
    device: VkDevice,
    ci: *const VkSamplerYcbcrConversionCreateInfo,
    alloc: *const VkAllocationCallbacks,
    out: *mut VkSamplerYcbcrConversion,
) -> VkResult {
    guard_vk("vkCreateSamplerYcbcrConversionKHR", || {
        // SAFETY: caller passes valid YCbCr create info and output pointer.
        unsafe { create_ycbcr_impl(device, ci, alloc, out, true) }
    })
}

// ---- Probe requirements without a buffer ----

#[expect(
    clippy::too_many_arguments,
    reason = "forwards wrapper image creation metadata to temporary modifier-list probe"
)]
unsafe fn probe_requirements(
    d: &DeviceState,
    ci_base: &VkImageCreateInfo,
    qfi: &[u32],
    view_formats: &[VkFormat],
    has_stencil_usage: bool,
    stencil_usage: VkImageUsageFlags,
    out: &mut VkMemoryRequirements2,
    who: &str,
) {
    out.memoryRequirements = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `d.inst` and `d.physical_device` are valid.
    let mods = unsafe {
        gralloc_modifiers(
            &d.inst,
            d.physical_device,
            ci_base.format,
            ci_base.tiling == VK_IMAGE_TILING_LINEAR,
        )
    };
    if mods.is_empty() {
        log_err!(
            "{who}: no modifier for VkFormat {}; requirements are zero",
            ci_base.format
        );
        return;
    }
    let (Some(create_img), Some(get_reqs2), Some(destroy_img)) = (
        d.CreateImage,
        d.anb_GetImageMemoryRequirements2,
        d.DestroyImage,
    ) else {
        return;
    };
    let zeros = [0u32; 2];
    let mut img: VkImage = nd_null();
    let r = with_icd_ci(
        ci_base,
        qfi,
        view_formats,
        has_stencil_usage,
        stencil_usage,
        0,
        0,
        &zeros,
        &zeros,
        Some(&mods),
        |ci| {
            let mut usage = ci.usage;
            // SAFETY: `ci` is valid.
            if unsafe { effective_usage(d, ci, mods[0], &mut usage, who) } != VK_SUCCESS {
                log_warn!(
                    "{who}: the ICD refuses usage 0x{:x} for modifier 0x{:016x}; probing anyway",
                    usage,
                    mods[0]
                );
            }
            ci.usage = usage;
            // SAFETY: `ci` and its stack `pNext` chain are live for `vkCreateImage`.
            unsafe { create_img(d.handle, &raw const *ci, std::ptr::null(), &raw mut img) }
        },
    );
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkCreateImage(probe, {} modifiers) -> {}; requirements are zero",
            mods.len(),
            vkr(r)
        );
        return;
    }
    let mri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: std::ptr::null(),
        image: img,
    };
    // SAFETY: `mri` and `out` are valid.
    unsafe { get_reqs2(d.handle, &raw const mri, &raw mut *out) };
    // SAFETY: destroying the temporary probe image.
    unsafe { destroy_img(d.handle, img, std::ptr::null()) };
    // SAFETY: `out.pNext` is a valid mutable Vulkan chain.
    if let Some(dr_ptr) = unsafe {
        crate::chain::chain_find_mut::<VkMemoryDedicatedRequirements>(
            out.pNext,
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        )
    } {
        // SAFETY: matched `VkMemoryDedicatedRequirements` by `sType`.
        let dr = unsafe { &mut *dr_ptr };
        dr.prefersDedicatedAllocation = VK_TRUE;
        dr.requiresDedicatedAllocation = VK_TRUE;
    }
    log_warn!(
        "{who}: memory requirements of an AHB image before it has memory are not defined by the \
         spec (VUID-VkImageMemoryRequirementsInfo2-image-01897: the image must be bound); \
         answering from a probe image ({} gralloc modifiers): {} B, alignment {}, types 0x{:x}. \
         The import uses vkGetAndroidHardwareBufferPropertiesANDROID's allocationSize",
        mods.len(),
        out.memoryRequirements.size,
        out.memoryRequirements.alignment,
        out.memoryRequirements.memoryTypeBits
    );
}

unsafe fn sc_probe_requirements(w: &WrapperImage, out: &mut VkMemoryRequirements2, who: &str) {
    out.memoryRequirements = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    let d = &w.dev;
    let (Some(create_img), Some(get_reqs2), Some(destroy_img)) = (
        d.CreateImage,
        d.anb_GetImageMemoryRequirements2,
        d.DestroyImage,
    ) else {
        return;
    };
    let mut img: VkImage = nd_null();
    let r = with_sc_icd_ci(w, |ci| {
        // SAFETY: `ci` is valid for `vkCreateImage`.
        unsafe { create_img(d.handle, &raw const *ci, w.alloc_ptr(), &raw mut img) }
    });
    if r != VK_SUCCESS {
        log_err!(
            "{who}: ICD vkCreateImage(probe, tiling {}, usage 0x{:x}, flags 0x{:x}) -> {}; \
             requirements are zero",
            w.ci.tiling,
            w.ci.usage,
            w.ci.flags,
            vkr(r)
        );
        return;
    }
    let mri = VkImageMemoryRequirementsInfo2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        pNext: std::ptr::null(),
        image: img,
    };
    // SAFETY: `mri` and `out` are valid.
    unsafe { get_reqs2(d.handle, &raw const mri, &raw mut *out) };
    // SAFETY: destroying the temporary probe image.
    unsafe { destroy_img(d.handle, img, w.alloc_ptr()) };
    log_trace!(
        "{who}: swapchain-bound image before its bind: answering from a probe image (tiling {}): \
         {} B, alignment {}, types 0x{:x}",
        w.ci.tiling,
        out.memoryRequirements.size,
        out.memoryRequirements.alignment,
        out.memoryRequirements.memoryTypeBits
    );
}

/// Answer `vkGetImageMemoryRequirements[2]` for an unrealised wrapper image.
///
/// # Safety
/// `out` must point to a valid writable `VkMemoryRequirements2`.
pub(crate) unsafe fn image_requirements(
    _d: &DeviceState,
    image: VkImage,
    out: &mut VkMemoryRequirements2,
) {
    let Some(w) = wrapper_get(image) else {
        return;
    };
    if w.kind == WrapperKind::Swapchain {
        // SAFETY: `w` and `out` are valid.
        unsafe {
            sc_probe_requirements(
                &w,
                out,
                "vkGetImageMemoryRequirements(swapchain-bound image before its bind)",
            );
        }
    } else {
        // SAFETY: `w` and `out` are valid.
        unsafe {
            probe_requirements(
                &w.dev,
                &w.ci,
                &w.qfi,
                &w.view_formats,
                w.has_stencil_usage,
                w.stencil_usage,
                out,
                "vkGetImageMemoryRequirements(AHB image without memory)",
            );
        }
    }
}

/// Answer `vkGetDeviceImageMemoryRequirements[KHR]` for an AHB `VkImageCreateInfo`.
///
/// # Safety
/// `ci` and `out` must be valid Vulkan pointers.
pub(crate) unsafe fn ci_requirements(
    d: &DeviceState,
    ci: &VkImageCreateInfo,
    out: &mut VkMemoryRequirements2,
) {
    out.memoryRequirements = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    // SAFETY: `ci` is valid.
    if let Ok(parsed) = unsafe { parse_ahb_ci(ci, "vkGetDeviceImageMemoryRequirements(AHB)") } {
        // SAFETY: `d` and `out` are valid.
        unsafe {
            probe_requirements(
                d,
                &parsed.ci,
                &parsed.qfi,
                &parsed.view_formats,
                parsed.has_stencil_usage,
                parsed.stencil_usage,
                out,
                "vkGetDeviceImageMemoryRequirements(AHB)",
            );
        }
    }
}

// ---- Pre-realisation private data & debug name ----

/// Store private data on an unrealised wrapper image (`true` if `handle` is a wrapper).
pub(crate) fn set_private_data(handle: u64, slot: VkPrivateDataSlot, data: u64) -> bool {
    let Some(w) = wrapper_get_u64(handle) else {
        return false;
    };
    let slot_key = nd_to_u64(slot);
    let mut m = w
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = m.pd.iter_mut().find(|e| e.0 == slot_key) {
        entry.1 = data;
    } else {
        m.pd.push((slot_key, data));
    }
    true
}

/// Read private data from an unrealised wrapper image (`Some(data)` if `handle` is a wrapper).
pub(crate) fn get_private_data(handle: u64, slot: VkPrivateDataSlot) -> Option<u64> {
    let w = wrapper_get_u64(handle)?;
    let slot_key = nd_to_u64(slot);
    let m = w
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let val = m.pd.iter().find(|e| e.0 == slot_key).map_or(0, |e| e.1);
    Some(val)
}

/// Store a debug object name on an unrealised wrapper image (`true` if `handle` is a wrapper).
///
/// # Safety
/// If `name` is non-null, it must point to a valid NUL-terminated C string.
pub(crate) unsafe fn set_object_name(handle: u64, name: *const c_char, is_marker: bool) -> bool {
    let Some(w) = wrapper_get_u64(handle) else {
        return false;
    };
    let copied = if name.is_null() {
        None
    } else {
        // SAFETY: caller guarantees `name` is a valid NUL-terminated C string.
        Some(unsafe { std::ffi::CStr::from_ptr(name) }.to_owned())
    };
    let mut m = w
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    m.name = copied;
    m.name_marker = is_marker;
    true
}

// ---- Device lifetime teardown ----

/// Clean up any wrappers or AHB memory records leaked by the app at `vkDestroyDevice`.
///
/// # Safety
/// Must be called from `nvhal_destroy_device` while `d.handle` is still valid.
pub(crate) unsafe fn device_teardown(d: &Arc<DeviceState>, _alloc: *const VkAllocationCallbacks) {
    let mut leaked_wrappers = Vec::new();
    if !no_wrappers() {
        let mut map = WRAPPERS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, w| {
            if Arc::ptr_eq(&w.dev, d) {
                leaked_wrappers.push(Arc::clone(w));
                false
            } else {
                true
            }
        });
    }
    if !leaked_wrappers.is_empty() {
        WRAPPER_COUNT.fetch_sub(leaked_wrappers.len(), Ordering::Release);
        log_err!(
            "vkDestroyDevice: {} AHB / swapchain-bound image(s) were not destroyed; dropping \
             records and freeing any swapchain-bound imported memory",
            leaked_wrappers.len()
        );
        for w in leaked_wrappers {
            if w.kind == WrapperKind::Swapchain {
                let mut m = w
                    .lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !nd_is_null(m.memory) {
                    let real = w.real_image();
                    if !nd_is_null(real)
                        && let Some(destroy_img) = d.DestroyImage
                    {
                        // SAFETY: destroying leaked swapchain ICD image before device destroy.
                        unsafe { destroy_img(d.handle, real, w.alloc_ptr()) };
                    }
                    if let Some(free_mem) = d.FreeMemory {
                        // SAFETY: freeing leaked swapchain imported memory before device destroy.
                        unsafe { free_mem(d.handle, m.memory, w.alloc_ptr()) };
                    }
                    m.memory = nd_null();
                }
            }
        }
    }

    let mut leaked_mems = Vec::new();
    {
        let mut map = AHB_MEMS
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, m| {
            if Arc::ptr_eq(&m.dev, d) {
                leaked_mems.push(Arc::clone(m));
                false
            } else {
                true
            }
        });
    }
    if !leaked_mems.is_empty() {
        log_err!(
            "vkDestroyDevice: {} AHB-backed memory object(s) were not freed; their AHBs are \
             released",
            leaked_mems.len()
        );
        if let Some(release) = ahb_fns().release {
            for m in leaked_mems {
                // SAFETY: releasing leaked AHB reference.
                unsafe { release(m.buffer) };
            }
        }
    }
}
