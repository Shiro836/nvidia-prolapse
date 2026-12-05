// SPDX-License-Identifier: MIT
//! Device-level HAL entry points: extension filtering, `vkCreateDevice` / `vkDestroyDevice`,
//! queue-timeline startup (for the proprietary NVIDIA `SYNC_FD` export defect), dispatchable
//! magic validation for queues and command buffers, and
//! `VkPhysicalDevicePresentationPropertiesANDROID`.
//!
//! Global device/queue maps live in `crate::state`; one-shot diagnostic flags use `AtomicBool`.

use std::{
    ffi::{CStr, c_char, c_void},
    fmt::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use hal_logic::{
    ext::{
        AHB_REQUIRED_EXTS, ANB_REQUIRED_EXTS, MISSING_LIB_REMEDY, PRIORITY_REMEDY,
        REQUIRED_EXTS_1_0, acquire_wait_flags, ahb_missing_ext, anb_missing_ext,
        global_priority_name, is_device_ext_exposed, is_device_ext_hidden,
        is_device_ext_missing_lib, is_device_ext_priority,
    },
    handle::{vk_api_major, vk_api_minor, vk_make_api_version},
    registry,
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
    ahb, anb, astc,
    chain::chain_find,
    diag::{guard_vk, guard_void, log_err, log_info, log_trace, log_warn, vkr},
    gputime, imgxlate,
    nd::{c_buf_to_string, c_ptr_to_string, dispatch_check, write_c_str_buf},
    os::{cast_pfn, monotonic_now_ms},
    state::{
        CsFns, DeviceMutable, DeviceState, EmulState, InstanceState, XlFns, cmd_device_forget,
        cmd_track, device_del, device_get, device_put, icd_gipa, physdev_instance, queue_put,
    },
};
#[cfg(not(feature = "source-rm"))]
use crate::{
    nd::nd_null,
    os::{close_raw_fd, poll_fd_in},
};

const ANB_EXT: &str = "VK_ANDROID_native_buffer";
const AHB_EXT: &str = "VK_ANDROID_external_memory_android_hardware_buffer";
#[cfg(not(feature = "source-rm"))]
const START_TIMEOUT_MS: std::ffi::c_int = 5000;

/// Check whether `name` appears in an extension properties slice.
pub(crate) fn ext_in(list: &[VkExtensionProperties], name: &str) -> bool {
    list.iter()
        .any(|p| c_buf_to_string(&p.extensionName) == name)
}

/// Fill a Vulkan two-call enumeration output buffer (`pCount` / `pProps`).
///
/// # Safety
/// `p_count` must point to a valid `u32`; if `p_props` is non-null, it must point to at least
/// `*p_count` writable `VkExtensionProperties` elements.
pub(crate) unsafe fn fill_ext_props(
    src: &[VkExtensionProperties],
    p_count: *mut u32,
    p_props: *mut VkExtensionProperties,
) -> VkResult {
    let total = u32::try_from(src.len()).unwrap_or(u32::MAX);
    if p_props.is_null() {
        // SAFETY: caller guarantees `p_count` is valid for writes.
        unsafe { *p_count = total };
        return VK_SUCCESS;
    }
    // SAFETY: caller guarantees `p_count` is valid for reads/writes.
    let cap = unsafe { *p_count };
    let count = cap.min(total);
    let count_usize = usize_from_u32(count);
    if count_usize > 0 {
        // SAFETY: `p_props` has room for at least `cap >= count` elements; `src` has `>= count`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p_props, count_usize) };
    }
    // SAFETY: caller guarantees `p_count` is valid for writes.
    unsafe { *p_count = count };
    if count < total {
        VK_INCOMPLETE
    } else {
        VK_SUCCESS
    }
}

fn anb_missing_hint(miss: &str) -> &'static str {
    if miss != "VK_EXT_external_memory_dma_buf" {
        return "";
    }
    #[cfg(feature = "source-rm")]
    {
        "; source NVK requires the Rust RM dma-buf import/export backend and \
         a matching source libdrm with access to the NVIDIA DRM render node"
    }
    #[cfg(all(not(feature = "source-rm"), target_os = "android"))]
    {
        "; NVIDIA's ICD only advertises it when both prerequisites hold: \
         libdrm.so.2 must be loadable from the ICD's namespace \
         (/vendor_extra/lib64/libdrm.so.2) and the NVIDIA render node must be present"
    }
    #[cfg(all(not(feature = "source-rm"), not(target_os = "android")))]
    {
        "; NVIDIA's ICD only advertises it when both prerequisites hold: \
         libdrm.so.2 must be loadable from the ICD's namespace \
         (the host's libdrm) and the NVIDIA render node must be present"
    }
}

fn icd_device_exts(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
) -> Result<Vec<VkExtensionProperties>, VkResult> {
    let Some(enum_fn) = inst.EnumerateDeviceExtensionProperties else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let mut props: Vec<VkExtensionProperties> = Vec::new();
    loop {
        let mut n: u32 = 0;
        // SAFETY: `enum_fn` is the ICD's valid `vkEnumerateDeviceExtensionProperties`.
        let r = unsafe { enum_fn(pd, std::ptr::null(), &raw mut n, std::ptr::null_mut()) };
        if r != VK_SUCCESS {
            log_err!("ICD vkEnumerateDeviceExtensionProperties -> {}", vkr(r));
            return Err(r);
        }
        let n_usize = usize_from_u32(n);
        props.clear();
        props.resize(n_usize, zero_ext_prop());
        // SAFETY: `props` has `n` writable `VkExtensionProperties` entries.
        let r = unsafe {
            enum_fn(
                pd,
                std::ptr::null(),
                &raw mut n,
                if n == 0 {
                    std::ptr::null_mut()
                } else {
                    props.as_mut_ptr()
                },
            )
        };
        if r == VK_INCOMPLETE {
            continue;
        }
        if r != VK_SUCCESS {
            log_err!("ICD vkEnumerateDeviceExtensionProperties -> {}", vkr(r));
            return Err(r);
        }
        props.truncate(usize_from_u32(n));
        return Ok(props);
    }
}

fn zero_ext_prop() -> VkExtensionProperties {
    VkExtensionProperties {
        extensionName: [0; 256],
        specVersion: 0,
    }
}

fn report_group_once(
    flag: &AtomicBool,
    names: &[String],
    pred: impl Fn(&str) -> bool,
    emit_msg: impl FnOnce(&str),
) {
    if flag.load(Ordering::Relaxed) {
        return;
    }
    let matched: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| pred(n))
        .collect();
    if matched.is_empty() || flag.swap(true, Ordering::Relaxed) {
        return;
    }
    let joined = matched.join(" ");
    emit_msg(&joined);
}

static ANB_MISS_REP: AtomicBool = AtomicBool::new(false);
static AHB_MISS_REP: AtomicBool = AtomicBool::new(false);
static MISSING_LIB_REP: AtomicBool = AtomicBool::new(false);
static PRIORITY_REP: AtomicBool = AtomicBool::new(false);
static UNKNOWN_REP: AtomicBool = AtomicBool::new(false);

/// `vkEnumerateDeviceExtensionProperties` intercept.
#[expect(
    clippy::too_many_lines,
    reason = "single pass over ICD extensions reporting one-shot diagnostics and appending Android extensions"
)]
pub(crate) unsafe extern "C" fn nvhal_enumerate_device_extension_properties(
    pd: VkPhysicalDevice,
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_props: *mut VkExtensionProperties,
) -> VkResult {
    guard_vk("vkEnumerateDeviceExtensionProperties", || {
        let Some(inst) = physdev_instance(pd) else {
            log_err!(
                "vkEnumerateDeviceExtensionProperties({pd:p}): physical device was not enumerated \
                 through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if !p_layer_name.is_null() {
            let Some(f) = inst.EnumerateDeviceExtensionProperties else {
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            // SAFETY: forwarding caller's layer enumeration arguments straight to the ICD.
            return unsafe { f(pd, p_layer_name, p_count, p_props) };
        }
        let icd = match icd_device_exts(&inst, pd) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let icd_names: Vec<String> = icd
            .iter()
            .map(|p| c_buf_to_string(&p.extensionName))
            .collect();
        let icd_refs: Vec<&str> = icd_names.iter().map(String::as_str).collect();

        if let Some(miss) = anb_missing_ext(&icd_refs, false)
            && !ANB_MISS_REP.swap(true, Ordering::Relaxed)
        {
            log_err!(
                "the ICD lacks {miss}, which {ANB_EXT} (VK_KHR_swapchain for apps) needs; \
                 vkCreateDevice with it will fail{} (reported once per process)",
                anb_missing_hint(miss)
            );
        }
        let amiss = ahb_missing_ext(&icd_refs, false);
        if let Some(miss) = amiss
            && !AHB_MISS_REP.swap(true, Ordering::Relaxed)
        {
            log_err!(
                "the ICD lacks {miss}, which {AHB_EXT} needs; the extension is not offered{} \
                 (reported once per process)",
                anb_missing_hint(miss)
            );
        }
        if !ahb::is_available() {
            ahb::report_unavailable();
        }
        report_group_once(
            &MISSING_LIB_REP,
            &icd_names,
            is_device_ext_missing_lib,
            |joined| {
                log_info!(
                    "hiding device extension(s) whose vkCreateDevice needs an NVIDIA library \
                     absent from the guest (VK_ERROR_INITIALIZATION_FAILED): {joined}. \
                     Remedy: {MISSING_LIB_REMEDY} (reported once per process)"
                );
            },
        );
        report_group_once(
            &PRIORITY_REP,
            &icd_names,
            is_device_ext_priority,
            |joined| {
                log_info!(
                    "hiding device extension(s) whose HIGH/REALTIME queue priority the ICD \
                     refuses to non-root processes (vkCreateDevice -> VK_ERROR_NOT_PERMITTED \
                     (-1000174001)): {joined}. Remedy: {PRIORITY_REMEDY} (reported once per process)"
                );
            },
        );
        report_group_once(
            &UNKNOWN_REP,
            &icd_names,
            |n| !registry::device_ext_known(n),
            |joined| {
                log_warn!(
                    "hiding device extension(s) unknown to this HAL's registry ({}): {joined}. \
                     Their commands cannot be checked for VkImage parameters, which AHB images \
                     need translated. Remedy: rebuild the HAL against a vk.xml that defines them \
                     (reported once per process)",
                    registry::REGISTRY_VERSION
                );
            },
        );

        let mut exposed: Vec<VkExtensionProperties> = Vec::with_capacity(icd.len() + 2);
        for (prop, name) in icd.iter().zip(icd_names.iter()) {
            if is_device_ext_exposed(name) {
                exposed.push(*prop);
            }
        }
        let mut anb_prop = zero_ext_prop();
        write_c_str_buf(&mut anb_prop.extensionName, ANB_EXT);
        anb_prop.specVersion = VK_ANDROID_NATIVE_BUFFER_SPEC_VERSION;
        exposed.push(anb_prop);

        if ahb::is_available() && amiss.is_none() {
            let mut ext_prop = zero_ext_prop();
            write_c_str_buf(&mut ext_prop.extensionName, AHB_EXT);
            ext_prop.specVersion = VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_SPEC_VERSION;
            exposed.push(ext_prop);
        }
        // SAFETY: `p_count` and `p_props` come directly from the Vulkan caller.
        unsafe { fill_ext_props(&exposed, p_count, p_props) }
    })
}

fn api_min(a: u32, b: u32) -> u32 {
    let ma = vk_make_api_version(0, vk_api_major(a), vk_api_minor(a), 0);
    let mb = vk_make_api_version(0, vk_api_major(b), vk_api_minor(b), 0);
    ma.min(mb)
}

fn add_name_cstr(
    names: &mut Vec<*const c_char>,
    owned: &mut Vec<std::ffi::CString>,
    name: &str,
) -> bool {
    for &p in names.iter() {
        // SAFETY: every pointer in `names` is a valid NUL-terminated C string.
        let s = unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("");
        if s == name {
            return false;
        }
    }
    if let Ok(cs) = std::ffi::CString::new(name) {
        let ptr = cs.as_ptr();
        owned.push(cs);
        names.push(ptr);
        return true;
    }
    false
}

fn add_prereq(
    names: &mut Vec<*const c_char>,
    owned: &mut Vec<std::ffi::CString>,
    name: &str,
    why: &str,
) -> bool {
    if is_device_ext_hidden(name) {
        log_err!(
            "vkCreateDevice: {why} needs {name}, which this HAL hides; refusing to enable it \
             behind the app's back"
        );
        return false;
    }
    if add_name_cstr(names, owned, name) {
        log_trace!("vkCreateDevice: {why}: also enabling {name}");
    }
    true
}

fn has_name_ptr(names: &[*const c_char], target: &str) -> bool {
    names.iter().any(|&p| {
        // SAFETY: every pointer in `names` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("") == target
    })
}

unsafe fn describe_device_ci(ci: &VkDeviceCreateInfo) -> String {
    let mut out = String::with_capacity(256);
    if write!(out, "{} queue create info(s):", ci.queueCreateInfoCount).is_err() {
        return out;
    }
    let q_count = usize_from_u32(ci.queueCreateInfoCount);
    if !ci.pQueueCreateInfos.is_null() {
        // SAFETY: caller guarantees `pQueueCreateInfos` has `queueCreateInfoCount` entries.
        let queues = unsafe { std::slice::from_raw_parts(ci.pQueueCreateInfos, q_count) };
        for q in queues {
            if write!(out, " [family {} x{}", q.queueFamilyIndex, q.queueCount).is_err() {
                return out;
            }
            if q.flags != 0 && write!(out, " flags 0x{:x}", q.flags).is_err() {
                return out;
            }
            // SAFETY: `q.pNext` is a valid Vulkan `pNext` chain.
            if let Some(gp_ptr) = unsafe {
                chain_find::<VkDeviceQueueGlobalPriorityCreateInfoKHR>(
                    q.pNext,
                    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
                )
            } {
                // SAFETY: `chain_find` matched `VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR`.
                let gp = unsafe { &*gp_ptr };
                if write!(
                    out,
                    " VkDeviceQueueGlobalPriorityCreateInfoKHR {} ({})",
                    global_priority_name(gp.globalPriority),
                    gp.globalPriority
                )
                .is_err()
                {
                    return out;
                }
            } else {
                out.push_str(" no global priority");
            }
            let mut cur = q.pNext;
            while !cur.is_null() {
                // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
                let b = unsafe { &*cur.cast::<VkBaseInStructure>() };
                if b.sType != VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
                    && write!(out, " +sType {}", b.sType).is_err()
                {
                    return out;
                }
                cur = b.pNext.cast();
            }
            out.push(']');
        }
    }
    out.push_str("; VkDeviceCreateInfo.pNext sTypes:");
    let mut n = 0u32;
    let mut cur = ci.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan `pNext` chain.
        let b = unsafe { &*cur.cast::<VkBaseInStructure>() };
        if write!(out, " {}", b.sType).is_err() {
            return out;
        }
        n += 1;
        cur = b.pNext.cast();
    }
    if n == 0 {
        out.push_str(" none");
    }
    if write!(
        out,
        "; pEnabledFeatures {}",
        if ci.pEnabledFeatures.is_null() {
            "NULL"
        } else {
            "set"
        }
    )
    .is_err()
    {
        return out;
    }
    out
}

#[cfg(not(feature = "source-rm"))]
struct QueueStartFns {
    submit: PFN_vkQueueSubmit,
    cfence: PFN_vkCreateFence,
    dfence: PFN_vkDestroyFence,
    fence_fd: PFN_vkGetFenceFdKHR,
    csem: PFN_vkCreateSemaphore,
    dsem: PFN_vkDestroySemaphore,
    sem_fd: PFN_vkGetSemaphoreFdKHR,
}

/// Establish the semaphore-timeline startup invariant on every created queue before the device is
/// handed to the app (proprietary NVIDIA driver workaround; skipped in `source-rm` builds).
#[cfg(not(feature = "source-rm"))]
#[expect(
    clippy::too_many_lines,
    reason = "single linear fence-or-semaphore SYNC_FD timeline probe and cleanup sequence"
)]
unsafe fn start_one_queue(
    dev: VkDevice,
    queue: VkQueue,
    fam: u32,
    idx: u32,
    use_fence: bool,
    alloc: *const VkAllocationCallbacks,
    fns: &QueueStartFns,
) -> VkResult {
    let mut fence: VkFence = nd_null();
    let mut sem: VkSemaphore = nd_null();
    let mut fd: std::ffi::c_int = -1;

    let mut si = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: std::ptr::null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: std::ptr::null(),
        pWaitDstStageMask: std::ptr::null(),
        commandBufferCount: 0,
        pCommandBuffers: std::ptr::null(),
        signalSemaphoreCount: 0,
        pSignalSemaphores: std::ptr::null(),
    };

    let fail_log = |what: &str, res: VkResult, sync_fd: std::ffi::c_int| {
        log_err!(
            "vkCreateDevice: starting the semaphore timeline of queue (family {fam}, index {idx}) \
             failed: {what} -> {}. Without it the queue's first exported sync_fd after an \
             imported-fence wait signals before the work it covers (AHB-CONTRACT.md §8); the \
             device is not created",
            vkr(res)
        );
        if sync_fd >= 0 {
            if poll_fd_in(sync_fd, START_TIMEOUT_MS, false).is_err() {
                // Best-effort wait before closing the failed timeline fd.
            }
            close_raw_fd(sync_fd);
        }
    };

    let Some(submit) = fns.submit else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };

    if use_fence {
        let (Some(cfence), Some(fence_fd)) = (fns.cfence, fns.fence_fd) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let export = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const export).cast(),
            flags: 0,
        };
        // SAFETY: `cfence` was validated non-null above.
        let r0 = unsafe { cfence(dev, &raw const fci, alloc, &raw mut fence) };
        if r0 != VK_SUCCESS {
            fail_log("vkCreateFence(exportable SYNC_FD)", r0, fd);
            return r0;
        }
        // SAFETY: empty submit on `queue` signalling `fence`.
        let r1 = unsafe { submit(queue, 1, &raw const si, fence) };
        if r1 != VK_SUCCESS {
            fail_log("vkQueueSubmit(empty, fence)", r1, fd);
            return r1;
        }
        let gi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: std::ptr::null(),
            fence,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        // SAFETY: exporting SYNC_FD from the fence just submitted.
        let r2 = unsafe { fence_fd(dev, &raw const gi, &raw mut fd) };
        if r2 != VK_SUCCESS {
            fail_log("vkGetFenceFdKHR(SYNC_FD)", r2, fd);
            return r2;
        }
    } else {
        let (Some(csem), Some(sem_fd)) = (fns.csem, fns.sem_fd) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let export = VkExportSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let sci = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const export).cast(),
            flags: 0,
        };
        // SAFETY: `csem` was validated non-null above.
        let r0 = unsafe { csem(dev, &raw const sci, alloc, &raw mut sem) };
        if r0 != VK_SUCCESS {
            fail_log("vkCreateSemaphore(exportable SYNC_FD)", r0, fd);
            return r0;
        }
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &raw const sem;
        // SAFETY: empty submit on `queue` signalling `sem`.
        let r1 = unsafe { submit(queue, 1, &raw const si, nd_null()) };
        if r1 != VK_SUCCESS {
            fail_log("vkQueueSubmit(empty, signal semaphore)", r1, fd);
            return r1;
        }
        let gi = VkSemaphoreGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            pNext: std::ptr::null(),
            semaphore: sem,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        // SAFETY: exporting SYNC_FD from the semaphore just submitted.
        let r2 = unsafe { sem_fd(dev, &raw const gi, &raw mut fd) };
        if r2 != VK_SUCCESS {
            fail_log("vkGetSemaphoreFdKHR(SYNC_FD)", r2, fd);
            return r2;
        }
    }

    if fd < 0 {
        let what = if use_fence {
            "vkGetFenceFdKHR(SYNC_FD) returned fd -1 (no fence was created, so the timeline is not started)"
        } else {
            "vkGetSemaphoreFdKHR(SYNC_FD) returned fd -1 (no fence was created, so the timeline is not started)"
        };
        let res = VK_ERROR_INITIALIZATION_FAILED;
        fail_log(what, res, fd);
        return res;
    }

    match poll_fd_in(fd, START_TIMEOUT_MS, false) {
        Ok(_) => {}
        Err((rc, _, _)) => {
            let what = if rc == 0 {
                "the empty submission's sync_fd did not signal within 5000 ms"
            } else {
                "poll() on the empty submission's sync_fd failed"
            };
            let res = VK_ERROR_INITIALIZATION_FAILED;
            fail_log(what, res, fd);
            return res;
        }
    }
    close_raw_fd(fd);
    if !crate::nd::nd_is_null(fence)
        && let Some(df) = fns.dfence
    {
        // SAFETY: `fence` completed and is destroyed with the same `alloc`.
        unsafe { df(dev, fence, alloc) };
    }
    if !crate::nd::nd_is_null(sem)
        && let Some(ds) = fns.dsem
    {
        // SAFETY: `sem` completed and is destroyed with the same `alloc`.
        unsafe { ds(dev, sem, alloc) };
    }
    VK_SUCCESS
}

#[cfg(feature = "source-rm")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the non-source-rm signature that can fail probing queue timelines"
)]
unsafe fn start_queue_timelines(
    _d: &DeviceState,
    _ci: &VkDeviceCreateInfo,
    _sem_ext: bool,
    _fence_ext: bool,
    _alloc: *const VkAllocationCallbacks,
) -> Result<u32, VkResult> {
    // Mesa's DRM syncobj path may validly export an already-signalled sync_file as fd -1.
    Ok(0)
}

#[cfg(not(feature = "source-rm"))]
unsafe fn start_queue_timelines(
    d: &DeviceState,
    ci: &VkDeviceCreateInfo,
    sem_ext: bool,
    fence_ext: bool,
    alloc: *const VkAllocationCallbacks,
) -> Result<u32, VkResult> {
    if !sem_ext && !fence_ext {
        return Ok(0);
    }
    let Some(gdpa) = d.inst.GetDeviceProcAddr else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let dev = d.handle;
    macro_rules! fetch {
        ($sym:literal) => {{
            // SAFETY: `gdpa` is valid for `dev`; `$sym` is NUL-terminated.
            let raw = unsafe { gdpa(dev, $sym.as_ptr()) };
            // SAFETY: `$sym` matches the target `PFN_vk*` signature per Vulkan spec.
            unsafe { cast_pfn(raw) }
        }};
    }
    let fns = QueueStartFns {
        submit: fetch!(c"vkQueueSubmit"),
        cfence: fetch!(c"vkCreateFence"),
        dfence: fetch!(c"vkDestroyFence"),
        fence_fd: if fence_ext {
            fetch!(c"vkGetFenceFdKHR")
        } else {
            None
        },
        csem: fetch!(c"vkCreateSemaphore"),
        dsem: fetch!(c"vkDestroySemaphore"),
        sem_fd: if fence_ext {
            None
        } else {
            fetch!(c"vkGetSemaphoreFdKHR")
        },
    };

    let missing = if fns.submit.is_none() {
        Some("vkQueueSubmit")
    } else if fence_ext && (fns.cfence.is_none() || fns.dfence.is_none() || fns.fence_fd.is_none())
    {
        Some("the fence entry points")
    } else if !fence_ext && (fns.csem.is_none() || fns.dsem.is_none() || fns.sem_fd.is_none()) {
        Some("the semaphore entry points")
    } else {
        None
    };
    if let Some(m) = missing {
        log_err!(
            "vkCreateDevice: the ICD returned NULL for {m} needed to start the queues' semaphore \
             timelines (AHB-CONTRACT.md §8) -> VK_ERROR_INITIALIZATION_FAILED"
        );
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    }

    let q_count = usize_from_u32(ci.queueCreateInfoCount);
    let queues = if q_count == 0 || ci.pQueueCreateInfos.is_null() {
        &[]
    } else {
        // SAFETY: `ci.pQueueCreateInfos` has `q_count` entries.
        unsafe { std::slice::from_raw_parts(ci.pQueueCreateInfos, q_count) }
    };

    let mut started = 0u32;
    for q in queues {
        for k in 0..q.queueCount {
            let mut queue: VkQueue = std::ptr::null_mut();
            if q.flags != 0 {
                let Some(gdq2) = d.GetDeviceQueue2 else {
                    log_err!(
                        "vkCreateDevice: queue family {} was created with flags 0x{:x} but the ICD \
                         has no vkGetDeviceQueue2 to fetch it for the timeline start -> \
                         VK_ERROR_INITIALIZATION_FAILED",
                        q.queueFamilyIndex,
                        q.flags
                    );
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                };
                let qi = VkDeviceQueueInfo2 {
                    sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
                    pNext: std::ptr::null(),
                    flags: q.flags,
                    queueFamilyIndex: q.queueFamilyIndex,
                    queueIndex: k,
                };
                // SAFETY: `gdq2` writes the queue handle into `queue`.
                unsafe { gdq2(dev, &raw const qi, &raw mut queue) };
            } else if let Some(gdq) = d.GetDeviceQueue {
                // SAFETY: `gdq` writes the queue handle into `queue`.
                unsafe { gdq(dev, q.queueFamilyIndex, k, &raw mut queue) };
            }
            if queue.is_null() {
                log_err!(
                    "vkCreateDevice: the ICD returned no VkQueue for family {} index {k} \
                     (flags 0x{:x}) of the device it just created -> VK_ERROR_INITIALIZATION_FAILED",
                    q.queueFamilyIndex,
                    q.flags
                );
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            // SAFETY: all function pointers were verified non-null above.
            let r = unsafe {
                start_one_queue(dev, queue, q.queueFamilyIndex, k, fence_ext, alloc, &fns)
            };
            if r != VK_SUCCESS {
                return Err(r);
            }
            started += 1;
        }
    }
    Ok(started)
}

unsafe fn query_acquire_wait_flags(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    props: &VkPhysicalDeviceProperties,
) -> (bool, bool) {
    if props.vendorID != 0x10de || props.apiVersion < HAL_SYS_VK_API_VERSION_1_2 {
        return (false, false);
    }
    let Some(gpdp2) = inst.GetPhysicalDeviceProperties2 else {
        return (false, false);
    };
    let mut drv = VkPhysicalDeviceDriverProperties {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        pNext: std::ptr::null_mut(),
        driverID: 0,
        driverName: [0; 256],
        driverInfo: [0; 256],
        conformanceVersion: VkConformanceVersion {
            major: 0,
            minor: 0,
            subminor: 0,
            patch: 0,
        },
    };
    // SAFETY: `VkPhysicalDeviceProperties2` is plain C data safe to zero-initialise before setting `sType`/`pNext`.
    let mut p2: VkPhysicalDeviceProperties2 = unsafe { std::mem::zeroed() };
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = (&raw mut drv).cast();
    // SAFETY: `pd` is a valid physical device and `p2`/`drv` are stack-allocated.
    unsafe { gpdp2(pd, &raw mut p2) };
    let flags = acquire_wait_flags(
        props.vendorID,
        props.apiVersion,
        drv.driverID,
        props.driverVersion,
    );
    if flags.wait_fence || flags.wait_semaphore {
        log_trace!(
            "NVIDIA driver branch {}: vkAcquireImageANDROID waits for the native fence before \
             importing it into a {}",
            props.driverVersion >> 22,
            if flags.wait_fence {
                "fence"
            } else {
                "semaphore"
            }
        );
    }
    (flags.wait_fence, flags.wait_semaphore)
}

macro_rules! fetch_xl_fns {
    ($gdpa:expr, $dev:expr, $inst_handle:expr, $gipa:expr, $xl:expr, [$(($field:ident, $name:literal)),* $(,)?]) => {
        $(
            // SAFETY: `$name` matches the exact Vulkan C prototype of `$xl.$field`.
            $xl.$field = unsafe { cast_pfn($gdpa($dev, concat!($name, "\0").as_ptr().cast())) };
            if $xl.$field.is_none()
                && let Some(gipa_fn) = $gipa
            {
                // SAFETY: fallback to `vk_icdGetInstanceProcAddr` matches C `XL_FETCH_GIPA`.
                $xl.$field = unsafe {
                    cast_pfn(gipa_fn($inst_handle, concat!($name, "\0").as_ptr().cast()))
                };
            }
        )*
    };
}

macro_rules! fetch_cs_fns {
    ($gdpa:expr, $dev:expr, $cs:expr, [$(($field:ident, $name:literal)),* $(,)?]) => {
        $(
            // SAFETY: `$name` matches the exact Vulkan C prototype of `$cs.$field`.
            $cs.$field = unsafe { cast_pfn($gdpa($dev, concat!($name, "\0").as_ptr().cast())) };
        )*
    };
}

#[expect(
    clippy::too_many_lines,
    reason = "flat table fetching every VkImage-translating ICD command pointer"
)]
unsafe fn populate_xl_fns(
    gdpa: unsafe extern "C" fn(VkDevice, *const c_char) -> PFN_vkVoidFunction,
    dev: VkDevice,
    inst_handle: VkInstance,
) -> XlFns {
    let inst_gipa = icd_gipa();
    let mut xl = XlFns::default();
    fetch_xl_fns!(
        gdpa,
        dev,
        inst_handle,
        inst_gipa,
        xl,
        [
            (BindImageMemory, "vkBindImageMemory"),
            (GetImageMemoryRequirements, "vkGetImageMemoryRequirements"),
            (GetImageMemoryRequirements2, "vkGetImageMemoryRequirements2"),
            (
                GetImageMemoryRequirements2KHR,
                "vkGetImageMemoryRequirements2KHR"
            ),
            (
                GetImageSparseMemoryRequirements,
                "vkGetImageSparseMemoryRequirements"
            ),
            (
                GetImageSparseMemoryRequirements2,
                "vkGetImageSparseMemoryRequirements2"
            ),
            (
                GetImageSparseMemoryRequirements2KHR,
                "vkGetImageSparseMemoryRequirements2KHR"
            ),
            (GetImageSubresourceLayout, "vkGetImageSubresourceLayout"),
            (GetImageSubresourceLayout2, "vkGetImageSubresourceLayout2"),
            (
                GetImageSubresourceLayout2KHR,
                "vkGetImageSubresourceLayout2KHR"
            ),
            (
                GetImageSubresourceLayout2EXT,
                "vkGetImageSubresourceLayout2EXT"
            ),
            (
                GetImageDrmFormatModifierPropertiesEXT,
                "vkGetImageDrmFormatModifierPropertiesEXT"
            ),
            (CreateImageView, "vkCreateImageView"),
            (CmdBlitImage, "vkCmdBlitImage"),
            (CmdBlitImage2, "vkCmdBlitImage2"),
            (CmdBlitImage2KHR, "vkCmdBlitImage2KHR"),
            (CmdClearColorImage, "vkCmdClearColorImage"),
            (CmdClearDepthStencilImage, "vkCmdClearDepthStencilImage"),
            (CmdCopyBufferToImage, "vkCmdCopyBufferToImage"),
            (CmdCopyBufferToImage2, "vkCmdCopyBufferToImage2"),
            (CmdCopyBufferToImage2KHR, "vkCmdCopyBufferToImage2KHR"),
            (CmdCopyImage, "vkCmdCopyImage"),
            (CmdCopyImage2, "vkCmdCopyImage2"),
            (CmdCopyImage2KHR, "vkCmdCopyImage2KHR"),
            (CmdCopyImageToBuffer, "vkCmdCopyImageToBuffer"),
            (CmdCopyImageToBuffer2, "vkCmdCopyImageToBuffer2"),
            (CmdCopyImageToBuffer2KHR, "vkCmdCopyImageToBuffer2KHR"),
            (CmdResolveImage, "vkCmdResolveImage"),
            (CmdResolveImage2, "vkCmdResolveImage2"),
            (CmdResolveImage2KHR, "vkCmdResolveImage2KHR"),
            (CmdPipelineBarrier, "vkCmdPipelineBarrier"),
            (CmdPipelineBarrier2, "vkCmdPipelineBarrier2"),
            (CmdPipelineBarrier2KHR, "vkCmdPipelineBarrier2KHR"),
            (CmdWaitEvents, "vkCmdWaitEvents"),
            (CmdWaitEvents2, "vkCmdWaitEvents2"),
            (CmdWaitEvents2KHR, "vkCmdWaitEvents2KHR"),
            (CmdSetEvent2, "vkCmdSetEvent2"),
            (CmdSetEvent2KHR, "vkCmdSetEvent2KHR"),
            (CopyImageToImage, "vkCopyImageToImage"),
            (CopyImageToImageEXT, "vkCopyImageToImageEXT"),
            (CopyImageToMemory, "vkCopyImageToMemory"),
            (CopyImageToMemoryEXT, "vkCopyImageToMemoryEXT"),
            (CopyMemoryToImage, "vkCopyMemoryToImage"),
            (CopyMemoryToImageEXT, "vkCopyMemoryToImageEXT"),
            (TransitionImageLayout, "vkTransitionImageLayout"),
            (TransitionImageLayoutEXT, "vkTransitionImageLayoutEXT"),
            (
                GetImageOpaqueCaptureDescriptorDataEXT,
                "vkGetImageOpaqueCaptureDescriptorDataEXT"
            ),
            (
                CmdCopyMemoryToImageIndirectNV,
                "vkCmdCopyMemoryToImageIndirectNV"
            ),
            (QueueBindSparse, "vkQueueBindSparse"),
            (SetDebugUtilsObjectNameEXT, "vkSetDebugUtilsObjectNameEXT"),
            (SetDebugUtilsObjectTagEXT, "vkSetDebugUtilsObjectTagEXT"),
            (DebugMarkerSetObjectNameEXT, "vkDebugMarkerSetObjectNameEXT"),
            (DebugMarkerSetObjectTagEXT, "vkDebugMarkerSetObjectTagEXT"),
            (SetPrivateData, "vkSetPrivateData"),
            (SetPrivateDataEXT, "vkSetPrivateDataEXT"),
            (GetPrivateData, "vkGetPrivateData"),
            (GetPrivateDataEXT, "vkGetPrivateDataEXT"),
            (DestroyPrivateDataSlot, "vkDestroyPrivateDataSlot"),
            (DestroyPrivateDataSlotEXT, "vkDestroyPrivateDataSlotEXT"),
            (
                GetDeviceImageMemoryRequirements,
                "vkGetDeviceImageMemoryRequirements"
            ),
            (
                GetDeviceImageMemoryRequirementsKHR,
                "vkGetDeviceImageMemoryRequirementsKHR"
            ),
            (
                GetDeviceImageSparseMemoryRequirements,
                "vkGetDeviceImageSparseMemoryRequirements"
            ),
            (
                GetDeviceImageSparseMemoryRequirementsKHR,
                "vkGetDeviceImageSparseMemoryRequirementsKHR"
            ),
            (
                GetDeviceImageSubresourceLayout,
                "vkGetDeviceImageSubresourceLayout"
            ),
            (
                GetDeviceImageSubresourceLayoutKHR,
                "vkGetDeviceImageSubresourceLayoutKHR"
            ),
            (
                GetDeviceBufferMemoryRequirements,
                "vkGetDeviceBufferMemoryRequirements"
            ),
            (
                GetDeviceBufferMemoryRequirementsKHR,
                "vkGetDeviceBufferMemoryRequirementsKHR"
            ),
            (CreateBuffer, "vkCreateBuffer"),
            (
                CreateSamplerYcbcrConversion,
                "vkCreateSamplerYcbcrConversion"
            ),
            (
                CreateSamplerYcbcrConversionKHR,
                "vkCreateSamplerYcbcrConversionKHR"
            ),
            (FreeCommandBuffers, "vkFreeCommandBuffers"),
            (DestroyCommandPool, "vkDestroyCommandPool"),
            (
                CmdCopyMemoryToImageIndirectKHR,
                "vkCmdCopyMemoryToImageIndirectKHR"
            ),
        ]
    );
    #[cfg(not(target_os = "android"))]
    fetch_xl_fns!(
        gdpa,
        dev,
        inst_handle,
        inst_gipa,
        xl,
        [
            (CmdCopyMemoryToImageKHR, "vkCmdCopyMemoryToImageKHR"),
            (CmdCopyImageToMemoryKHR, "vkCmdCopyImageToMemoryKHR"),
            (WriteResourceDescriptorsEXT, "vkWriteResourceDescriptorsEXT"),
            (
                GetImageOpaqueCaptureDataEXT,
                "vkGetImageOpaqueCaptureDataEXT"
            ),
        ]
    );
    xl
}

unsafe fn populate_cs_fns(
    gdpa: unsafe extern "C" fn(VkDevice, *const c_char) -> PFN_vkVoidFunction,
    dev: VkDevice,
) -> CsFns {
    let mut cs = CsFns::default();
    fetch_cs_fns!(
        gdpa,
        dev,
        cs,
        [
            (BeginCommandBuffer, "vkBeginCommandBuffer"),
            (CreateCommandPool, "vkCreateCommandPool"),
            (CmdBindPipeline, "vkCmdBindPipeline"),
            (CmdBindDescriptorSets, "vkCmdBindDescriptorSets"),
            (CmdBindDescriptorSets2, "vkCmdBindDescriptorSets2"),
            (CmdBindDescriptorSets2KHR, "vkCmdBindDescriptorSets2KHR"),
            (CmdPushConstants, "vkCmdPushConstants"),
            (CmdPushConstants2, "vkCmdPushConstants2"),
            (CmdPushConstants2KHR, "vkCmdPushConstants2KHR"),
            (CmdPushDescriptorSet, "vkCmdPushDescriptorSet"),
            (CmdPushDescriptorSetKHR, "vkCmdPushDescriptorSetKHR"),
            (CmdPushDescriptorSet2, "vkCmdPushDescriptorSet2"),
            (CmdPushDescriptorSet2KHR, "vkCmdPushDescriptorSet2KHR"),
            (
                CmdPushDescriptorSetWithTemplate,
                "vkCmdPushDescriptorSetWithTemplate"
            ),
            (
                CmdPushDescriptorSetWithTemplateKHR,
                "vkCmdPushDescriptorSetWithTemplateKHR"
            ),
            (
                CmdPushDescriptorSetWithTemplate2,
                "vkCmdPushDescriptorSetWithTemplate2"
            ),
            (
                CmdPushDescriptorSetWithTemplate2KHR,
                "vkCmdPushDescriptorSetWithTemplate2KHR"
            ),
            (
                CmdSetDescriptorBufferOffsetsEXT,
                "vkCmdSetDescriptorBufferOffsetsEXT"
            ),
            (
                CmdSetDescriptorBufferOffsets2EXT,
                "vkCmdSetDescriptorBufferOffsets2EXT"
            ),
            (
                CmdBindDescriptorBufferEmbeddedSamplersEXT,
                "vkCmdBindDescriptorBufferEmbeddedSamplersEXT"
            ),
            (
                CmdBindDescriptorBufferEmbeddedSamplers2EXT,
                "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT"
            ),
            (CmdBindShadersEXT, "vkCmdBindShadersEXT"),
            (
                CmdBeginConditionalRenderingEXT,
                "vkCmdBeginConditionalRenderingEXT"
            ),
            (
                CmdEndConditionalRenderingEXT,
                "vkCmdEndConditionalRenderingEXT"
            ),
            (CmdDispatch, "vkCmdDispatch"),
            (DestroyImageView, "vkDestroyImageView"),
            (CreateDescriptorSetLayout, "vkCreateDescriptorSetLayout"),
            (DestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout"),
            (CreatePipelineLayout, "vkCreatePipelineLayout"),
            (DestroyPipelineLayout, "vkDestroyPipelineLayout"),
            (CreateShaderModule, "vkCreateShaderModule"),
            (DestroyShaderModule, "vkDestroyShaderModule"),
            (CreateComputePipelines, "vkCreateComputePipelines"),
            (DestroyPipeline, "vkDestroyPipeline"),
            (DestroyBuffer, "vkDestroyBuffer"),
            (GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements"),
            (BindBufferMemory, "vkBindBufferMemory"),
            (MapMemory, "vkMapMemory"),
            (UnmapMemory, "vkUnmapMemory"),
            (CreateBufferView, "vkCreateBufferView"),
            (DestroyBufferView, "vkDestroyBufferView"),
            (CreateDescriptorPool, "vkCreateDescriptorPool"),
            (DestroyDescriptorPool, "vkDestroyDescriptorPool"),
            (AllocateDescriptorSets, "vkAllocateDescriptorSets"),
            (FreeDescriptorSets, "vkFreeDescriptorSets"),
            (UpdateDescriptorSets, "vkUpdateDescriptorSets"),
        ]
    );
    #[cfg(not(target_os = "android"))]
    fetch_cs_fns!(
        gdpa,
        dev,
        cs,
        [
            (CmdBindSamplerHeapEXT, "vkCmdBindSamplerHeapEXT"),
            (CmdBindResourceHeapEXT, "vkCmdBindResourceHeapEXT"),
            (CmdPushDataEXT, "vkCmdPushDataEXT"),
        ]
    );
    cs
}

/// `vkCreateDevice` intercept.
#[expect(
    clippy::too_many_lines,
    reason = "device creation validates extensions, rewrites ASTC/ANB/AHB prerequisites, creates the ICD device, populates dispatch tables, and starts queue timelines"
)]
pub(crate) unsafe extern "C" fn nvhal_create_device(
    pd: VkPhysicalDevice,
    ci_ptr: *const VkDeviceCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_device: *mut VkDevice,
) -> VkResult {
    guard_vk("vkCreateDevice", || {
        let Some(inst) = physdev_instance(pd) else {
            log_err!("vkCreateDevice({pd:p}): physical device was not enumerated through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if ci_ptr.is_null() || p_device.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: caller guarantees `ci_ptr` points to a valid `VkDeviceCreateInfo`.
        let ci = unsafe { &*ci_ptr };
        let icd = match icd_device_exts(&inst, pd) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let icd_names: Vec<String> = icd
            .iter()
            .map(|p| c_buf_to_string(&p.extensionName))
            .collect();
        let icd_refs: Vec<&str> = icd_names.iter().map(String::as_str).collect();

        // SAFETY: `VkPhysicalDeviceProperties` is plain C data safe to zero-initialise.
        let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        if let Some(gpdp) = inst.GetPhysicalDeviceProperties {
            // SAFETY: `pd` is a valid physical device and `props` is writable.
            unsafe { gpdp(pd, &raw mut props) };
        }
        let api = api_min(inst.api_version, props.apiVersion);
        let legacy = api < HAL_SYS_VK_API_VERSION_1_1;

        let mut names: Vec<*const c_char> =
            Vec::with_capacity(usize_from_u32(ci.enabledExtensionCount) + 24);
        let mut owned_names: Vec<std::ffi::CString> = Vec::new();
        let mut anb = false;
        let mut ahb_ext = false;

        let req_count = usize_from_u32(ci.enabledExtensionCount);
        let req_slice = if req_count == 0 || ci.ppEnabledExtensionNames.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `ppEnabledExtensionNames` has `enabledExtensionCount` entries.
            unsafe { std::slice::from_raw_parts(ci.ppEnabledExtensionNames, req_count) }
        };

        for &ext_ptr in req_slice {
            // SAFETY: each element in `ppEnabledExtensionNames` is a NUL-terminated C string.
            let e = unsafe { c_ptr_to_string(ext_ptr) };
            if e == ANB_EXT {
                anb = true;
                continue;
            }
            if e == AHB_EXT {
                ahb_ext = true;
                continue;
            }
            let in_icd = ext_in(&icd, &e);
            if !is_device_ext_exposed(&e) || !in_icd {
                let why = if !in_icd {
                    anb_missing_hint(&e).to_string()
                } else if is_device_ext_missing_lib(&e) {
                    format!(
                        " (its vkCreateDevice needs an NVIDIA library absent from the guest; \
                         remedy: {MISSING_LIB_REMEDY})"
                    )
                } else if is_device_ext_priority(&e) {
                    format!(
                        " (NVIDIA refuses its HIGH/REALTIME priorities to non-root processes with \
                         VK_ERROR_NOT_PERMITTED; remedy: {PRIORITY_REMEDY})"
                    )
                } else if registry::image_ext_hidden(&e) {
                    String::from(
                        " (its commands take VkImages this HAL does not translate for AHB images; \
                         tools/image-hidden-exts.txt)",
                    )
                } else if !registry::device_ext_known(&e) {
                    String::from(
                        " (unknown to this HAL's registry, so its VkImage parameters cannot be checked)",
                    )
                } else {
                    String::from(
                        " (it needs a surface/swapchain owned by the ICD; on Android the loader \
                         implements VK_KHR_swapchain over VK_ANDROID_native_buffer)",
                    )
                };
                log_err!(
                    "vkCreateDevice: extension {e} is not exposed by this driver{why} -> \
                     VK_ERROR_EXTENSION_NOT_PRESENT"
                );
                return VK_ERROR_EXTENSION_NOT_PRESENT;
            }
            if !has_name_ptr(&names, &e) {
                names.push(ext_ptr);
            }
        }

        let mut ok = true;
        if anb {
            if let Some(miss) = anb_missing_ext(&icd_refs, legacy) {
                log_err!(
                    "vkCreateDevice: {ANB_EXT} requested, but the ICD lacks {miss} (needed to \
                     import gralloc dma-bufs and sync_fds){} -> VK_ERROR_EXTENSION_NOT_PRESENT",
                    anb_missing_hint(miss)
                );
                return VK_ERROR_EXTENSION_NOT_PRESENT;
            }
            for &req in ANB_REQUIRED_EXTS {
                ok &= add_prereq(&mut names, &mut owned_names, req, ANB_EXT);
            }
            if legacy {
                for &req in REQUIRED_EXTS_1_0 {
                    ok &= add_prereq(
                        &mut names,
                        &mut owned_names,
                        req,
                        "VK_ANDROID_native_buffer on a 1.0 device",
                    );
                }
            }
        }
        if ahb_ext {
            let miss = if ahb::is_available() {
                ahb_missing_ext(&icd_refs, legacy)
            } else {
                Some("the AHardwareBuffer entry points")
            };
            if let Some(m) = miss {
                log_err!(
                    "vkCreateDevice: {AHB_EXT} requested, but {m} {} missing{} -> \
                     VK_ERROR_EXTENSION_NOT_PRESENT",
                    if ahb::is_available() {
                        "(ICD extension) is"
                    } else {
                        "are"
                    },
                    anb_missing_hint(m)
                );
                return VK_ERROR_EXTENSION_NOT_PRESENT;
            }
            for &req in AHB_REQUIRED_EXTS {
                ok &= add_prereq(&mut names, &mut owned_names, req, AHB_EXT);
            }
            if legacy {
                for &req in REQUIRED_EXTS_1_0 {
                    ok &= add_prereq(
                        &mut names,
                        &mut owned_names,
                        req,
                        "VK_ANDROID_external_memory_android_hardware_buffer on a 1.0 device",
                    );
                }
            }
        }

        // Compressed-format emulation (ASTC LDR, ETC2/EAC) feature rewriting.
        let mut astc_st = astc::AstcCiStorage::new();
        // SAFETY: `ci` is a valid caller `VkDeviceCreateInfo` and `astc_st` outlives `vkCreateDevice`.
        let (aci, emulate_astc, maint2) =
            match unsafe { astc::device_ci(&inst, pd, api, ci, &mut astc_st) } {
                Ok(res) => res,
                Err(r) => return r,
            };
        if maint2 {
            if ext_in(&icd, "VK_KHR_maintenance2") {
                ok &= add_prereq(
                    &mut names,
                    &mut owned_names,
                    "VK_KHR_maintenance2",
                    "the compressed-format emulation on a 1.0 device",
                );
            } else {
                log_err!(
                    "vkCreateDevice: the compressed-format emulation on an API 1.0 device needs \
                     VK_KHR_maintenance2 (image view usage, EXTENDED_USAGE), which the ICD lacks \
                     -> VK_ERROR_EXTENSION_NOT_PRESENT"
                );
                ok = false;
            }
        }
        if !ok {
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }

        // Refuse VkDeviceQueueGlobalPriorityCreateInfoKHR on pre-1.4 devices (hidden extension).
        if api < HAL_SYS_VK_API_VERSION_1_4 && !ci.pQueueCreateInfos.is_null() {
            let q_count = usize_from_u32(ci.queueCreateInfoCount);
            // SAFETY: `pQueueCreateInfos` has `q_count` entries.
            let q_slice = unsafe { std::slice::from_raw_parts(ci.pQueueCreateInfos, q_count) };
            for (i, q) in q_slice.iter().enumerate() {
                // SAFETY: `q.pNext` is a valid Vulkan chain.
                if let Some(gp_ptr) = unsafe {
                    chain_find::<VkDeviceQueueGlobalPriorityCreateInfoKHR>(
                        q.pNext,
                        VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
                    )
                } {
                    // SAFETY: matched `VkDeviceQueueGlobalPriorityCreateInfoKHR`.
                    let gp = unsafe { &*gp_ptr };
                    log_err!(
                        "vkCreateDevice: pQueueCreateInfos[{i}] (family {}) chains \
                         VkDeviceQueueGlobalPriorityCreateInfoKHR (priority {} ({})) on an API \
                         {}.{} device, but VK_KHR_global_priority / VK_EXT_global_priority are \
                         not exposed by this driver (NVIDIA refuses HIGH/REALTIME to non-root \
                         processes with VK_ERROR_NOT_PERMITTED; remedy: {PRIORITY_REMEDY}) -> \
                         VK_ERROR_EXTENSION_NOT_PRESENT",
                        q.queueFamilyIndex,
                        global_priority_name(gp.globalPriority),
                        gp.globalPriority,
                        vk_api_major(api),
                        vk_api_minor(api)
                    );
                    return VK_ERROR_EXTENSION_NOT_PRESENT;
                }
            }
        }

        let mut dci = aci;
        dci.enabledExtensionCount = u32::try_from(names.len()).unwrap_or(u32::MAX);
        dci.ppEnabledExtensionNames = if names.is_empty() {
            std::ptr::null()
        } else {
            names.as_ptr()
        };
        let sync_sem_fd = has_name_ptr(&names, "VK_KHR_external_semaphore_fd");
        let sync_fence_fd = has_name_ptr(&names, "VK_KHR_external_fence_fd");

        let Some(create_dev_fn) = inst.CreateDevice else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let mut dev: VkDevice = std::ptr::null_mut();
        // SAFETY: `dci` and all backing storage (`names`, `owned_names`, `astc_st`) stay live across the call.
        let r = unsafe { create_dev_fn(pd, &raw const dci, alloc, &raw mut dev) };
        if r != VK_SUCCESS {
            // SAFETY: `dci` is still valid for diagnostic formatting.
            let desc = unsafe { describe_device_ci(&dci) };
            log_err!(
                "ICD vkCreateDevice({} extensions{}{}, API {}.{}) -> {}; {desc}",
                names.len(),
                if anb { ", ANB prerequisites" } else { "" },
                if ahb_ext { ", AHB prerequisites" } else { "" },
                vk_api_major(api),
                vk_api_minor(api),
                vkr(r)
            );
            return r;
        }
        // SAFETY: `dev` is a freshly created dispatchable `VkDevice`.
        unsafe { dispatch_check(dev.cast::<c_void>(), std::ptr::null(), "VkDevice") };

        let Some(inst_gdpa) = inst.GetDeviceProcAddr else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: `inst_gdpa` is valid for `dev`.
        let destroy_dev_raw = unsafe { inst_gdpa(dev, c"vkDestroyDevice".as_ptr()) };
        // SAFETY: `vkDestroyDevice` signature matches `PFN_vkDestroyDevice`.
        let destroy_dev: PFN_vkDestroyDevice = unsafe { cast_pfn(destroy_dev_raw) };

        let mut missing: Option<&'static str> = None;
        macro_rules! dfn {
            ($name:literal) => {{
                // SAFETY: `inst_gdpa` is valid for `dev`; `$name` is NUL-terminated.
                let raw = unsafe { inst_gdpa(dev, concat!($name, "\0").as_ptr().cast()) };
                // SAFETY: `$name` matches the exact Vulkan C signature of the target `PFN_vk*`.
                unsafe { cast_pfn(raw) }
            }};
        }
        macro_rules! dreq {
            ($name:literal) => {{
                // SAFETY: `inst_gdpa` is valid for `dev`; `$name` is NUL-terminated.
                let raw = unsafe { inst_gdpa(dev, concat!($name, "\0").as_ptr().cast()) };
                if raw.is_none() && missing.is_none() {
                    missing = Some($name);
                }
                // SAFETY: `$name` matches the target `PFN_vk*` type per Vulkan spec.
                unsafe { cast_pfn(raw) }
            }};
        }

        let gdpa: PFN_vkGetDeviceProcAddr = dreq!("vkGetDeviceProcAddr");
        let destroy_fn: PFN_vkDestroyDevice = dreq!("vkDestroyDevice");
        let get_queue: PFN_vkGetDeviceQueue = dreq!("vkGetDeviceQueue");
        let alloc_cbs: PFN_vkAllocateCommandBuffers = dreq!("vkAllocateCommandBuffers");
        let create_img: PFN_vkCreateImage = dreq!("vkCreateImage");
        let destroy_img: PFN_vkDestroyImage = dreq!("vkDestroyImage");
        let get_queue2: PFN_vkGetDeviceQueue2 = dfn!("vkGetDeviceQueue2");
        let bind_img2: PFN_vkBindImageMemory2 = dfn!("vkBindImageMemory2");
        let bind_img2_khr: PFN_vkBindImageMemory2 = dfn!("vkBindImageMemory2KHR");

        // SAFETY: `inst_gdpa` is valid for `dev`; `inst.handle` is valid.
        let mut xl = unsafe { populate_xl_fns(inst_gdpa, dev, inst.handle) };
        // SAFETY: `inst_gdpa` is valid for `dev`.
        let cs = unsafe { populate_cs_fns(inst_gdpa, dev) };

        let alloc_mem: PFN_vkAllocateMemory = dreq!("vkAllocateMemory");
        let free_mem: PFN_vkFreeMemory = dreq!("vkFreeMemory");
        xl.BindImageMemory = dreq!("vkBindImageMemory");
        xl.CreateBuffer = dreq!("vkCreateBuffer");
        xl.CreateImageView = dreq!("vkCreateImageView");
        xl.FreeCommandBuffers = dreq!("vkFreeCommandBuffers");
        xl.DestroyCommandPool = dreq!("vkDestroyCommandPool");

        let mut anb_bind2: PFN_vkBindImageMemory2 = None;
        let mut anb_get_reqs2: PFN_vkGetImageMemoryRequirements2 = None;
        let mut get_fd_props: PFN_vkGetMemoryFdPropertiesKHR = None;
        let mut import_sem_fd: PFN_vkImportSemaphoreFdKHR = None;
        let mut import_fence_fd: PFN_vkImportFenceFdKHR = None;
        let mut queue_submit: PFN_vkQueueSubmit = None;
        let mut create_fence: PFN_vkCreateFence = None;
        let mut destroy_fence: PFN_vkDestroyFence = None;
        let mut get_fence_status: PFN_vkGetFenceStatus = None;
        let mut reset_fences: PFN_vkResetFences = None;
        let mut wait_fences: PFN_vkWaitForFences = None;
        let mut get_fence_fd: PFN_vkGetFenceFdKHR = None;

        if anb || ahb_ext {
            if legacy {
                anb_bind2 = dreq!("vkBindImageMemory2KHR");
                anb_get_reqs2 = dreq!("vkGetImageMemoryRequirements2KHR");
            } else {
                anb_bind2 = dreq!("vkBindImageMemory2");
                anb_get_reqs2 = dreq!("vkGetImageMemoryRequirements2");
            }
            get_fd_props = dreq!("vkGetMemoryFdPropertiesKHR");
            if inst.GetPhysicalDeviceImageFormatProperties2.is_none() && missing.is_none() {
                missing = Some(if legacy {
                    "vkGetPhysicalDeviceImageFormatProperties2KHR"
                } else {
                    "vkGetPhysicalDeviceImageFormatProperties2"
                });
            }
        }
        if anb {
            import_sem_fd = dreq!("vkImportSemaphoreFdKHR");
            import_fence_fd = dreq!("vkImportFenceFdKHR");
            queue_submit = dreq!("vkQueueSubmit");
            create_fence = dreq!("vkCreateFence");
            destroy_fence = dreq!("vkDestroyFence");
            get_fence_status = dreq!("vkGetFenceStatus");
            reset_fences = dreq!("vkResetFences");
            wait_fences = dreq!("vkWaitForFences");
            get_fence_fd = dreq!("vkGetFenceFdKHR");
        }
        if ahb_ext && inst.GetPhysicalDeviceFormatProperties2.is_none() && missing.is_none() {
            missing = Some(if legacy {
                "vkGetPhysicalDeviceFormatProperties2KHR"
            } else {
                "vkGetPhysicalDeviceFormatProperties2"
            });
        }

        if let Some(m) = missing {
            log_err!(
                "vkCreateDevice: the ICD returned NULL for {m} on a device it just created -> \
                 VK_ERROR_INITIALIZATION_FAILED"
            );
            if let Some(df) = destroy_dev {
                // SAFETY: tearing down the ICD device we just created.
                unsafe { df(dev, alloc) };
            }
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        // SAFETY: `VkPhysicalDeviceMemoryProperties` is plain C data safe to zero-initialise.
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        if let Some(gpmp) = inst.GetPhysicalDeviceMemoryProperties {
            // SAFETY: `pd` is valid and `mem_props` is writable.
            unsafe { gpmp(pd, &raw mut mem_props) };
        }
        // SAFETY: `inst` and `pd` are valid.
        let (acquire_wait_fence, acquire_wait_semaphore) =
            unsafe { query_acquire_wait_flags(&inst, pd, &props) };
        let astc_pd = astc::pd_get(&inst, pd);

        let mut device_state = DeviceState {
            handle: dev,
            physical_device: pd,
            inst: Arc::clone(&inst),
            api_version: api,
            anb_enabled: anb,
            ahb_enabled: ahb_ext,
            acquire_wait_fence,
            acquire_wait_semaphore,
            mem_props,
            GetDeviceProcAddr: gdpa,
            DestroyDevice: destroy_fn,
            GetDeviceQueue: get_queue,
            GetDeviceQueue2: get_queue2,
            AllocateCommandBuffers: alloc_cbs,
            CreateImage: create_img,
            DestroyImage: destroy_img,
            BindImageMemory2: bind_img2,
            BindImageMemory2KHR: bind_img2_khr,
            anb_BindImageMemory2: anb_bind2,
            anb_GetImageMemoryRequirements2: anb_get_reqs2,
            GetMemoryFdPropertiesKHR: get_fd_props,
            AllocateMemory: alloc_mem,
            FreeMemory: free_mem,
            ImportSemaphoreFdKHR: import_sem_fd,
            ImportFenceFdKHR: import_fence_fd,
            QueueSubmit: queue_submit,
            CreateFence: create_fence,
            DestroyFence: destroy_fence,
            GetFenceStatus: get_fence_status,
            ResetFences: reset_fences,
            WaitForFences: wait_fences,
            GetFenceFdKHR: get_fence_fd,
            xl,
            cs,
            astc: None,
            astc_pd: Arc::clone(&astc_pd),
            gt: None,
            mem_remap: [0; 32],
            mutable: Mutex::new(DeviceMutable {
                anb_images: Vec::new(),
                fence_pool: Vec::new(),
                loader_pd: Vec::new(),
            }),
        };

        if emulate_astc {
            match astc::device_init(&device_state) {
                Ok(astc_dev) => device_state.astc = Some(astc_dev),
                Err(astc_r) => {
                    if let Some(df) = destroy_dev {
                        // SAFETY: tearing down the ICD device on failed ASTC init.
                        unsafe { df(dev, alloc) };
                    }
                    return astc_r;
                }
            }
        }
        gputime::exp_mem_init(&mut device_state);
        device_state.gt = gputime::device_init(&device_state);

        let start_t0 = monotonic_now_ms();
        // SAFETY: `device_state` and `ci` are valid and the device is not yet visible to the app.
        let n_started = match unsafe {
            start_queue_timelines(&device_state, ci, sync_sem_fd, sync_fence_fd, alloc)
        } {
            Ok(n) => n,
            Err(start_r) => {
                astc::device_teardown(&device_state);
                gputime::device_teardown(&device_state);
                if let Some(df) = destroy_dev {
                    // SAFETY: tearing down the ICD device after failed queue timeline start.
                    unsafe { df(dev, alloc) };
                }
                return start_r;
            }
        };
        let start_ms = monotonic_now_ms() - start_t0;

        let dev_arc = Arc::new(device_state);
        device_put(dev, Arc::clone(&dev_arc));

        let emul_str = |st: EmulState| match st {
            EmulState::Native => "native",
            EmulState::Emulate => "emulated",
            EmulState::Unavailable => "unavailable",
        };
        log_trace!(
            "vkCreateDevice: VkDevice {dev:p} ({}), effective API {}.{}, {} extension(s) to the \
             ICD, {ANB_EXT} {}, {AHB_EXT} {}, ASTC LDR {}, ETC2/EAC {}, {n_started} queue \
             timeline(s) started ({}, {start_ms:.3} ms)",
            c_buf_to_string(&props.deviceName),
            vk_api_major(api),
            vk_api_minor(api),
            names.len(),
            if anb { "enabled" } else { "not requested" },
            if ahb_ext { "enabled" } else { "not requested" },
            emul_str(astc_pd.state),
            emul_str(astc_pd.etc2_state),
            if sync_fence_fd {
                "fence export"
            } else if sync_sem_fd {
                "semaphore export"
            } else {
                "no sync_fd extension: none needed"
            }
        );

        // SAFETY: caller guarantees `p_device` is valid for writes.
        unsafe { *p_device = dev };
        VK_SUCCESS
    })
}

/// `vkDestroyDevice` intercept.
pub(crate) unsafe extern "C" fn nvhal_destroy_device(
    device: VkDevice,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyDevice", || {
        if device.is_null() {
            return;
        }
        let Some(d) = device_del(device) else {
            log_err!(
                "vkDestroyDevice({device:p}): not a device created through this HAL; not destroyed"
            );
            return;
        };
        // SAFETY: tearing down HAL-owned ICD objects before calling ICD `vkDestroyDevice`.
        unsafe { anb::device_teardown(&d, alloc) };
        // SAFETY: tearing down AHB wrappers/memory belonging to `d`.
        unsafe { ahb::device_teardown(&d, alloc) };
        astc::device_teardown(&d);
        imgxlate::loader_pd_teardown(&d);
        cmd_device_forget(&d);
        gputime::device_teardown(&d);
        if let Some(df) = d.DestroyDevice {
            // SAFETY: forwarding `vkDestroyDevice` to the ICD.
            unsafe { df(device, alloc) };
        }
    });
}

fn record_queue(d: &Arc<DeviceState>, q: VkQueue) {
    // SAFETY: `q` is a valid dispatchable `VkQueue` returned by the ICD.
    unsafe {
        dispatch_check(
            q.cast::<c_void>(),
            d.handle.cast::<c_void>().cast_const(),
            "VkQueue",
        );
    };
    queue_put(q, Arc::clone(d));
}

/// `vkGetDeviceQueue` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_device_queue(
    device: VkDevice,
    family: u32,
    index: u32,
    p_queue: *mut VkQueue,
) {
    guard_void("vkGetDeviceQueue", || {
        let Some(d) = device_get(device) else {
            log_err!("vkGetDeviceQueue({device:p}): unknown device");
            if !p_queue.is_null() {
                // SAFETY: `p_queue` is non-null.
                unsafe { *p_queue = std::ptr::null_mut() };
            }
            return;
        };
        if let Some(f) = d.GetDeviceQueue {
            // SAFETY: forwarding `vkGetDeviceQueue` to the ICD.
            unsafe { f(device, family, index, p_queue) };
        }
        if !p_queue.is_null() {
            // SAFETY: ICD wrote `*p_queue`.
            let q = unsafe { *p_queue };
            if !q.is_null() {
                record_queue(&d, q);
            }
        }
    });
}

/// `vkGetDeviceQueue2` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_device_queue2(
    device: VkDevice,
    info: *const VkDeviceQueueInfo2,
    p_queue: *mut VkQueue,
) {
    guard_void("vkGetDeviceQueue2", || {
        let Some(d) = device_get(device) else {
            log_err!("vkGetDeviceQueue2({device:p}): unknown device");
            if !p_queue.is_null() {
                // SAFETY: `p_queue` is non-null.
                unsafe { *p_queue = std::ptr::null_mut() };
            }
            return;
        };
        let Some(f) = d.GetDeviceQueue2 else {
            log_err!("vkGetDeviceQueue2({device:p}): ICD has no vkGetDeviceQueue2");
            if !p_queue.is_null() {
                // SAFETY: `p_queue` is non-null.
                unsafe { *p_queue = std::ptr::null_mut() };
            }
            return;
        };
        // SAFETY: forwarding `vkGetDeviceQueue2` to the ICD.
        unsafe { f(device, info, p_queue) };
        if !p_queue.is_null() {
            // SAFETY: ICD wrote `*p_queue`.
            let q = unsafe { *p_queue };
            if !q.is_null() {
                record_queue(&d, q);
            }
        }
    });
}

/// `vkAllocateCommandBuffers` intercept.
pub(crate) unsafe extern "C" fn nvhal_allocate_command_buffers(
    device: VkDevice,
    info: *const VkCommandBufferAllocateInfo,
    p_cmd: *mut VkCommandBuffer,
) -> VkResult {
    guard_vk("vkAllocateCommandBuffers", || {
        let Some(d) = device_get(device) else {
            log_err!("vkAllocateCommandBuffers({device:p}): unknown device");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.AllocateCommandBuffers else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding `vkAllocateCommandBuffers` to the ICD.
        let r = unsafe { f(device, info, p_cmd) };
        if r == VK_SUCCESS && !info.is_null() && !p_cmd.is_null() {
            // SAFETY: caller guarantees `info` is valid.
            let ai = unsafe { &*info };
            let count = usize_from_u32(ai.commandBufferCount);
            // SAFETY: ICD initialised `count` command buffer handles in `p_cmd`.
            let cbs = unsafe { std::slice::from_raw_parts(p_cmd, count) };
            for &cb in cbs {
                // SAFETY: each `cb` is a valid dispatchable `VkCommandBuffer`.
                unsafe {
                    dispatch_check(
                        cb.cast::<c_void>(),
                        device.cast::<c_void>().cast_const(),
                        "VkCommandBuffer",
                    );
                }
            }
            cmd_track(&d, ai.commandPool, cbs);
        }
        r
    })
}

fn props2_impl(pd: VkPhysicalDevice, p: *mut VkPhysicalDeviceProperties2, khr: bool) {
    let Some(inst) = physdev_instance(pd) else {
        log_err!(
            "vkGetPhysicalDeviceProperties2({pd:p}): physical device was not enumerated through \
             this HAL"
        );
        return;
    };
    let f = if khr {
        inst.GetPhysicalDeviceProperties2KHR
    } else {
        inst.GetPhysicalDeviceProperties2
    };
    let Some(gpdp2) = f else {
        return;
    };
    if p.is_null() {
        return;
    }
    let mut prev: *mut VkBaseOutStructure = p.cast();
    let mut found_pres: *mut VkBaseOutStructure = std::ptr::null_mut();
    // SAFETY: `p` heads a valid mutable Vulkan `pNext` chain.
    let mut cur = unsafe { (*prev).pNext };
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid mutable `VkBaseOutStructure` chain.
        let node = unsafe { &mut *cur };
        if node.sType == HAL_SYS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID {
            found_pres = cur;
            break;
        }
        prev = cur;
        cur = node.pNext;
    }
    if found_pres.is_null() {
        // SAFETY: forwarding unmodified `p` to the ICD.
        unsafe { gpdp2(pd, p) };
        return;
    }
    // SAFETY: `found_pres` is a non-null node in the caller's mutable `pNext` chain.
    let pres_next = unsafe { (*found_pres).pNext };
    // SAFETY: unlinking `found_pres` from `prev` before forwarding to the ICD.
    unsafe { (*prev).pNext = pres_next };
    // SAFETY: matched `VkPhysicalDevicePresentationPropertiesANDROID` by `sType`.
    unsafe {
        (*found_pres.cast::<VkPhysicalDevicePresentationPropertiesANDROID>()).sharedImage =
            VK_FALSE;
    }
    // SAFETY: forwarding `p` without the Android presentation properties node to the ICD.
    unsafe { gpdp2(pd, p) };
    // SAFETY: restoring `found_pres` into the caller's `pNext` chain before returning.
    unsafe { (*prev).pNext = found_pres };
}

/// `vkGetPhysicalDeviceProperties2` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_properties2(
    pd: VkPhysicalDevice,
    p: *mut VkPhysicalDeviceProperties2,
) {
    guard_void("vkGetPhysicalDeviceProperties2", || {
        props2_impl(pd, p, false);
    });
}

/// `vkGetPhysicalDeviceProperties2KHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_properties2_khr(
    pd: VkPhysicalDevice,
    p: *mut VkPhysicalDeviceProperties2,
) {
    guard_void("vkGetPhysicalDeviceProperties2KHR", || {
        props2_impl(pd, p, true);
    });
}
