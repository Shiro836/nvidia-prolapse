// SPDX-License-Identifier: MIT
//! `vulkan.nvidia.so`: Android `hwvulkan` HAL module, ICD bootstrap, instance-level entry points,
//! and `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` dispatch.
//!
//! Exports exactly one dynamic symbol, [`HMI`] (`HAL_MODULE_INFO_SYM`), in a writable data
//! section (`vulkan.nvidia.ver`). NVIDIA's handles are returned to the Android loader unwrapped;
//! commands outside the intercept tables resolve directly to the ICD.

mod ahb;
mod anb;
mod astc;
mod chain;
mod cmdstate;
mod device;
mod diag;
mod gputime;
mod imgxlate;
mod nd;
mod os;
mod process;
mod state;

use std::{
    cell::UnsafeCell,
    ffi::{CStr, CString, c_char, c_int, c_void},
    ptr,
    sync::{Arc, Mutex},
};

use hal_logic::{
    ext::{
        DeviceInterceptState, DeviceProcAction, InterceptKind, LEGACY_INSTANCE_EXTS,
        decide_device_proc, is_instance_ext_hidden,
    },
    handle::{api_minor_ge, vk_api_major, vk_api_minor},
};
use hal_sys::{
    EINVAL, ENOENT, HAL_SYS_HARDWARE_DEVICE_TAG, HAL_SYS_HARDWARE_HAL_API_VERSION,
    HAL_SYS_HARDWARE_MODULE_TAG, HAL_SYS_HWVULKAN_DEVICE_API_VERSION_0_1,
    HAL_SYS_HWVULKAN_MODULE_API_VERSION_0_1, HAL_SYS_VK_API_VERSION_1_0,
    HAL_SYS_VK_API_VERSION_1_1, PFN_vkAcquireImageANDROID, PFN_vkAllocateCommandBuffers,
    PFN_vkAllocateMemory, PFN_vkBindImageMemory, PFN_vkBindImageMemory2, PFN_vkCreateBuffer,
    PFN_vkCreateDevice, PFN_vkCreateImage, PFN_vkCreateInstance,
    PFN_vkCreateSamplerYcbcrConversion, PFN_vkDestroyDevice, PFN_vkDestroyImage,
    PFN_vkDestroyInstance, PFN_vkEnumerateDeviceExtensionProperties,
    PFN_vkEnumerateInstanceExtensionProperties, PFN_vkEnumerateInstanceLayerProperties,
    PFN_vkEnumerateInstanceVersion, PFN_vkEnumeratePhysicalDeviceGroups,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory,
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID, PFN_vkGetDeviceProcAddr, PFN_vkGetDeviceQueue,
    PFN_vkGetDeviceQueue2, PFN_vkGetInstanceProcAddr, PFN_vkGetMemoryAndroidHardwareBufferANDROID,
    PFN_vkGetPhysicalDeviceExternalBufferProperties, PFN_vkGetPhysicalDeviceFeatures,
    PFN_vkGetPhysicalDeviceFeatures2, PFN_vkGetPhysicalDeviceFormatProperties,
    PFN_vkGetPhysicalDeviceFormatProperties2, PFN_vkGetPhysicalDeviceImageFormatProperties,
    PFN_vkGetPhysicalDeviceImageFormatProperties2, PFN_vkGetPhysicalDeviceProperties2,
    PFN_vkGetSwapchainGrallocUsage2ANDROID, PFN_vkGetSwapchainGrallocUsageANDROID,
    PFN_vkQueueSignalReleaseImageANDROID, PFN_vkVoidFunction, VK_ERROR_EXTENSION_NOT_PRESENT,
    VK_ERROR_INCOMPATIBLE_DRIVER, VK_ERROR_INITIALIZATION_FAILED, VK_ERROR_LAYER_NOT_PRESENT,
    VK_ERROR_OUT_OF_HOST_MEMORY, VK_INCOMPLETE, VK_SUCCESS, VkAllocationCallbacks, VkDevice,
    VkExtensionProperties, VkInstance, VkInstanceCreateInfo, VkLayerProperties, VkPhysicalDevice,
    VkPhysicalDeviceGroupProperties, VkResult, hw_device_t, hw_module_methods_t, hw_module_t,
    hwvulkan_device_t, hwvulkan_module_t,
};
use nv_rm_core::conv::usize_from_u32;

use crate::{
    device::{ext_in, fill_ext_props},
    diag::{guard_errno, guard_pfn, guard_vk, guard_void, log_err, log_trace, vkr},
    nd::{c_buf_to_string, c_ptr_to_string, dispatch_check},
    os::{DynLibrary, cast_dynamic_fn_ptr, cast_pfn, const_c_int, dladdr_fname},
    process::ProcessBound,
    state::{
        ICD_STATE, InstanceState, InterceptEntry, clear_empty_instance_maps, device_get, icd_gipa,
        instance_count, instance_del, instance_get, instance_put, physdev_put,
    },
};

#[cfg(feature = "source-rm")]
const ICD_DEFAULT: &str = "libvulkan_nouveau.so";
#[cfg(feature = "source-rm")]
const ICD_REMEDY: &str = "make source-built libvulkan_nouveau.so, libnv_bionic_native.so and \
    their libdrm/Android platform dependencies resolvable in the caller's linker namespace; \
    check the source-native mounts and matching host NVIDIA kernel device nodes";

#[cfg(all(not(feature = "source-rm"), target_os = "android"))]
const ICD_DEFAULT: &str = "libEGL_nvidia.so.0";
#[cfg(all(not(feature = "source-rm"), target_os = "android"))]
const ICD_REMEDY: &str = "libEGL_nvidia.so.0, the matching libnvidia-* blobs and the libnvglibc \
    shims must be resolvable in the sphal linker namespace (/vendor_extra/lib64 with the host \
    driver bind-mounted); redeploy with dev/native-deploy and check the container mounts";

#[cfg(all(
    not(feature = "source-rm"),
    not(target_os = "android"),
    target_arch = "x86"
))]
const ICD_DEFAULT: &str = "/usr/lib32/libEGL_nvidia.so.0";
#[cfg(all(
    not(feature = "source-rm"),
    not(target_os = "android"),
    target_arch = "x86"
))]
const ICD_REMEDY: &str = "install the 32-bit NVIDIA driver userspace (lib32-nvidia-utils), or \
    set NVHAL_ICD to the path of the 32-bit libEGL_nvidia.so.0";

#[cfg(all(
    not(feature = "source-rm"),
    not(target_os = "android"),
    not(target_arch = "x86")
))]
const ICD_DEFAULT: &str = "/usr/lib/libEGL_nvidia.so.0";
#[cfg(all(
    not(feature = "source-rm"),
    not(target_os = "android"),
    not(target_arch = "x86")
))]
const ICD_REMEDY: &str = "install the NVIDIA driver userspace, or set NVHAL_ICD to the path \
    of libEGL_nvidia.so.0";

/// Highest loader<->ICD interface version whose semantics this HAL implements (v5).
const ICD_INTERFACE_MAX: u32 = 5;
const ICD_INTERFACE_MIN: u32 = 3;

type PfnIcdNegotiate = unsafe extern "C" fn(*mut u32) -> VkResult;

const fn const_u16(v: u32) -> u16 {
    assert!(v <= 0xffff, "constant does not fit u16");
    let b = v.to_le_bytes();
    u16::from_le_bytes([b[0], b[1]])
}

fn icd_instance_exts() -> Result<(Vec<VkExtensionProperties>, Vec<VkExtensionProperties>), VkResult>
{
    let eie = ICD_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .enum_inst_exts;
    let Some(eie) = eie else {
        log_err!("ICD vkEnumerateInstanceExtensionProperties missing");
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    let mut all: Vec<VkExtensionProperties> = Vec::new();
    loop {
        let mut n: u32 = 0;
        // SAFETY: `eie` is the ICD's `vkEnumerateInstanceExtensionProperties`; `n` is writable.
        let r = unsafe { eie(ptr::null(), &raw mut n, ptr::null_mut()) };
        if r != VK_SUCCESS {
            log_err!("ICD vkEnumerateInstanceExtensionProperties -> {}", vkr(r));
            return Err(r);
        }
        let cap = usize_from_u32(n);
        all.clear();
        // SAFETY: `VkExtensionProperties` is a POD C struct zero-initialisable with all-zero bytes.
        all.resize(cap, unsafe { std::mem::zeroed() });
        let out_ptr = if cap == 0 {
            ptr::null_mut()
        } else {
            all.as_mut_ptr()
        };
        // SAFETY: `out_ptr` has capacity `n` (or null when `n == 0`); `n` is writable.
        let r = unsafe { eie(ptr::null(), &raw mut n, out_ptr) };
        if r == VK_INCOMPLETE {
            continue;
        }
        if r != VK_SUCCESS {
            log_err!("ICD vkEnumerateInstanceExtensionProperties -> {}", vkr(r));
            return Err(r);
        }
        all.truncate(usize_from_u32(n));
        break;
    }
    let vis = all
        .iter()
        .copied()
        .filter(|e| !is_instance_ext_hidden(&c_buf_to_string(&e.extensionName)))
        .collect();
    Ok((all, vis))
}

// ---- Global entry points ----

unsafe extern "C" fn hal_enumerate_instance_extension_properties(
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_props: *mut VkExtensionProperties,
) -> VkResult {
    guard_vk("vkEnumerateInstanceExtensionProperties", || {
        if !p_layer_name.is_null() {
            let eie = ICD_STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .enum_inst_exts;
            let Some(eie) = eie else {
                return VK_ERROR_INITIALIZATION_FAILED;
            };
            // SAFETY: forwarding caller pointers verbatim to the ICD.
            return unsafe { eie(p_layer_name, p_count, p_props) };
        }
        let (_all, vis) = match icd_instance_exts() {
            Ok(v) => v,
            Err(r) => return r,
        };
        // SAFETY: `p_count` and `p_props` come from the Vulkan loader/app per spec.
        unsafe { fill_ext_props(&vis, p_count, p_props) }
    })
}

unsafe extern "C" fn hal_enumerate_instance_layer_properties(
    p_count: *mut u32,
    _p_props: *mut VkLayerProperties,
) -> VkResult {
    guard_vk("vkEnumerateInstanceLayerProperties", || {
        if !p_count.is_null() {
            // SAFETY: caller provides writable `pPropertyCount` per Vulkan spec.
            unsafe { *p_count = 0 };
        }
        VK_SUCCESS
    })
}

unsafe extern "C" fn hal_enumerate_instance_version(p_api_version: *mut u32) -> VkResult {
    guard_vk("vkEnumerateInstanceVersion", || {
        let f = ICD_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .enum_inst_ver;
        let Some(f) = f else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding `p_api_version` directly to the ICD.
        unsafe { f(p_api_version) }
    })
}

fn gipa_inst(inst: VkInstance, name: &CStr) -> PFN_vkVoidFunction {
    let gipa = icd_gipa()?;
    // SAFETY: `gipa` is the ICD's `vk_icdGetInstanceProcAddr` and `name` is NUL-terminated.
    unsafe { gipa(inst, name.as_ptr()) }
}

fn build_instance_state(
    inst: VkInstance,
    api: u32,
    bound: ProcessBound,
) -> Result<InstanceState, &'static str> {
    macro_rules! ifn {
        ($name:literal) => {{
            let proc = gipa_inst(inst, $name);
            // SAFETY: `$name` matches the target `PFN_vk*` type per Vulkan spec.
            unsafe { cast_pfn(proc) }
        }};
    }

    let is_11 = api_minor_ge(api, HAL_SYS_VK_API_VERSION_1_1);
    let state = InstanceState {
        handle: inst,
        api_version: api,
        bound,
        DestroyInstance: ifn!(c"vkDestroyInstance"),
        EnumeratePhysicalDevices: ifn!(c"vkEnumeratePhysicalDevices"),
        EnumeratePhysicalDeviceGroups: ifn!(c"vkEnumeratePhysicalDeviceGroups"),
        EnumeratePhysicalDeviceGroupsKHR: ifn!(c"vkEnumeratePhysicalDeviceGroupsKHR"),
        EnumerateDeviceExtensionProperties: ifn!(c"vkEnumerateDeviceExtensionProperties"),
        CreateDevice: ifn!(c"vkCreateDevice"),
        GetPhysicalDeviceProperties: ifn!(c"vkGetPhysicalDeviceProperties"),
        GetPhysicalDeviceProperties2: ifn!(c"vkGetPhysicalDeviceProperties2"),
        GetPhysicalDeviceProperties2KHR: ifn!(c"vkGetPhysicalDeviceProperties2KHR"),
        GetPhysicalDeviceMemoryProperties: ifn!(c"vkGetPhysicalDeviceMemoryProperties"),
        GetDeviceProcAddr: ifn!(c"vkGetDeviceProcAddr"),
        GetPhysicalDeviceImageFormatProperties2: if is_11 {
            ifn!(c"vkGetPhysicalDeviceImageFormatProperties2")
        } else {
            ifn!(c"vkGetPhysicalDeviceImageFormatProperties2KHR")
        },
        GetPhysicalDeviceFormatProperties2: if is_11 {
            ifn!(c"vkGetPhysicalDeviceFormatProperties2")
        } else {
            ifn!(c"vkGetPhysicalDeviceFormatProperties2KHR")
        },
        GPDIFP2_core: ifn!(c"vkGetPhysicalDeviceImageFormatProperties2"),
        GPDIFP2_khr: ifn!(c"vkGetPhysicalDeviceImageFormatProperties2KHR"),
        GPDEBP_core: ifn!(c"vkGetPhysicalDeviceExternalBufferProperties"),
        GPDEBP_khr: ifn!(c"vkGetPhysicalDeviceExternalBufferPropertiesKHR"),
        GetPhysicalDeviceFeatures: ifn!(c"vkGetPhysicalDeviceFeatures"),
        GPDF2_core: ifn!(c"vkGetPhysicalDeviceFeatures2"),
        GPDF2_khr: ifn!(c"vkGetPhysicalDeviceFeatures2KHR"),
        GetPhysicalDeviceFormatProperties: ifn!(c"vkGetPhysicalDeviceFormatProperties"),
        GPDFP2_core: ifn!(c"vkGetPhysicalDeviceFormatProperties2"),
        GPDFP2_khr: ifn!(c"vkGetPhysicalDeviceFormatProperties2KHR"),
        GetPhysicalDeviceImageFormatProperties: ifn!(c"vkGetPhysicalDeviceImageFormatProperties"),
        GetPhysicalDeviceQueueFamilyProperties: ifn!(c"vkGetPhysicalDeviceQueueFamilyProperties"),
        astc_pds: Mutex::new(Vec::new()),
    };

    let missing: Option<&'static str> = if state.DestroyInstance.is_none() {
        Some("vkDestroyInstance")
    } else if state.EnumeratePhysicalDevices.is_none() {
        Some("vkEnumeratePhysicalDevices")
    } else if state.EnumerateDeviceExtensionProperties.is_none() {
        Some("vkEnumerateDeviceExtensionProperties")
    } else if state.CreateDevice.is_none() {
        Some("vkCreateDevice")
    } else if state.GetPhysicalDeviceProperties.is_none() {
        Some("vkGetPhysicalDeviceProperties")
    } else if state.GetPhysicalDeviceMemoryProperties.is_none() {
        Some("vkGetPhysicalDeviceMemoryProperties")
    } else if state.GetPhysicalDeviceFeatures.is_none() {
        Some("vkGetPhysicalDeviceFeatures")
    } else if state.GetPhysicalDeviceFormatProperties.is_none() {
        Some("vkGetPhysicalDeviceFormatProperties")
    } else if state.GetPhysicalDeviceImageFormatProperties.is_none() {
        Some("vkGetPhysicalDeviceImageFormatProperties")
    } else if state.GetPhysicalDeviceQueueFamilyProperties.is_none() {
        Some("vkGetPhysicalDeviceQueueFamilyProperties")
    } else if state.GetDeviceProcAddr.is_none() {
        Some("vkGetDeviceProcAddr")
    } else {
        None
    };
    if let Some(m) = missing {
        return Err(m);
    }
    Ok(state)
}

#[expect(
    clippy::too_many_lines,
    reason = "validates layers/extensions, appends 1.0 legacy prerequisites, creates the ICD instance, and registers state"
)]
unsafe extern "C" fn hal_create_instance(
    ci_ptr: *const VkInstanceCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_instance: *mut VkInstance,
) -> VkResult {
    guard_vk("vkCreateInstance", || {
        if ci_ptr.is_null() || p_instance.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let bound = match ProcessBound::new() {
            Ok(b) => b,
            Err(e) => {
                log_err!("vkCreateInstance: pthread_atfork failed: errno {e}");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        };
        // SAFETY: caller provides a valid `VkInstanceCreateInfo`.
        let ci = unsafe { *ci_ptr };
        if ci.enabledLayerCount != 0 {
            log_err!(
                "vkCreateInstance: {} layer(s) requested from the driver; a Vulkan HAL has no \
                 layers (the loader handles them) -> VK_ERROR_LAYER_NOT_PRESENT",
                ci.enabledLayerCount
            );
            return VK_ERROR_LAYER_NOT_PRESENT;
        }
        let (all, vis) = match icd_instance_exts() {
            Ok(v) => v,
            Err(r) => return r,
        };
        let app_ver = if ci.pApplicationInfo.is_null() {
            0
        } else {
            // SAFETY: non-null `pApplicationInfo` points to a valid `VkApplicationInfo`.
            unsafe { (*ci.pApplicationInfo).apiVersion }
        };
        let api = if app_ver != 0 {
            app_ver
        } else {
            HAL_SYS_VK_API_VERSION_1_0
        };

        let enabled_count = usize_from_u32(ci.enabledExtensionCount);
        let mut names: Vec<*const c_char> =
            Vec::with_capacity(enabled_count + LEGACY_INSTANCE_EXTS.len());
        let mut names_str: Vec<String> =
            Vec::with_capacity(enabled_count + LEGACY_INSTANCE_EXTS.len());
        let mut owned_cstrs: Vec<CString> = Vec::new();

        for i in 0..enabled_count {
            // SAFETY: `ppEnabledExtensionNames` has `enabledExtensionCount` elements and `i < count`.
            let slot = unsafe { ci.ppEnabledExtensionNames.add(i) };
            // SAFETY: `slot` points to element `i` of `ppEnabledExtensionNames`.
            let ext_ptr = unsafe { *slot };
            // SAFETY: each enabled extension name is a valid NUL-terminated C string.
            let ext_name = unsafe { c_ptr_to_string(ext_ptr) };
            if !ext_in(&vis, &ext_name) {
                let extra = if ext_in(&all, &ext_name) {
                    " (the ICD has it, but it needs a native window system the Android loader replaces)"
                } else {
                    ""
                };
                log_err!(
                    "vkCreateInstance: extension {ext_name} is not exposed by this driver{extra} -> \
                     VK_ERROR_EXTENSION_NOT_PRESENT"
                );
                return VK_ERROR_EXTENSION_NOT_PRESENT;
            }
            names.push(ext_ptr);
            names_str.push(ext_name);
        }

        if !api_minor_ge(api, HAL_SYS_VK_API_VERSION_1_1) {
            for &legacy in LEGACY_INSTANCE_EXTS {
                if !names_str.iter().any(|s| s == legacy)
                    && ext_in(&all, legacy)
                    && let Ok(cs) = CString::new(legacy)
                {
                    names.push(cs.as_ptr());
                    names_str.push(String::from(legacy));
                    owned_cstrs.push(cs);
                    log_trace!("vkCreateInstance: apiVersion 1.0 instance, also enabling {legacy}");
                }
            }
        }
        let Ok(nn) = u32::try_from(names.len()) else {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        let mut ici = ci;
        ici.enabledExtensionCount = nn;
        ici.ppEnabledExtensionNames = if names.is_empty() {
            ptr::null()
        } else {
            names.as_ptr()
        };

        let create_inst = ICD_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .create_instance;
        let Some(create_inst) = create_inst else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };

        let mut inst: VkInstance = ptr::null_mut();
        // SAFETY: `ici` borrows `names` and `owned_cstrs` which remain live through the call.
        let r = unsafe { create_inst(&raw const ici, alloc, &raw mut inst) };
        drop(owned_cstrs);
        if r != VK_SUCCESS {
            log_err!(
                "ICD vkCreateInstance(apiVersion {}.{}, {nn} extensions) -> {}",
                vk_api_major(api),
                vk_api_minor(api),
                vkr(r)
            );
            return r;
        }
        // SAFETY: `inst` is a freshly created dispatchable `VkInstance` returned by the ICD.
        unsafe { dispatch_check(inst.cast::<c_void>(), ptr::null(), "VkInstance") };

        let state = match build_instance_state(inst, api, bound) {
            Ok(s) => s,
            Err(m) => {
                log_err!(
                    "ICD vk_icdGetInstanceProcAddr(instance, \"{m}\") returned NULL; the ICD is \
                     unusable -> VK_ERROR_INCOMPATIBLE_DRIVER"
                );
                let destroy_raw = gipa_inst(inst, c"vkDestroyInstance");
                // SAFETY: `vkDestroyInstance` matches `PFN_vkDestroyInstance`.
                let destroy: PFN_vkDestroyInstance = unsafe { cast_pfn(destroy_raw) };
                if let Some(d) = destroy {
                    // SAFETY: destroying the instance we just created on error cleanup.
                    unsafe { d(inst, alloc) };
                }
                return VK_ERROR_INCOMPATIBLE_DRIVER;
            }
        };

        instance_put(inst, Arc::new(state));
        log_trace!(
            "vkCreateInstance: VkInstance {inst:p}, apiVersion {}.{}, {nn} extension(s) passed to the ICD",
            vk_api_major(api),
            vk_api_minor(api)
        );
        // SAFETY: `p_instance` was checked non-null and is the Vulkan out-parameter.
        unsafe { *p_instance = inst };
        VK_SUCCESS
    })
}

unsafe extern "C" fn hal_destroy_instance(
    instance: VkInstance,
    alloc: *const VkAllocationCallbacks,
) {
    guard_void("vkDestroyInstance", || {
        if instance.is_null() {
            return;
        }
        let Some(s) = instance_del(instance) else {
            log_err!(
                "vkDestroyInstance({instance:p}): not an instance created through this HAL; not destroyed"
            );
            return;
        };
        if !s.bound.is_current() {
            log_err!("vkDestroyInstance({instance:p}): inherited across fork; refusing to destroy");
            return;
        }
        if let Some(destroy) = s.DestroyInstance {
            // SAFETY: `instance` was created by this ICD and removed from the HAL map.
            unsafe { destroy(instance, alloc) };
        }
    });
}

/// Validate dispatch words on enumerated physical devices and map each to its owning instance.
///
/// # Safety
/// `pds` must point to at least `n` valid `VkPhysicalDevice` handles returned by `s`.
unsafe fn record_physdevs(s: &Arc<InstanceState>, pds: *const VkPhysicalDevice, n: u32) {
    let count = usize_from_u32(n);
    for i in 0..count {
        // SAFETY: caller guarantees `pds` has at least `n` elements and `i < count`.
        let pd_slot = unsafe { pds.add(i) };
        // SAFETY: `pd_slot` points to element `i` of `pds`.
        let pd = unsafe { *pd_slot };
        // SAFETY: `pd` and `s.handle` are valid dispatchable Vulkan objects.
        unsafe {
            dispatch_check(
                pd.cast::<c_void>(),
                s.handle.cast::<c_void>().cast_const(),
                "VkPhysicalDevice",
            );
        }
        if let Some(prev) = physdev_put(pd, Arc::clone(s))
            && !Arc::ptr_eq(&prev, s)
        {
            log_err!(
                "VkPhysicalDevice {pd:p} is shared by instances {:p} and {:p}; this HAL keys \
                 physical devices to one instance, so the older instance loses it",
                prev.handle,
                s.handle
            );
        }
    }
}

unsafe extern "C" fn hal_enumerate_physical_devices(
    instance: VkInstance,
    p_count: *mut u32,
    p_devs: *mut VkPhysicalDevice,
) -> VkResult {
    guard_vk("vkEnumeratePhysicalDevices", || {
        let Some(s) = instance_get(instance) else {
            log_err!("vkEnumeratePhysicalDevices({instance:p}): unknown instance");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        if !s.bound.is_current() {
            log_err!("vkEnumeratePhysicalDevices({instance:p}): inherited across fork");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let Some(f) = s.EnumeratePhysicalDevices else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding caller pointers to the ICD.
        let r = unsafe { f(instance, p_count, p_devs) };
        if (r == VK_SUCCESS || r == VK_INCOMPLETE) && !p_devs.is_null() && !p_count.is_null() {
            // SAFETY: ICD populated `*p_count` elements in `p_devs`.
            let n = unsafe { *p_count };
            // SAFETY: `p_devs` holds `n` valid physical devices from `s`.
            unsafe { record_physdevs(&s, p_devs, n) };
        }
        r
    })
}

fn enumerate_groups(
    instance: VkInstance,
    p_count: *mut u32,
    p_props: *mut VkPhysicalDeviceGroupProperties,
    khr: bool,
) -> VkResult {
    let Some(s) = instance_get(instance) else {
        log_err!("vkEnumeratePhysicalDeviceGroups({instance:p}): unknown instance");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if !s.bound.is_current() {
        log_err!("vkEnumeratePhysicalDeviceGroups({instance:p}): inherited across fork");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let f = if khr {
        s.EnumeratePhysicalDeviceGroupsKHR
    } else {
        s.EnumeratePhysicalDeviceGroups
    };
    let Some(f) = f else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: forwarding caller pointers to the ICD.
    let r = unsafe { f(instance, p_count, p_props) };
    if (r == VK_SUCCESS || r == VK_INCOMPLETE) && !p_props.is_null() && !p_count.is_null() {
        // SAFETY: ICD populated `*p_count` group structs in `p_props`.
        let groups = usize_from_u32(unsafe { *p_count });
        for g in 0..groups {
            // SAFETY: `g < *p_count` stays within the array populated by the ICD.
            let gp_ptr = unsafe { p_props.add(g) };
            // SAFETY: `gp_ptr` points to element `g` populated by the ICD.
            let gp = unsafe { &*gp_ptr };
            // SAFETY: `gp.physicalDevices` contains `gp.physicalDeviceCount` valid handles.
            unsafe { record_physdevs(&s, gp.physicalDevices.as_ptr(), gp.physicalDeviceCount) };
        }
    }
    r
}

unsafe extern "C" fn hal_enumerate_physical_device_groups(
    i: VkInstance,
    c: *mut u32,
    p: *mut VkPhysicalDeviceGroupProperties,
) -> VkResult {
    guard_vk("vkEnumeratePhysicalDeviceGroups", || {
        enumerate_groups(i, c, p, false)
    })
}

unsafe extern "C" fn hal_enumerate_physical_device_groups_khr(
    i: VkInstance,
    c: *mut u32,
    p: *mut VkPhysicalDeviceGroupProperties,
) -> VkResult {
    guard_vk("vkEnumeratePhysicalDeviceGroupsKHR", || {
        enumerate_groups(i, c, p, true)
    })
}

// ---- Proc addr dispatch ----

fn erase_pfn<Pfn: Copy>(pfn: Pfn) -> PFN_vkVoidFunction {
    // SAFETY: `Pfn` is a bindgen `Option<unsafe extern "C" fn(...)>` typedef with identical
    // nullable function-pointer ABI to `PFN_vkVoidFunction`.
    unsafe { cast_dynamic_fn_ptr::<Pfn, PFN_vkVoidFunction>(pfn) }
}

macro_rules! ic {
    ($name:literal, $fn:path, $pfn:ty, $kind:expr, $needs:expr) => {{
        let f: $pfn = Some($fn);
        InterceptEntry {
            fn_ptr: erase_pfn(f),
            kind: $kind,
            needs: $needs,
        }
    }};
}

#[expect(
    clippy::too_many_lines,
    reason = "flat dispatch table of all instance-level HAL intercepts"
)]
fn find_instance_intercept(name: &str) -> Option<InterceptEntry> {
    let entry = match name {
        "vkGetInstanceProcAddr" => ic!(
            "vkGetInstanceProcAddr",
            hal_get_instance_proc_addr,
            PFN_vkGetInstanceProcAddr,
            InterceptKind::Any,
            None
        ),
        "vkDestroyInstance" => ic!(
            "vkDestroyInstance",
            hal_destroy_instance,
            PFN_vkDestroyInstance,
            InterceptKind::Any,
            None
        ),
        "vkEnumeratePhysicalDevices" => ic!(
            "vkEnumeratePhysicalDevices",
            hal_enumerate_physical_devices,
            PFN_vkEnumeratePhysicalDevices,
            InterceptKind::Any,
            None
        ),
        "vkEnumeratePhysicalDeviceGroups" => ic!(
            "vkEnumeratePhysicalDeviceGroups",
            hal_enumerate_physical_device_groups,
            PFN_vkEnumeratePhysicalDeviceGroups,
            InterceptKind::Any,
            Some("vkEnumeratePhysicalDeviceGroups")
        ),
        "vkEnumeratePhysicalDeviceGroupsKHR" => ic!(
            "vkEnumeratePhysicalDeviceGroupsKHR",
            hal_enumerate_physical_device_groups_khr,
            PFN_vkEnumeratePhysicalDeviceGroups,
            InterceptKind::Any,
            Some("vkEnumeratePhysicalDeviceGroupsKHR")
        ),
        "vkEnumerateDeviceExtensionProperties" => ic!(
            "vkEnumerateDeviceExtensionProperties",
            device::nvhal_enumerate_device_extension_properties,
            PFN_vkEnumerateDeviceExtensionProperties,
            InterceptKind::Any,
            None
        ),
        "vkCreateDevice" => ic!(
            "vkCreateDevice",
            device::nvhal_create_device,
            PFN_vkCreateDevice,
            InterceptKind::Any,
            None
        ),
        "vkGetPhysicalDeviceProperties2" => ic!(
            "vkGetPhysicalDeviceProperties2",
            device::nvhal_get_physical_device_properties2,
            PFN_vkGetPhysicalDeviceProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceProperties2")
        ),
        "vkGetPhysicalDeviceProperties2KHR" => ic!(
            "vkGetPhysicalDeviceProperties2KHR",
            device::nvhal_get_physical_device_properties2_khr,
            PFN_vkGetPhysicalDeviceProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceProperties2KHR")
        ),
        "vkGetPhysicalDeviceImageFormatProperties2" => ic!(
            "vkGetPhysicalDeviceImageFormatProperties2",
            ahb::nvhal_get_physical_device_image_format_properties2,
            PFN_vkGetPhysicalDeviceImageFormatProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceImageFormatProperties2")
        ),
        "vkGetPhysicalDeviceImageFormatProperties2KHR" => ic!(
            "vkGetPhysicalDeviceImageFormatProperties2KHR",
            ahb::nvhal_get_physical_device_image_format_properties2_khr,
            PFN_vkGetPhysicalDeviceImageFormatProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceImageFormatProperties2KHR")
        ),
        "vkGetPhysicalDeviceExternalBufferProperties" => ic!(
            "vkGetPhysicalDeviceExternalBufferProperties",
            ahb::nvhal_get_physical_device_external_buffer_properties,
            PFN_vkGetPhysicalDeviceExternalBufferProperties,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceExternalBufferProperties")
        ),
        "vkGetPhysicalDeviceExternalBufferPropertiesKHR" => ic!(
            "vkGetPhysicalDeviceExternalBufferPropertiesKHR",
            ahb::nvhal_get_physical_device_external_buffer_properties_khr,
            PFN_vkGetPhysicalDeviceExternalBufferProperties,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceExternalBufferPropertiesKHR")
        ),
        "vkGetPhysicalDeviceFeatures" => ic!(
            "vkGetPhysicalDeviceFeatures",
            astc::nvhal_get_physical_device_features,
            PFN_vkGetPhysicalDeviceFeatures,
            InterceptKind::Any,
            None
        ),
        "vkGetPhysicalDeviceFeatures2" => ic!(
            "vkGetPhysicalDeviceFeatures2",
            astc::nvhal_get_physical_device_features2,
            PFN_vkGetPhysicalDeviceFeatures2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceFeatures2")
        ),
        "vkGetPhysicalDeviceFeatures2KHR" => ic!(
            "vkGetPhysicalDeviceFeatures2KHR",
            astc::nvhal_get_physical_device_features2_khr,
            PFN_vkGetPhysicalDeviceFeatures2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceFeatures2KHR")
        ),
        "vkGetPhysicalDeviceFormatProperties" => ic!(
            "vkGetPhysicalDeviceFormatProperties",
            astc::nvhal_get_physical_device_format_properties,
            PFN_vkGetPhysicalDeviceFormatProperties,
            InterceptKind::Any,
            None
        ),
        "vkGetPhysicalDeviceFormatProperties2" => ic!(
            "vkGetPhysicalDeviceFormatProperties2",
            astc::nvhal_get_physical_device_format_properties2,
            PFN_vkGetPhysicalDeviceFormatProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceFormatProperties2")
        ),
        "vkGetPhysicalDeviceFormatProperties2KHR" => ic!(
            "vkGetPhysicalDeviceFormatProperties2KHR",
            astc::nvhal_get_physical_device_format_properties2_khr,
            PFN_vkGetPhysicalDeviceFormatProperties2,
            InterceptKind::Any,
            Some("vkGetPhysicalDeviceFormatProperties2KHR")
        ),
        "vkGetPhysicalDeviceImageFormatProperties" => ic!(
            "vkGetPhysicalDeviceImageFormatProperties",
            astc::nvhal_get_physical_device_image_format_properties,
            PFN_vkGetPhysicalDeviceImageFormatProperties,
            InterceptKind::Any,
            None
        ),
        _ => return None,
    };
    Some(entry)
}

#[expect(
    clippy::too_many_lines,
    reason = "flat dispatch table of all device-level core, ANB, and AHB intercepts"
)]
fn find_device_intercept(name: &str) -> Option<InterceptEntry> {
    let entry = match name {
        "vkGetDeviceProcAddr" => ic!(
            "vkGetDeviceProcAddr",
            hal_get_device_proc_addr,
            PFN_vkGetDeviceProcAddr,
            InterceptKind::Device,
            None
        ),
        "vkDestroyDevice" => ic!(
            "vkDestroyDevice",
            device::nvhal_destroy_device,
            PFN_vkDestroyDevice,
            InterceptKind::Device,
            None
        ),
        "vkGetDeviceQueue" => ic!(
            "vkGetDeviceQueue",
            device::nvhal_get_device_queue,
            PFN_vkGetDeviceQueue,
            InterceptKind::Device,
            None
        ),
        "vkGetDeviceQueue2" => ic!(
            "vkGetDeviceQueue2",
            device::nvhal_get_device_queue2,
            PFN_vkGetDeviceQueue2,
            InterceptKind::Device,
            Some("vkGetDeviceQueue2")
        ),
        "vkAllocateCommandBuffers" => ic!(
            "vkAllocateCommandBuffers",
            device::nvhal_allocate_command_buffers,
            PFN_vkAllocateCommandBuffers,
            InterceptKind::Device,
            None
        ),
        "vkCreateImage" => ic!(
            "vkCreateImage",
            anb::nvhal_create_image,
            PFN_vkCreateImage,
            InterceptKind::Device,
            None
        ),
        "vkDestroyImage" => ic!(
            "vkDestroyImage",
            anb::nvhal_destroy_image,
            PFN_vkDestroyImage,
            InterceptKind::Device,
            None
        ),
        "vkBindImageMemory2" => ic!(
            "vkBindImageMemory2",
            anb::nvhal_bind_image_memory2,
            PFN_vkBindImageMemory2,
            InterceptKind::Device,
            Some("vkBindImageMemory2")
        ),
        "vkBindImageMemory2KHR" => ic!(
            "vkBindImageMemory2KHR",
            anb::nvhal_bind_image_memory2_khr,
            PFN_vkBindImageMemory2,
            InterceptKind::Device,
            Some("vkBindImageMemory2KHR")
        ),
        "vkGetSwapchainGrallocUsageANDROID" => ic!(
            "vkGetSwapchainGrallocUsageANDROID",
            anb::nvhal_get_swapchain_gralloc_usage_android,
            PFN_vkGetSwapchainGrallocUsageANDROID,
            InterceptKind::Anb,
            None
        ),
        "vkGetSwapchainGrallocUsage2ANDROID" => ic!(
            "vkGetSwapchainGrallocUsage2ANDROID",
            anb::nvhal_get_swapchain_gralloc_usage2_android,
            PFN_vkGetSwapchainGrallocUsage2ANDROID,
            InterceptKind::Anb,
            None
        ),
        "vkAcquireImageANDROID" => ic!(
            "vkAcquireImageANDROID",
            anb::nvhal_acquire_image_android,
            PFN_vkAcquireImageANDROID,
            InterceptKind::Anb,
            None
        ),
        "vkQueueSignalReleaseImageANDROID" => ic!(
            "vkQueueSignalReleaseImageANDROID",
            anb::nvhal_queue_signal_release_image_android,
            PFN_vkQueueSignalReleaseImageANDROID,
            InterceptKind::Anb,
            None
        ),
        "vkGetAndroidHardwareBufferPropertiesANDROID" => ic!(
            "vkGetAndroidHardwareBufferPropertiesANDROID",
            ahb::nvhal_get_ahb_properties_android,
            PFN_vkGetAndroidHardwareBufferPropertiesANDROID,
            InterceptKind::AhbOnly,
            None
        ),
        "vkGetMemoryAndroidHardwareBufferANDROID" => ic!(
            "vkGetMemoryAndroidHardwareBufferANDROID",
            ahb::nvhal_get_memory_ahb_android,
            PFN_vkGetMemoryAndroidHardwareBufferANDROID,
            InterceptKind::AhbOnly,
            None
        ),
        "vkAllocateMemory" => ic!(
            "vkAllocateMemory",
            ahb::nvhal_allocate_memory,
            PFN_vkAllocateMemory,
            InterceptKind::Wrap,
            None
        ),
        "vkFreeMemory" => ic!(
            "vkFreeMemory",
            ahb::nvhal_free_memory,
            PFN_vkFreeMemory,
            InterceptKind::Ahb,
            None
        ),
        "vkBindImageMemory" => ic!(
            "vkBindImageMemory",
            ahb::nvhal_bind_image_memory,
            PFN_vkBindImageMemory,
            InterceptKind::Wrap,
            None
        ),
        "vkCreateBuffer" => ic!(
            "vkCreateBuffer",
            ahb::nvhal_create_buffer,
            PFN_vkCreateBuffer,
            InterceptKind::Ahb,
            None
        ),
        "vkCreateSamplerYcbcrConversion" => ic!(
            "vkCreateSamplerYcbcrConversion",
            ahb::nvhal_create_sampler_ycbcr_conversion,
            PFN_vkCreateSamplerYcbcrConversion,
            InterceptKind::Ahb,
            Some("vkCreateSamplerYcbcrConversion")
        ),
        "vkCreateSamplerYcbcrConversionKHR" => ic!(
            "vkCreateSamplerYcbcrConversionKHR",
            ahb::nvhal_create_sampler_ycbcr_conversion_khr,
            PFN_vkCreateSamplerYcbcrConversion,
            InterceptKind::Ahb,
            Some("vkCreateSamplerYcbcrConversionKHR")
        ),
        _ => return None,
    };
    Some(entry)
}

fn find_intercept(name: &str) -> Option<InterceptEntry> {
    find_instance_intercept(name)
        .or_else(|| find_device_intercept(name))
        .or_else(|| imgxlate::find_xl_entry(name))
        .or_else(|| cmdstate::find_cs_entry(name))
}

fn global_proc(name: &str) -> PFN_vkVoidFunction {
    match name {
        "vkCreateInstance" => erase_pfn::<PFN_vkCreateInstance>(Some(hal_create_instance)),
        "vkEnumerateInstanceExtensionProperties" => {
            erase_pfn::<PFN_vkEnumerateInstanceExtensionProperties>(Some(
                hal_enumerate_instance_extension_properties,
            ))
        }
        "vkEnumerateInstanceLayerProperties" => {
            erase_pfn::<PFN_vkEnumerateInstanceLayerProperties>(Some(
                hal_enumerate_instance_layer_properties,
            ))
        }
        "vkEnumerateInstanceVersion" => {
            let has_ver = ICD_STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .enum_inst_ver
                .is_some();
            if has_ver {
                erase_pfn::<PFN_vkEnumerateInstanceVersion>(Some(hal_enumerate_instance_version))
            } else {
                None
            }
        }
        _ => None,
    }
}

unsafe extern "C" fn hal_get_instance_proc_addr(
    instance: VkInstance,
    p_name: *const c_char,
) -> PFN_vkVoidFunction {
    guard_pfn("vkGetInstanceProcAddr", || {
        if p_name.is_null() {
            return None;
        }
        // SAFETY: `p_name` is non-null and NUL-terminated per Vulkan spec.
        let name = unsafe { CStr::from_ptr(p_name) };
        let name_str = name.to_str().ok();
        let g = name_str.and_then(global_proc);
        if instance.is_null() {
            if g.is_some() {
                return g;
            }
            if name_str == Some("vkGetInstanceProcAddr") {
                return erase_pfn::<PFN_vkGetInstanceProcAddr>(Some(hal_get_instance_proc_addr));
            }
            return None;
        }
        // Never hand out the ICD's own global commands: vkCreateInstance must stay ours.
        if g.is_some() {
            return g;
        }
        if let Some(ic) = name_str.and_then(find_intercept) {
            if ic.kind == InterceptKind::AhbOnly {
                return if ahb::is_available() { ic.fn_ptr } else { None };
            }
            if let Some(needs) = ic.needs {
                let needs_c = CString::new(needs).ok()?;
                gipa_inst(instance, &needs_c)?;
            }
            return ic.fn_ptr;
        }
        gipa_inst(instance, name)
    })
}

fn device_proc(
    d: &state::DeviceState,
    device: VkDevice,
    name: &CStr,
    name_str: Option<&str>,
) -> PFN_vkVoidFunction {
    let gdpa = d.GetDeviceProcAddr?;
    if let Some(ic) = name_str.and_then(find_intercept) {
        let state = DeviceInterceptState {
            anb_enabled: d.anb_enabled,
            ahb_enabled: d.ahb_enabled,
            astc_emulating: d.astc.is_some(),
        };
        return match decide_device_proc(ic.kind, state) {
            DeviceProcAction::ReturnNull => None,
            DeviceProcAction::ForwardIcd => {
                // SAFETY: forwarding `name` to the ICD's `vkGetDeviceProcAddr`.
                unsafe { gdpa(device, name.as_ptr()) }
            }
            DeviceProcAction::UseHal => {
                if let Some(needs) = ic.needs {
                    let needs_c = CString::new(needs).ok()?;
                    // SAFETY: checking ICD support for `needs` via `vkGetDeviceProcAddr`.
                    unsafe { gdpa(device, needs_c.as_ptr()) }?;
                }
                ic.fn_ptr
            }
        };
    }
    if name_str.and_then(global_proc).is_some() {
        return None;
    }
    // SAFETY: forwarding non-intercepted device command to the ICD.
    unsafe { gdpa(device, name.as_ptr()) }
}

unsafe extern "C" fn hal_get_device_proc_addr(
    device: VkDevice,
    p_name: *const c_char,
) -> PFN_vkVoidFunction {
    guard_pfn("vkGetDeviceProcAddr", || {
        if p_name.is_null() {
            return None;
        }
        // SAFETY: `p_name` is non-null and NUL-terminated per Vulkan spec.
        let name = unsafe { CStr::from_ptr(p_name) };
        let name_str = name.to_str().ok();
        if name_str == Some("vkGetDeviceProcAddr") {
            return erase_pfn::<PFN_vkGetDeviceProcAddr>(Some(hal_get_device_proc_addr));
        }
        let Some(d) = device_get(device) else {
            log_err!(
                "vkGetDeviceProcAddr({device:p}, {}): not a device created through this HAL",
                name.to_string_lossy()
            );
            return None;
        };
        let fn_ptr = device_proc(&d, device, name, name_str);
        if d.gt.is_some()
            && let Some(s) = name_str
        {
            gputime::wrap(&d, s, fn_ptr)
        } else {
            fn_ptr
        }
    })
}

// ---- ICD loader and hwvulkan module ----

fn load_icd(icd: &mut state::IcdState) -> c_int {
    #[cfg(not(target_os = "android"))]
    let path_str = std::env::var("NVHAL_ICD")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from(ICD_DEFAULT));
    #[cfg(target_os = "android")]
    let path_str = String::from(ICD_DEFAULT);
    let Ok(path_c) = CString::new(path_str.as_str()) else {
        log_err!("invalid ICD path containing NUL byte");
        return -const_c_int(EINVAL);
    };
    let h = match DynLibrary::open(&path_c) {
        Ok(h) => h,
        Err(e) => {
            log_err!(
                "cannot load the NVIDIA Vulkan ICD: dlopen({path_str}): {e}. Remedy: {ICD_REMEDY}"
            );
            return -const_c_int(ENOENT);
        }
    };
    // SAFETY: `vk_icdNegotiateLoaderICDInterfaceVersion` matches `PfnIcdNegotiate`.
    let neg: Option<PfnIcdNegotiate> =
        unsafe { h.resolve_fn(c"vk_icdNegotiateLoaderICDInterfaceVersion") };
    // SAFETY: `vk_icdGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
    let gipa: PFN_vkGetInstanceProcAddr = unsafe { h.resolve_fn(c"vk_icdGetInstanceProcAddr") };
    let (Some(neg), Some(gipa)) = (neg, gipa) else {
        let missing = if neg.is_none() {
            "vk_icdNegotiateLoaderICDInterfaceVersion"
        } else {
            "vk_icdGetInstanceProcAddr"
        };
        log_err!(
            "{path_str} does not export {missing}: not a Vulkan ICD of loader interface >= \
             {ICD_INTERFACE_MIN}. Remedy: {ICD_REMEDY}"
        );
        // SAFETY: ICD was never exposed to any caller.
        unsafe { h.close() };
        return -const_c_int(EINVAL);
    };

    let mut ver = ICD_INTERFACE_MAX;
    // SAFETY: `ver` is a valid writable `u32` per Khronos loader<->ICD interface spec.
    let r = unsafe { neg(&raw mut ver) };
    if r != VK_SUCCESS || ver < ICD_INTERFACE_MIN {
        log_err!(
            "{path_str}: vk_icdNegotiateLoaderICDInterfaceVersion({ICD_INTERFACE_MAX}) -> {}, \
             version {ver}; this HAL needs {ICD_INTERFACE_MIN}..{ICD_INTERFACE_MAX}. Remedy: \
             use a driver whose ICD supports loader interface >= {ICD_INTERFACE_MIN}",
            vkr(r)
        );
        // SAFETY: ICD negotiation failed before any object was created.
        unsafe { h.close() };
        return -const_c_int(EINVAL);
    }

    // SAFETY: querying global ICD `vkCreateInstance` with `VK_NULL_HANDLE`.
    let ci_raw = unsafe { gipa(ptr::null_mut(), c"vkCreateInstance".as_ptr()) };
    // SAFETY: `vkCreateInstance` matches `PFN_vkCreateInstance`.
    let ci: PFN_vkCreateInstance = unsafe { cast_pfn(ci_raw) };

    // SAFETY: querying global ICD `vkEnumerateInstanceExtensionProperties`.
    let eie_raw = unsafe {
        gipa(
            ptr::null_mut(),
            c"vkEnumerateInstanceExtensionProperties".as_ptr(),
        )
    };
    // SAFETY: `vkEnumerateInstanceExtensionProperties` matches its typedef.
    let eie: PFN_vkEnumerateInstanceExtensionProperties = unsafe { cast_pfn(eie_raw) };

    if ci.is_none() || eie.is_none() {
        let missing = if ci.is_none() {
            "vkCreateInstance"
        } else {
            "vkEnumerateInstanceExtensionProperties"
        };
        log_err!(
            "{path_str}: vk_icdGetInstanceProcAddr(NULL, \"{missing}\") returned NULL; the ICD is unusable"
        );
        // SAFETY: ICD is unusable and never exposed.
        unsafe { h.close() };
        return -const_c_int(EINVAL);
    }

    // SAFETY: querying optional global ICD `vkEnumerateInstanceVersion`.
    let inst_ver_raw = unsafe { gipa(ptr::null_mut(), c"vkEnumerateInstanceVersion".as_ptr()) };
    // SAFETY: `vkEnumerateInstanceVersion` matches `PFN_vkEnumerateInstanceVersion`.
    let inst_ver: PFN_vkEnumerateInstanceVersion = unsafe { cast_pfn(inst_ver_raw) };

    // SAFETY: converting function pointer to `*const c_void` only to query `dladdr`.
    let gipa_addr: *const c_void = unsafe { cast_dynamic_fn_ptr(gipa) };
    let resolved = dladdr_fname(gipa_addr).unwrap_or_else(|| String::from("?"));
    log_trace!("ICD {path_str} ({resolved}) loaded, loader<->ICD interface version {ver}");

    icd.dl = Some(h);
    icd.gipa = Some(gipa);
    icd.create_instance = ci;
    icd.enum_inst_exts = eie;
    icd.enum_inst_ver = inst_ver;
    0
}

unsafe extern "C" fn hal_open(
    _module: *const hw_module_t,
    id: *const c_char,
    device: *mut *mut hw_device_t,
) -> c_int {
    guard_errno("hal_open", || {
        diag::init_trace();
        if id.is_null() {
            log_err!("open(\"(null)\"): unknown device id (only \"vk0\")");
            return -const_c_int(ENOENT);
        }
        // SAFETY: `id` is non-null and NUL-terminated per `hw_module_methods_t::open`.
        let id_str = unsafe { CStr::from_ptr(id) };
        if id_str.to_bytes() != b"vk0" {
            log_err!(
                "open(\"{}\"): unknown device id (only \"vk0\")",
                id_str.to_string_lossy()
            );
            return -const_c_int(ENOENT);
        }
        if device.is_null() {
            return -const_c_int(EINVAL);
        }
        if let Err(e) = ProcessBound::new() {
            log_err!("open: pthread_atfork failed: errno {e}");
            return -e;
        }
        let mut icd = ICD_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rc = if icd.dl.is_none() {
            load_icd(&mut icd)
        } else {
            0
        };
        if rc == 0 {
            icd.open_refs = icd.open_refs.saturating_add(1);
            ahb::load();
        }
        drop(icd);
        if rc != 0 {
            return rc;
        }
        // SAFETY: `HAL_DEVICE` is a static `hwvulkan_device_t` whose first field is `common`.
        unsafe { *device = HAL_DEVICE.0.get().cast::<hw_device_t>() };
        0
    })
}

/// `close()` never unloads the ICD: once loaded it stays for the life of the process.
///
/// Proprietary `libEGL_nvidia.so.0` keeps an internal `dlopen` reference to itself and releases it
/// from a `__cxa_atexit` destructor; dropping our handle first lets bionic unmap the library while
/// its destructor is still executing, causing SIGSEGV at process exit.
unsafe extern "C" fn hal_close(_dev: *mut hw_device_t) -> c_int {
    guard_errno("hal_close", || {
        let mut icd = ICD_STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if icd.open_refs > 0 {
            icd.open_refs -= 1;
            if icd.open_refs == 0 {
                let alive = instance_count();
                if alive > 0 {
                    log_err!("close(): {alive} VkInstance(s) still alive");
                } else {
                    clear_empty_instance_maps();
                }
            }
        }
        0
    })
}

/// Interior-mutable wrapper placing static C HAL descriptors in writable `.data`.
#[repr(transparent)]
pub struct HmiCell<T>(UnsafeCell<T>);

// SAFETY: `HMI`, `HAL_MODULE_METHODS`, and `HAL_DEVICE` follow Android's `hwvulkan` ABI contract;
// the loader writes `HMI.common.dso` once on load before any HAL entry point is called.
unsafe impl<T> Sync for HmiCell<T> {}

impl<T> std::fmt::Debug for HmiCell<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HmiCell(..)")
    }
}

static HAL_MODULE_METHODS: HmiCell<hw_module_methods_t> =
    HmiCell(UnsafeCell::new(hw_module_methods_t {
        open: Some(hal_open),
    }));

static HAL_DEVICE: HmiCell<hwvulkan_device_t> = HmiCell(UnsafeCell::new(hwvulkan_device_t {
    common: hw_device_t {
        tag: HAL_SYS_HARDWARE_DEVICE_TAG,
        version: HAL_SYS_HWVULKAN_DEVICE_API_VERSION_0_1,
        module: HMI.0.get().cast::<hw_module_t>(),
        reserved: [0; 12],
        close: Some(hal_close),
    },
    EnumerateInstanceExtensionProperties: Some(hal_enumerate_instance_extension_properties),
    CreateInstance: Some(hal_create_instance),
    GetInstanceProcAddr: Some(hal_get_instance_proc_addr),
}));

/// Android `hwvulkan` module entry symbol (`HAL_MODULE_INFO_SYM`).
///
/// Android's `libvulkan` writes `HMI.common.dso` directly into this symbol after `dlopen`, so
/// wrapping it in `UnsafeCell` ensures the linker places `HMI` in writable `.data` rather than
/// read-only `.rodata`.
#[unsafe(no_mangle)]
pub static HMI: HmiCell<hwvulkan_module_t> = HmiCell(UnsafeCell::new(hwvulkan_module_t {
    common: hw_module_t {
        tag: HAL_SYS_HARDWARE_MODULE_TAG,
        module_api_version: const_u16(HAL_SYS_HWVULKAN_MODULE_API_VERSION_0_1),
        hal_api_version: const_u16(HAL_SYS_HARDWARE_HAL_API_VERSION),
        id: c"vulkan".as_ptr(),
        name: c"NVIDIA Vulkan HAL (nvidia-prolapse)".as_ptr(),
        author: c"nvidia-prolapse".as_ptr(),
        methods: HAL_MODULE_METHODS.0.get(),
        dso: ptr::null_mut(),
        reserved: [0; 25],
    },
}));

const _: () = {
    assert!(size_of::<HmiCell<hwvulkan_module_t>>() == size_of::<hwvulkan_module_t>());
};
