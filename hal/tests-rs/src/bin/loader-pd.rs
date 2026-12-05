// SPDX-License-Identifier: MIT
//! Host test of `vkSetPrivateData`/`vkGetPrivateData` on loader-owned objects (`VkSwapchainKHR`,
//! `VkSurfaceKHR`) through `vulkan.nvidia.so` on the real GPU.
//!
//! Usage: `loader-pd [HAL.so]`

use std::env;
use std::ffi::{CStr, c_void};
use std::io::Write as _;
use std::mem::zeroed;
use std::ptr;

use hal_tests::checks::{Checks, fatal, must};
use hal_tests::hal::HalSession;
use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::{DynLib, dladdr_contains};
use vk_probes::io_util::{
    cbuf_to_string, outln, vk_version_major, vk_version_minor, vk_version_patch,
};
use vk_probes::vk::{
    VkHandle, VkPfn, cast_vk_fn, device_pfn, instance_pfn, load_gipa, resolve_gdpa,
    select_nvidia_pd, try_device_pfn, vk_fn_addr, vk_null,
};
use vk_test_sys::{
    PFN_vkCreateDevice, PFN_vkCreateImage, PFN_vkCreatePrivateDataSlot, PFN_vkDestroyDevice,
    PFN_vkDestroyImage, PFN_vkDestroyInstance, PFN_vkDestroyPrivateDataSlot,
    PFN_vkEnumeratePhysicalDevices, PFN_vkGetDeviceProcAddr, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceQueueFamilyProperties, PFN_vkGetPrivateData, PFN_vkSetPrivateData,
    VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_OBJECT_TYPE_IMAGE, VK_OBJECT_TYPE_SURFACE_KHR,
    VK_OBJECT_TYPE_SWAPCHAIN_KHR, VK_QUEUE_GRAPHICS_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
    VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO, VK_SUCCESS, VK_TEST_SYS_VK_API_VERSION_1_3,
    VK_TRUE, VkApplicationInfo, VkDevice, VkDeviceCreateInfo, VkDeviceQueueCreateInfo, VkExtent3D,
    VkImage, VkImageCreateInfo, VkInstance, VkInstanceCreateInfo, VkPhysicalDevice,
    VkPhysicalDevicePrivateDataFeatures, VkPrivateDataSlot, VkPrivateDataSlotCreateInfo,
    VkQueueFamilyProperties,
};

fn dp_hal<P: VkPfn>(
    checks: &mut Checks,
    dev_proc: <PFN_vkGetDeviceProcAddr as VkPfn>::Fn,
    dev: VkDevice,
    name: &CStr,
) -> P::Fn {
    // SAFETY: `dev_proc` and `dev` are valid.
    let raw = unsafe { dev_proc(dev, name.as_ptr()) };
    if raw.is_none() {
        fatal(format!("GDPA(device, {}) = NULL", name.to_string_lossy()));
    }
    let addr = vk_fn_addr(raw);
    // SAFETY: `addr` is a non-null code pointer returned by `vkGetDeviceProcAddr`.
    let (in_hal, fname) = unsafe { dladdr_contains(addr, "vulkan.nvidia.so") };
    checks.check(
        in_hal,
        format_args!(
            "GDPA(device, {}) = {addr:p} in {fname}",
            name.to_string_lossy()
        ),
    );
    // SAFETY: `P` matches `name`'s declared Vulkan C signature.
    unsafe { cast_vk_fn::<P::Fn>(raw) }
        .unwrap_or_else(|| fatal(format!("GDPA(device, {}) = NULL", name.to_string_lossy())))
}

#[expect(
    clippy::too_many_lines,
    reason = "linear private-data verification sequence mirroring the HAL contract checks"
)]
fn main() {
    let halpath = env::args()
        .nth(1)
        .unwrap_or_else(|| String::from("out/host/vulkan.nvidia.so"));
    outln(format_args!("loader-pd: HAL {halpath}"));

    let hal =
        HalSession::open(&halpath, false).unwrap_or_else(|e| fatal(format!("open {halpath}: {e}")));
    let gipa = hal.gipa().unwrap_or_else(|e| fatal(e));
    let create_inst = hal.create_instance().unwrap_or_else(|e| fatal(e));

    let ai = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"loader-pd".as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_3,
    };
    let ici = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: &raw const ai,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    let mut inst: VkInstance = vk_null();
    // SAFETY: `ici` and `inst` are valid.
    must("hal->CreateInstance", unsafe {
        create_inst(&raw const ici, ptr::null(), &raw mut inst)
    });

    // SAFETY: standard core Vulkan 1.3 instance entry points.
    let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkEnumeratePhysicalDevices`.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceProperties`.
    let get_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkGetPhysicalDeviceQueueFamilyProperties`.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkCreateDevice`.
    let create_dev = unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
        .unwrap_or_else(|e| fatal(e));
    // SAFETY: `vkDestroyInstance`.
    let destroy_inst =
        unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
            .unwrap_or_else(|e| fatal(e));

    let mut npd = 0_u32;
    // SAFETY: count query.
    must("EnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, ptr::null_mut())
    });
    let mut pds = vec![vk_null::<VkPhysicalDevice>(); usize_from_u32(npd)];
    // SAFETY: `pds` has `npd` entries.
    must("EnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut npd, pds.as_mut_ptr())
    });
    // SAFETY: `pds` belong to `inst`.
    let (pd, props) = unsafe { select_nvidia_pd(&pds, get_props) }
        .unwrap_or_else(|| fatal("no NVIDIA (0x10de) physical device"));
    outln(format_args!(
        "  device: {} api {}.{}.{}",
        cbuf_to_string(&props.deviceName),
        vk_version_major(props.apiVersion),
        vk_version_minor(props.apiVersion),
        vk_version_patch(props.apiVersion),
    ));
    if props.apiVersion < VK_TEST_SYS_VK_API_VERSION_1_3 {
        fatal("needs a Vulkan 1.3 device");
    }

    let mut nq = 0_u32;
    // SAFETY: count query.
    unsafe { get_qf(pd, &raw mut nq, ptr::null_mut()) };
    let mut qf: Vec<VkQueueFamilyProperties> = vec![
        // SAFETY: plain C struct.
        unsafe { zeroed() };
        usize_from_u32(nq)
    ];
    // SAFETY: `qf` has `nq` entries.
    unsafe { get_qf(pd, &raw mut nq, qf.as_mut_ptr()) };
    let qfi = qf
        .iter()
        .enumerate()
        .find(|(_, q)| (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .and_then(|(i, _)| u32::try_from(i).ok())
        .unwrap_or(0);

    let qprio = 1.0_f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        queueFamilyIndex: qfi,
        queueCount: 1,
        pQueuePriorities: &raw const qprio,
    };
    let dexts = [
        c"VK_ANDROID_native_buffer".as_ptr(),
        c"VK_EXT_private_data".as_ptr(),
    ];
    let pdf = VkPhysicalDevicePrivateDataFeatures {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
        pNext: ptr::null_mut(),
        privateData: VK_TRUE,
    };
    let dci = VkDeviceCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        pNext: (&raw const pdf).cast::<c_void>(),
        flags: 0,
        queueCreateInfoCount: 1,
        pQueueCreateInfos: &raw const qci,
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 2,
        ppEnabledExtensionNames: dexts.as_ptr(),
        pEnabledFeatures: ptr::null(),
    };
    let mut dev: VkDevice = vk_null();
    // SAFETY: `pd`, `dci`, and `dev` are valid.
    must("CreateDevice", unsafe {
        create_dev(pd, &raw const dci, ptr::null(), &raw mut dev)
    });

    let mut checks = Checks::new();
    let set_pd = dp_hal::<PFN_vkSetPrivateData>(&mut checks, dev_proc, dev, c"vkSetPrivateData");
    let get_pd = dp_hal::<PFN_vkGetPrivateData>(&mut checks, dev_proc, dev, c"vkGetPrivateData");
    let set_pd_ext =
        dp_hal::<PFN_vkSetPrivateData>(&mut checks, dev_proc, dev, c"vkSetPrivateDataEXT");
    let get_pd_ext =
        dp_hal::<PFN_vkGetPrivateData>(&mut checks, dev_proc, dev, c"vkGetPrivateDataEXT");
    let destroy_slot = dp_hal::<PFN_vkDestroyPrivateDataSlot>(
        &mut checks,
        dev_proc,
        dev,
        c"vkDestroyPrivateDataSlot",
    );
    let destroy_slot_ext = dp_hal::<PFN_vkDestroyPrivateDataSlot>(
        &mut checks,
        dev_proc,
        dev,
        c"vkDestroyPrivateDataSlotEXT",
    );

    // SAFETY: standard device entry points.
    let create_slot = unsafe {
        device_pfn::<PFN_vkCreatePrivateDataSlot>(dev_proc, dev, c"vkCreatePrivateDataSlot")
    }
    .unwrap_or_else(|_| fatal("missing device entry point"));
    // SAFETY: `vkCreatePrivateDataSlotEXT`.
    let create_slot_ext = unsafe {
        device_pfn::<PFN_vkCreatePrivateDataSlot>(dev_proc, dev, c"vkCreatePrivateDataSlotEXT")
    }
    .unwrap_or_else(|_| fatal("missing device entry point"));
    // SAFETY: `vkCreateImage`.
    let create_image = unsafe { device_pfn::<PFN_vkCreateImage>(dev_proc, dev, c"vkCreateImage") }
        .unwrap_or_else(|_| fatal("missing device entry point"));
    // SAFETY: `vkDestroyImage`.
    let destroy_image =
        unsafe { device_pfn::<PFN_vkDestroyImage>(dev_proc, dev, c"vkDestroyImage") }
            .unwrap_or_else(|_| fatal("missing device entry point"));
    // SAFETY: `vkDestroyDevice`.
    let destroy_dev =
        unsafe { device_pfn::<PFN_vkDestroyDevice>(dev_proc, dev, c"vkDestroyDevice") }
            .unwrap_or_else(|_| fatal("missing device entry point"));

    let sci = VkPrivateDataSlotCreateInfo {
        sType: VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
    };
    let mut s1: VkPrivateDataSlot = vk_null();
    let mut s2: VkPrivateDataSlot = vk_null();
    let mut s3: VkPrivateDataSlot = vk_null();
    // SAFETY: `dev` and `sci` are valid.
    must("CreateSlot(s1)", unsafe {
        create_slot(dev, &raw const sci, ptr::null(), &raw mut s1)
    });
    // SAFETY: `dev` and `sci` are valid.
    must("CreateSlot(s2)", unsafe {
        create_slot(dev, &raw const sci, ptr::null(), &raw mut s2)
    });
    // SAFETY: `dev` and `sci` are valid.
    must("CreateSlotEXT(s3)", unsafe {
        create_slot_ext(dev, &raw const sci, ptr::null(), &raw mut s3)
    });

    let sc = 0x5c_u64;
    let mut v1 = 1234_u64;
    let mut v2 = 1234_u64;
    let mut v3 = 1234_u64;
    // SAFETY: `dev` and slots are valid.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s1, &raw mut v1) };
    // SAFETY: `dev` and slots are valid.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s2, &raw mut v2) };
    // SAFETY: `dev` and slots are valid.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SURFACE_KHR, sc, s3, &raw mut v3) };
    checks.check(
        v1 == 0 && v2 == 0 && v3 == 0,
        format_args!(
            "never-set private data of swapchain 0x5C / surface 0x5C reads 0 (core {v1}, EXT {v2}, surface {v3})"
        ),
    );

    // SAFETY: setting private data on loader-owned object types.
    let r1 = unsafe { set_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s1, 111) };
    // SAFETY: `set_pd_ext`.
    let r2 = unsafe { set_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s2, 222) };
    // SAFETY: `set_pd`.
    let r3 = unsafe { set_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s3, 333) };
    // SAFETY: `set_pd_ext` on surface with same handle value.
    let r4 = unsafe { set_pd_ext(dev, VK_OBJECT_TYPE_SURFACE_KHR, sc, s1, 444) };
    checks.check(
        r1 == VK_SUCCESS && r2 == VK_SUCCESS && r3 == VK_SUCCESS && r4 == VK_SUCCESS,
        format_args!(
            "vkSetPrivateData(swapchain 0x5C: s1 core, s2 EXT, s3 core; surface 0x5C: s1 EXT) -> {r1} {r2} {r3} {r4}"
        ),
    );

    v1 = 0;
    v2 = 0;
    v3 = 0;
    let mut v4 = 0_u64;
    // SAFETY: read back across core/EXT entry points.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s1, &raw mut v1) };
    // SAFETY: `get_pd`.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s2, &raw mut v2) };
    // SAFETY: `get_pd_ext`.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s3, &raw mut v3) };
    // SAFETY: `get_pd`.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SURFACE_KHR, sc, s1, &raw mut v4) };
    checks.check(
        v1 == 111 && v2 == 222 && v3 == 333 && v4 == 444,
        format_args!(
            "read back across core/EXT entry points: swapchain s1 {v1} s2 {v2} s3 {v3}, surface s1 {v4}"
        ),
    );

    // SAFETY: overwrite s1.
    must("SetPD overwrite", unsafe {
        set_pd(
            dev,
            VK_OBJECT_TYPE_SWAPCHAIN_KHR,
            sc,
            s1,
            0xdead_beef_cafe_f00d,
        )
    });
    // SAFETY: read back overwritten s1.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s1, &raw mut v1) };
    // SAFETY: read another handle on s1.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc + 1, s1, &raw mut v2) };
    checks.check(
        v1 == 0xdead_beef_cafe_f00d && v2 == 0,
        format_args!("overwrite s1 -> 0x{v1:x}; another handle (0x5D) on s1 reads {v2}"),
    );

    let old1 = s1;
    let old3 = s3;
    // SAFETY: destroying valid slots.
    unsafe { destroy_slot(dev, s1, ptr::null()) };
    // SAFETY: destroying valid slot via EXT entry point.
    unsafe { destroy_slot_ext(dev, s3, ptr::null()) };
    let mut s4: VkPrivateDataSlot = vk_null();
    let mut s5: VkPrivateDataSlot = vk_null();
    // SAFETY: creating fresh slots.
    must("CreateSlot(s4)", unsafe {
        create_slot(dev, &raw const sci, ptr::null(), &raw mut s4)
    });
    // SAFETY: creating fresh slot via EXT entry point.
    must("CreateSlotEXT(s5)", unsafe {
        create_slot_ext(dev, &raw const sci, ptr::null(), &raw mut s5)
    });
    v1 = 1234;
    v3 = 1234;
    // SAFETY: reading fresh slots and surviving s2.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s4, &raw mut v1) };
    // SAFETY: `get_pd_ext`.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s5, &raw mut v3) };
    // SAFETY: `get_pd`.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s2, &raw mut v2) };
    let recycled = s4 == old1 || s4 == old3 || s5 == old1 || s5 == old3;
    checks.check(
        v1 == 0 && v3 == 0 && v2 == 222,
        format_args!(
            "after destroying s1/s3: new slots read {v1} / {v3} (handles {}), s2 still {v2}",
            if recycled { "recycled" } else { "fresh" }
        ),
    );

    let ci = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: 16,
            height: 16,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_SAMPLED_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: ptr::null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut img: VkImage = vk_null();
    // SAFETY: `dev`, `ci`, and `img` are valid.
    must("CreateImage", unsafe {
        create_image(dev, &raw const ci, ptr::null(), &raw mut img)
    });
    let ih = img.to_u64();
    let mut iv = 0_u64;
    let mut iv0 = 1234_u64;
    // SAFETY: reading/writing private data on a real `VkImage`.
    unsafe { get_pd(dev, VK_OBJECT_TYPE_IMAGE, ih, s4, &raw mut iv0) };
    // SAFETY: `set_pd`.
    let ri = unsafe { set_pd(dev, VK_OBJECT_TYPE_IMAGE, ih, s2, 555) };
    // SAFETY: `get_pd_ext`.
    unsafe { get_pd_ext(dev, VK_OBJECT_TYPE_IMAGE, ih, s2, &raw mut iv) };
    checks.check(
        ri == VK_SUCCESS && iv == 555 && iv0 == 0,
        format_args!(
            "real VkImage 0x{ih:x}: never-set {iv0}, set s2 = 555 -> {ri}, read back {iv}"
        ),
    );

    // Informational control: raw ICD `vkSetPrivateData` on the same fake swapchain handle in a child.
    {
        #[cfg(target_arch = "x86")]
        let icd_path = "/usr/lib32/libEGL_nvidia.so.0";
        #[cfg(not(target_arch = "x86"))]
        let icd_path = "/usr/lib/libEGL_nvidia.so.0";
        let raw_fn = DynLib::open_noload(icd_path).and_then(|icd_lib| {
            let icd_gipa = load_gipa(&icd_lib, true, false).ok()?;
            // SAFETY: resolving `vkGetDeviceProcAddr` from the already-loaded ICD.
            let icd_dev_proc = unsafe { resolve_gdpa(icd_gipa, inst) }.ok()?;
            // SAFETY: resolving `vkSetPrivateData` from the raw ICD.
            let raw = unsafe {
                try_device_pfn::<PFN_vkSetPrivateData>(icd_dev_proc, dev, c"vkSetPrivateData")
            };
            Some((icd_lib, raw))
        });
        match raw_fn {
            Some((_icd_lib, Some(raw))) => {
                let _flushed = std::io::stdout().flush();
                // SAFETY: `fork()` in a single-threaded test to isolate a potential raw-ICD crash.
                let pid = unsafe { libc::fork() };
                if pid == 0 {
                    // SAFETY: testing raw ICD behaviour in an isolated child process.
                    let rr = unsafe { raw(dev, VK_OBJECT_TYPE_SWAPCHAIN_KHR, sc, s2, 1) };
                    // SAFETY: `_exit` terminates the forked child without running parent destructors.
                    unsafe { libc::_exit(i32::from(rr != VK_SUCCESS)) };
                }
                let mut st: libc::c_int = 0;
                // SAFETY: wait for the forked child process.
                let _waited = unsafe { libc::waitpid(pid, &raw mut st, 0) };
                let (how, code) = if libc::WIFSIGNALED(st) {
                    ("killed by signal", libc::WTERMSIG(st))
                } else {
                    ("exited", libc::WEXITSTATUS(st))
                };
                outln(format_args!(
                    "  control: raw ICD vkSetPrivateData(SWAPCHAIN, 0x5C) in a child: {how} {code}"
                ));
            }
            _ => {
                outln(format_args!(
                    "  control: raw ICD vkSetPrivateData not reachable (not run)"
                ));
            }
        }
    }

    // SAFETY: orderly teardown of device objects, device, instance, and HAL.
    unsafe { destroy_image(dev, img, ptr::null()) };
    // SAFETY: `s2` is valid.
    unsafe { destroy_slot(dev, s2, ptr::null()) };
    // SAFETY: `s4` is valid.
    unsafe { destroy_slot(dev, s4, ptr::null()) };
    // SAFETY: `s5` is valid.
    unsafe { destroy_slot_ext(dev, s5, ptr::null()) };
    // SAFETY: all child device objects destroyed.
    unsafe { destroy_dev(dev, ptr::null()) };
    // SAFETY: device destroyed.
    unsafe { destroy_inst(inst, ptr::null()) };
    let _close_rc = hal.close();

    outln(format_args!(
        "loader-pd: {} failure(s) -> {}",
        checks.failures(),
        if checks.failures() != 0 { "FAIL" } else { "OK" }
    ));
    std::process::exit(checks.exit_code());
}
