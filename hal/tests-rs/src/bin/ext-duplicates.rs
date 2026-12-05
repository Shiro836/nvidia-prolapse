// SPDX-License-Identifier: MIT
//! Extension-duplicate reproducer (`dEQP-VK.api.extension_duplicates.*`): enables every exposed
//! instance and device extension `--dup` times through `--icd`, `--hal`, or `--loader`.
//!
//! Usage:
//! `ext-duplicates (--icd ICD.so | --hal HAL.so | --loader libvulkan.so) [--sphal] [--dup N]`
//! `[--loop K] [--no-instance-dup] [--no-device-dup] [--skip name,name,...]`

use std::env;
use std::ffi::c_char;
use std::mem::zeroed;
use std::ptr;

use hal_tests::checks::fatal;
use hal_tests::hal::HalSession;
use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::{cbuf_eq, errln, outln};
use vk_probes::vk::{VkPfn, instance_pfn, load_gipa, vk_null};
use vk_test_sys::{
    PFN_vkCreateDevice, PFN_vkCreateInstance, PFN_vkDestroyDevice, PFN_vkDestroyInstance,
    PFN_vkEnumerateDeviceExtensionProperties, PFN_vkEnumerateInstanceExtensionProperties,
    PFN_vkEnumeratePhysicalDevices, VK_INCOMPLETE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_SUCCESS, VK_TEST_SYS_VK_API_VERSION_1_3,
    VkApplicationInfo, VkDevice, VkDeviceCreateInfo, VkDeviceQueueCreateInfo,
    VkExtensionProperties, VkInstance, VkInstanceCreateInfo, VkPhysicalDevice,
};

const DEFAULT_SKIP: &[&str] = &[
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_ray_tracing_pipeline",
    "VK_NV_cuda_kernel_launch",
    "VK_NV_optical_flow",
    "VK_NV_ray_tracing",
    "VK_NVX_binary_import",
];

fn is_skipped(name: &[c_char], extra_skip: &[String]) -> bool {
    extra_skip.iter().any(|s| cbuf_eq(name, s)) || DEFAULT_SKIP.iter().any(|&s| cbuf_eq(name, s))
}

fn duplicate_names(
    props: &[VkExtensionProperties],
    dup: u32,
    extra_skip: &[String],
) -> (Vec<*const c_char>, u32) {
    let mut names = Vec::with_capacity(props.len() * usize_from_u32(dup));
    let mut unique = 0_u32;
    for prop in props {
        if is_skipped(&prop.extensionName, extra_skip) {
            continue;
        }
        unique += 1;
        for _ in 0..dup {
            names.push(prop.extensionName.as_ptr());
        }
    }
    (names, unique)
}

enum Source {
    Icd { _lib: DynLib },
    Loader { _lib: DynLib },
    Hal { _hal: HalSession },
}

enum TargetKind {
    Icd(String),
    Hal(String),
    Loader(String),
}

struct CliArgs {
    target: TargetKind,
    dup_count: u32,
    loops: u32,
    inst_dup: bool,
    dev_dup: bool,
    sphal: bool,
    skip: Vec<String>,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut icd = None;
    let mut hal = None;
    let mut loader = None;
    let mut dup_count = 3_u32;
    let mut loops = 1_u32;
    let mut inst_dup = true;
    let mut dev_dup = true;
    let mut sphal = false;
    let mut skip = Vec::new();

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--icd" if idx + 1 < args.len() => {
                idx += 1;
                icd = Some(args[idx].clone());
            }
            "--hal" if idx + 1 < args.len() => {
                idx += 1;
                hal = Some(args[idx].clone());
            }
            "--loader" if idx + 1 < args.len() => {
                idx += 1;
                loader = Some(args[idx].clone());
            }
            "--sphal" => sphal = true,
            "--dup" if idx + 1 < args.len() => {
                idx += 1;
                dup_count = args[idx].parse::<u32>().unwrap_or(0);
            }
            "--loop" if idx + 1 < args.len() => {
                idx += 1;
                loops = args[idx].parse::<u32>().unwrap_or(0);
            }
            "--no-instance-dup" => inst_dup = false,
            "--no-device-dup" => dev_dup = false,
            "--skip" if idx + 1 < args.len() => {
                idx += 1;
                for tok in args[idx].split(',').filter(|s| !s.is_empty()) {
                    if skip.len() < 64 {
                        skip.push(tok.to_owned());
                    }
                }
            }
            other => {
                errln(format_args!("bad arg {other}"));
                std::process::exit(2);
            }
        }
        idx += 1;
    }

    let chosen = u8::from(icd.is_some()) + u8::from(hal.is_some()) + u8::from(loader.is_some());
    if chosen != 1 || dup_count == 0 {
        errln(format_args!(
            "usage: --icd ICD.so | --hal HAL.so | --loader libvulkan.so [--sphal] [--dup N]"
        ));
        std::process::exit(2);
    }
    let target = if let Some(p) = icd {
        TargetKind::Icd(p)
    } else if let Some(p) = loader {
        TargetKind::Loader(p)
    } else {
        TargetKind::Hal(hal.unwrap_or_default())
    };
    CliArgs {
        target,
        dup_count,
        loops,
        inst_dup,
        dev_dup,
        sphal,
        skip,
    }
}

type EntryPoints = (
    Source,
    <vk_test_sys::PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    <PFN_vkEnumerateInstanceExtensionProperties as VkPfn>::Fn,
    <PFN_vkCreateInstance as VkPfn>::Fn,
);

fn open_source(cli: &CliArgs) -> EntryPoints {
    match &cli.target {
        TargetKind::Icd(path) | TargetKind::Loader(path) => {
            let is_icd = matches!(cli.target, TargetKind::Icd(_));
            let lib = if cli.sphal {
                DynLib::open_sphal(path)
            } else {
                DynLib::open(path)
            }
            .unwrap_or_else(|e| fatal(format!("dlopen {path}: {e}")));
            let gipa =
                load_gipa(&lib, is_icd, false).unwrap_or_else(|e| fatal(format!("{e} in {path}")));
            // SAFETY: global Vulkan entry points resolved from `gipa(NULL, ...)`.
            let enum_inst_ext = unsafe {
                instance_pfn::<PFN_vkEnumerateInstanceExtensionProperties>(
                    gipa,
                    vk_null(),
                    c"vkEnumerateInstanceExtensionProperties",
                )
            }
            .unwrap_or_else(|_| fatal("global entry points missing"));
            // SAFETY: `vkCreateInstance` resolved from `gipa(NULL, ...)`.
            let create_inst = unsafe {
                instance_pfn::<PFN_vkCreateInstance>(gipa, vk_null(), c"vkCreateInstance")
            }
            .unwrap_or_else(|_| fatal("global entry points missing"));
            let owner = if is_icd {
                Source::Icd { _lib: lib }
            } else {
                Source::Loader { _lib: lib }
            };
            (owner, gipa, enum_inst_ext, create_inst)
        }
        TargetKind::Hal(hal_path) => {
            let session = HalSession::open(hal_path, cli.sphal)
                .unwrap_or_else(|e| fatal(format!("HAL {hal_path}: {e}")));
            let gipa = session.gipa().unwrap_or_else(|e| fatal(e));
            let enum_inst_ext = session.enum_instance_exts().unwrap_or_else(|e| fatal(e));
            let create_inst = session.create_instance().unwrap_or_else(|e| fatal(e));
            (
                Source::Hal { _hal: session },
                gipa,
                enum_inst_ext,
                create_inst,
            )
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single sequential harness enumerating and recreating instance/device extension lists"
)]
fn main() {
    let cli = parse_args();
    let (_owner, gipa, enum_inst_ext, create_inst) = open_source(&cli);

    for it in 0..cli.loops {
        let mut n = 0_u32;
        // SAFETY: count query for instance extensions.
        if unsafe { enum_inst_ext(ptr::null(), &raw mut n, ptr::null_mut()) } != VK_SUCCESS {
            fatal("enumerate instance exts");
        }
        let mut ie: Vec<VkExtensionProperties> = vec![
            // SAFETY: plain C struct.
            unsafe { zeroed() };
            usize_from_u32(n)
        ];
        // SAFETY: `ie` holds `n` writable entries.
        if unsafe { enum_inst_ext(ptr::null(), &raw mut n, ie.as_mut_ptr()) } != VK_SUCCESS {
            fatal("enumerate instance exts");
        }
        let mult_i = if cli.inst_dup { cli.dup_count } else { 1 };
        let (inames, ui) = duplicate_names(&ie, mult_i, &cli.skip);
        let ni = u32::try_from(inames.len()).unwrap_or_else(|_| fatal("extension count overflow"));
        let ai = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: c"ext-duplicates".as_ptr(),
            applicationVersion: 0,
            pEngineName: c"ext-duplicates".as_ptr(),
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
            enabledExtensionCount: ni,
            ppEnabledExtensionNames: inames.as_ptr(),
        };
        let mut inst: VkInstance = vk_null();
        // SAFETY: `ici` and `inames` remain live through `vkCreateInstance`.
        let r = unsafe { create_inst(&raw const ici, ptr::null(), &raw mut inst) };
        outln(format_args!(
            "[{it}] vkCreateInstance({ni} names = {ui} unique x {mult_i}) -> {r}"
        ));
        if r != VK_SUCCESS {
            std::process::exit(3);
        }

        // SAFETY: standard instance entry points on live `inst`.
        let enum_pd = unsafe {
            instance_pfn::<PFN_vkEnumeratePhysicalDevices>(
                gipa,
                inst,
                c"vkEnumeratePhysicalDevices",
            )
        }
        .unwrap_or_else(|_| fatal("instance entry points missing"));
        // SAFETY: `vkEnumerateDeviceExtensionProperties`.
        let enum_dev_ext = unsafe {
            instance_pfn::<PFN_vkEnumerateDeviceExtensionProperties>(
                gipa,
                inst,
                c"vkEnumerateDeviceExtensionProperties",
            )
        }
        .unwrap_or_else(|_| fatal("instance entry points missing"));
        // SAFETY: `vkCreateDevice`.
        let create_dev =
            unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
                .unwrap_or_else(|_| fatal("instance entry points missing"));
        // SAFETY: `vkDestroyDevice`.
        let destroy_dev =
            unsafe { instance_pfn::<PFN_vkDestroyDevice>(gipa, inst, c"vkDestroyDevice") }
                .unwrap_or_else(|_| fatal("instance entry points missing"));
        // SAFETY: `vkDestroyInstance`.
        let destroy_inst =
            unsafe { instance_pfn::<PFN_vkDestroyInstance>(gipa, inst, c"vkDestroyInstance") }
                .unwrap_or_else(|_| fatal("instance entry points missing"));

        let mut npd = 1_u32;
        let mut pd: VkPhysicalDevice = vk_null();
        // SAFETY: query first physical device.
        let r = unsafe { enum_pd(inst, &raw mut npd, &raw mut pd) };
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) || pd.is_null() {
            fatal(format!("no physical device ({r})"));
        }

        let mut dn = 0_u32;
        // SAFETY: count query for device extensions.
        if unsafe { enum_dev_ext(pd, ptr::null(), &raw mut dn, ptr::null_mut()) } != VK_SUCCESS {
            fatal("enumerate device exts");
        }
        let mut de: Vec<VkExtensionProperties> = vec![
            // SAFETY: plain C struct.
            unsafe { zeroed() };
            usize_from_u32(dn)
        ];
        // SAFETY: `de` holds `dn` writable entries.
        if unsafe { enum_dev_ext(pd, ptr::null(), &raw mut dn, de.as_mut_ptr()) } != VK_SUCCESS {
            fatal("enumerate device exts");
        }
        let mult_d = if cli.dev_dup { cli.dup_count } else { 1 };
        let (dnames, ud) = duplicate_names(&de, mult_d, &cli.skip);
        let nd = u32::try_from(dnames.len()).unwrap_or_else(|_| fatal("extension count overflow"));
        let prio = 1.0_f32;
        let qci = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &raw const prio,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: nd,
            ppEnabledExtensionNames: dnames.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut dev: VkDevice = vk_null();
        // SAFETY: `pd`, `dci`, and `dnames` are valid.
        let r = unsafe { create_dev(pd, &raw const dci, ptr::null(), &raw mut dev) };
        outln(format_args!(
            "[{it}] vkCreateDevice({nd} names = {ud} unique x {mult_d}) -> {r}"
        ));
        if r != VK_SUCCESS {
            std::process::exit(4);
        }
        // SAFETY: `dev` is idle and valid.
        unsafe { destroy_dev(dev, ptr::null()) };
        // SAFETY: `dev` has been destroyed.
        unsafe { destroy_inst(inst, ptr::null()) };
        outln(format_args!("[{it}] destroyed"));
    }
    outln(format_args!("OK"));
}
