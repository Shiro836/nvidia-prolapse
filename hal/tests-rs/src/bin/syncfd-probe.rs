// SPDX-License-Identifier: MIT
//! Raw-ICD probe for NVIDIA driver defects with temporarily imported `SYNC_FD` payloads
//! (`fence-pending-wait`, `sem-signalled-leak`, `sem-pending`, `sem-minus-one`).
//!
//! Each case runs in a forked child process (a crash reports as `DEFECT`).
//!
//! Usage: `syncfd-probe --icd /usr/lib/libEGL_nvidia.so.0`

use std::env;
use std::ffi::c_void;
use std::io::Write as _;
use std::mem::zeroed;
use std::ptr;

use hal_tests::checks::{fatal, must};
use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::{cbuf_to_string, outln};
use vk_probes::sys::{close_fd, disable_mesa_shader_cache, open_fd_count, poll_in};
use vk_probes::vk::{
    VkHandle, VkPfn, device_pfn, instance_pfn, load_gipa, resolve_create_instance, resolve_gdpa,
    select_nvidia_pd, vk_null,
};
use vk_test_sys::{
    PFN_vkCreateDevice, PFN_vkCreateFence, PFN_vkCreateSemaphore, PFN_vkDestroyDevice,
    PFN_vkDestroyFence, PFN_vkDestroySemaphore, PFN_vkEnumeratePhysicalDevices,
    PFN_vkGetDeviceQueue, PFN_vkGetFenceFdKHR, PFN_vkGetPhysicalDeviceProperties,
    PFN_vkGetPhysicalDeviceProperties2, PFN_vkImportFenceFdKHR, PFN_vkImportSemaphoreFdKHR,
    PFN_vkQueueSubmit, PFN_vkQueueWaitIdle, PFN_vkSignalSemaphore, PFN_vkWaitForFences,
    VK_DRIVER_ID_NVIDIA_PROPRIETARY, VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, VK_FENCE_IMPORT_TEMPORARY_BIT,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
    VK_SEMAPHORE_TYPE_TIMELINE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
    VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_SUCCESS, VK_TEST_SYS_VK_API_VERSION_1_2,
    VK_TIMEOUT, VK_TRUE, VkApplicationInfo, VkDevice, VkDeviceCreateInfo, VkDeviceQueueCreateInfo,
    VkExportFenceCreateInfo, VkFence, VkFenceCreateInfo, VkFenceGetFdInfoKHR,
    VkImportFenceFdInfoKHR, VkImportSemaphoreFdInfoKHR, VkInstance, VkInstanceCreateInfo,
    VkPhysicalDevice, VkPhysicalDeviceDriverProperties, VkPhysicalDeviceProperties,
    VkPhysicalDeviceProperties2, VkPhysicalDeviceTimelineSemaphoreFeatures, VkPipelineStageFlags,
    VkQueue, VkSemaphore, VkSemaphoreCreateInfo, VkSemaphoreSignalInfo, VkSemaphoreTypeCreateInfo,
    VkSubmitInfo, VkTimelineSemaphoreSubmitInfo,
};

struct ProbeCtx {
    _lib: DynLib,
    dev: VkDevice,
    queue: VkQueue,
    props: VkPhysicalDeviceProperties,
    drv: VkPhysicalDeviceDriverProperties,
    create_fence: <PFN_vkCreateFence as VkPfn>::Fn,
    destroy_fence: <PFN_vkDestroyFence as VkPfn>::Fn,
    create_sem: <PFN_vkCreateSemaphore as VkPfn>::Fn,
    destroy_sem: <PFN_vkDestroySemaphore as VkPfn>::Fn,
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    queue_wait_idle: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    wait_fences: <PFN_vkWaitForFences as VkPfn>::Fn,
    get_fence_fd: <PFN_vkGetFenceFdKHR as VkPfn>::Fn,
    import_fence_fd: <PFN_vkImportFenceFdKHR as VkPfn>::Fn,
    import_sem_fd: <PFN_vkImportSemaphoreFdKHR as VkPfn>::Fn,
    signal_sem: <PFN_vkSignalSemaphore as VkPfn>::Fn,
    destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
}

impl ProbeCtx {
    #[expect(
        clippy::too_many_lines,
        reason = "linear Vulkan ICD setup for sync_fd export/import probe"
    )]
    fn setup(icd: &str, quiet: bool) -> Self {
        let lib = DynLib::open(icd).unwrap_or_else(|e| fatal(format!("dlopen({icd}): {e}")));
        let gipa = load_gipa(&lib, true, false)
            .unwrap_or_else(|_| fatal(format!("{icd} has no vk_icdGetInstanceProcAddr")));
        // SAFETY: `gipa` is valid.
        let create_inst = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| fatal(e));
        let ai = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: ptr::null(),
            applicationVersion: 0,
            pEngineName: ptr::null(),
            engineVersion: 0,
            apiVersion: VK_TEST_SYS_VK_API_VERSION_1_2,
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
        must("vkCreateInstance", unsafe {
            create_inst(&raw const ici, ptr::null(), &raw mut inst)
        });

        // SAFETY: standard Vulkan 1.2 instance functions.
        let enum_pds = unsafe {
            instance_pfn::<PFN_vkEnumeratePhysicalDevices>(
                gipa,
                inst,
                c"vkEnumeratePhysicalDevices",
            )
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
        // SAFETY: `vkGetPhysicalDeviceProperties2`.
        let get_props2 = unsafe {
            instance_pfn::<PFN_vkGetPhysicalDeviceProperties2>(
                gipa,
                inst,
                c"vkGetPhysicalDeviceProperties2",
            )
        }
        .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkCreateDevice`.
        let create_dev =
            unsafe { instance_pfn::<PFN_vkCreateDevice>(gipa, inst, c"vkCreateDevice") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkGetDeviceProcAddr`.
        let dev_proc = unsafe { resolve_gdpa(gipa, inst) }.unwrap_or_else(|e| fatal(e));

        let mut pds = [vk_null::<VkPhysicalDevice>(); 16];
        let mut n = 16_u32;
        // SAFETY: `pds` holds 16 slots.
        must("vkEnumeratePhysicalDevices", unsafe {
            enum_pds(inst, &raw mut n, pds.as_mut_ptr())
        });
        // SAFETY: `pds[..n]` belong to `inst`.
        let (pd, props) = unsafe { select_nvidia_pd(&pds[..usize_from_u32(n)], get_props) }
            .unwrap_or_else(|| fatal("no NVIDIA Vulkan 1.2 device"));
        if props.apiVersion < VK_TEST_SYS_VK_API_VERSION_1_2 {
            fatal("no NVIDIA Vulkan 1.2 device");
        }
        let mut drv: VkPhysicalDeviceDriverProperties = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        let mut p2: VkPhysicalDeviceProperties2 = {
            // SAFETY: plain C struct.
            unsafe { zeroed() }
        };
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = (&raw mut drv).cast::<c_void>();
        // SAFETY: `pd` and `p2` are valid.
        unsafe { get_props2(pd, &raw mut p2) };
        if !quiet {
            outln(format_args!(
                "device: {}, driver {} {} (branch {})",
                cbuf_to_string(&props.deviceName),
                cbuf_to_string(&drv.driverName),
                cbuf_to_string(&drv.driverInfo),
                props.driverVersion >> 22,
            ));
        }

        let prio = 1.0_f32;
        let qi = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &raw const prio,
        };
        let exts = [
            c"VK_KHR_external_fence_fd".as_ptr(),
            c"VK_KHR_external_semaphore_fd".as_ptr(),
        ];
        let tsf = VkPhysicalDeviceTimelineSemaphoreFeatures {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            pNext: ptr::null_mut(),
            timelineSemaphore: VK_TRUE,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: (&raw const tsf).cast::<c_void>(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &raw const qi,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 2,
            ppEnabledExtensionNames: exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut dev: VkDevice = vk_null();
        // SAFETY: `pd`, `dci`, and `dev` are valid.
        must("vkCreateDevice", unsafe {
            create_dev(pd, &raw const dci, ptr::null(), &raw mut dev)
        });

        // SAFETY: device functions on `dev`.
        let get_queue =
            unsafe { device_pfn::<PFN_vkGetDeviceQueue>(dev_proc, dev, c"vkGetDeviceQueue") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkCreateFence`.
        let create_fence =
            unsafe { device_pfn::<PFN_vkCreateFence>(dev_proc, dev, c"vkCreateFence") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkDestroyFence`.
        let destroy_fence =
            unsafe { device_pfn::<PFN_vkDestroyFence>(dev_proc, dev, c"vkDestroyFence") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkCreateSemaphore`.
        let create_sem =
            unsafe { device_pfn::<PFN_vkCreateSemaphore>(dev_proc, dev, c"vkCreateSemaphore") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkDestroySemaphore`.
        let destroy_sem =
            unsafe { device_pfn::<PFN_vkDestroySemaphore>(dev_proc, dev, c"vkDestroySemaphore") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkQueueSubmit`.
        let queue_submit =
            unsafe { device_pfn::<PFN_vkQueueSubmit>(dev_proc, dev, c"vkQueueSubmit") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkQueueWaitIdle`.
        let queue_wait_idle =
            unsafe { device_pfn::<PFN_vkQueueWaitIdle>(dev_proc, dev, c"vkQueueWaitIdle") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkWaitForFences`.
        let wait_fences =
            unsafe { device_pfn::<PFN_vkWaitForFences>(dev_proc, dev, c"vkWaitForFences") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkGetFenceFdKHR`.
        let get_fence_fd =
            unsafe { device_pfn::<PFN_vkGetFenceFdKHR>(dev_proc, dev, c"vkGetFenceFdKHR") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkImportFenceFdKHR`.
        let import_fence_fd =
            unsafe { device_pfn::<PFN_vkImportFenceFdKHR>(dev_proc, dev, c"vkImportFenceFdKHR") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkImportSemaphoreFdKHR`.
        let import_sem_fd = unsafe {
            device_pfn::<PFN_vkImportSemaphoreFdKHR>(dev_proc, dev, c"vkImportSemaphoreFdKHR")
        }
        .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkSignalSemaphore`.
        let signal_sem =
            unsafe { device_pfn::<PFN_vkSignalSemaphore>(dev_proc, dev, c"vkSignalSemaphore") }
                .unwrap_or_else(|e| fatal(e));
        // SAFETY: `vkDestroyDevice`.
        let destroy_dev =
            unsafe { device_pfn::<PFN_vkDestroyDevice>(dev_proc, dev, c"vkDestroyDevice") }
                .unwrap_or_else(|e| fatal(e));

        let mut queue: VkQueue = vk_null();
        // SAFETY: queue family 0, index 0.
        unsafe { get_queue(dev, 0, 0, &raw mut queue) };

        Self {
            _lib: lib,
            dev,
            queue,
            props,
            drv,
            create_fence,
            destroy_fence,
            create_sem,
            destroy_sem,
            queue_submit,
            queue_wait_idle,
            wait_fences,
            get_fence_fd,
            import_fence_fd,
            import_sem_fd,
            signal_sem,
            destroy_dev,
        }
    }

    fn timeline(&self) -> VkSemaphore {
        let t = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: 0,
        };
        let ci = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const t).cast::<c_void>(),
            flags: 0,
        };
        let mut s: VkSemaphore = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        must("CreateSemaphore(timeline)", unsafe {
            (self.create_sem)(self.dev, &raw const ci, ptr::null(), &raw mut s)
        });
        s
    }

    fn host_signal(&self, tl: VkSemaphore) {
        let si = VkSemaphoreSignalInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            pNext: ptr::null(),
            semaphore: tl,
            value: 1,
        };
        // SAFETY: `tl` is a live timeline semaphore.
        must("SignalSemaphore", unsafe {
            (self.signal_sem)(self.dev, &raw const si)
        });
    }

    fn export_fence(&self) -> VkFence {
        let e = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: (&raw const e).cast::<c_void>(),
            flags: 0,
        };
        let mut f: VkFence = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        must("CreateFence(export)", unsafe {
            (self.create_fence)(self.dev, &raw const ci, ptr::null(), &raw mut f)
        });
        f
    }

    fn export_fd(&self, xf: VkFence, tl: VkSemaphore) -> i32 {
        let one = 1_u64;
        let st: VkPipelineStageFlags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        let ts = VkTimelineSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreValueCount: 1,
            pWaitSemaphoreValues: &raw const one,
            signalSemaphoreValueCount: 0,
            pSignalSemaphoreValues: ptr::null(),
        };
        let has_tl = !tl.is_vk_null();
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: if has_tl {
                (&raw const ts).cast::<c_void>()
            } else {
                ptr::null()
            },
            waitSemaphoreCount: u32::from(has_tl),
            pWaitSemaphores: if has_tl { &raw const tl } else { ptr::null() },
            pWaitDstStageMask: if has_tl { &raw const st } else { ptr::null() },
            commandBufferCount: 0,
            pCommandBuffers: ptr::null(),
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `self.queue`, `si`, and `xf` are valid.
        must("QueueSubmit", unsafe {
            (self.queue_submit)(self.queue, 1, &raw const si, xf)
        });
        let g = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: xf,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut fd = -1_i32;
        // SAFETY: `xf` was just submitted.
        must("GetFenceFdKHR", unsafe {
            (self.get_fence_fd)(self.dev, &raw const g, &raw mut fd)
        });
        fd
    }

    fn import_sem(&self, s: VkSemaphore, fd: i32) {
        let info = VkImportSemaphoreFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            pNext: ptr::null(),
            semaphore: s,
            flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            fd,
        };
        // SAFETY: transfers `fd` ownership to `s`.
        must("ImportSemaphoreFdKHR", unsafe {
            (self.import_sem_fd)(self.dev, &raw const info)
        });
    }

    fn wait_sem(&self, s: VkSemaphore) {
        let st: VkPipelineStageFlags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        let w = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &raw const s,
            pWaitDstStageMask: &raw const st,
            commandBufferCount: 0,
            pCommandBuffers: ptr::null(),
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        // SAFETY: `self.queue` and `w` are valid.
        must("QueueSubmit(wait)", unsafe {
            (self.queue_submit)(self.queue, 1, &raw const w, vk_null())
        });
    }

    fn case_fence_pending_wait(&self) -> i32 {
        let tl = self.timeline();
        let xf = self.export_fence();
        let ci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut af: VkFence = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        must("CreateFence(af)", unsafe {
            (self.create_fence)(self.dev, &raw const ci, ptr::null(), &raw mut af)
        });
        let fd = self.export_fd(xf, tl);
        let (pr, _) = poll_in(fd, 0);
        if pr != 0 {
            outln(format_args!("    sync_file {fd} not pending at the import"));
            return 1;
        }
        let imp = VkImportFenceFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: af,
            flags: VK_FENCE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
            fd,
        };
        // SAFETY: transfers `fd` ownership into `af`.
        must("ImportFenceFdKHR", unsafe {
            (self.import_fence_fd)(self.dev, &raw const imp)
        });
        let _flushed = std::io::stdout().flush();
        // SAFETY: bounded 100 ms wait on pending fence.
        let w1 = unsafe { (self.wait_fences)(self.dev, 1, &raw const af, VK_TRUE, 100_000_000) };
        self.host_signal(tl);
        // SAFETY: bounded 5 s wait after signalling `tl`.
        let w2 = unsafe { (self.wait_fences)(self.dev, 1, &raw const af, VK_TRUE, 5_000_000_000) };
        // SAFETY: drain queue.
        must("QueueWaitIdle", unsafe {
            (self.queue_wait_idle)(self.queue)
        });
        outln(format_args!(
            "    vkWaitForFences while pending -> {w1} (want VK_TIMEOUT), after the signal -> {w2}"
        ));
        i32::from(!(w1 == VK_TIMEOUT && w2 == VK_SUCCESS))
    }

    fn case_sem(&self, kind: SemKind) -> i32 {
        let xf = self.export_fence();
        let ci = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut s: VkSemaphore = vk_null();
        // SAFETY: `self.dev` and `ci` are valid.
        must("CreateSemaphore", unsafe {
            (self.create_sem)(self.dev, &raw const ci, ptr::null(), &raw mut s)
        });
        let mut fds = [0_usize; 3];
        fds[0] = open_fd_count().unwrap_or(0);
        for round in 0..2 {
            for _ in 0..4 {
                let tl = if matches!(kind, SemKind::Pending) {
                    self.timeline()
                } else {
                    vk_null()
                };
                let fd = if matches!(kind, SemKind::MinusOne) {
                    -1
                } else {
                    self.export_fd(xf, tl)
                };
                self.import_sem(s, fd);
                self.wait_sem(s);
                if !tl.is_vk_null() {
                    self.host_signal(tl);
                    // SAFETY: wait for queue idle before destroying `tl`.
                    must("QueueWaitIdle", unsafe {
                        (self.queue_wait_idle)(self.queue)
                    });
                    // SAFETY: `tl` is idle.
                    unsafe { (self.destroy_sem)(self.dev, tl, ptr::null()) };
                }
            }
            // SAFETY: drain queue before sampling fd count.
            must("QueueWaitIdle", unsafe {
                (self.queue_wait_idle)(self.queue)
            });
            fds[round + 1] = open_fd_count().unwrap_or(0);
        }
        // SAFETY: teardown local sync objects.
        unsafe { (self.destroy_sem)(self.dev, s, ptr::null()) };
        // SAFETY: teardown local export fence.
        unsafe { (self.destroy_fence)(self.dev, xf, ptr::null()) };
        outln(format_args!(
            "    open fds {} -> {} (round 1) -> {} (round 2)",
            fds[0], fds[1], fds[2]
        ));
        i32::from(fds[2] != fds[1])
    }

    fn destroy(&self) {
        // SAFETY: device is idle at child exit.
        unsafe { (self.destroy_dev)(self.dev, ptr::null()) };
    }
}

#[derive(Clone, Copy)]
enum SemKind {
    Signalled,
    Pending,
    MinusOne,
}

fn run_case(icd: &str, name: &str, f: impl FnOnce(&ProbeCtx) -> i32) -> bool {
    let _flushed = std::io::stdout().flush();
    // SAFETY: parent holds no open Vulkan state across `fork()`.
    let pid = unsafe { libc::fork() };
    if pid == 0 {
        let ctx = ProbeCtx::setup(icd, true);
        let r = f(&ctx);
        ctx.destroy();
        let _child_flushed = std::io::stdout().flush();
        // SAFETY: `_exit` exits child without running parent cleanup.
        unsafe { libc::_exit(r) };
    }
    let mut st: libc::c_int = 0;
    // SAFETY: reap forked child.
    let _waited = unsafe { libc::waitpid(pid, &raw mut st, 0) };
    let ok = libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0;
    if libc::WIFSIGNALED(st) {
        outln(format_args!(
            "  {name:<20} DEFECT (child killed by signal {})",
            libc::WTERMSIG(st)
        ));
    } else {
        outln(format_args!(
            "  {name:<20} {}",
            if ok { "ok" } else { "DEFECT" }
        ));
    }
    !ok
}

fn main() {
    if let Err(e) = disable_mesa_shader_cache() {
        fatal(e);
    }
    let args: Vec<String> = env::args().collect();
    let mut icd: Option<String> = None;
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--icd" && idx + 1 < args.len() {
            idx += 1;
            icd = Some(args[idx].clone());
        }
        idx += 1;
    }
    let Some(icd_path) = icd else {
        let prog = args.first().map_or("syncfd-probe", String::as_str);
        outln(format_args!("usage: {prog} --icd libGLX_nvidia.so.0"));
        std::process::exit(2);
    };

    let mut pipefd = [-1_i32; 2];
    // SAFETY: `pipefd` is a valid 2-int array.
    if unsafe { libc::pipe(pipefd.as_mut_ptr()) } != 0 {
        std::process::exit(2);
    }
    let _flushed = std::io::stdout().flush();
    // SAFETY: query device identity inside a child so parent holds no driver state across forks.
    let pid = unsafe { libc::fork() };
    if pid == 0 {
        close_fd(pipefd[0]);
        let ctx = ProbeCtx::setup(&icd_path, false);
        let mut id = [0_u8; 8];
        id[..4].copy_from_slice(&ctx.props.driverVersion.to_ne_bytes());
        id[4..].copy_from_slice(&ctx.drv.driverID.to_ne_bytes());
        let _child_flushed = std::io::stdout().flush();
        // SAFETY: `id` is 8 readable bytes.
        let wrote = unsafe { libc::write(pipefd[1], id.as_ptr().cast::<c_void>(), id.len()) };
        // SAFETY: exit child immediately.
        unsafe { libc::_exit(if wrote == 8 { 0 } else { 2 }) };
    }
    close_fd(pipefd[1]);
    let mut st: libc::c_int = 0;
    // SAFETY: reap identity child.
    let _waited = unsafe { libc::waitpid(pid, &raw mut st, 0) };
    let mut id_bytes = [0_u8; 8];
    // SAFETY: `id_bytes` is 8 writable bytes.
    let nread = unsafe {
        libc::read(
            pipefd[0],
            id_bytes.as_mut_ptr().cast::<c_void>(),
            id_bytes.len(),
        )
    };
    close_fd(pipefd[0]);
    if !libc::WIFEXITED(st) || libc::WEXITSTATUS(st) != 0 || nread != 8 {
        std::process::exit(2);
    }
    let driver_version = u32::from_ne_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]);
    let driver_id = u32::from_ne_bytes([id_bytes[4], id_bytes[5], id_bytes[6], id_bytes[7]]);

    let fence_bad = run_case(
        &icd_path,
        "fence-pending-wait",
        ProbeCtx::case_fence_pending_wait,
    );
    let sem_bad = run_case(&icd_path, "sem-signalled-leak", |c| {
        c.case_sem(SemKind::Signalled)
    });
    let ctrl_pending = run_case(&icd_path, "sem-pending", |c| c.case_sem(SemKind::Pending));
    let ctrl_m1 = run_case(&icd_path, "sem-minus-one", |c| {
        c.case_sem(SemKind::MinusOne)
    });
    let controls = ctrl_pending || ctrl_m1;

    let branch = driver_version >> 22;
    let hal_fence = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY && branch < 565;
    let hal_sem = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY && branch == 580;
    outln(format_args!(
        "HAL decision for branch {branch}: wait before a fence import {}, before a semaphore import {}",
        if hal_fence { "yes" } else { "no" },
        if hal_sem { "yes" } else { "no" },
    ));
    if (fence_bad && !hal_fence) || (sem_bad && !hal_sem) {
        outln(format_args!(
            "MISMATCH: a defect is not covered by the HAL's acquire_wait_flags"
        ));
    }
    let any_bad = fence_bad || sem_bad || controls;
    outln(format_args!(
        "{}: fence-pending-wait {}, sem-signalled-leak {}, controls {}",
        if any_bad { "DEFECT" } else { "PASS" },
        if fence_bad { "DEFECT" } else { "ok" },
        if sem_bad { "DEFECT" } else { "ok" },
        if controls { "DEFECT" } else { "ok" },
    ));
    std::process::exit(i32::from(any_bad));
}
