// SPDX-License-Identifier: MIT
//! Tests whether a `sync_fd` exported by a Vulkan ICD or HAL covers work submitted before it
//! when the queue's first external-sync operation was a GPU wait on an imported `sync_fd`.
//!
//! Spawns a fresh OS thread and `VkDevice` per round, synchronising with the producer via
//! `Mutex`/`Condvar` so the consumer device is set up before the producer exports `Fa`.
//! Exit status is the number of early rounds (`0` on pass, `100` on setup failure).

use std::env;
use std::ffi::{CStr, c_void};
use std::mem::zeroed;
use std::os::fd::RawFd;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use hal_tests::hal::HalSession;
use nv_rm_core::conv::usize_from_u32;
use vk_probes::dl::DynLib;
use vk_probes::io_util::{cbuf_to_string, outln};
use vk_probes::sys::{close_fd, dup_cloexec, now_ms, poll_in};
use vk_probes::vk::{
    VkHandle, VkPfn, device_pfn, instance_pfn, load_gipa, negotiate_icd_version,
    resolve_create_instance, resolve_gdpa, select_nvidia_pd, vk_null,
};
use vk_test_sys::{
    PFN_vkAcquireImageANDROID, PFN_vkAllocateCommandBuffers, PFN_vkAllocateMemory,
    PFN_vkBeginCommandBuffer, PFN_vkBindBufferMemory, PFN_vkCmdFillBuffer, PFN_vkCmdResetQueryPool,
    PFN_vkCmdWriteTimestamp, PFN_vkCreateBuffer, PFN_vkCreateCommandPool, PFN_vkCreateDevice,
    PFN_vkCreateFence, PFN_vkCreateQueryPool, PFN_vkCreateSemaphore, PFN_vkDestroyBuffer,
    PFN_vkDestroyCommandPool, PFN_vkDestroyDevice, PFN_vkDestroyFence, PFN_vkDestroyQueryPool,
    PFN_vkDestroySemaphore, PFN_vkDeviceWaitIdle, PFN_vkEndCommandBuffer,
    PFN_vkEnumeratePhysicalDevices, PFN_vkFreeMemory, PFN_vkGetBufferMemoryRequirements,
    PFN_vkGetCalibratedTimestampsKHR, PFN_vkGetDeviceQueue, PFN_vkGetDeviceQueue2,
    PFN_vkGetFenceFdKHR, PFN_vkGetInstanceProcAddr, PFN_vkGetPhysicalDeviceMemoryProperties,
    PFN_vkGetPhysicalDeviceProperties, PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    PFN_vkGetQueryPoolResults, PFN_vkGetSemaphoreFdKHR, PFN_vkImportFenceFdKHR,
    PFN_vkImportSemaphoreFdKHR, PFN_vkQueueSignalReleaseImageANDROID, PFN_vkQueueSubmit,
    PFN_vkQueueWaitIdle, PFN_vkWaitForFences, VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    VK_FENCE_IMPORT_TEMPORARY_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_QUERY_RESULT_64_BIT, VK_QUERY_RESULT_WAIT_BIT,
    VK_QUERY_TYPE_TIMESTAMP, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT,
    VK_QUEUE_SPARSE_BINDING_BIT, VK_QUEUE_TRANSFER_BIT, VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
    VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR, VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS,
    VK_TEST_SYS_VK_API_VERSION_1_1, VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, VK_TIME_DOMAIN_DEVICE_KHR,
    VK_TRUE, VK_WHOLE_SIZE, VkApplicationInfo, VkBuffer, VkBufferCreateInfo,
    VkCalibratedTimestampInfoKHR, VkCommandBuffer, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo, VkDevice, VkDeviceCreateInfo,
    VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceQueueInfo2, VkExportFenceCreateInfo,
    VkExportSemaphoreCreateInfo, VkFence, VkFenceCreateInfo, VkFenceGetFdInfoKHR,
    VkImportFenceFdInfoKHR, VkImportSemaphoreFdInfoKHR, VkInstance, VkInstanceCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkPhysicalDevice, VkPhysicalDeviceMemoryProperties,
    VkQueryPool, VkQueryPoolCreateInfo, VkQueue, VkQueueFamilyProperties, VkResult, VkSemaphore,
    VkSemaphoreCreateInfo, VkSemaphoreGetFdInfoKHR, VkSubmitInfo,
};

fn die100(msg: impl std::fmt::Display) -> ! {
    outln(format_args!("FATAL: {msg}"));
    std::process::exit(100);
}

fn must(what: &str, r: VkResult) {
    if r != VK_SUCCESS {
        die100(format!("{what} -> {r}"));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seq {
    SemExport,
    FenceExport,
    Hal,
    HalM1,
    FenceImportCpu,
    NoImport,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    G1,
    G2,
    Gc,
    All,
    G16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StartHow {
    None,
    Fence,
    Sem,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AfterStart {
    None,
    QIdle,
    DIdle,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WarmVariant {
    Normal,
    OtherThread,
    Queue2,
}

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    seq: Seq,
    layout: Layout,
    tfam: char,
    tidx: u32,
    warm: &'static str,
    how: StartHow,
    after: AfterStart,
    variant: WarmVariant,
    what: &'static str,
}

const MODES: &[Mode] = &[
    Mode {
        name: "sem-export",
        seq: Seq::SemExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "fresh queue: import-wait; work; export semaphore",
    },
    Mode {
        name: "fence-export",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "fresh queue: import-wait; work; export fence",
    },
    Mode {
        name: "hal-seq",
        seq: Seq::Hal,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "fresh queue: acquire(Fa); render; signal-release",
    },
    Mode {
        name: "hal-seq-m1first",
        seq: Seq::HalM1,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "frame 1 acquire(-1), then hal-seq",
    },
    Mode {
        name: "fence-import-cpu",
        seq: Seq::FenceImportCpu,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "CPU wait on imported fence; work; export",
    },
    Mode {
        name: "no-import",
        seq: Seq::NoImport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "no import; work; export",
    },
    Mode {
        name: "sem-export-warm",
        seq: Seq::SemExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "start; then sem-export",
    },
    Mode {
        name: "fence-export-warm",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "start; then fence-export",
    },
    Mode {
        name: "hal-seq-warm",
        seq: Seq::Hal,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "start; then hal-seq",
    },
    Mode {
        name: "mq-fresh-g1",
        seq: Seq::FenceExport,
        layout: Layout::G2,
        tfam: 'g',
        tidx: 1,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x2, nothing started; fence-export on g1",
    },
    Mode {
        name: "mq-warm-g0-use-g1",
        seq: Seq::FenceExport,
        layout: Layout::G2,
        tfam: 'g',
        tidx: 1,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x2; start g0; fence-export on g1",
    },
    Mode {
        name: "mq-warm-g1-use-g1",
        seq: Seq::FenceExport,
        layout: Layout::G2,
        tfam: 'g',
        tidx: 1,
        warm: "g1",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x2; start g1; fence-export on g1",
    },
    Mode {
        name: "mq-warm-g0-use-g15",
        seq: Seq::FenceExport,
        layout: Layout::G16,
        tfam: 'g',
        tidx: 15,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x16; start g0; fence-export on g15",
    },
    Mode {
        name: "mq-fresh-c0",
        seq: Seq::FenceExport,
        layout: Layout::Gc,
        tfam: 'c',
        tidx: 0,
        warm: "",
        how: StartHow::None,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics + compute family; nothing started; fence-export on c0",
    },
    Mode {
        name: "mq-warm-g0-use-c0",
        seq: Seq::FenceExport,
        layout: Layout::Gc,
        tfam: 'c',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics + compute; start g0; fence-export on c0",
    },
    Mode {
        name: "mq-warm-all-use-c0",
        seq: Seq::FenceExport,
        layout: Layout::All,
        tfam: 'c',
        tidx: 0,
        warm: "all",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x2 + compute + transfer; start all; fence-export on c0",
    },
    Mode {
        name: "mq-warm-all-use-g1",
        seq: Seq::FenceExport,
        layout: Layout::All,
        tfam: 'g',
        tidx: 1,
        warm: "all",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "graphics x2 + compute + transfer; start all; fence-export on g1",
    },
    Mode {
        name: "warm-qidle",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::QIdle,
        variant: WarmVariant::Normal,
        what: "start; vkQueueWaitIdle; fence-export",
    },
    Mode {
        name: "warm-didle",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::DIdle,
        variant: WarmVariant::Normal,
        what: "start; vkDeviceWaitIdle; fence-export",
    },
    Mode {
        name: "warm-thread",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::OtherThread,
        what: "start in another thread; fence-export in this one",
    },
    Mode {
        name: "warm-q2",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Fence,
        after: AfterStart::None,
        variant: WarmVariant::Queue2,
        what: "start on vkGetDeviceQueue2(flags 0)'s handle; fence-export on vkGetDeviceQueue's",
    },
    Mode {
        name: "sem-warm",
        seq: Seq::FenceExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Sem,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "start = empty submit + semaphore export; fence-export",
    },
    Mode {
        name: "sem-warm-sem-export",
        seq: Seq::SemExport,
        layout: Layout::G1,
        tfam: 'g',
        tidx: 0,
        warm: "g0",
        how: StartHow::Sem,
        after: AfterStart::None,
        variant: WarmVariant::Normal,
        what: "start = semaphore export; sem-export",
    },
];

#[derive(Clone, Copy)]
struct Env {
    gipa: <PFN_vkGetInstanceProcAddr as VkPfn>::Fn,
    inst: VkInstance,
    pd: VkPhysicalDevice,
    via_hal: bool,
    no_anb: bool,
    use_ts: bool,
    memtype: u32,
    fam_g: u32,
    fam_c: u32,
    fam_t: u32,
    cnt_g: u32,
    ts_period: f32,
    fills: i32,
    mode: Mode,
}

// SAFETY: Vulkan `VkInstance` and `VkPhysicalDevice` are immutable across consumer threads per
// Vulkan external-synchronization rules; device creation on `pd` is thread-safe.
unsafe impl Send for Env {}
// SAFETY: `Env` is read-only once constructed.
unsafe impl Sync for Env {}

struct VkDev {
    d: VkDevice,
    nfam: usize,
    fam: [u32; 4],
    cnt: [u32; 4],
    qs: [[VkQueue; 16]; 4],
    q: VkQueue,
    pool: VkCommandPool,
    work: VkCommandBuffer,
    buf: VkBuffer,
    mem: VkDeviceMemory,
    qp: VkQueryPool,
    no_fence_ext: bool,
    use_ts: bool,
    destroy_dev: <PFN_vkDestroyDevice as VkPfn>::Fn,
    destroy_buf: <PFN_vkDestroyBuffer as VkPfn>::Fn,
    free_mem: <PFN_vkFreeMemory as VkPfn>::Fn,
    destroy_pool: <PFN_vkDestroyCommandPool as VkPfn>::Fn,
    queue_submit: <PFN_vkQueueSubmit as VkPfn>::Fn,
    queue_wait: <PFN_vkQueueWaitIdle as VkPfn>::Fn,
    dev_wait: <PFN_vkDeviceWaitIdle as VkPfn>::Fn,
    create_fence: <PFN_vkCreateFence as VkPfn>::Fn,
    destroy_fence: <PFN_vkDestroyFence as VkPfn>::Fn,
    wait_fences: <PFN_vkWaitForFences as VkPfn>::Fn,
    create_sem: <PFN_vkCreateSemaphore as VkPfn>::Fn,
    destroy_sem: <PFN_vkDestroySemaphore as VkPfn>::Fn,
    get_sem_fd: <PFN_vkGetSemaphoreFdKHR as VkPfn>::Fn,
    import_sem_fd: <PFN_vkImportSemaphoreFdKHR as VkPfn>::Fn,
    get_queue2: <PFN_vkGetDeviceQueue2 as VkPfn>::Fn,
    get_fence_fd: Option<<PFN_vkGetFenceFdKHR as VkPfn>::Fn>,
    import_fence_fd: Option<<PFN_vkImportFenceFdKHR as VkPfn>::Fn>,
    destroy_qp: Option<<PFN_vkDestroyQueryPool as VkPfn>::Fn>,
    get_qp_results: Option<<PFN_vkGetQueryPoolResults as VkPfn>::Fn>,
    get_cal_ts: Option<<PFN_vkGetCalibratedTimestampsKHR as VkPfn>::Fn>,
    acquire_anb: Option<<PFN_vkAcquireImageANDROID as VkPfn>::Fn>,
    release_anb: Option<<PFN_vkQueueSignalReleaseImageANDROID as VkPfn>::Fn>,
}

// SAFETY: `Dev` is only shared across the brief `warm_thread` join when `WarmVariant::OtherThread`
// runs `start_set` before the consumer thread touches the device again.
unsafe impl Sync for VkDev {}

fn layout_spec(env: &Env, layout: Layout) -> (usize, [u32; 4], [u32; 4]) {
    let mut nfam = 0_usize;
    let mut fam = [0_u32; 4];
    let mut cnt = [0_u32; 4];
    let mut add = |f: u32, c: u32| {
        if f == u32::MAX {
            die100("layout needs a queue family this GPU lacks");
        }
        fam[nfam] = f;
        cnt[nfam] = c;
        nfam += 1;
    };
    match layout {
        Layout::G1 => add(env.fam_g, 1),
        Layout::G2 => add(env.fam_g, 2),
        Layout::Gc => {
            add(env.fam_g, 1);
            add(env.fam_c, 1);
        }
        Layout::All => {
            add(env.fam_g, 2);
            add(env.fam_c, 1);
            add(env.fam_t, 1);
        }
        Layout::G16 => {
            if env.cnt_g < 16 {
                die100(format!(
                    "graphics family has {} queues, layout needs 16",
                    env.cnt_g
                ));
            }
            add(env.fam_g, 16);
        }
    }
    (nfam, fam, cnt)
}

impl VkDev {
    #[expect(
        clippy::too_many_lines,
        reason = "Vulkan device, queue, work buffer, and timestamp pool setup in one linear sequence"
    )]
    fn create(
        env: &Env,
        nfill: i32,
        layout: Layout,
        tfam: char,
        tidx: u32,
        no_fence_ext: bool,
    ) -> Self {
        // SAFETY: `env.inst` is live.
        let create_dev =
            unsafe { instance_pfn::<PFN_vkCreateDevice>(env.gipa, env.inst, c"vkCreateDevice") }
                .unwrap_or_else(|e| die100(e));
        // SAFETY: `env.inst` is live.
        let dev_proc = unsafe { resolve_gdpa(env.gipa, env.inst) }.unwrap_or_else(|e| die100(e));

        let prio = [1.0_f32; 16];
        let (nfam, fam, cnt) = layout_spec(env, layout);
        // SAFETY: plain C structs.
        let mut qci = [unsafe { zeroed::<VkDeviceQueueCreateInfo>() }; 4];
        for i in 0..nfam {
            qci[i] = VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: fam[i],
                queueCount: cnt[i],
                pQueuePriorities: prio.as_ptr(),
            };
        }
        let anb_ext = CStr::from_bytes_with_nul(VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME)
            .unwrap_or(c"VK_ANDROID_native_buffer");
        let mut exts = [ptr::null::<libc::c_char>(); 4];
        let mut ne = 0_usize;
        exts[ne] = c"VK_KHR_external_semaphore_fd".as_ptr();
        ne += 1;
        if !no_fence_ext {
            exts[ne] = c"VK_KHR_external_fence_fd".as_ptr();
            ne += 1;
        }
        if env.via_hal && !env.no_anb {
            exts[ne] = anb_ext.as_ptr();
            ne += 1;
        }
        let with_ts = env.use_ts && nfill >= 0;
        if with_ts {
            exts[ne] = c"VK_KHR_calibrated_timestamps".as_ptr();
            ne += 1;
        }
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: u32::try_from(nfam).unwrap_or(0),
            pQueueCreateInfos: qci.as_ptr(),
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: u32::try_from(ne).unwrap_or(0),
            ppEnabledExtensionNames: exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut d: VkDevice = vk_null();
        // SAFETY: `env.pd` and `dci` are valid.
        must("vkCreateDevice", unsafe {
            create_dev(env.pd, &raw const dci, ptr::null(), &raw mut d)
        });

        macro_rules! load_dp {
            ($ty:ty, $name:expr) => {{
                // SAFETY: `$ty` matches `$name` in `<vulkan/vulkan_core.h>`.
                unsafe { device_pfn::<$ty>(dev_proc, d, $name) }.unwrap_or_else(|e| die100(e))
            }};
        }
        let get_queue = load_dp!(PFN_vkGetDeviceQueue, c"vkGetDeviceQueue");
        let create_buf = load_dp!(PFN_vkCreateBuffer, c"vkCreateBuffer");
        let get_buf_reqs = load_dp!(
            PFN_vkGetBufferMemoryRequirements,
            c"vkGetBufferMemoryRequirements"
        );
        let alloc_mem = load_dp!(PFN_vkAllocateMemory, c"vkAllocateMemory");
        let bind_buf = load_dp!(PFN_vkBindBufferMemory, c"vkBindBufferMemory");
        let create_pool = load_dp!(PFN_vkCreateCommandPool, c"vkCreateCommandPool");
        let alloc_cmds = load_dp!(PFN_vkAllocateCommandBuffers, c"vkAllocateCommandBuffers");
        let begin_cmd = load_dp!(PFN_vkBeginCommandBuffer, c"vkBeginCommandBuffer");
        let end_cmd = load_dp!(PFN_vkEndCommandBuffer, c"vkEndCommandBuffer");
        let cmd_fill = load_dp!(PFN_vkCmdFillBuffer, c"vkCmdFillBuffer");

        let mut qs = [[vk_null::<VkQueue>(); 16]; 4];
        for i in 0..nfam {
            for k in 0..cnt[i] {
                // SAFETY: `d`, `fam[i]`, and `k` are valid.
                unsafe { get_queue(d, fam[i], k, &raw mut qs[i][usize_from_u32(k)]) };
            }
        }

        let mut v = Self {
            d,
            nfam,
            fam,
            cnt,
            qs,
            q: vk_null(),
            pool: vk_null(),
            work: vk_null(),
            buf: vk_null(),
            mem: vk_null(),
            qp: vk_null(),
            no_fence_ext,
            use_ts: with_ts,
            destroy_dev: load_dp!(PFN_vkDestroyDevice, c"vkDestroyDevice"),
            destroy_buf: load_dp!(PFN_vkDestroyBuffer, c"vkDestroyBuffer"),
            free_mem: load_dp!(PFN_vkFreeMemory, c"vkFreeMemory"),
            destroy_pool: load_dp!(PFN_vkDestroyCommandPool, c"vkDestroyCommandPool"),
            queue_submit: load_dp!(PFN_vkQueueSubmit, c"vkQueueSubmit"),
            queue_wait: load_dp!(PFN_vkQueueWaitIdle, c"vkQueueWaitIdle"),
            dev_wait: load_dp!(PFN_vkDeviceWaitIdle, c"vkDeviceWaitIdle"),
            create_fence: load_dp!(PFN_vkCreateFence, c"vkCreateFence"),
            destroy_fence: load_dp!(PFN_vkDestroyFence, c"vkDestroyFence"),
            wait_fences: load_dp!(PFN_vkWaitForFences, c"vkWaitForFences"),
            create_sem: load_dp!(PFN_vkCreateSemaphore, c"vkCreateSemaphore"),
            destroy_sem: load_dp!(PFN_vkDestroySemaphore, c"vkDestroySemaphore"),
            get_sem_fd: load_dp!(PFN_vkGetSemaphoreFdKHR, c"vkGetSemaphoreFdKHR"),
            import_sem_fd: load_dp!(PFN_vkImportSemaphoreFdKHR, c"vkImportSemaphoreFdKHR"),
            get_queue2: load_dp!(PFN_vkGetDeviceQueue2, c"vkGetDeviceQueue2"),
            get_fence_fd: if no_fence_ext {
                None
            } else {
                Some(load_dp!(PFN_vkGetFenceFdKHR, c"vkGetFenceFdKHR"))
            },
            import_fence_fd: if no_fence_ext {
                None
            } else {
                Some(load_dp!(PFN_vkImportFenceFdKHR, c"vkImportFenceFdKHR"))
            },
            destroy_qp: None,
            get_qp_results: None,
            get_cal_ts: None,
            acquire_anb: None,
            release_anb: None,
        };

        if nfill < 0 {
            return v;
        }
        v.q = v.queue_of(env, tfam, tidx);
        let tf = if tfam == 'g' { env.fam_g } else { env.fam_c };

        let mut cmd_reset_qp = None;
        let mut cmd_write_ts = None;
        if with_ts {
            let create_qp = load_dp!(PFN_vkCreateQueryPool, c"vkCreateQueryPool");
            v.destroy_qp = Some(load_dp!(PFN_vkDestroyQueryPool, c"vkDestroyQueryPool"));
            cmd_reset_qp = Some(load_dp!(PFN_vkCmdResetQueryPool, c"vkCmdResetQueryPool"));
            cmd_write_ts = Some(load_dp!(PFN_vkCmdWriteTimestamp, c"vkCmdWriteTimestamp"));
            v.get_qp_results = Some(load_dp!(
                PFN_vkGetQueryPoolResults,
                c"vkGetQueryPoolResults"
            ));
            v.get_cal_ts = Some(load_dp!(
                PFN_vkGetCalibratedTimestampsKHR,
                c"vkGetCalibratedTimestampsKHR"
            ));
            let query_pool_ci = VkQueryPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queryType: VK_QUERY_TYPE_TIMESTAMP,
                queryCount: 2,
                pipelineStatistics: 0,
            };
            // SAFETY: `v.d` and `query_pool_ci` are valid.
            must("vkCreateQueryPool", unsafe {
                create_qp(v.d, &raw const query_pool_ci, ptr::null(), &raw mut v.qp)
            });
        }
        if env.via_hal && !env.no_anb {
            v.acquire_anb = Some(load_dp!(
                PFN_vkAcquireImageANDROID,
                c"vkAcquireImageANDROID"
            ));
            v.release_anb = Some(load_dp!(
                PFN_vkQueueSignalReleaseImageANDROID,
                c"vkQueueSignalReleaseImageANDROID"
            ));
        }

        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: 256_u64 << 20,
            usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        // SAFETY: `v.d` and `bci` are valid.
        must("vkCreateBuffer", unsafe {
            create_buf(v.d, &raw const bci, ptr::null(), &raw mut v.buf)
        });
        // SAFETY: plain C struct.
        let mut mr: VkMemoryRequirements = unsafe { zeroed() };
        // SAFETY: `v.buf` is valid.
        unsafe { get_buf_reqs(v.d, v.buf, &raw mut mr) };
        if (mr.memoryTypeBits & (1_u32 << env.memtype)) == 0 {
            die100(format!("buffer cannot live in memory type {}", env.memtype));
        }
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: env.memtype,
        };
        // SAFETY: `mai` is valid.
        must("vkAllocateMemory", unsafe {
            alloc_mem(v.d, &raw const mai, ptr::null(), &raw mut v.mem)
        });
        // SAFETY: `v.buf` and `v.mem` are valid.
        must("vkBindBufferMemory", unsafe {
            bind_buf(v.d, v.buf, v.mem, 0)
        });
        let cpci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: tf,
        };
        // SAFETY: `cpci` is valid.
        must("vkCreateCommandPool", unsafe {
            create_pool(v.d, &raw const cpci, ptr::null(), &raw mut v.pool)
        });
        let cbai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: v.pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        // SAFETY: `cbai` is valid.
        must("vkAllocateCommandBuffers", unsafe {
            alloc_cmds(v.d, &raw const cbai, &raw mut v.work)
        });
        let bi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: 0,
            pInheritanceInfo: ptr::null(),
        };
        // SAFETY: `v.work` is fresh.
        must("vkBeginCommandBuffer", unsafe {
            begin_cmd(v.work, &raw const bi)
        });
        if let (Some(reset_qp), Some(write_ts)) = (cmd_reset_qp, cmd_write_ts) {
            // SAFETY: `v.work` is recording and `v.qp` has 2 queries.
            unsafe { reset_qp(v.work, v.qp, 0, 2) };
            // SAFETY: write start timestamp.
            unsafe { write_ts(v.work, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, v.qp, 0) };
        }
        let nfill_u = u32::try_from(nfill).unwrap_or(0);
        for i in 0..nfill_u {
            // SAFETY: `v.buf` is bound and 256 MiB.
            unsafe { cmd_fill(v.work, v.buf, 0, VK_WHOLE_SIZE, i) };
        }
        if let Some(write_ts) = cmd_write_ts {
            // SAFETY: write end timestamp.
            unsafe { write_ts(v.work, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, v.qp, 1) };
        }
        // SAFETY: end recording.
        must("vkEndCommandBuffer", unsafe { end_cmd(v.work) });
        v
    }

    fn queue_of(&self, env: &Env, fam_ch: char, idx: u32) -> VkQueue {
        let f = match fam_ch {
            'g' => env.fam_g,
            'c' => env.fam_c,
            _ => env.fam_t,
        };
        for i in 0..self.nfam {
            if self.fam[i] == f && idx < self.cnt[i] {
                return self.qs[i][usize_from_u32(idx)];
            }
        }
        die100(format!("queue {fam_ch}{idx} not in the layout"));
    }

    fn destroy(self) {
        // SAFETY: wait for device idle before destroying resources.
        let _idle = unsafe { (self.dev_wait)(self.d) };
        if self.use_ts
            && let Some(destroy_qp) = self.destroy_qp
        {
            // SAFETY: `self.qp` is idle.
            unsafe { destroy_qp(self.d, self.qp, ptr::null()) };
        }
        if !self.pool.is_vk_null() {
            // SAFETY: `self.pool` is idle.
            unsafe { (self.destroy_pool)(self.d, self.pool, ptr::null()) };
        }
        if !self.buf.is_vk_null() {
            // SAFETY: `self.buf` is idle.
            unsafe { (self.destroy_buf)(self.d, self.buf, ptr::null()) };
        }
        if !self.mem.is_vk_null() {
            // SAFETY: `self.mem` is idle.
            unsafe { (self.free_mem)(self.d, self.mem, ptr::null()) };
        }
        // SAFETY: `self.d` is idle.
        unsafe { (self.destroy_dev)(self.d, ptr::null()) };
    }

    fn export_fence(&self) -> VkFence {
        let e = VkExportFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: if self.no_fence_ext {
                ptr::null()
            } else {
                (&raw const e).cast::<c_void>()
            },
            flags: 0,
        };
        let mut f: VkFence = vk_null();
        // SAFETY: `self.d` and `fci` are valid.
        must("vkCreateFence", unsafe {
            (self.create_fence)(self.d, &raw const fci, ptr::null(), &raw mut f)
        });
        f
    }

    fn semaphore(&self, exportable: bool) -> VkSemaphore {
        let e = VkExportSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            handleTypes: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let sci = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: if exportable {
                (&raw const e).cast::<c_void>()
            } else {
                ptr::null()
            },
            flags: 0,
        };
        let mut s: VkSemaphore = vk_null();
        // SAFETY: `self.d` and `sci` are valid.
        must("vkCreateSemaphore", unsafe {
            (self.create_sem)(self.d, &raw const sci, ptr::null(), &raw mut s)
        });
        s
    }

    fn fence_fd(&self, f: VkFence) -> RawFd {
        let func = self
            .get_fence_fd
            .unwrap_or_else(|| die100("vkGetFenceFdKHR missing"));
        let gi = VkFenceGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: f,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut fd = -1_i32;
        // SAFETY: `f` is an exportable fence.
        must("vkGetFenceFdKHR", unsafe {
            func(self.d, &raw const gi, &raw mut fd)
        });
        fd
    }

    fn sem_fd(&self, s: VkSemaphore) -> RawFd {
        let gi = VkSemaphoreGetFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            pNext: ptr::null(),
            semaphore: s,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let mut fd = -1_i32;
        // SAFETY: `s` is an exportable semaphore.
        must("vkGetSemaphoreFdKHR", unsafe {
            (self.get_sem_fd)(self.d, &raw const gi, &raw mut fd)
        });
        fd
    }

    fn import_sem(&self, s: VkSemaphore, fd: RawFd) {
        let ii = VkImportSemaphoreFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            pNext: ptr::null(),
            semaphore: s,
            flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            fd,
        };
        // SAFETY: `s` is valid and ownership of `fd` transfers to Vulkan.
        must("vkImportSemaphoreFdKHR", unsafe {
            (self.import_sem_fd)(self.d, &raw const ii)
        });
    }

    fn import_fence(&self, f: VkFence, fd: RawFd) {
        let func = self
            .import_fence_fd
            .unwrap_or_else(|| die100("vkImportFenceFdKHR missing"));
        let ii = VkImportFenceFdInfoKHR {
            sType: VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
            pNext: ptr::null(),
            fence: f,
            flags: VK_FENCE_IMPORT_TEMPORARY_BIT,
            handleType: VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
            fd,
        };
        // SAFETY: `f` is valid and ownership of `fd` transfers to Vulkan.
        must("vkImportFenceFdKHR", unsafe { func(self.d, &raw const ii) });
    }

    fn submit_q(
        &self,
        q: VkQueue,
        wait: VkSemaphore,
        cb: VkCommandBuffer,
        signal: VkSemaphore,
        f: VkFence,
    ) {
        let st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        let si = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: u32::from(!wait.is_vk_null()),
            pWaitSemaphores: &raw const wait,
            pWaitDstStageMask: &raw const st,
            commandBufferCount: u32::from(!cb.is_vk_null()),
            pCommandBuffers: &raw const cb,
            signalSemaphoreCount: u32::from(!signal.is_vk_null()),
            pSignalSemaphores: &raw const signal,
        };
        // SAFETY: `q`, `si`, and `f` are valid.
        must("vkQueueSubmit", unsafe {
            (self.queue_submit)(q, 1, &raw const si, f)
        });
    }

    fn submit(&self, wait: VkSemaphore, cb: VkCommandBuffer, signal: VkSemaphore, f: VkFence) {
        self.submit_q(self.q, wait, cb, signal, f);
    }

    fn start_queue(&self, q: VkQueue, how: StartHow) {
        let fd = if how == StartHow::Sem {
            let s = self.semaphore(true);
            self.submit_q(q, vk_null(), vk_null(), s, vk_null());
            let fd = self.sem_fd(s);
            if poll_in(fd, 5000).0 != 1 {
                die100("start (semaphore) did not signal");
            }
            // SAFETY: `s` has signalled.
            unsafe { (self.destroy_sem)(self.d, s, ptr::null()) };
            fd
        } else {
            let f = self.export_fence();
            self.submit_q(q, vk_null(), vk_null(), vk_null(), f);
            let fd = self.fence_fd(f);
            if poll_in(fd, 5000).0 != 1 {
                die100("start (fence) did not signal");
            }
            // SAFETY: `f` has signalled.
            unsafe { (self.destroy_fence)(self.d, f, ptr::null()) };
            fd
        };
        close_fd(fd);
    }

    fn start_set(&self, env: &Env) {
        let warm = env.mode.warm;
        if warm.is_empty() {
            return;
        }
        if warm == "all" {
            for i in 0..self.nfam {
                for k in 0..self.cnt[i] {
                    self.start_queue(self.qs[i][usize_from_u32(k)], env.mode.how);
                }
            }
            return;
        }
        let mut chars = warm.chars();
        let fam_ch = chars.next().unwrap_or('g');
        let idx: u32 = chars.as_str().parse().unwrap_or(0);
        let mut q = self.queue_of(env, fam_ch, idx);
        if env.mode.variant == WarmVariant::Queue2 {
            let qi = VkDeviceQueueInfo2 {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: env.fam_g,
                queueIndex: idx,
            };
            let mut q2: VkQueue = vk_null();
            // SAFETY: `self.d` and `qi` are valid.
            unsafe { (self.get_queue2)(self.d, &raw const qi, &raw mut q2) };
            let cmp = if q2 == q { "same" } else { "DIFFERENT" };
            outln(format_args!(
                "  vkGetDeviceQueue2(flags 0) handle {q2:p}, vkGetDeviceQueue handle {q:p} ({cmp})"
            ));
            q = q2;
        }
        self.start_queue(q, env.mode.how);
    }
}

struct Handoff {
    ready: bool,
    posted: bool,
    fa: RawFd,
}

#[derive(Default)]
struct RoundResult {
    at_creation: bool,
    t_sig: f64,
    t_idle: f64,
    end_after_sig: f64,
    work_ms: f64,
    cal_dev_ms: f64,
}

#[expect(
    clippy::too_many_lines,
    reason = "single consumer round covering all six external-sync sequences and timestamp readout"
)]
fn run_consumer(
    env: Env,
    no_fence_ext: bool,
    sync: &Arc<(Mutex<Handoff>, Condvar)>,
) -> RoundResult {
    let c = VkDev::create(
        &env,
        env.fills,
        env.mode.layout,
        env.mode.tfam,
        env.mode.tidx,
        no_fence_ext,
    );
    let s1 = c.semaphore(false);
    let s2 = c.semaphore(false);
    let sx = c.semaphore(true);
    let f1 = c.export_fence();
    let fx = c.export_fence();
    let fw = c.export_fence();

    if env.mode.variant == WarmVariant::OtherThread {
        thread::scope(|scope| {
            let handle = scope.spawn(|| c.start_set(&env));
            if handle.join().is_err() {
                die100("warm thread panicked");
            }
        });
    } else {
        c.start_set(&env);
    }
    match env.mode.after {
        AfterStart::None => {}
        AfterStart::QIdle => {
            // SAFETY: `c.q` is valid.
            must("vkQueueWaitIdle", unsafe { (c.queue_wait)(c.q) });
        }
        AfterStart::DIdle => {
            // SAFETY: `c.d` is valid.
            must("vkDeviceWaitIdle", unsafe { (c.dev_wait)(c.d) });
        }
    }

    let fa = {
        let (lock, cv) = &**sync;
        let mut guard = lock
            .lock()
            .unwrap_or_else(|e| die100(format!("handoff mutex poisoned: {e}")));
        guard.ready = true;
        cv.notify_all();
        while !guard.posted {
            guard = cv
                .wait(guard)
                .unwrap_or_else(|e| die100(format!("handoff condvar poisoned: {e}")));
        }
        guard.fa
    };

    let fr: RawFd;
    let t0: f64;
    match env.mode.seq {
        Seq::SemExport => {
            c.import_sem(s1, fa);
            c.submit(s1, c.work, sx, vk_null());
            fr = c.sem_fd(sx);
            t0 = now_ms();
        }
        Seq::FenceExport => {
            c.import_sem(s1, fa);
            c.submit(s1, c.work, vk_null(), fx);
            fr = c.fence_fd(fx);
            t0 = now_ms();
        }
        Seq::Hal | Seq::HalM1 => {
            if env.mode.seq == Seq::HalM1 {
                let mut f1fd = -1_i32;
                if env.via_hal {
                    let acq = c
                        .acquire_anb
                        .unwrap_or_else(|| die100("HAL lacks vkAcquireImageANDROID"));
                    // SAFETY: HAL ignores the image parameter for `-1` acquire fence.
                    must("vkAcquireImageANDROID(-1)", unsafe {
                        acq(c.d, vk_null(), -1, s1, f1)
                    });
                } else {
                    c.import_sem(s1, -1);
                    c.import_fence(f1, -1);
                }
                c.submit(s1, c.work, s2, vk_null());
                if env.via_hal {
                    let rel = c
                        .release_anb
                        .unwrap_or_else(|| die100("HAL lacks vkQueueSignalReleaseImageANDROID"));
                    // SAFETY: `c.q` and `s2` are valid.
                    must("vkQueueSignalReleaseImageANDROID", unsafe {
                        rel(c.q, 1, &raw const s2, vk_null(), &raw mut f1fd)
                    });
                } else {
                    c.submit(s2, vk_null(), vk_null(), fw);
                    f1fd = c.fence_fd(fw);
                }
                close_fd(f1fd);
                // SAFETY: wait for frame 1 to complete.
                must("vkQueueWaitIdle", unsafe { (c.queue_wait)(c.q) });
            }
            if env.via_hal {
                let acq = c
                    .acquire_anb
                    .unwrap_or_else(|| die100("HAL lacks vkAcquireImageANDROID"));
                // SAFETY: HAL takes ownership of `fa`.
                must("vkAcquireImageANDROID", unsafe {
                    acq(c.d, vk_null(), fa, s1, f1)
                });
            } else {
                let d2 = dup_cloexec(fa).unwrap_or_else(|e| die100(format!("dup(fa): {e}")));
                c.import_sem(s1, fa);
                c.import_fence(f1, d2);
            }
            c.submit(s1, c.work, s2, vk_null());
            let mut out_fd = -1_i32;
            if env.via_hal {
                let rel = c
                    .release_anb
                    .unwrap_or_else(|| die100("HAL lacks vkQueueSignalReleaseImageANDROID"));
                // SAFETY: `c.q` and `s2` are valid.
                must("vkQueueSignalReleaseImageANDROID", unsafe {
                    rel(c.q, 1, &raw const s2, vk_null(), &raw mut out_fd)
                });
            } else {
                c.submit(s2, vk_null(), vk_null(), fx);
                out_fd = c.fence_fd(fx);
            }
            fr = out_fd;
            t0 = now_ms();
        }
        Seq::FenceImportCpu => {
            c.import_fence(f1, fa);
            // SAFETY: `f1` is valid.
            must("vkWaitForFences", unsafe {
                (c.wait_fences)(c.d, 1, &raw const f1, VK_TRUE, 5_000_000_000)
            });
            c.submit(vk_null(), c.work, vk_null(), fx);
            fr = c.fence_fd(fx);
            t0 = now_ms();
        }
        Seq::NoImport => {
            close_fd(fa);
            c.submit(vk_null(), c.work, vk_null(), fx);
            fr = c.fence_fd(fx);
            t0 = now_ms();
        }
    }

    if fr < 0 {
        die100("no sync_fd exported");
    }
    let at_creation = poll_in(fr, 0).0 == 1;
    if poll_in(fr, 5000).0 != 1 {
        die100("Fr did not signal in 5 s");
    }
    let sig_abs = now_ms();
    let t_sig = sig_abs - t0;
    // SAFETY: `c.q` is valid.
    must("vkQueueWaitIdle", unsafe { (c.queue_wait)(c.q) });
    let t_idle = now_ms() - t0;

    let mut res = RoundResult {
        at_creation,
        t_sig,
        t_idle,
        end_after_sig: 0.0,
        work_ms: 0.0,
        cal_dev_ms: 0.0,
    };

    if env.use_ts
        && let (Some(get_qp), Some(get_cal)) = (c.get_qp_results, c.get_cal_ts)
    {
        let mut qr = [0_u64; 2];
        // SAFETY: `c.qp` has 2 64-bit timestamps.
        must("vkGetQueryPoolResults", unsafe {
            get_qp(
                c.d,
                c.qp,
                0,
                2,
                size_of_val(&qr),
                qr.as_mut_ptr().cast::<c_void>(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        });
        let ci = [
            VkCalibratedTimestampInfoKHR {
                sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
                pNext: ptr::null(),
                timeDomain: VK_TIME_DOMAIN_DEVICE_KHR,
            },
            VkCalibratedTimestampInfoKHR {
                sType: VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
                pNext: ptr::null(),
                timeDomain: VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR,
            },
        ];
        let mut ct = [0_u64; 2];
        let mut maxdev = 0_u64;
        // SAFETY: `ci`, `ct`, and `maxdev` are valid.
        must("vkGetCalibratedTimestampsKHR", unsafe {
            get_cal(c.d, 2, ci.as_ptr(), ct.as_mut_ptr(), &raw mut maxdev)
        });
        let period = f64::from(env.ts_period);
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "calibrated timestamps convert ns/tick deltas to f64 ms for diagnostic reporting"
        )]
        {
            let end_mono_ms = (ct[1] as f64) / 1e6
                - ((ct[0].wrapping_sub(qr[1]).cast_signed() as f64) * period) / 1e6;
            res.end_after_sig = end_mono_ms - sig_abs;
            res.work_ms = ((qr[1].wrapping_sub(qr[0]).cast_signed() as f64) * period) / 1e6;
            res.cal_dev_ms = (maxdev as f64) / 1e6;
        }
    }

    close_fd(fr);
    // SAFETY: queue is idle; destroy sync objects and device.
    unsafe { (c.destroy_sem)(c.d, s1, ptr::null()) };
    // SAFETY: `s2` idle.
    unsafe { (c.destroy_sem)(c.d, s2, ptr::null()) };
    // SAFETY: `sx` idle.
    unsafe { (c.destroy_sem)(c.d, sx, ptr::null()) };
    // SAFETY: `f1` idle.
    unsafe { (c.destroy_fence)(c.d, f1, ptr::null()) };
    // SAFETY: `fx` idle.
    unsafe { (c.destroy_fence)(c.d, fx, ptr::null()) };
    // SAFETY: `fw` idle.
    unsafe { (c.destroy_fence)(c.d, fw, ptr::null()) };
    c.destroy();
    res
}

fn bench_create(env: &Env, n: usize, layout: Layout, no_fence_ext: bool) {
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        let t0 = now_ms();
        let v = VkDev::create(env, -1, layout, 'g', 0, no_fence_ext);
        times.push(now_ms() - t0);
        // SAFETY: `v.d` is idle.
        unsafe { (v.destroy_dev)(v.d, ptr::null()) };
    }
    times.sort_by(f64::total_cmp);
    let sum: f64 = times.iter().sum();
    let (nfam, _, cnt) = layout_spec(env, layout);
    let nq: u32 = cnt[..nfam].iter().sum();
    let via = if env.via_hal { "HAL" } else { "ICD" };
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "benchmark sample count converts to f64 for mean latency"
    )]
    let mean = sum / (n as f64);
    outln(format_args!(
        "bench-create: {n} x (vkCreateDevice + vkGetDeviceQueue x{nq}) via {via}: median {:.3} ms, mean {mean:.3}, min {:.3}, p90 {:.3}, max {:.3}",
        times[n / 2],
        times[0],
        times[(n * 9) / 10],
        times[n - 1]
    ));
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI dispatch, instance setup, producer device creation, and per-round orchestration"
)]
fn main() {
    let args: Vec<String> = env::args().collect();
    let mut icd: Option<String> = None;
    let mut hal_path: Option<String> = None;
    let mut mode_name = String::from("sem-export");
    let mut blayout = String::from("g1");
    let mut rounds = 20_i32;
    let mut fills = 30_i32;
    let mut a_fills = 400_i32;
    let mut bench = 0_usize;
    let mut use_ts = false;
    let mut no_fence_ext = false;
    let mut no_anb = false;

    let mut i = 1_usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--icd" && i + 1 < args.len() {
            i += 1;
            icd = Some(args[i].clone());
        } else if a == "--hal" && i + 1 < args.len() {
            i += 1;
            hal_path = Some(args[i].clone());
        } else if a == "--mode" && i + 1 < args.len() {
            i += 1;
            mode_name.clone_from(&args[i]);
        } else if a == "--rounds" && i + 1 < args.len() {
            i += 1;
            rounds = args[i].parse().unwrap_or(0);
        } else if a == "--fills" && i + 1 < args.len() {
            i += 1;
            fills = args[i].parse().unwrap_or(0);
        } else if a == "--a-fills" && i + 1 < args.len() {
            i += 1;
            a_fills = args[i].parse().unwrap_or(0);
        } else if a == "--timestamps" {
            use_ts = true;
        } else if a == "--no-fence-ext" {
            no_fence_ext = true;
        } else if a == "--no-anb" {
            no_anb = true;
        } else if a == "--bench-create" && i + 1 < args.len() {
            i += 1;
            bench = args[i].parse().unwrap_or(0);
        } else if a == "--bench-layout" && i + 1 < args.len() {
            i += 1;
            blayout.clone_from(&args[i]);
        } else if a == "--list-modes" {
            for m in MODES {
                outln(format_args!("{:<22} {}", m.name, m.what));
            }
            return;
        } else {
            die100(
                "usage: vk-first-wait (--icd ICD.so | --hal vulkan.nvidia.so) [--mode M] [--rounds N] [--fills N] [--a-fills N] [--timestamps] [--no-fence-ext] [--no-anb] [--bench-create N [--bench-layout L]] [--list-modes]",
            );
        }
        i += 1;
    }

    let mode = *MODES
        .iter()
        .find(|m| m.name == mode_name)
        .unwrap_or_else(|| die100(format!("unknown mode {mode_name} (--list-modes)")));
    if no_fence_ext && (mode.seq != Seq::SemExport || mode.how == StartHow::Fence) {
        die100("--no-fence-ext needs a semaphore-only mode (sem-export, sem-warm-sem-export)");
    }
    if icd.is_some() == hal_path.is_some() {
        die100("give exactly one of --icd, --hal");
    }

    let _icd_lib: Option<DynLib>;
    let _hal_session: Option<HalSession>;
    let via_hal: bool;
    let target_label: String;
    let gipa = if let Some(ref icd_p) = icd {
        via_hal = false;
        target_label = icd_p.clone();
        let lib = DynLib::open(icd_p).unwrap_or_else(|e| die100(format!("dlopen {icd_p}: {e}")));
        negotiate_icd_version(&lib).unwrap_or_else(|e| die100(e));
        let g = load_gipa(&lib, true, false).unwrap_or_else(|e| die100(e));
        _icd_lib = Some(lib);
        _hal_session = None;
        g
    } else {
        via_hal = true;
        let hp = hal_path.as_deref().unwrap_or("");
        target_label = hp.to_owned();
        let hal = HalSession::open(hp, false).unwrap_or_else(|e| die100(e));
        let g = hal.gipa().unwrap_or_else(|e| die100(e));
        _icd_lib = None;
        _hal_session = Some(hal);
        g
    };

    if matches!(mode.seq, Seq::Hal | Seq::HalM1) && via_hal && no_anb {
        die100("hal-seq modes need VK_ANDROID_native_buffer");
    }

    // SAFETY: `gipa` is valid.
    let create_inst = unsafe { resolve_create_instance(gipa) }.unwrap_or_else(|e| die100(e));
    let ai = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: ptr::null(),
        pApplicationName: c"vk-first-wait".as_ptr(),
        applicationVersion: 0,
        pEngineName: ptr::null(),
        engineVersion: 0,
        apiVersion: VK_TEST_SYS_VK_API_VERSION_1_1,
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
    // SAFETY: `ici` is valid.
    must("vkCreateInstance", unsafe {
        create_inst(&raw const ici, ptr::null(), &raw mut inst)
    });

    // SAFETY: `inst` is live.
    let enum_pds = unsafe {
        instance_pfn::<PFN_vkEnumeratePhysicalDevices>(gipa, inst, c"vkEnumeratePhysicalDevices")
    }
    .unwrap_or_else(|e| die100(e));
    // SAFETY: `inst` is live.
    let get_props = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )
    }
    .unwrap_or_else(|e| die100(e));
    // SAFETY: `inst` is live.
    let get_qf = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }
    .unwrap_or_else(|e| die100(e));
    // SAFETY: `inst` is live.
    let get_mp = unsafe {
        instance_pfn::<PFN_vkGetPhysicalDeviceMemoryProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceMemoryProperties",
        )
    }
    .unwrap_or_else(|e| die100(e));

    let mut n = 0_u32;
    // SAFETY: query physical device count.
    must("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut n, ptr::null_mut())
    });
    let mut pds = [vk_null::<VkPhysicalDevice>(); 8];
    n = n.min(8);
    // SAFETY: enumerate up to 8 devices.
    must("vkEnumeratePhysicalDevices", unsafe {
        enum_pds(inst, &raw mut n, pds.as_mut_ptr())
    });
    // SAFETY: `pds[..n]` belong to `inst`.
    let (pd, props) = unsafe { select_nvidia_pd(&pds[..usize_from_u32(n)], get_props) }
        .unwrap_or_else(|| die100("no NVIDIA (0x10de) physical device"));

    let mut nq = 16_u32;
    // SAFETY: plain C structs.
    let mut qf = [unsafe { zeroed::<VkQueueFamilyProperties>() }; 16];
    // SAFETY: query queue family properties.
    unsafe { get_qf(pd, &raw mut nq, qf.as_mut_ptr()) };
    let mut fam_g = u32::MAX;
    let mut fam_c = u32::MAX;
    let mut fam_t = u32::MAX;
    let mut cnt_g = 0_u32;
    let mut cnt_c = 0_u32;
    let mut cnt_t = 0_u32;
    for qi in 0..nq {
        let fl = qf[usize_from_u32(qi)].queueFlags;
        if fam_g == u32::MAX && (fl & VK_QUEUE_GRAPHICS_BIT) != 0 {
            fam_g = qi;
            cnt_g = qf[usize_from_u32(qi)].queueCount;
        } else if fam_c == u32::MAX
            && (fl & VK_QUEUE_COMPUTE_BIT) != 0
            && (fl & VK_QUEUE_GRAPHICS_BIT) == 0
        {
            fam_c = qi;
            cnt_c = qf[usize_from_u32(qi)].queueCount;
        } else if fam_t == u32::MAX && fl == (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT) {
            fam_t = qi;
            cnt_t = qf[usize_from_u32(qi)].queueCount;
        }
    }
    // SAFETY: plain C struct.
    let mut mp: VkPhysicalDeviceMemoryProperties = unsafe { zeroed() };
    // SAFETY: `pd` is valid.
    unsafe { get_mp(pd, &raw mut mp) };
    let memtype = (0..mp.memoryTypeCount)
        .find(|&mi| {
            (mp.memoryTypes[usize_from_u32(mi)].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                != 0
        })
        .unwrap_or_else(|| die100("no DEVICE_LOCAL memory type"));

    let env = Env {
        gipa,
        inst,
        pd,
        via_hal,
        no_anb,
        use_ts,
        memtype,
        fam_g,
        fam_c,
        fam_t,
        cnt_g,
        ts_period: props.limits.timestampPeriod,
        fills,
        mode,
    };

    if bench > 0 {
        let layout = match blayout.as_str() {
            "g1" => Layout::G1,
            "g2" => Layout::G2,
            "g16" => Layout::G16,
            "all" => Layout::All,
            _ => die100("--bench-layout g1|g2|g16|all"),
        };
        bench_create(&env, bench, layout, no_fence_ext);
        return;
    }

    outln(format_args!(
        "vk-first-wait: {} via {target_label}, driver {}.{} (NVIDIA encoding), mode {} ({}), {rounds} rounds, {fills} fills (consumer), {a_fills} fills (producer); families graphics {fam_g} x{cnt_g}, compute {fam_c} x{cnt_c}, transfer {fam_t} x{cnt_t}",
        cbuf_to_string(&props.deviceName),
        props.driverVersion >> 22,
        (props.driverVersion >> 14) & 0xff,
        mode.name,
        mode.what
    ));

    // Producer always exports a fence.
    let prod = VkDev::create(&env, a_fills, Layout::G1, 'g', 0, false);
    let mut bad = 0_i32;

    for r in 0..rounds {
        let sync = Arc::new((
            Mutex::new(Handoff {
                ready: false,
                posted: false,
                fa: -1,
            }),
            Condvar::new(),
        ));
        let sync_c = Arc::clone(&sync);
        let handle = thread::spawn(move || run_consumer(env, no_fence_ext, &sync_c));

        {
            let (lock, cv) = &*sync;
            let mut guard = lock
                .lock()
                .unwrap_or_else(|e| die100(format!("handoff lock poisoned: {e}")));
            while !guard.ready {
                guard = cv
                    .wait(guard)
                    .unwrap_or_else(|e| die100(format!("handoff condvar poisoned: {e}")));
            }
        }

        let pf = prod.export_fence();
        prod.submit(vk_null(), prod.work, vk_null(), pf);
        let fa = prod.fence_fd(pf);
        let fa_pending = poll_in(fa, 0).0 == 0;

        {
            let (lock, cv) = &*sync;
            let mut guard = lock
                .lock()
                .unwrap_or_else(|e| die100(format!("handoff lock poisoned: {e}")));
            guard.fa = fa;
            guard.posted = true;
            cv.notify_all();
        }

        let res = handle
            .join()
            .unwrap_or_else(|_| die100("consumer thread panicked"));
        // SAFETY: wait for producer queue idle before destroying `pf`.
        must("vkQueueWaitIdle(producer)", unsafe {
            (prod.queue_wait)(prod.q)
        });
        // SAFETY: `pf` is idle.
        unsafe { (prod.destroy_fence)(prod.d, pf, ptr::null()) };

        let gap = res.t_idle - res.t_sig;
        let early = if use_ts {
            res.end_after_sig > 0.1
        } else {
            gap > 2.0
        };
        if early {
            bad += 1;
        }
        let tsb = if use_ts {
            let dir = if res.end_after_sig > 0.0 {
                "AFTER"
            } else {
                "before"
            };
            format!(
                "; GPU work ({:.2} ms) ended {:.3} ms {dir} poll() saw Fr signalled (calibration +-{:.3} ms)",
                res.work_ms,
                res.end_after_sig.abs(),
                res.cal_dev_ms
            )
        } else {
            String::new()
        };
        let fa_state = if fa_pending { "pending" } else { "signalled" };
        let rel_state = if res.at_creation {
            "SIGNALLED"
        } else {
            "pending"
        };
        let mark = if early { "  <-- EARLY FENCE" } else { "" };
        outln(format_args!(
            "round {r}: Fa {fa_state} when posted; Fr {rel_state} at export, signalled at {:.2} ms, queue idle at {:.2} ms (gap {gap:.2}){tsb}{mark}",
            res.t_sig, res.t_idle
        ));
    }

    let via = if via_hal { "HAL" } else { "ICD" };
    outln(format_args!(
        "vk-first-wait: mode {} via {via}: {bad} of {rounds} rounds had an exported sync_fd signalled before the work it covers",
        mode.name
    ));
    prod.destroy();
    std::process::exit(bad);
}
