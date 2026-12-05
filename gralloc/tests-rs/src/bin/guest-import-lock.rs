// SPDX-License-Identifier: MIT
//! Android guest test: CPU-locks GPU/codec-only `NV12` and `P010` `AHardwareBuffer`s through a
//! path-selected `libminigbm_gralloc_gbm_mesa.so` (`cros_gralloc_driver::retain/lock/unlock/release`).

use std::process::ExitCode;

#[cfg(not(target_os = "android"))]
fn main() -> ExitCode {
    vk_probes::io_util::errln(format_args!(
        "guest-import-lock is an Android-only guest binary"
    ));
    ExitCode::from(2)
}

#[cfg(target_os = "android")]
mod android_impl {
    use std::env;
    use std::ffi::{c_int, c_void};
    use std::ptr;
    use std::slice;

    use gralloc_tests::patterns::MgLayout;
    use gralloc_tests::sys_info::{MappedFd, dmabuf_sync};
    use nv_rm_core::conv::usize_from_u32;
    use vk_probes::dl::DynLib;
    use vk_probes::io_util::{errln, outln};
    use vk_test_sys::{
        AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420, AHARDWAREBUFFER_FORMAT_YCbCr_P010, AHardwareBuffer,
        AHardwareBuffer_Desc, DMA_BUF_SYNC_END, DMA_BUF_SYNC_START, DMA_BUF_SYNC_WRITE,
        cros_gralloc_handle,
    };

    #[repr(C)]
    struct Rectangle {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    }

    type AhbAllocateFn =
        unsafe extern "C" fn(*const AHardwareBuffer_Desc, *mut *mut AHardwareBuffer) -> c_int;
    type AhbReleaseFn = unsafe extern "C" fn(*mut AHardwareBuffer);
    type AhbGetNativeHandleFn = unsafe extern "C" fn(*const AHardwareBuffer) -> *const c_void;

    type GetInstanceFn = unsafe extern "C" fn() -> *mut c_void;
    type RetainFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> i32;
    type LockFn = unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        i32,
        bool,
        *const Rectangle,
        u32,
        *mut *mut u8,
    ) -> i32;
    type UnlockFn = unsafe extern "C" fn(*mut c_void, *const c_void, *mut i32) -> i32;

    struct AhbRuntime {
        _android: DynLib,
        _nativewindow: DynLib,
        allocate: AhbAllocateFn,
        release: AhbReleaseFn,
        get_handle: AhbGetNativeHandleFn,
    }

    impl AhbRuntime {
        fn open() -> Result<Self, String> {
            let android = DynLib::open("libandroid.so")?;
            let nativewindow = DynLib::open("libnativewindow.so")?;
            // SAFETY: NDK `AHardwareBuffer_allocate` signature in `<android/hardware_buffer.h>`.
            let allocate = unsafe { android.dlsym_fn(c"AHardwareBuffer_allocate") }
                .ok_or_else(|| "missing AHardwareBuffer_allocate".to_owned())?;
            // SAFETY: NDK `AHardwareBuffer_release` signature.
            let release = unsafe { android.dlsym_fn(c"AHardwareBuffer_release") }
                .ok_or_else(|| "missing AHardwareBuffer_release".to_owned())?;
            // SAFETY: LLNDK `AHardwareBuffer_getNativeHandle` signature in `libnativewindow.so`.
            let get_handle = unsafe { nativewindow.dlsym_fn(c"AHardwareBuffer_getNativeHandle") }
                .ok_or_else(|| "missing AHardwareBuffer_getNativeHandle".to_owned())?;
            Ok(Self {
                _android: android,
                _nativewindow: nativewindow,
                allocate,
                release,
                get_handle,
            })
        }
    }

    struct CrosDriver {
        get_instance: GetInstanceFn,
        retain: RetainFn,
        release: RetainFn,
        lock: LockFn,
        unlock: UnlockFn,
    }

    impl CrosDriver {
        fn resolve(lib: &DynLib) -> Option<Self> {
            // SAFETY: Itanium-mangled `cros_gralloc_driver` symbols exported by minigbm.
            let get_instance =
                unsafe { lib.dlsym_fn(c"_ZN19cros_gralloc_driver12get_instanceEv") }?;
            // SAFETY: see above.
            let retain =
                unsafe { lib.dlsym_fn(c"_ZN19cros_gralloc_driver6retainEPK13native_handle") }?;
            // SAFETY: see above.
            let release =
                unsafe { lib.dlsym_fn(c"_ZN19cros_gralloc_driver7releaseEPK13native_handle") }?;
            // SAFETY: see above.
            let lock = unsafe {
                lib.dlsym_fn(c"_ZN19cros_gralloc_driver4lockEPK13native_handleibPK9rectanglejPPh")
            }?;
            // SAFETY: see above.
            let unlock =
                unsafe { lib.dlsym_fn(c"_ZN19cros_gralloc_driver6unlockEPK13native_handlePi") }?;
            Some(Self {
                get_instance,
                retain,
                release,
                lock,
                unlock,
            })
        }
    }

    unsafe fn verify_locked_planes(
        cros: &CrosDriver,
        drv: *mut c_void,
        raw_hd: *const c_void,
        layout: MgLayout,
    ) -> i32 {
        let rect = Rectangle {
            x: 0,
            y: 0,
            width: layout.width,
            height: layout.height,
        };
        let mut addrs = [ptr::null_mut::<u8>(); 4];
        // SAFETY: `drv`, `raw_hd`, `rect`, and `addrs` are valid; `1` = `BO_MAP_READ`.
        let rc = unsafe {
            (cros.lock)(
                drv,
                raw_hd,
                -1,
                false,
                &raw const rect,
                1,
                addrs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            outln(format_args!("  lock(READ) = {rc}\n  FAIL"));
            return 1;
        }

        let mut bad = 0_u64;
        for plane in 0..layout.num_planes.min(4) {
            let pidx = usize_from_u32(plane);
            let stride = usize_from_u32(layout.strides[pidx]);
            let rows = layout.plane_rows(plane);
            let plane_len = usize_from_u32(rows) * stride;
            // SAFETY: `cros_gralloc_driver::lock` returned `addrs[pidx]` covering `rows * stride`.
            let plane_bytes = unsafe { slice::from_raw_parts(addrs[pidx], plane_len) };
            for r in 0..rows {
                let row_off = usize_from_u32(r) * stride;
                for c in 0..layout.strides[pidx] {
                    if plane_bytes[row_off + usize_from_u32(c)]
                        != MgLayout::plane_byte(plane, r, c, 1)
                    {
                        bad += 1;
                    }
                }
            }
        }
        // SAFETY: `addrs[0]` and `addrs[1]` point into the same mapped dma-buf allocation.
        let plane1_delta = unsafe { addrs[1].offset_from(addrs[0]) };

        let mut fence = -1_i32;
        // SAFETY: balances `lock`.
        let _u_rc: i32 = unsafe { (cros.unlock)(drv, raw_hd, &raw mut fence) };
        outln(format_args!(
            "  lock(READ): planes at +0/+{plane1_delta}, {bad} bad bytes\n  {}",
            if bad == 0 { "PASS" } else { "FAIL" }
        ));
        i32::from(bad != 0)
    }

    fn run_case(
        ahb_rt: &AhbRuntime,
        cros: &CrosDriver,
        ahb_format: u32,
        name: &str,
        w: u32,
        h: u32,
    ) -> i32 {
        let desc = AHardwareBuffer_Desc {
            width: w,
            height: h,
            layers: 1,
            format: ahb_format,
            // BufferUsage::VIDEO_DECODER (no SW usage bit).
            usage: 1_u64 << 22,
            stride: 0,
            rfu0: 0,
            rfu1: 0,
        };
        let mut ahb: *mut AHardwareBuffer = ptr::null_mut();
        // SAFETY: `desc` and `ahb` are valid.
        let e = unsafe { (ahb_rt.allocate)(&raw const desc, &raw mut ahb) };
        if e != 0 || ahb.is_null() {
            outln(format_args!(
                "{name}: AHardwareBuffer_allocate(usage VIDEO_DECODER) = {e}"
            ));
            return 2;
        }
        // SAFETY: `ahb` was allocated by `AHardwareBuffer_allocate`.
        let raw_hd = unsafe { (ahb_rt.get_handle)(ahb) };
        if raw_hd.is_null() {
            outln(format_args!(
                "{name}: AHardwareBuffer_getNativeHandle returned NULL"
            ));
            // SAFETY: releases `ahb`.
            unsafe { (ahb_rt.release)(ahb) };
            return 2;
        }
        // SAFETY: `cros_gralloc_handle` is `#[repr(C, packed)]`; `read_unaligned` copies it out.
        let hd = unsafe { ptr::read_unaligned(raw_hd.cast::<cros_gralloc_handle>()) };
        let use_flags = hd.use_flags;
        let usage = hd.usage;
        let num_planes = hd.num_planes;
        let strides = hd.strides;
        let offsets = hd.offsets;
        let modifier = hd.format_modifier;
        let total_size = hd.total_size;
        let fd0 = hd.fds[0];
        outln(format_args!(
            "== {name} {w}x{h}: handle use_flags 0x{use_flags:x} usage 0x{usage:x} planes {num_planes} strides {}/{} offsets {}/{} modifier 0x{modifier:x} total {total_size}",
            strides[0], strides[1], offsets[0], offsets[1]
        ));

        let layout = MgLayout {
            width: w,
            height: h,
            format: hd.format,
            num_planes,
            strides,
            offsets,
            modifier,
            use_flags,
            total_size,
        };
        let total = usize::try_from(total_size).unwrap_or(0);
        let mut raw = match MappedFd::map(fd0, total, true) {
            Ok(m) => m,
            Err(err) => {
                outln(format_args!("{err}"));
                // SAFETY: releases `ahb`.
                unsafe { (ahb_rt.release)(ahb) };
                return 2;
            }
        };
        dmabuf_sync(fd0, u64::from(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE));
        layout.fill_planes(raw.as_mut_slice(), 1);
        dmabuf_sync(fd0, u64::from(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE));
        drop(raw);

        // SAFETY: returns process-wide `cros_gralloc_driver` singleton.
        let drv = unsafe { (cros.get_instance)() };
        // SAFETY: `drv` and `raw_hd` are live.
        let retained = !drv.is_null() && unsafe { (cros.retain)(drv, raw_hd) } == 0;
        if !retained {
            outln(format_args!("retain failed"));
            // SAFETY: releases `ahb`.
            unsafe { (ahb_rt.release)(ahb) };
            return 1;
        }

        // SAFETY: `drv` and `raw_hd` are retained and valid.
        let rc = unsafe { verify_locked_planes(cros, drv, raw_hd, layout) };
        // SAFETY: balances `retain`.
        let _r_rc: i32 = unsafe { (cros.release)(drv, raw_hd) };
        // SAFETY: releases `ahb`.
        unsafe { (ahb_rt.release)(ahb) };
        rc
    }

    pub(crate) fn run() -> i32 {
        let args: Vec<String> = env::args().collect();
        if args.len() != 2 {
            errln(format_args!(
                "usage: {} /path/libminigbm_gralloc_gbm_mesa.so",
                args.first().map_or("guest-import-lock", String::as_str)
            ));
            return 2;
        }
        let ahb_rt = match AhbRuntime::open() {
            Ok(r) => r,
            Err(e) => {
                outln(format_args!("load AHardwareBuffer runtime: {e}"));
                return 2;
            }
        };
        let lib = match DynLib::open(&args[1]) {
            Ok(l) => l,
            Err(e) => {
                outln(format_args!("dlopen {}: {e}", args[1]));
                return 2;
            }
        };
        let Some(cros) = CrosDriver::resolve(&lib) else {
            outln(format_args!("missing cros_gralloc_driver symbols"));
            return 2;
        };
        outln(format_args!("libminigbm under test: {}", args[1]));
        let mut fails = 0_i32;
        if run_case(
            &ahb_rt,
            &cros,
            AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420,
            "NV12 (YCbCr_420_888)",
            854,
            480,
        ) != 0
        {
            fails += 1;
        }
        if run_case(
            &ahb_rt,
            &cros,
            AHARDWAREBUFFER_FORMAT_YCbCr_P010,
            "P010",
            1280,
            720,
        ) != 0
        {
            fails += 1;
        }
        outln(format_args!(
            "guest-import-lock: {}",
            if fails == 0 { "PASS" } else { "FAIL" }
        ));
        i32::from(fails != 0)
    }
}

#[cfg(target_os = "android")]
fn main() -> ExitCode {
    let code = android_impl::run();
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
