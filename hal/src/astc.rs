// SPDX-License-Identifier: MIT
//! Compressed-format emulation (ASTC LDR 2D and ETC2/EAC) via compute decode shaders.
//!
//! Each family is decided independently per physical device: native ICD support passes straight
//! through; otherwise, if the physical-device probe passes, compressed images are backed by a
//! decoded ICD image (the app's `VkImage` handle) plus one per-mip block image bound inside the
//! same memory allocation. Uploads copy blocks into the block image and dispatch the compute
//! decoder (Mesa's `astc_decoder.glsl` or `src/etc2_decoder.comp`) into an unsigned-integer
//! storage view, then restore the app's compute state via `crate::cmdstate::restore`.

use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use hal_logic::astc::{
    ASTC_BLOCK_DIMS, ASTC_NUM_LUTS, ASTC_NUM_PARTITION_TABLES, ASTC_PUSH_SIZE, BLOCK_USAGE,
    CompressionFamily, DECODED_EXTRA_FLAGS, EMULATED_BASE_FLAGS, EMULATED_FEATURES,
    EMULATED_FEATURES_REQUIRED, EMULATED_USAGE, ETC2_NUM_VARIANTS, ETC2_PUSH_SIZE, ETC2_SPECS,
    ETC2_VARIANT_NAMES, EmulatedFormat, MAX_MIPS, SPARSE_FLAGS, SparseBindRange,
    astc_dispatch_groups, astc_push_constants, buffer_image_copy_to_blocks,
    combine_memory_requirements, compute_lut_layout, decoded_pair, div_up, emulated_format,
    etc2_dispatch_groups, etc2_push_constants, ifp_check, layers_of, mip_dim, range_mips,
    split_sparse_opaque_binds,
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C constants and structs imported from hal-sys"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::{u64_from_usize, usize_from_u32};

use crate::{
    chain::{ChainStorage, chain_find, chain_find_mut, chain_replace},
    cmdstate,
    diag::{guard_vk, guard_void, log_err, log_trace, log_warn, vkr},
    nd::{nd_is_null, nd_null, nd_to_u64, u64_to_nd},
    state::{AstcPdState, DeviceState, EmulState, InstanceState, cmd_get, physdev_instance},
};

/// Build-time generated ASTC LUT descriptor (referenced by `OUT_DIR/astc_luts.rs`).
pub(crate) struct AstcLut {
    pub(crate) data: &'static [u8],
    pub(crate) format: VkFormat,
}

mod gen_data {
    use super::AstcLut;
    include!(concat!(env!("OUT_DIR"), "/astc_luts.rs"));
    include!(concat!(env!("OUT_DIR"), "/astc_spv.rs"));
    include!(concat!(env!("OUT_DIR"), "/etc2_spv.rs"));
}

use gen_data::{ASTC_LUTS, ASTC_PARTITION_TABLES, ASTC_SPV, ETC2_SPV};

// ---- Physical-device probing ----

unsafe fn probe_astc(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    f: &VkPhysicalDeviceFeatures,
    l: &VkPhysicalDeviceLimits,
    feat_out: &mut [VkFormatFeatureFlags; 2],
) -> Result<(), String> {
    let Some(gpdfp) = inst.GetPhysicalDeviceFormatProperties else {
        return Err(String::from("no vkGetPhysicalDeviceFormatProperties"));
    };
    let get_fp = |fmt: VkFormat| {
        let mut fp = VkFormatProperties {
            linearTilingFeatures: 0,
            optimalTilingFeatures: 0,
            bufferFeatures: 0,
        };
        // SAFETY: `pd` is valid and `fp` is writable stack storage.
        unsafe { gpdfp(pd, fmt, &raw mut fp) };
        fp
    };
    let unorm = get_fp(VK_FORMAT_R8G8B8A8_UNORM);
    let srgb = get_fp(VK_FORMAT_R8G8B8A8_SRGB);
    let u8_fp = get_fp(VK_FORMAT_R8G8B8A8_UINT);
    let u128 = get_fp(VK_FORMAT_R32G32B32A32_UINT);

    if (u8_fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0 {
        return Err(format!(
            "R8G8B8A8_UINT has no optimal-tiling STORAGE_IMAGE feature (0x{:x}); the decoder \
             writes through it",
            u8_fp.optimalTilingFeatures
        ));
    }
    let bf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (u128.optimalTilingFeatures & bf) != bf {
        return Err(format!(
            "R32G32B32A32_UINT optimal-tiling features 0x{:x} lack \
             SAMPLED_IMAGE|TRANSFER_SRC|TRANSFER_DST (block images)",
            u128.optimalTilingFeatures
        ));
    }
    for (i, lut) in ASTC_LUTS.iter().enumerate() {
        let lf = get_fp(lut.format);
        if (lf.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) == 0 {
            return Err(format!(
                "VkFormat {} has no UNIFORM_TEXEL_BUFFER feature (decoder LUT {i})",
                lut.format
            ));
        }
    }
    if f.shaderStorageImageWriteWithoutFormat == 0 {
        return Err(String::from(
            "shaderStorageImageWriteWithoutFormat is unsupported (the decoder's output image has \
             no format qualifier)",
        ));
    }
    if l.maxComputeWorkGroupInvocations < 12 * 12 * 4
        || l.maxComputeWorkGroupSize[0] < 12
        || l.maxComputeWorkGroupSize[1] < 12
        || l.maxComputeWorkGroupSize[2] < 4
    {
        return Err(format!(
            "compute workgroup limits ({} invocations, {}x{}x{}) below the 12x12x4 the decoder \
             needs",
            l.maxComputeWorkGroupInvocations,
            l.maxComputeWorkGroupSize[0],
            l.maxComputeWorkGroupSize[1],
            l.maxComputeWorkGroupSize[2]
        ));
    }
    if l.maxTexelBufferElements < 12 * 32 * 12 * 32 {
        return Err(format!(
            "maxTexelBufferElements {} below the 12x12 partition table",
            l.maxTexelBufferElements
        ));
    }
    feat_out[0] = unorm.optimalTilingFeatures & EMULATED_FEATURES;
    feat_out[1] = srgb.optimalTilingFeatures & EMULATED_FEATURES;
    if (feat_out[0] & EMULATED_FEATURES_REQUIRED) != EMULATED_FEATURES_REQUIRED
        || (feat_out[1] & EMULATED_FEATURES_REQUIRED) != EMULATED_FEATURES_REQUIRED
    {
        return Err(format!(
            "R8G8B8A8_UNORM/SRGB optimal features 0x{:x}/0x{:x} lack \
             SAMPLED_IMAGE|BLIT_SRC|SAMPLED_IMAGE_FILTER_LINEAR, which \
             textureCompressionASTC_LDR makes mandatory",
            unorm.optimalTilingFeatures, srgb.optimalTilingFeatures
        ));
    }
    Ok(())
}

unsafe fn probe_etc2(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    f: &VkPhysicalDeviceFeatures,
    l: &VkPhysicalDeviceLimits,
    etc2_feat_out: &mut [VkFormatFeatureFlags; 10],
) -> Result<(), String> {
    let Some(gpdfp) = inst.GetPhysicalDeviceFormatProperties else {
        return Err(String::from("no vkGetPhysicalDeviceFormatProperties"));
    };
    let get_fp = |fmt: VkFormat| {
        let mut fp = VkFormatProperties {
            linearTilingFeatures: 0,
            optimalTilingFeatures: 0,
            bufferFeatures: 0,
        };
        // SAFETY: `pd` is valid and `fp` is writable.
        unsafe { gpdfp(pd, fmt, &raw mut fp) };
        fp
    };
    for &store in &[
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R16_UINT,
        VK_FORMAT_R16G16_UINT,
    ] {
        let fp = get_fp(store);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0 {
            return Err(format!(
                "VkFormat {store} has no optimal-tiling STORAGE_IMAGE feature (0x{:x}); the \
                 decoder writes through it",
                fp.optimalTilingFeatures
            ));
        }
    }
    let bf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    for &blk in &[VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32A32_UINT] {
        let fp = get_fp(blk);
        if (fp.optimalTilingFeatures & bf) != bf {
            return Err(format!(
                "VkFormat {blk} optimal-tiling features 0x{:x} lack \
                 SAMPLED_IMAGE|TRANSFER_SRC|TRANSFER_DST (block images)",
                fp.optimalTilingFeatures
            ));
        }
    }
    if f.shaderStorageImageWriteWithoutFormat == 0 {
        return Err(String::from(
            "shaderStorageImageWriteWithoutFormat is unsupported (the decoder's output image has \
             no format qualifier)",
        ));
    }
    if l.maxComputeWorkGroupInvocations < 64
        || l.maxComputeWorkGroupSize[0] < 8
        || l.maxComputeWorkGroupSize[1] < 8
    {
        return Err(format!(
            "compute workgroup limits ({} invocations, {}x{}) below the 8x8 the decoder needs",
            l.maxComputeWorkGroupInvocations,
            l.maxComputeWorkGroupSize[0],
            l.maxComputeWorkGroupSize[1]
        ));
    }
    for offset in 0..10u32 {
        let fm = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK + offset;
        let Some(e) = emulated_format(fm) else {
            continue;
        };
        let fp = get_fp(e.decoded);
        let masked = fp.optimalTilingFeatures & EMULATED_FEATURES;
        etc2_feat_out[usize_from_u32(offset)] = masked;
        if (masked & EMULATED_FEATURES_REQUIRED) != EMULATED_FEATURES_REQUIRED {
            return Err(format!(
                "VkFormat {} (decoded format of VkFormat {fm}) optimal features 0x{:x} lack \
                 SAMPLED_IMAGE|BLIT_SRC|SAMPLED_IMAGE_FILTER_LINEAR, which \
                 textureCompressionETC2 makes mandatory",
                e.decoded, fp.optimalTilingFeatures
            ));
        }
    }
    Ok(())
}

unsafe fn probe_pd(inst: &InstanceState, pd: VkPhysicalDevice) -> AstcPdState {
    // SAFETY: plain C structs safe to zero-initialise.
    let mut f: VkPhysicalDeviceFeatures = unsafe { std::mem::zeroed() };
    // SAFETY: plain C struct safe to zero-initialise.
    let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
    if let Some(gpdf) = inst.GetPhysicalDeviceFeatures {
        // SAFETY: `pd` is valid.
        unsafe { gpdf(pd, &raw mut f) };
    }
    if let Some(gpdp) = inst.GetPhysicalDeviceProperties {
        // SAFETY: `pd` is valid.
        unsafe { gpdp(pd, &raw mut props) };
    }
    let mut nq: u32 = 0;
    let mut qflags = [0u32; 16];
    let mut compute = false;
    if let Some(gpq) = inst.GetPhysicalDeviceQueueFamilyProperties {
        // SAFETY: querying queue family count.
        unsafe { gpq(pd, &raw mut nq, std::ptr::null_mut()) };
        nq = nq.min(16);
        let mut qf = [VkQueueFamilyProperties {
            queueFlags: 0,
            queueCount: 0,
            timestampValidBits: 0,
            minImageTransferGranularity: VkExtent3D {
                width: 0,
                height: 0,
                depth: 0,
            },
        }; 16];
        if nq > 0 {
            // SAFETY: `qf` has `nq <= 16` writable entries.
            unsafe { gpq(pd, &raw mut nq, qf.as_mut_ptr()) };
        }
        for i in 0..usize_from_u32(nq) {
            qflags[i] = qf[i].queueFlags;
            compute |= (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        }
    }

    let flags = EMULATED_BASE_FLAGS
        | if f.sparseBinding != 0 {
            VK_IMAGE_CREATE_SPARSE_BINDING_BIT
        } else {
            0
        }
        | if f.sparseBinding != 0 && f.sparseResidencyAliased != 0 {
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT
        } else {
            0
        };

    let mut feat = [0u32; 2];
    let mut etc2_feat = [0u32; 10];
    let (state, why) = if f.textureCompressionASTC_LDR != 0 {
        (EmulState::Native, String::new())
    } else if !compute {
        (
            EmulState::Unavailable,
            String::from("no queue family has VK_QUEUE_COMPUTE_BIT"),
        )
    } else {
        // SAFETY: `inst` and `pd` are valid.
        match unsafe { probe_astc(inst, pd, &f, &props.limits, &mut feat) } {
            Ok(()) => (EmulState::Emulate, String::new()),
            Err(w) => (EmulState::Unavailable, w),
        }
    };

    let (etc2_state, etc2_why) = if f.textureCompressionETC2 != 0 {
        (EmulState::Native, String::new())
    } else if !compute {
        (
            EmulState::Unavailable,
            String::from("no queue family has VK_QUEUE_COMPUTE_BIT"),
        )
    } else {
        // SAFETY: `inst` and `pd` are valid.
        match unsafe { probe_etc2(inst, pd, &f, &props.limits, &mut etc2_feat) } {
            Ok(()) => (EmulState::Emulate, String::new()),
            Err(w) => (EmulState::Unavailable, w),
        }
    };

    AstcPdState {
        pd_addr: pd.addr(),
        state,
        why,
        feat,
        etc2_state,
        etc2_why,
        etc2_feat,
        usage: EMULATED_USAGE,
        flags,
        nq,
        qflags,
    }
}

static ASTC_REPORTED: AtomicBool = AtomicBool::new(false);
static ETC2_REPORTED: AtomicBool = AtomicBool::new(false);

/// Probe (once per physical device per instance) and return the cached [`AstcPdState`].
pub(crate) fn pd_get(inst: &InstanceState, pd: VkPhysicalDevice) -> Arc<AstcPdState> {
    let addr = pd.addr();
    {
        let list = inst
            .astc_pds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = list.iter().find(|p| p.pd_addr == addr) {
            return Arc::clone(existing);
        }
    }
    // Probe outside the lock (calls into ICD).
    // SAFETY: `inst` and `pd` are valid.
    let probed = Arc::new(unsafe { probe_pd(inst, pd) });
    {
        let mut list = inst
            .astc_pds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = list.iter().find(|p| p.pd_addr == addr) {
            return Arc::clone(existing);
        }
        list.push(Arc::clone(&probed));
    }

    if probed.state == EmulState::Unavailable && !ASTC_REPORTED.swap(true, Ordering::Relaxed) {
        log_err!(
            "ASTC LDR emulation is unavailable on physical device {pd:p}: {}. \
             textureCompressionASTC_LDR stays 0 and every ASTC image is refused (reported once \
             per process)",
            probed.why
        );
    } else if probed.state == EmulState::Emulate {
        log_trace!(
            "ASTC LDR emulation active on physical device {pd:p} (ASTC features UNORM 0x{:x} \
             SRGB 0x{:x})",
            probed.feat[0],
            probed.feat[1]
        );
    }
    if probed.etc2_state == EmulState::Unavailable && !ETC2_REPORTED.swap(true, Ordering::Relaxed) {
        log_err!(
            "ETC2/EAC emulation is unavailable on physical device {pd:p}: {}. \
             textureCompressionETC2 stays 0 and every ETC2/EAC image is refused (reported once \
             per process)",
            probed.etc2_why
        );
    } else if probed.etc2_state == EmulState::Emulate {
        log_trace!("ETC2/EAC emulation active on physical device {pd:p}");
    }
    probed
}

fn fam_state(p: &AstcPdState, e: EmulatedFormat) -> EmulState {
    match e.family {
        CompressionFamily::Astc => p.state,
        CompressionFamily::Etc2 => p.etc2_state,
    }
}

fn fmt_features(p: &AstcPdState, format: VkFormat, e: EmulatedFormat) -> VkFormatFeatureFlags {
    match e.family {
        CompressionFamily::Astc => p.feat[usize::from(e.is_twin)],
        CompressionFamily::Etc2 => {
            let idx = format - VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
            p.etc2_feat[usize_from_u32(idx)]
        }
    }
}

fn apply_emulated_features(p: &AstcPdState, f: &mut VkPhysicalDeviceFeatures) {
    if p.state == EmulState::Emulate {
        f.textureCompressionASTC_LDR = VK_TRUE;
    }
    if p.etc2_state == EmulState::Emulate {
        f.textureCompressionETC2 = VK_TRUE;
    }
}

// ---- Physical-device feature / format-property intercepts ----

/// `vkGetPhysicalDeviceFeatures` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_features(
    pd: VkPhysicalDevice,
    f: *mut VkPhysicalDeviceFeatures,
) {
    guard_void("vkGetPhysicalDeviceFeatures", || {
        let Some(inst) = physdev_instance(pd) else {
            log_err!(
                "vkGetPhysicalDeviceFeatures({pd:p}): physical device was not enumerated through \
                 this HAL"
            );
            if !f.is_null() {
                // SAFETY: `VkPhysicalDeviceFeatures` is a plain C struct zero-initialisable with all zeros.
                let zeroed: VkPhysicalDeviceFeatures = unsafe { std::mem::zeroed() };
                // SAFETY: caller guarantees `f` is writable.
                unsafe { *f = zeroed };
            }
            return;
        };
        let p = pd_get(&inst, pd);
        if let Some(gpdf) = inst.GetPhysicalDeviceFeatures {
            // SAFETY: forwarding to ICD.
            unsafe { gpdf(pd, f) };
        }
        if !f.is_null() {
            // SAFETY: `f` is valid and initialised by ICD.
            apply_emulated_features(&p, unsafe { &mut *f });
        }
    });
}

unsafe fn features2_impl(pd: VkPhysicalDevice, f: *mut VkPhysicalDeviceFeatures2, khr: bool) {
    let Some(inst) = physdev_instance(pd) else {
        log_err!(
            "vkGetPhysicalDeviceFeatures2({pd:p}): physical device was not enumerated through \
             this HAL"
        );
        return;
    };
    let p = pd_get(&inst, pd);
    let func = if khr { inst.GPDF2_khr } else { inst.GPDF2_core };
    if let Some(gpdf2) = func {
        // SAFETY: forwarding to ICD.
        unsafe { gpdf2(pd, f) };
    }
    if !f.is_null() {
        // SAFETY: `f` is valid and initialised by ICD.
        apply_emulated_features(&p, unsafe { &mut (*f).features });
    }
}

/// `vkGetPhysicalDeviceFeatures2` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_features2(
    pd: VkPhysicalDevice,
    f: *mut VkPhysicalDeviceFeatures2,
) {
    guard_void("vkGetPhysicalDeviceFeatures2", || {
        // SAFETY: caller passes a valid `VkPhysicalDeviceFeatures2` pointer.
        unsafe { features2_impl(pd, f, false) };
    });
}

/// `vkGetPhysicalDeviceFeatures2KHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_features2_khr(
    pd: VkPhysicalDevice,
    f: *mut VkPhysicalDeviceFeatures2,
) {
    guard_void("vkGetPhysicalDeviceFeatures2KHR", || {
        // SAFETY: caller passes a valid `VkPhysicalDeviceFeatures2` pointer.
        unsafe { features2_impl(pd, f, true) };
    });
}

/// `vkGetPhysicalDeviceFormatProperties` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_format_properties(
    pd: VkPhysicalDevice,
    format: VkFormat,
    fp: *mut VkFormatProperties,
) {
    guard_void("vkGetPhysicalDeviceFormatProperties", || {
        let Some(inst) = physdev_instance(pd) else {
            log_err!(
                "vkGetPhysicalDeviceFormatProperties({pd:p}): physical device was not enumerated \
                 through this HAL"
            );
            if !fp.is_null() {
                // SAFETY: `VkFormatProperties` is a plain C struct zero-initialisable with all zeros.
                let zeroed: VkFormatProperties = unsafe { std::mem::zeroed() };
                // SAFETY: caller guarantees `fp` is writable.
                unsafe { *fp = zeroed };
            }
            return;
        };
        if let Some(e) = emulated_format(format) {
            let p = pd_get(&inst, pd);
            if fam_state(&p, e) == EmulState::Emulate {
                if !fp.is_null() {
                    // SAFETY: caller guarantees `fp` is writable.
                    unsafe {
                        *fp = VkFormatProperties {
                            linearTilingFeatures: 0,
                            optimalTilingFeatures: fmt_features(&p, format, e),
                            bufferFeatures: 0,
                        };
                    }
                }
                return;
            }
        }
        if let Some(gpdfp) = inst.GetPhysicalDeviceFormatProperties {
            // SAFETY: forwarding to ICD.
            unsafe { gpdfp(pd, format, fp) };
        }
    });
}

unsafe fn format_props2_impl(
    pd: VkPhysicalDevice,
    format: VkFormat,
    fp: *mut VkFormatProperties2,
    khr: bool,
) {
    let Some(inst) = physdev_instance(pd) else {
        log_err!(
            "vkGetPhysicalDeviceFormatProperties2({pd:p}): physical device was not enumerated \
             through this HAL"
        );
        return;
    };
    let func = if khr {
        inst.GPDFP2_khr
    } else {
        inst.GPDFP2_core
    };
    if let Some(gpdfp2) = func {
        // SAFETY: forwarding to ICD first so unknown chained structs get ICD defaults.
        unsafe { gpdfp2(pd, format, fp) };
    }
    let Some(e) = emulated_format(format) else {
        return;
    };
    let p = pd_get(&inst, pd);
    if fam_state(&p, e) != EmulState::Emulate || fp.is_null() {
        return;
    }
    let feat = fmt_features(&p, format, e);
    // SAFETY: `fp` is non-null and writable.
    let fp_ref = unsafe { &mut *fp };
    fp_ref.formatProperties = VkFormatProperties {
        linearTilingFeatures: 0,
        optimalTilingFeatures: feat,
        bufferFeatures: 0,
    };
    let mut cur = fp_ref.pNext.cast::<VkBaseOutStructure>();
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid mutable `pNext` chain.
        let s = unsafe { &mut *cur };
        match s.sType {
            VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 => {
                // SAFETY: matched `VkFormatProperties3`.
                let f3 = unsafe { &mut *cur.cast::<VkFormatProperties3>() };
                f3.linearTilingFeatures = 0;
                f3.optimalTilingFeatures = u64::from(feat);
                f3.bufferFeatures = 0;
            }
            VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT => {
                // SAFETY: matched `VkDrmFormatModifierPropertiesListEXT`.
                unsafe {
                    (*cur.cast::<VkDrmFormatModifierPropertiesListEXT>()).drmFormatModifierCount =
                        0;
                }
            }
            VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT => {
                // SAFETY: matched `VkDrmFormatModifierPropertiesList2EXT`.
                unsafe {
                    (*cur.cast::<VkDrmFormatModifierPropertiesList2EXT>()).drmFormatModifierCount =
                        0;
                }
            }
            _ => {}
        }
        cur = s.pNext;
    }
}

/// `vkGetPhysicalDeviceFormatProperties2` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_format_properties2(
    pd: VkPhysicalDevice,
    f: VkFormat,
    p: *mut VkFormatProperties2,
) {
    guard_void("vkGetPhysicalDeviceFormatProperties2", || {
        // SAFETY: caller passes a valid `VkFormatProperties2` pointer.
        unsafe { format_props2_impl(pd, f, p, false) };
    });
}

/// `vkGetPhysicalDeviceFormatProperties2KHR` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_format_properties2_khr(
    pd: VkPhysicalDevice,
    f: VkFormat,
    p: *mut VkFormatProperties2,
) {
    guard_void("vkGetPhysicalDeviceFormatProperties2KHR", || {
        // SAFETY: caller passes a valid `VkFormatProperties2` pointer.
        unsafe { format_props2_impl(pd, f, p, true) };
    });
}

/// `vkGetPhysicalDeviceImageFormatProperties` intercept.
pub(crate) unsafe extern "C" fn nvhal_get_physical_device_image_format_properties(
    pd: VkPhysicalDevice,
    format: VkFormat,
    img_type: VkImageType,
    tiling: VkImageTiling,
    usage: VkImageUsageFlags,
    flags: VkImageCreateFlags,
    out: *mut VkImageFormatProperties,
) -> VkResult {
    guard_vk("vkGetPhysicalDeviceImageFormatProperties", || {
        let Some(inst) = physdev_instance(pd) else {
            log_err!(
                "vkGetPhysicalDeviceImageFormatProperties({pd:p}): physical device was not \
                 enumerated through this HAL"
            );
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(gpdifp) = inst.GetPhysicalDeviceImageFormatProperties else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let emul = emulated_format(format).and_then(|e| {
            let p = pd_get(&inst, pd);
            (fam_state(&p, e) == EmulState::Emulate).then_some((p, e))
        });
        let Some((p, e)) = emul else {
            // SAFETY: forwarding non-emulated format query to ICD.
            return unsafe { gpdifp(pd, format, img_type, tiling, usage, flags, out) };
        };
        let mut why: Option<&'static str> = None;
        let r = match ifp_check(p.usage, p.flags, img_type, tiling, usage, flags) {
            Ok(()) => {
                // SAFETY: querying ICD for the backing decoded image parameters.
                unsafe {
                    gpdifp(
                        pd,
                        e.decoded,
                        VK_IMAGE_TYPE_2D,
                        VK_IMAGE_TILING_OPTIMAL,
                        usage | VK_IMAGE_USAGE_STORAGE_BIT,
                        flags | DECODED_EXTRA_FLAGS,
                        out,
                    )
                }
            }
            Err(w) => {
                why = Some(w);
                VK_ERROR_FORMAT_NOT_SUPPORTED
            }
        };
        if !out.is_null() {
            if r == VK_SUCCESS {
                // SAFETY: `out` is writable.
                unsafe { (*out).sampleCounts = VK_SAMPLE_COUNT_1_BIT };
            } else {
                // SAFETY: `VkImageFormatProperties` is a plain C struct zero-initialisable with all zeros.
                let zeroed: VkImageFormatProperties = unsafe { std::mem::zeroed() };
                // SAFETY: zeroing `out` on error.
                unsafe { *out = zeroed };
            }
        }
        if r != VK_SUCCESS {
            log_trace!(
                "vkGetPhysicalDeviceImageFormatProperties({} VkFormat {format}, type {img_type}, \
                 tiling {tiling}, usage 0x{usage:x}, flags 0x{flags:x}) -> {}{}{}",
                e.family.name(),
                vkr(r),
                if why.is_some() { ": " } else { "" },
                why.unwrap_or("")
            );
        }
        r
    })
}

/// Answer `vkGetPhysicalDeviceImageFormatProperties2` for an emulated compressed format (`None`
/// when the format is not emulated on `pd`).
///
/// # Safety
/// `info` and `p` must be valid Vulkan pointers.
#[expect(
    clippy::too_many_lines,
    reason = "validates VkPhysicalDeviceImageFormatInfo2 pNext chain and queries backing format"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan parameter names for image-format property queries"
)]
pub(crate) unsafe fn gpdifp2(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    info: &VkPhysicalDeviceImageFormatInfo2,
    p: *mut VkImageFormatProperties2,
    f: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkPhysicalDeviceImageFormatInfo2,
        *mut VkImageFormatProperties2,
    ) -> VkResult,
) -> Option<VkResult> {
    let e = emulated_format(info.format)?;
    let ap = pd_get(inst, pd);
    if fam_state(&ap, e) != EmulState::Emulate {
        return None;
    }
    let mut why: Option<String> = None;
    let mut r = match ifp_check(
        ap.usage,
        ap.flags,
        info.type_,
        info.tiling,
        info.usage,
        info.flags,
    ) {
        Ok(()) => VK_SUCCESS,
        Err(w) => {
            why = Some(String::from(w));
            VK_ERROR_FORMAT_NOT_SUPPORTED
        }
    };

    let mut cur = info.pNext;
    while !cur.is_null() && r == VK_SUCCESS {
        // SAFETY: `cur` walks a valid Vulkan chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO => {
                // SAFETY: matched `VkPhysicalDeviceExternalImageFormatInfo`.
                if unsafe { (*cur.cast::<VkPhysicalDeviceExternalImageFormatInfo>()).handleType }
                    != 0
                {
                    why = Some(String::from(
                        "external memory is not emulated for compressed-format images",
                    ));
                    r = VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
            }
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO => {
                // SAFETY: matched `VkImageFormatListCreateInfo`.
                let fl = unsafe { &*cur.cast::<VkImageFormatListCreateInfo>() };
                if fl.viewFormatCount > 0 && !fl.pViewFormats.is_null() {
                    // SAFETY: `pViewFormats` has `viewFormatCount` entries.
                    let fmts = unsafe {
                        std::slice::from_raw_parts(
                            fl.pViewFormats,
                            usize_from_u32(fl.viewFormatCount),
                        )
                    };
                    for &vf in fmts {
                        if emulated_format(vf).is_none_or(|v| v.decode_class != e.decode_class) {
                            why = Some(String::from(
                                "a view format outside the image's decode class (block-texel \
                                 views and EAC UNORM/SNORM reinterpretation are not emulated)",
                            ));
                            r = VK_ERROR_FORMAT_NOT_SUPPORTED;
                        }
                    }
                }
            }
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {}
            other => {
                why = Some(format!(
                    "input structure sType {other} is not answered for an emulated compressed format"
                ));
                r = VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        cur = s.pNext.cast();
    }

    if r == VK_SUCCESS {
        let q = VkPhysicalDeviceImageFormatInfo2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            pNext: std::ptr::null(),
            format: e.decoded,
            type_: VK_IMAGE_TYPE_2D,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: info.usage | VK_IMAGE_USAGE_STORAGE_BIT,
            flags: info.flags | DECODED_EXTRA_FLAGS,
        };
        // SAFETY: querying ICD with backing decoded format parameters.
        r = unsafe { f(pd, &raw const q, p) };
        why = None;
    }

    if !p.is_null() {
        // SAFETY: `p` is non-null and writable.
        let p_ref = unsafe { &mut *p };
        if r == VK_SUCCESS {
            p_ref.imageFormatProperties.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
            // SAFETY: `p_ref.pNext` is a valid mutable chain.
            if let Some(ep) = unsafe {
                chain_find_mut::<VkExternalImageFormatProperties>(
                    p_ref.pNext,
                    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
                )
            } {
                // SAFETY: `VkExternalMemoryProperties` is a plain C struct zero-initialisable with all zeros.
                let zeroed: VkExternalMemoryProperties = unsafe { std::mem::zeroed() };
                // SAFETY: matched `VkExternalImageFormatProperties`.
                unsafe { (*ep).externalMemoryProperties = zeroed };
            }
        } else {
            // SAFETY: zeroing `imageFormatProperties` on error.
            p_ref.imageFormatProperties = unsafe { std::mem::zeroed() };
        }
    }
    if r != VK_SUCCESS {
        log_trace!(
            "vkGetPhysicalDeviceImageFormatProperties2({} VkFormat {}, type {}, tiling {}, usage \
             0x{:x}, flags 0x{:x}) -> {}{}{}",
            e.family.name(),
            info.format,
            info.type_,
            info.tiling,
            info.usage,
            info.flags,
            vkr(r),
            if why.is_some() { ": " } else { "" },
            why.as_deref().unwrap_or("")
        );
    }
    Some(r)
}

// ---- Device setup & lazy compute decoders ----

/// Caller-owned stack storage for rewritten `VkDeviceCreateInfo` feature structs.
pub(crate) struct AstcCiStorage {
    feats: VkPhysicalDeviceFeatures,
    f2: VkPhysicalDeviceFeatures2,
    chain: ChainStorage<2048>,
}

impl AstcCiStorage {
    /// Initialise zeroed stack storage.
    pub(crate) fn new() -> Self {
        Self {
            // SAFETY: plain C structs safe to zero-initialise.
            feats: unsafe { std::mem::zeroed() },
            // SAFETY: plain C structs safe to zero-initialise.
            f2: unsafe { std::mem::zeroed() },
            chain: ChainStorage::new(),
        }
    }
}

/// Decide compressed-format emulation for `vkCreateDevice` and rewrite enabled features into `st`.
/// Returns `(rewritten_ci, emulate_active, needs_maint2)`.
///
/// # Safety
/// `ci` must be valid and `st` must outlive the returned `VkDeviceCreateInfo`.
pub(crate) unsafe fn device_ci(
    inst: &InstanceState,
    pd: VkPhysicalDevice,
    api: u32,
    ci: &VkDeviceCreateInfo,
    st: &mut AstcCiStorage,
) -> Result<(VkDeviceCreateInfo, bool, bool), VkResult> {
    let mut out = *ci;
    let p = pd_get(inst, pd);
    let astc_on = p.state == EmulState::Emulate;
    let etc2_on = p.etc2_state == EmulState::Emulate;
    if !astc_on && !etc2_on {
        return Ok((out, false, false));
    }
    let maint2 = api < HAL_SYS_VK_API_VERSION_1_1;
    // SAFETY: `ci.pNext` is a valid Vulkan chain.
    let f2_ptr = unsafe {
        chain_find::<VkPhysicalDeviceFeatures2>(
            ci.pNext,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        )
    };
    if !ci.pEnabledFeatures.is_null() || f2_ptr.is_none() {
        if !ci.pEnabledFeatures.is_null() {
            // SAFETY: caller guarantees `pEnabledFeatures` is valid.
            st.feats = unsafe { *ci.pEnabledFeatures };
        }
        if (astc_on && st.feats.textureCompressionASTC_LDR != 0)
            || (etc2_on && st.feats.textureCompressionETC2 != 0)
        {
            log_trace!(
                "vkCreateDevice: textureCompressionASTC_LDR/ETC2 are emulated by the HAL; not \
                 passed to the ICD"
            );
        }
        if astc_on {
            st.feats.textureCompressionASTC_LDR = VK_FALSE;
        }
        if etc2_on {
            st.feats.textureCompressionETC2 = VK_FALSE;
        }
        st.feats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        out.pEnabledFeatures = &raw const st.feats;
        return Ok((out, true, maint2));
    }

    let f2_p = f2_ptr.expect("f2_ptr present");
    // SAFETY: matched `VkPhysicalDeviceFeatures2`.
    st.f2 = unsafe { *f2_p };
    if astc_on {
        st.f2.features.textureCompressionASTC_LDR = VK_FALSE;
    }
    if etc2_on {
        st.f2.features.textureCompressionETC2 = VK_FALSE;
    }
    st.f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    let f2_addr: *const c_void = (&raw const st.f2).cast();
    let mut f2_next: *const c_void = st.f2.pNext.cast_const();
    // SAFETY: `st.f2` and `st.chain` outlive `out`.
    let Some(new_next) = (unsafe {
        chain_replace(
            ci.pNext,
            f2_p.cast(),
            f2_addr,
            Some(&mut f2_next),
            &mut st.chain,
            "vkCreateDevice(compressed-format emulation features)",
        )
    }) else {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    };
    st.f2.pNext = f2_next.cast_mut();
    out.pNext = new_next;
    Ok((out, true, maint2))
}

struct AstcDevInner {
    init: i8, // 0 not tried, 1 ready, -1 failed
    texel_align: VkDeviceSize,
    lut_buf: VkBuffer,
    lut_mem: VkDeviceMemory,
    lut_view: [VkBufferView; ASTC_NUM_LUTS],
    part_view: [VkBufferView; ASTC_NUM_PARTITION_TABLES],
    dsl: VkDescriptorSetLayout,
    pl: VkPipelineLayout,
    sm: VkShaderModule,
    pipe: [VkPipeline; ASTC_NUM_PARTITION_TABLES],
    pipe_failed: [bool; ASTC_NUM_PARTITION_TABLES],
    pools: Vec<VkDescriptorPool>,
    // ETC2/EAC decoder state
    etc2_init: i8,
    etc2_dsl: VkDescriptorSetLayout,
    etc2_pl: VkPipelineLayout,
    etc2_sm: VkShaderModule,
    etc2_pipe: [VkPipeline; ETC2_NUM_VARIANTS],
    etc2_pipe_failed: [bool; ETC2_NUM_VARIANTS],
    etc2_pools: Vec<VkDescriptorPool>,
}

// SAFETY: Vulkan non-dispatchable handles inside `AstcDevInner` are only accessed under `AstcDevice::lock`.
unsafe impl Send for AstcDevInner {}

/// Per-device compressed-texture compute decoder state.
pub(crate) struct AstcDevice {
    lock: Mutex<AstcDevInner>,
}

/// Validate required ICD entry points and allocate per-device decoder state.
#[expect(
    clippy::too_many_lines,
    reason = "checks every required compute-decoder ICD entry point before allocating state"
)]
pub(crate) fn device_init(d: &DeviceState) -> Result<Arc<AstcDevice>, VkResult> {
    let missing: Option<&'static str> = if d.cs.CmdDispatch.is_none() {
        Some("vkCmdDispatch")
    } else if d.cs.DestroyImageView.is_none() {
        Some("vkDestroyImageView")
    } else if d.cs.CreateDescriptorSetLayout.is_none() {
        Some("vkCreateDescriptorSetLayout")
    } else if d.cs.DestroyDescriptorSetLayout.is_none() {
        Some("vkDestroyDescriptorSetLayout")
    } else if d.cs.CreatePipelineLayout.is_none() {
        Some("vkCreatePipelineLayout")
    } else if d.cs.DestroyPipelineLayout.is_none() {
        Some("vkDestroyPipelineLayout")
    } else if d.cs.CreateShaderModule.is_none() {
        Some("vkCreateShaderModule")
    } else if d.cs.DestroyShaderModule.is_none() {
        Some("vkDestroyShaderModule")
    } else if d.cs.CreateComputePipelines.is_none() {
        Some("vkCreateComputePipelines")
    } else if d.cs.DestroyPipeline.is_none() {
        Some("vkDestroyPipeline")
    } else if d.cs.DestroyBuffer.is_none() {
        Some("vkDestroyBuffer")
    } else if d.cs.GetBufferMemoryRequirements.is_none() {
        Some("vkGetBufferMemoryRequirements")
    } else if d.cs.BindBufferMemory.is_none() {
        Some("vkBindBufferMemory")
    } else if d.cs.MapMemory.is_none() {
        Some("vkMapMemory")
    } else if d.cs.UnmapMemory.is_none() {
        Some("vkUnmapMemory")
    } else if d.cs.CreateBufferView.is_none() {
        Some("vkCreateBufferView")
    } else if d.cs.DestroyBufferView.is_none() {
        Some("vkDestroyBufferView")
    } else if d.cs.CreateDescriptorPool.is_none() {
        Some("vkCreateDescriptorPool")
    } else if d.cs.DestroyDescriptorPool.is_none() {
        Some("vkDestroyDescriptorPool")
    } else if d.cs.AllocateDescriptorSets.is_none() {
        Some("vkAllocateDescriptorSets")
    } else if d.cs.FreeDescriptorSets.is_none() {
        Some("vkFreeDescriptorSets")
    } else if d.cs.UpdateDescriptorSets.is_none() {
        Some("vkUpdateDescriptorSets")
    } else if d.cs.BeginCommandBuffer.is_none() {
        Some("vkBeginCommandBuffer")
    } else if d.cs.CreateCommandPool.is_none() {
        Some("vkCreateCommandPool")
    } else if d.cs.CmdBindPipeline.is_none() {
        Some("vkCmdBindPipeline")
    } else if d.cs.CmdBindDescriptorSets.is_none() {
        Some("vkCmdBindDescriptorSets")
    } else if d.cs.CmdPushConstants.is_none() {
        Some("vkCmdPushConstants")
    } else if d.xl.CmdPipelineBarrier.is_none() {
        Some("vkCmdPipelineBarrier")
    } else if d.xl.CmdCopyBufferToImage.is_none() {
        Some("vkCmdCopyBufferToImage")
    } else if d.xl.CmdCopyImage.is_none() {
        Some("vkCmdCopyImage")
    } else if d.xl.CmdCopyImageToBuffer.is_none() {
        Some("vkCmdCopyImageToBuffer")
    } else if d.xl.GetImageMemoryRequirements.is_none() {
        Some("vkGetImageMemoryRequirements")
    } else {
        None
    };
    if let Some(m) = missing {
        log_err!(
            "vkCreateDevice: the ICD returned NULL for {m}, which the compressed-format emulation \
             needs -> VK_ERROR_INITIALIZATION_FAILED"
        );
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    }
    // SAFETY: plain C struct safe to zero-initialise.
    let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
    if let Some(gpdp) = d.inst.GetPhysicalDeviceProperties {
        // SAFETY: `d.physical_device` is valid.
        unsafe { gpdp(d.physical_device, &raw mut props) };
    }
    let texel_align = props.limits.minTexelBufferOffsetAlignment.max(1);
    Ok(Arc::new(AstcDevice {
        lock: Mutex::new(AstcDevInner {
            init: 0,
            texel_align,
            lut_buf: nd_null(),
            lut_mem: nd_null(),
            lut_view: [nd_null(); ASTC_NUM_LUTS],
            part_view: [nd_null(); ASTC_NUM_PARTITION_TABLES],
            dsl: nd_null(),
            pl: nd_null(),
            sm: nd_null(),
            pipe: [nd_null(); ASTC_NUM_PARTITION_TABLES],
            pipe_failed: [false; ASTC_NUM_PARTITION_TABLES],
            pools: Vec::new(),
            etc2_init: 0,
            etc2_dsl: nd_null(),
            etc2_pl: nd_null(),
            etc2_sm: nd_null(),
            etc2_pipe: [nd_null(); ETC2_NUM_VARIANTS],
            etc2_pipe_failed: [false; ETC2_NUM_VARIANTS],
            etc2_pools: Vec::new(),
        }),
    }))
}

fn find_mem_type(d: &DeviceState, bits: u32, want: VkMemoryPropertyFlags) -> Option<u32> {
    let count = d
        .mem_props
        .memoryTypeCount
        .min(u32::try_from(d.mem_props.memoryTypes.len()).unwrap_or(0));
    for i in 0..count {
        let bit = 1u32.checked_shl(i).unwrap_or(0);
        if (bits & bit) != 0
            && (d.mem_props.memoryTypes[usize_from_u32(i)].propertyFlags & want) == want
        {
            return Some(i);
        }
    }
    None
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential Vulkan LUT buffer/view/descriptor/pipeline setup with single-point error rollback"
)]
unsafe fn astc_decoder_init(d: &DeviceState, a: &mut AstcDevInner) -> VkResult {
    if a.init != 0 {
        return if a.init > 0 {
            VK_SUCCESS
        } else {
            VK_ERROR_INITIALIZATION_FAILED
        };
    }
    a.init = -1;
    let dev = d.handle;
    let mut all_luts: Vec<&AstcLut> = Vec::with_capacity(ASTC_NUM_LUTS + ASTC_NUM_PARTITION_TABLES);
    for lut in &ASTC_LUTS {
        all_luts.push(lut);
    }
    for lut in &ASTC_PARTITION_TABLES {
        all_luts.push(lut);
    }
    let sizes: Vec<u64> = all_luts
        .iter()
        .map(|l| u64_from_usize(l.data.len()))
        .collect();
    let Some((offsets, total_size)) = compute_lut_layout(&sizes, a.texel_align) else {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    };

    let bci = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        size: total_size,
        usage: VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: std::ptr::null(),
    };
    let mut step = "vkCreateBuffer(LUTs)";
    // SAFETY: `d.xl.CreateBuffer` was verified non-null in `device_init`.
    let mut r = unsafe {
        d.xl.CreateBuffer.expect("CreateBuffer")(
            dev,
            &raw const bci,
            std::ptr::null(),
            &raw mut a.lut_buf,
        )
    };
    let mut mr = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    let mut mem_type = 0u32;
    if r == VK_SUCCESS {
        // SAFETY: `d.cs.GetBufferMemoryRequirements` was verified non-null.
        unsafe {
            d.cs.GetBufferMemoryRequirements
                .expect("GetBufferMemoryRequirements")(dev, a.lut_buf, &raw mut mr);
        }
        step = "a HOST_VISIBLE|HOST_COHERENT memory type for the LUT buffer";
        match find_mem_type(
            d,
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) {
            Some(t) => mem_type = t,
            None => r = VK_ERROR_OUT_OF_DEVICE_MEMORY,
        }
    }
    if r == VK_SUCCESS {
        step = "vkAllocateMemory(LUTs)";
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: mr.size,
            memoryTypeIndex: mem_type,
        };
        // SAFETY: `d.AllocateMemory` was verified non-null.
        r = unsafe {
            d.AllocateMemory.expect("AllocateMemory")(
                dev,
                &raw const mai,
                std::ptr::null(),
                &raw mut a.lut_mem,
            )
        };
    }
    if r == VK_SUCCESS {
        step = "vkBindBufferMemory(LUTs)";
        // SAFETY: binding LUT buffer to its freshly allocated memory.
        r = unsafe {
            d.cs.BindBufferMemory.expect("BindBufferMemory")(dev, a.lut_buf, a.lut_mem, 0)
        };
    }
    let mut map: *mut c_void = std::ptr::null_mut();
    if r == VK_SUCCESS {
        step = "vkMapMemory(LUTs)";
        // SAFETY: mapping host-visible LUT memory.
        r = unsafe {
            d.cs.MapMemory.expect("MapMemory")(dev, a.lut_mem, 0, u64::MAX, 0, &raw mut map)
        };
    }
    if r == VK_SUCCESS {
        let base = map.cast::<u8>();
        for (i, lut) in all_luts.iter().enumerate() {
            let off = usize::try_from(offsets[i]).unwrap_or(0);
            // SAFETY: `off + lut.data.len() <= total_size <= mr.size` inside mapped buffer.
            let dst = unsafe { base.add(off) };
            // SAFETY: `dst` has `lut.data.len()` writable bytes and does not overlap static `lut.data`.
            unsafe {
                std::ptr::copy_nonoverlapping(lut.data.as_ptr(), dst, lut.data.len());
            }
        }
        // SAFETY: unmapping the LUT memory after upload.
        unsafe { d.cs.UnmapMemory.expect("UnmapMemory")(dev, a.lut_mem) };
        step = "vkCreateBufferView(LUTs)";
        for (i, lut) in all_luts.iter().enumerate() {
            if r != VK_SUCCESS {
                break;
            }
            let v = VkBufferViewCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                buffer: a.lut_buf,
                format: lut.format,
                offset: offsets[i],
                range: u64_from_usize(lut.data.len()),
            };
            let dst_view = if i < ASTC_NUM_LUTS {
                &raw mut a.lut_view[i]
            } else {
                &raw mut a.part_view[i - ASTC_NUM_LUTS]
            };
            // SAFETY: creating uniform texel buffer view over LUT slice.
            r = unsafe {
                d.cs.CreateBufferView.expect("CreateBufferView")(
                    dev,
                    &raw const v,
                    std::ptr::null(),
                    dst_view,
                )
            };
        }
    }
    if r == VK_SUCCESS {
        let mut bindings = [VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: std::ptr::null(),
        }; 8];
        for (i, b) in bindings.iter_mut().enumerate() {
            b.binding = u32::try_from(i).unwrap_or(0);
            b.descriptorType = match i {
                0 => VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                1 => VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                _ => VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            };
        }
        let dci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            bindingCount: 8,
            pBindings: bindings.as_ptr(),
        };
        step = "vkCreateDescriptorSetLayout";
        // SAFETY: creating ASTC decoder descriptor set layout.
        r = unsafe {
            d.cs.CreateDescriptorSetLayout
                .expect("CreateDescriptorSetLayout")(
                dev,
                &raw const dci,
                std::ptr::null(),
                &raw mut a.dsl,
            )
        };
    }
    if r == VK_SUCCESS {
        let pcr = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: ASTC_PUSH_SIZE,
        };
        let pci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &raw const a.dsl,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &raw const pcr,
        };
        step = "vkCreatePipelineLayout";
        // SAFETY: creating ASTC decoder pipeline layout.
        r = unsafe {
            d.cs.CreatePipelineLayout.expect("CreatePipelineLayout")(
                dev,
                &raw const pci,
                std::ptr::null(),
                &raw mut a.pl,
            )
        };
    }
    if r == VK_SUCCESS {
        let smi = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            codeSize: size_of_val(ASTC_SPV),
            pCode: ASTC_SPV.as_ptr(),
        };
        step = "vkCreateShaderModule(astc_decoder.glsl)";
        // SAFETY: `ASTC_SPV` is static validated SPIR-V.
        r = unsafe {
            d.cs.CreateShaderModule.expect("CreateShaderModule")(
                dev,
                &raw const smi,
                std::ptr::null(),
                &raw mut a.sm,
            )
        };
    }
    if r != VK_SUCCESS {
        log_err!(
            "ASTC emulation: decoder setup failed at {step} -> {}; ASTC uploads on device \
             {dev:p} stay undecoded",
            vkr(r)
        );
        return r;
    }
    log_trace!(
        "ASTC emulation: decoder ready on device {dev:p} (LUT buffer {total_size} B, texel \
         alignment {})",
        a.texel_align
    );
    a.init = 1;
    VK_SUCCESS
}

unsafe fn astc_decoder_pipeline(d: &DeviceState, a: &mut AstcDevInner, t: usize) -> VkPipeline {
    if !nd_is_null(a.pipe[t]) || a.pipe_failed[t] {
        return a.pipe[t];
    }
    let spec: [u32; 3] = [
        u32::from(ASTC_BLOCK_DIMS[t][0]),
        u32::from(ASTC_BLOCK_DIMS[t][1]),
        1,
    ];
    let me = [
        VkSpecializationMapEntry {
            constantID: 0,
            offset: 0,
            size: 4,
        },
        VkSpecializationMapEntry {
            constantID: 1,
            offset: 4,
            size: 4,
        },
        VkSpecializationMapEntry {
            constantID: 2,
            offset: 8,
            size: 4,
        },
    ];
    let si = VkSpecializationInfo {
        mapEntryCount: 3,
        pMapEntries: me.as_ptr(),
        dataSize: size_of_val(&spec),
        pData: spec.as_ptr().cast(),
    };
    let ci = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: a.sm,
            pName: c"main".as_ptr(),
            pSpecializationInfo: &raw const si,
        },
        layout: a.pl,
        basePipelineHandle: nd_null(),
        basePipelineIndex: -1,
    };
    // SAFETY: creating specialized ASTC decode compute pipeline.
    let r = unsafe {
        d.cs.CreateComputePipelines.expect("CreateComputePipelines")(
            d.handle,
            nd_null(),
            1,
            &raw const ci,
            std::ptr::null(),
            &raw mut a.pipe[t],
        )
    };
    if r != VK_SUCCESS {
        a.pipe[t] = nd_null();
        a.pipe_failed[t] = true;
        log_err!(
            "ASTC emulation: vkCreateComputePipelines(decoder {}x{}) -> {}; uploads of that block \
             size stay undecoded",
            ASTC_BLOCK_DIMS[t][0],
            ASTC_BLOCK_DIMS[t][1],
            vkr(r)
        );
    }
    a.pipe[t]
}

unsafe fn etc2_decoder_init(d: &DeviceState, a: &mut AstcDevInner) -> VkResult {
    if a.etc2_init != 0 {
        return if a.etc2_init > 0 {
            VK_SUCCESS
        } else {
            VK_ERROR_INITIALIZATION_FAILED
        };
    }
    a.etc2_init = -1;
    let dev = d.handle;
    let bindings = [
        VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: std::ptr::null(),
        },
        VkDescriptorSetLayoutBinding {
            binding: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: std::ptr::null(),
        },
    ];
    let dci = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        bindingCount: 2,
        pBindings: bindings.as_ptr(),
    };
    let mut step = "vkCreateDescriptorSetLayout";
    // SAFETY: creating ETC2 decoder descriptor set layout.
    let mut r = unsafe {
        d.cs.CreateDescriptorSetLayout
            .expect("CreateDescriptorSetLayout")(
            dev,
            &raw const dci,
            std::ptr::null(),
            &raw mut a.etc2_dsl,
        )
    };
    if r == VK_SUCCESS {
        let pcr = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: ETC2_PUSH_SIZE,
        };
        let pci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &raw const a.etc2_dsl,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &raw const pcr,
        };
        step = "vkCreatePipelineLayout";
        // SAFETY: creating ETC2 decoder pipeline layout.
        r = unsafe {
            d.cs.CreatePipelineLayout.expect("CreatePipelineLayout")(
                dev,
                &raw const pci,
                std::ptr::null(),
                &raw mut a.etc2_pl,
            )
        };
    }
    if r == VK_SUCCESS {
        let smi = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            codeSize: size_of_val(ETC2_SPV),
            pCode: ETC2_SPV.as_ptr(),
        };
        step = "vkCreateShaderModule(etc2_decoder.comp)";
        // SAFETY: `ETC2_SPV` is static validated SPIR-V.
        r = unsafe {
            d.cs.CreateShaderModule.expect("CreateShaderModule")(
                dev,
                &raw const smi,
                std::ptr::null(),
                &raw mut a.etc2_sm,
            )
        };
    }
    if r != VK_SUCCESS {
        log_err!(
            "ETC2/EAC emulation: decoder setup failed at {step} -> {}; ETC2/EAC uploads on device \
             {dev:p} stay undecoded",
            vkr(r)
        );
        return r;
    }
    log_trace!("ETC2/EAC emulation: decoder ready on device {dev:p}");
    a.etc2_init = 1;
    VK_SUCCESS
}

unsafe fn etc2_decoder_pipeline(d: &DeviceState, a: &mut AstcDevInner, v: usize) -> VkPipeline {
    if !nd_is_null(a.etc2_pipe[v]) || a.etc2_pipe_failed[v] {
        return a.etc2_pipe[v];
    }
    let spec: [u32; 2] = ETC2_SPECS[v];
    let me = [
        VkSpecializationMapEntry {
            constantID: 0,
            offset: 0,
            size: 4,
        },
        VkSpecializationMapEntry {
            constantID: 1,
            offset: 4,
            size: 4,
        },
    ];
    let si = VkSpecializationInfo {
        mapEntryCount: 2,
        pMapEntries: me.as_ptr(),
        dataSize: size_of_val(&spec),
        pData: spec.as_ptr().cast(),
    };
    let ci = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: a.etc2_sm,
            pName: c"main".as_ptr(),
            pSpecializationInfo: &raw const si,
        },
        layout: a.etc2_pl,
        basePipelineHandle: nd_null(),
        basePipelineIndex: -1,
    };
    // SAFETY: creating specialized ETC2 decode compute pipeline.
    let r = unsafe {
        d.cs.CreateComputePipelines.expect("CreateComputePipelines")(
            d.handle,
            nd_null(),
            1,
            &raw const ci,
            std::ptr::null(),
            &raw mut a.etc2_pipe[v],
        )
    };
    if r != VK_SUCCESS {
        a.etc2_pipe[v] = nd_null();
        a.etc2_pipe_failed[v] = true;
        log_err!(
            "ETC2/EAC emulation: vkCreateComputePipelines(decoder {}) -> {}; uploads of that \
             format stay undecoded",
            ETC2_VARIANT_NAMES[v],
            vkr(r)
        );
    }
    a.etc2_pipe[v]
}

unsafe fn set_alloc(
    d: &DeviceState,
    a: &mut AstcDevInner,
    fam: CompressionFamily,
) -> Result<(VkDescriptorSet, VkDescriptorPool), VkResult> {
    const SETS: u32 = 64;
    let (pools, dsl) = match fam {
        CompressionFamily::Astc => (&mut a.pools, a.dsl),
        CompressionFamily::Etc2 => (&mut a.etc2_pools, a.etc2_dsl),
    };
    let alloc_fn = d.cs.AllocateDescriptorSets.expect("AllocateDescriptorSets");
    let mut set: VkDescriptorSet = nd_null();
    for &pool in pools.iter().rev() {
        let ai = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            descriptorPool: pool,
            descriptorSetCount: 1,
            pSetLayouts: &raw const dsl,
        };
        // SAFETY: allocating one descriptor set from our pool.
        let r = unsafe { alloc_fn(d.handle, &raw const ai, &raw mut set) };
        if r == VK_SUCCESS {
            return Ok((set, pool));
        }
        if r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL {
            return Err(r);
        }
    }
    let sz = [
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: SETS,
        },
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount: SETS,
        },
        VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            descriptorCount: 6 * SETS,
        },
    ];
    let pci = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        maxSets: SETS,
        poolSizeCount: if fam == CompressionFamily::Astc { 3 } else { 2 },
        pPoolSizes: sz.as_ptr(),
    };
    let mut pool: VkDescriptorPool = nd_null();
    // SAFETY: creating a new descriptor pool.
    let r = unsafe {
        d.cs.CreateDescriptorPool.expect("CreateDescriptorPool")(
            d.handle,
            &raw const pci,
            std::ptr::null(),
            &raw mut pool,
        )
    };
    if r != VK_SUCCESS {
        return Err(r);
    }
    pools.push(pool);
    let ai = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: std::ptr::null(),
        descriptorPool: pool,
        descriptorSetCount: 1,
        pSetLayouts: &raw const dsl,
    };
    // SAFETY: allocating one descriptor set from the new pool.
    let r = unsafe { alloc_fn(d.handle, &raw const ai, &raw mut set) };
    if r != VK_SUCCESS {
        return Err(r);
    }
    Ok((set, pool))
}

// ---- Emulated image registry ----

#[derive(Clone, Copy)]
struct AstcSlot {
    mip: u32,
    base: u32,
    count: u32,
    src: VkImageView,
    dst: VkImageView,
    set: VkDescriptorSet,
    pool: VkDescriptorPool,
}

// SAFETY: Vulkan handles are opaque tokens guarded by `AstcDevice::lock`.
unsafe impl Send for AstcSlot {}

struct AstcImage {
    dev: Arc<DeviceState>,
    image: VkImage,
    format: VkFormat,
    e: EmulatedFormat,
    extent: VkExtent3D,
    mips: u32,
    layers: u32,
    usage: VkImageUsageFlags,
    block: [VkImage; MAX_MIPS],
    off: [VkDeviceSize; 1 + MAX_MIPS],
    size: [VkDeviceSize; 1 + MAX_MIPS],
    req: VkMemoryRequirements,
    slots: Mutex<Vec<AstcSlot>>,
}

// SAFETY: opaque Vulkan handles with mutable `slots` behind `Mutex`.
unsafe impl Send for AstcImage {}
// SAFETY: see above.
unsafe impl Sync for AstcImage {}

static ASTC_IMAGES: LazyLock<RwLock<HashMap<u64, Arc<AstcImage>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static ASTC_IMAGE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Fast check: true when no emulated compressed images exist in the process.
#[inline]
pub(crate) fn no_astc() -> bool {
    ASTC_IMAGE_COUNT.load(Ordering::Acquire) == 0
}

fn lookup_astc(image: VkImage) -> Option<Arc<AstcImage>> {
    if nd_is_null(image) || no_astc() {
        return None;
    }
    ASTC_IMAGES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&nd_to_u64(image))
        .cloned()
}

struct AstcCis {
    rgba: VkImageCreateInfo,
    list_fmts: [VkFormat; 3],
    list_count: u32,
    e: EmulatedFormat,
    block: [VkImageCreateInfo; MAX_MIPS],
    mips: u32,
}

#[expect(
    clippy::too_many_lines,
    reason = "validates emulated compressed image parameters and constructs decoded + per-mip block create infos"
)]
unsafe fn build_cis(
    p: &AstcPdState,
    ci: &VkImageCreateInfo,
    who: &str,
) -> Result<AstcCis, VkResult> {
    let e = emulated_format(ci.format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
    let mut why: Option<String> = match ifp_check(
        p.usage,
        p.flags,
        ci.imageType,
        ci.tiling,
        ci.usage,
        ci.flags,
    ) {
        Ok(()) => {
            if ci.samples != VK_SAMPLE_COUNT_1_BIT {
                Some(String::from("multisampled"))
            } else if ci.mipLevels == 0 || usize_from_u32(ci.mipLevels) > MAX_MIPS {
                Some(String::from("mip level count out of range"))
            } else if ci.extent.depth != 1 {
                Some(String::from("depth != 1"))
            } else {
                None
            }
        }
        Err(w) => Some(String::from(w)),
    };

    let mut has_list = false;
    let mut plain = false;
    let mut twin = false;
    let mut cur = ci.pNext;
    while !cur.is_null() && why.is_none() {
        // SAFETY: `cur` walks a valid Vulkan chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO => {
                // SAFETY: matched `VkImageFormatListCreateInfo`.
                let fl = unsafe { &*cur.cast::<VkImageFormatListCreateInfo>() };
                if fl.viewFormatCount > 0 && !fl.pViewFormats.is_null() {
                    // SAFETY: `pViewFormats` has `viewFormatCount` entries.
                    let fmts = unsafe {
                        std::slice::from_raw_parts(
                            fl.pViewFormats,
                            usize_from_u32(fl.viewFormatCount),
                        )
                    };
                    for &vf in fmts {
                        match emulated_format(vf) {
                            Some(ve) if ve.decode_class == e.decode_class => {
                                plain |= !ve.is_twin;
                                twin |= ve.is_twin;
                            }
                            _ => {
                                why = Some(format!(
                                    "view format {vf} in VkImageFormatListCreateInfo (block-texel \
                                     views and EAC UNORM/SNORM reinterpretation are not emulated)"
                                ));
                                break;
                            }
                        }
                    }
                    has_list = true;
                }
            }
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO => {
                // SAFETY: matched `VkExternalMemoryImageCreateInfo`.
                if unsafe { (*cur.cast::<VkExternalMemoryImageCreateInfo>()).handleTypes } != 0 {
                    why = Some(String::from("external memory handle types"));
                }
            }
            VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                // SAFETY: matched `VkExternalFormatANDROID`.
                if unsafe { (*cur.cast::<VkExternalFormatANDROID>()).externalFormat } != 0 {
                    why = Some(String::from("an Android external format"));
                }
            }
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO
            | VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_IMAGE_CREATE_INFO_NV => {}
            other => {
                why = Some(format!("pNext structure sType {other}"));
            }
        }
        cur = s.pNext.cast();
    }

    if let Some(w) = why {
        log_err!(
            "{who}: VkFormat {} ({} {}x{} blocks) {}x{}, {} mip(s), {} layer(s), type {}, tiling \
             {}, samples {}, usage 0x{:x}, flags 0x{:x}: not emulated: {w} {} -> \
             VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.format,
            e.family.name(),
            e.bw,
            e.bh,
            ci.extent.width,
            ci.extent.height,
            ci.mipLevels,
            ci.arrayLayers,
            ci.imageType,
            ci.tiling,
            ci.samples,
            ci.usage,
            ci.flags,
            e.family.gap_tag()
        );
        return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }

    let mut rgba = *ci;
    rgba.pNext = std::ptr::null();
    rgba.format = e.decoded;
    rgba.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    rgba.flags |= DECODED_EXTRA_FLAGS;

    let mut list_fmts = [VK_FORMAT_UNDEFINED; 3];
    let mut list_count = 0u32;
    if has_list && let Some((plain_dec, twin_dec)) = decoded_pair(ci.format) {
        if plain {
            list_fmts[usize_from_u32(list_count)] = plain_dec;
            list_count += 1;
        }
        if twin {
            list_fmts[usize_from_u32(list_count)] = twin_dec;
            list_count += 1;
        }
        list_fmts[usize_from_u32(list_count)] = e.store;
        list_count += 1;
    }

    // SAFETY: plain C struct safe to zero-initialise before filling `0..mips`.
    let mut block: [VkImageCreateInfo; MAX_MIPS] = unsafe { std::mem::zeroed() };
    for m in 0..ci.mipLevels {
        block[usize_from_u32(m)] = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: ci.flags & SPARSE_FLAGS,
            imageType: VK_IMAGE_TYPE_2D,
            format: e.block,
            extent: VkExtent3D {
                width: div_up(mip_dim(ci.extent.width, m), u32::from(e.bw)),
                height: div_up(mip_dim(ci.extent.height, m), u32::from(e.bh)),
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: ci.arrayLayers,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: BLOCK_USAGE,
            sharingMode: ci.sharingMode,
            queueFamilyIndexCount: ci.queueFamilyIndexCount,
            pQueueFamilyIndices: ci.pQueueFamilyIndices,
            initialLayout: ci.initialLayout,
        };
    }

    Ok(AstcCis {
        rgba,
        list_fmts,
        list_count,
        e,
        block,
        mips: ci.mipLevels,
    })
}

fn icd_lacks(d: &DeviceState, format: VkFormat) -> Option<EmulatedFormat> {
    let e = emulated_format(format)?;
    (fam_state(&d.astc_pd, e) != EmulState::Native).then_some(e)
}

fn emulating(d: &DeviceState, e: EmulatedFormat) -> bool {
    d.astc.is_some() && fam_state(&d.astc_pd, e) == EmulState::Emulate
}

fn unavailable_why(d: &DeviceState, e: EmulatedFormat) -> &str {
    let w = match e.family {
        CompressionFamily::Astc => d.astc_pd.why.as_str(),
        CompressionFamily::Etc2 => d.astc_pd.etc2_why.as_str(),
    };
    if w.is_empty() { "not set up" } else { w }
}

unsafe fn destroy_parts(
    d: &DeviceState,
    ai: &AstcImage,
    alloc: *const VkAllocationCallbacks,
    destroy_app_image: bool,
) {
    let slots = std::mem::take(
        &mut *ai
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    if !slots.is_empty() {
        let _guard = d.astc.as_ref().map(|a| {
            a.lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        for s in slots {
            if !nd_is_null(s.set)
                && let Some(free_ds) = d.cs.FreeDescriptorSets
            {
                // SAFETY: freeing decoder descriptor set under `AstcDevice::lock`.
                let _: VkResult = unsafe { free_ds(d.handle, s.pool, 1, &raw const s.set) };
            }
            if !nd_is_null(s.src)
                && let Some(div) = d.cs.DestroyImageView
            {
                // SAFETY: destroying internal block image view.
                unsafe { div(d.handle, s.src, std::ptr::null()) };
            }
            if !nd_is_null(s.dst)
                && let Some(div) = d.cs.DestroyImageView
            {
                // SAFETY: destroying internal storage image view.
                unsafe { div(d.handle, s.dst, std::ptr::null()) };
            }
        }
    }
    if let Some(destroy_img) = d.DestroyImage {
        for &blk in &ai.block {
            if !nd_is_null(blk) {
                // SAFETY: destroying per-mip block image.
                unsafe { destroy_img(d.handle, blk, std::ptr::null()) };
            }
        }
        if destroy_app_image && !nd_is_null(ai.image) {
            // SAFETY: destroying decoded app image with caller's `alloc`.
            unsafe { destroy_img(d.handle, ai.image, alloc) };
        }
    }
}

/// Intercept `vkCreateImage` for emulated compressed formats (`None` if ICD handles format).
///
/// # Safety
/// `ci`, `alloc`, and `p_image` must be valid Vulkan pointers.
#[expect(
    clippy::too_many_lines,
    reason = "creates decoded and per-mip block images, combines memory requirements, and rolls back on error"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan handle and counter names"
)]
pub(crate) unsafe fn create_image(
    d: &Arc<DeviceState>,
    ci: &VkImageCreateInfo,
    alloc: *const VkAllocationCallbacks,
    p_image: *mut VkImage,
) -> Option<VkResult> {
    const WHO: &str = "vkCreateImage(compressed-format emulation)";
    let e = icd_lacks(d, ci.format)?;
    if !emulating(d, e) {
        log_err!(
            "{WHO}: VkFormat {} is {}, which the ICD does not support, and this device has no {} \
             emulation ({}) {} -> VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.format,
            e.family.name(),
            e.family.name(),
            unavailable_why(d, e),
            e.family.gap_tag()
        );
        return Some(VK_ERROR_FORMAT_NOT_SUPPORTED);
    }
    // SAFETY: `ci` is valid.
    let c = match unsafe { build_cis(&d.astc_pd, ci, WHO) } {
        Ok(c) => c,
        Err(r) => return Some(r),
    };
    let (Some(create_img), Some(get_reqs)) = (d.CreateImage, d.xl.GetImageMemoryRequirements)
    else {
        return Some(VK_ERROR_INITIALIZATION_FAILED);
    };

    let dev = d.handle;
    let mut app_img: VkImage = nd_null();
    let mut blocks = [nd_null::<VkImage>(); MAX_MIPS];
    let mut step = "vkCreateImage(decoded image)";

    let list_info = VkImageFormatListCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        pNext: std::ptr::null(),
        viewFormatCount: c.list_count,
        pViewFormats: c.list_fmts.as_ptr(),
    };
    let mut rgba_ci = c.rgba;
    if c.list_count > 0 {
        rgba_ci.pNext = (&raw const list_info).cast();
    }
    // SAFETY: `rgba_ci` and `list_info` stay live across `create_img`.
    let mut r = unsafe { create_img(dev, &raw const rgba_ci, alloc, &raw mut app_img) };
    for (m, blk_slot) in blocks.iter_mut().take(usize_from_u32(c.mips)).enumerate() {
        if r != VK_SUCCESS {
            break;
        }
        step = "vkCreateImage(block image)";
        // SAFETY: `c.block[m]` is valid.
        r = unsafe {
            create_img(
                dev,
                &raw const c.block[m],
                std::ptr::null(),
                &raw mut *blk_slot,
            )
        };
    }

    let mut parts: Vec<VkMemoryRequirements> = Vec::with_capacity(1 + usize_from_u32(c.mips));
    let mut off_arr = [0u64; 1 + MAX_MIPS];
    let mut size_arr = [0u64; 1 + MAX_MIPS];
    let mut combined_req = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };

    if r == VK_SUCCESS {
        let mut mr = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        // SAFETY: querying decoded image memory requirements.
        unsafe { get_reqs(dev, app_img, &raw mut mr) };
        parts.push(mr);
        for &blk in blocks.iter().take(usize_from_u32(c.mips)) {
            // SAFETY: querying block image memory requirements.
            unsafe { get_reqs(dev, blk, &raw mut mr) };
            parts.push(mr);
        }

        if let Some(req2) = d.xl.GetImageMemoryRequirements2
            && d.api_version >= HAL_SYS_VK_API_VERSION_1_1
        {
            for i in 0..=usize_from_u32(c.mips) {
                if r != VK_SUCCESS {
                    break;
                }
                let mut dr = VkMemoryDedicatedRequirements {
                    sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
                    pNext: std::ptr::null_mut(),
                    prefersDedicatedAllocation: 0,
                    requiresDedicatedAllocation: 0,
                };
                let mut m2 = VkMemoryRequirements2 {
                    sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                    pNext: (&raw mut dr).cast(),
                    memoryRequirements: VkMemoryRequirements {
                        size: 0,
                        alignment: 0,
                        memoryTypeBits: 0,
                    },
                };
                let q = VkImageMemoryRequirementsInfo2 {
                    sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
                    pNext: std::ptr::null(),
                    image: if i == 0 { app_img } else { blocks[i - 1] },
                };
                // SAFETY: querying dedicated requirements for each part.
                unsafe { req2(dev, &raw const q, &raw mut m2) };
                if dr.requiresDedicatedAllocation != 0 {
                    step = "memory requirements (the ICD requires a dedicated allocation for a \
                            part; the parts share one)";
                    r = VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
            }
        }

        let sparse = (ci.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
        for (i, p) in parts.iter().enumerate() {
            size_arr[i] = p.size;
        }
        if r == VK_SUCCESS {
            if let Some((offsets, req)) = combine_memory_requirements(&parts, sparse) {
                for (i, &o) in offsets.iter().enumerate() {
                    off_arr[i] = o;
                }
                combined_req = req;
            } else {
                step = "memory requirements (no memory type fits the decoded image and the \
                        block images)";
                r = VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
    }

    let ai = Arc::new(AstcImage {
        dev: Arc::clone(d),
        image: app_img,
        format: ci.format,
        e: c.e,
        extent: ci.extent,
        mips: c.mips,
        layers: ci.arrayLayers,
        usage: ci.usage,
        block: blocks,
        off: off_arr,
        size: size_arr,
        req: combined_req,
        slots: Mutex::new(Vec::new()),
    });

    if r != VK_SUCCESS {
        log_err!(
            "{WHO}: VkFormat {} {}x{}: {step} -> {} {}",
            ci.format,
            ci.extent.width,
            ci.extent.height,
            vkr(r),
            c.e.family.gap_tag()
        );
        // SAFETY: cleaning up partially created ICD images on error.
        unsafe { destroy_parts(d, &ai, alloc, true) };
        return Some(r);
    }

    ASTC_IMAGES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(nd_to_u64(app_img), Arc::clone(&ai));
    ASTC_IMAGE_COUNT.fetch_add(1, Ordering::Release);

    log_trace!(
        "{WHO}: VkImage 0x{:x} (VkFormat {}) = VkFormat {} {}x{}, {} mip(s), {} layer(s) + {} \
         block image(s); memory {} B (decoded image {} B), alignment {}, types 0x{:x}",
        nd_to_u64(app_img),
        ci.format,
        c.e.decoded,
        ci.extent.width,
        ci.extent.height,
        ai.mips,
        ai.layers,
        ai.mips,
        ai.req.size,
        parts[0].size,
        ai.req.alignment,
        ai.req.memoryTypeBits
    );
    // SAFETY: caller guarantees `p_image` is writable.
    unsafe { *p_image = app_img };
    Some(VK_SUCCESS)
}

/// Intercept `vkDestroyImage` if `image` is an emulated compressed image (`true` if handled).
///
/// # Safety
/// `alloc` must be null or valid for the call duration.
pub(crate) unsafe fn destroy_image(
    d: &DeviceState,
    image: VkImage,
    alloc: *const VkAllocationCallbacks,
) -> bool {
    if nd_is_null(image) || no_astc() {
        return false;
    }
    let removed = ASTC_IMAGES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&nd_to_u64(image));
    let Some(ai) = removed else {
        return false;
    };
    ASTC_IMAGE_COUNT.fetch_sub(1, Ordering::Release);
    // SAFETY: destroying all internal views, block images, and decoded image.
    unsafe { destroy_parts(d, &ai, alloc, true) };
    true
}

fn fill_reqs(req: &VkMemoryRequirements, out: &mut VkMemoryRequirements2) {
    out.memoryRequirements = *req;
    // SAFETY: `out.pNext` is a valid mutable Vulkan chain.
    if let Some(dr) = unsafe {
        chain_find_mut::<VkMemoryDedicatedRequirements>(
            out.pNext,
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        )
    } {
        // SAFETY: matched `VkMemoryDedicatedRequirements` by `sType`.
        let dr_ref = unsafe { &mut *dr };
        dr_ref.prefersDedicatedAllocation = VK_FALSE;
        dr_ref.requiresDedicatedAllocation = VK_FALSE;
    }
}

/// Answer `vkGetImageMemoryRequirements[2]` for an emulated compressed image.
pub(crate) fn image_requirements(image: VkImage, out: &mut VkMemoryRequirements2) -> bool {
    let Some(ai) = lookup_astc(image) else {
        return false;
    };
    fill_reqs(&ai.req, out);
    true
}

/// True if `ci` names a compressed format the ICD lacks natively (logged at trace level).
pub(crate) fn ci_refused(d: &DeviceState, ci: &VkImageCreateInfo, who: &str) -> bool {
    let Some(e) = icd_lacks(d, ci.format) else {
        return false;
    };
    log_trace!(
        "{who}: {} create info (VkFormat {}) answered by the HAL, not the ICD",
        e.family.name(),
        ci.format
    );
    true
}

/// Answer `vkGetDeviceImageMemoryRequirements[KHR]` for an emulated compressed format.
///
/// # Safety
/// `ci` and `out` must be valid Vulkan pointers.
#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan parameter names for memory-requirement queries"
)]
pub(crate) unsafe fn ci_requirements(
    d: &DeviceState,
    ci: &VkImageCreateInfo,
    out: &mut VkMemoryRequirements2,
    khr: bool,
) -> bool {
    const WHO: &str = "vkGetDeviceImageMemoryRequirements(compressed-format emulation)";
    let Some(e) = icd_lacks(d, ci.format) else {
        return false;
    };
    out.memoryRequirements = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memoryTypeBits: 0,
    };
    if !emulating(d, e) {
        log_err!(
            "{WHO}: VkFormat {} is {}, which the ICD does not support, and this device has no {} \
             emulation ({}) {}; zero requirements returned",
            ci.format,
            e.family.name(),
            e.family.name(),
            unavailable_why(d, e),
            e.family.gap_tag()
        );
        return true;
    }
    // SAFETY: `ci` is valid.
    let Ok(c) = (unsafe { build_cis(&d.astc_pd, ci, WHO) }) else {
        return true;
    };
    let f = if khr {
        d.xl.GetDeviceImageMemoryRequirementsKHR
    } else {
        d.xl.GetDeviceImageMemoryRequirements
    };
    let Some(get_fn) = f else {
        return true;
    };
    let list_info = VkImageFormatListCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        pNext: std::ptr::null(),
        viewFormatCount: c.list_count,
        pViewFormats: c.list_fmts.as_ptr(),
    };
    let mut rgba_ci = c.rgba;
    if c.list_count > 0 {
        rgba_ci.pNext = (&raw const list_info).cast();
    }
    let mut parts: Vec<VkMemoryRequirements> = Vec::with_capacity(1 + usize_from_u32(c.mips));
    for i in 0..=usize_from_u32(c.mips) {
        let q = VkDeviceImageMemoryRequirements {
            sType: VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
            pNext: std::ptr::null(),
            pCreateInfo: if i == 0 {
                &raw const rgba_ci
            } else {
                &raw const c.block[i - 1]
            },
            planeAspect: 0,
        };
        let mut m2 = VkMemoryRequirements2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            pNext: std::ptr::null_mut(),
            memoryRequirements: VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memoryTypeBits: 0,
            },
        };
        // SAFETY: querying device image memory requirements for each part.
        unsafe { get_fn(d.handle, &raw const q, &raw mut m2) };
        parts.push(m2.memoryRequirements);
    }
    let sparse = (ci.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
    match combine_memory_requirements(&parts, sparse) {
        Some((_, req)) => fill_reqs(&req, out),
        None => {
            log_err!(
                "{WHO}: VkFormat {}: no memory type fits the decoded image and the block images {}",
                ci.format,
                e.family.gap_tag()
            );
        }
    }
    true
}

/// Bind an emulated compressed image and all its per-mip block images (`None` if not emulated).
pub(crate) fn bind1(
    d: &DeviceState,
    image: VkImage,
    mem: VkDeviceMemory,
    offset: VkDeviceSize,
) -> Option<VkResult> {
    let ai = lookup_astc(image)?;
    let bind_fn = d.xl.BindImageMemory?;
    // SAFETY: binding decoded app image at `offset + ai.off[0]`.
    let mut r = unsafe { bind_fn(d.handle, image, mem, offset + ai.off[0]) };
    for m in 0..usize_from_u32(ai.mips) {
        if r != VK_SUCCESS {
            break;
        }
        // SAFETY: binding block image `m` at `offset + ai.off[1 + m]`.
        r = unsafe { bind_fn(d.handle, ai.block[m], mem, offset + ai.off[1 + m]) };
    }
    if r != VK_SUCCESS {
        log_err!(
            "vkBindImageMemory: emulated compressed image 0x{:x} (+{} block images) at memory \
             0x{:x} offset {offset} -> {}",
            nd_to_u64(image),
            ai.mips,
            nd_to_u64(mem),
            vkr(r)
        );
    }
    Some(r)
}

/// Expand `vkBindImageMemory2` binds to include every emulated image's block images (`None` when
/// no emulated image appears).
pub(crate) fn expand_binds(infos: &[VkBindImageMemoryInfo]) -> Option<Vec<VkBindImageMemoryInfo>> {
    if no_astc() {
        return None;
    }
    let mut extra = 0usize;
    for info in infos {
        if let Some(ai) = lookup_astc(info.image) {
            extra += usize_from_u32(ai.mips);
        }
    }
    if extra == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(infos.len() + extra);
    for info in infos {
        out.push(*info);
        if let Some(ai) = lookup_astc(info.image) {
            for m in 0..usize_from_u32(ai.mips) {
                out.push(VkBindImageMemoryInfo {
                    sType: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                    pNext: std::ptr::null(),
                    image: ai.block[m],
                    memory: info.memory,
                    memoryOffset: info.memoryOffset + ai.off[1 + m],
                });
            }
        }
    }
    Some(out)
}

/// Intercept `vkCreateImageView` for emulated compressed images (`None` when not emulated).
///
/// # Safety
/// `ci`, `alloc`, and `view` must be valid Vulkan pointers.
pub(crate) unsafe fn create_image_view(
    d: &DeviceState,
    device: VkDevice,
    ci: &VkImageViewCreateInfo,
    alloc: *const VkAllocationCallbacks,
    view: *mut VkImageView,
) -> Option<VkResult> {
    let ai = lookup_astc(ci.image)?;
    let Some(ve) = emulated_format(ci.format).filter(|v| v.decode_class == ai.e.decode_class)
    else {
        log_err!(
            "vkCreateImageView: view format {} of {} image 0x{:x} (VkFormat {}): only formats of \
             the image's own decode class are emulated (block-texel views and EAC UNORM/SNORM \
             reinterpretation are not) {} -> VK_ERROR_FORMAT_NOT_SUPPORTED",
            ci.format,
            ai.e.family.name(),
            nd_to_u64(ci.image),
            ai.format,
            ai.e.family.gap_tag()
        );
        return Some(VK_ERROR_FORMAT_NOT_SUPPORTED);
    };
    let create_view = d.xl.CreateImageView?;
    let mut t = *ci;
    t.format = ve.decoded;
    let mut has_usage = false;
    let mut decode_mode: *const c_void = std::ptr::null();
    let mut cur = ci.pNext;
    while !cur.is_null() {
        // SAFETY: `cur` walks a valid Vulkan chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        if s.sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO {
            has_usage = true;
        }
        if s.sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT {
            decode_mode = cur;
        }
        cur = s.pNext.cast();
    }
    let mut u = VkImageViewUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        pNext: std::ptr::null(),
        usage: ai.usage,
    };
    let mut storage = ChainStorage::<1024>::new();
    if !decode_mode.is_null() || !has_usage {
        let add_head: *const c_void = if has_usage {
            std::ptr::null()
        } else {
            (&raw const u).cast()
        };
        let tail_next = if has_usage { None } else { Some(&mut u.pNext) };
        // SAFETY: `u` and `storage` outlive `create_view`.
        let Some(new_next) = (unsafe {
            chain_replace(
                ci.pNext,
                decode_mode,
                add_head,
                tail_next,
                &mut storage,
                "vkCreateImageView(compressed-format emulation)",
            )
        }) else {
            return Some(VK_ERROR_FORMAT_NOT_SUPPORTED);
        };
        t.pNext = new_next;
    }
    // SAFETY: `t`, `u`, and `storage` stay live across `create_view`.
    Some(unsafe { create_view(device, &raw const t, alloc, view) })
}

/// Result of checking a `VkMemoryAllocateInfo` for a dedicated emulated compressed image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocRewrite {
    Unchanged,
    Rewritten,
    Error,
}

/// Remove a dedicated-allocation struct naming an emulated compressed image (its memory also
/// backs the per-mip block images).
///
/// # Safety
/// `ai` must be valid; `storage` must outlive `out`.
pub(crate) unsafe fn rewrite_alloc_info<const N: usize>(
    ai: &VkMemoryAllocateInfo,
    out: &mut VkMemoryAllocateInfo,
    storage: &mut ChainStorage<N>,
) -> AllocRewrite {
    if no_astc() {
        return AllocRewrite::Unchanged;
    }
    let mut ded: *const c_void = std::ptr::null();
    let mut image: VkImage = nd_null();
    let mut cur = ai.pNext;
    while !cur.is_null() && ded.is_null() {
        // SAFETY: `cur` walks a valid Vulkan chain.
        let s = unsafe { &*cur.cast::<VkBaseInStructure>() };
        match s.sType {
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO => {
                // SAFETY: matched `VkMemoryDedicatedAllocateInfo`.
                image = unsafe { (*cur.cast::<VkMemoryDedicatedAllocateInfo>()).image };
            }
            VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_MEMORY_ALLOCATE_INFO_NV => {
                // SAFETY: matched `VkDedicatedAllocationMemoryAllocateInfoNV`.
                image = unsafe { (*cur.cast::<VkDedicatedAllocationMemoryAllocateInfoNV>()).image };
            }
            _ => {
                cur = s.pNext.cast();
                continue;
            }
        }
        if lookup_astc(image).is_some() {
            ded = cur;
        }
        cur = s.pNext.cast();
    }
    if ded.is_null() {
        return AllocRewrite::Unchanged;
    }
    *out = *ai;
    // SAFETY: `ded` is in `ai.pNext` and `storage` outlives `out`.
    let Some(new_next) = (unsafe {
        chain_replace(
            ai.pNext,
            ded,
            std::ptr::null(),
            None,
            storage,
            "vkAllocateMemory(compressed-format emulation)",
        )
    }) else {
        return AllocRewrite::Error;
    };
    out.pNext = new_next;
    log_trace!(
        "vkAllocateMemory: dedicated allocation for emulated compressed image 0x{:x} made \
         non-dedicated (its memory also backs the block images)",
        nd_to_u64(image)
    );
    AllocRewrite::Rewritten
}

// ---- Sparse binding ----

/// Owned backing storage for expanded `vkQueueBindSparse` arrays.
pub(crate) struct ExpandedSparse {
    pub(crate) infos: Vec<VkBindSparseInfo>,
    _opaque_vecs: Vec<Vec<VkSparseImageOpaqueMemoryBindInfo>>,
    _bind_vecs: Vec<Vec<VkSparseMemoryBind>>,
}

/// Split opaque sparse binds of emulated compressed images over their decoded image and per-mip
/// block images. Returns `Ok(None)` when no emulated image appears.
///
/// # Safety
/// Every pointer inside `in_infos` must be valid per Vulkan `vkQueueBindSparse`.
#[expect(
    clippy::too_many_lines,
    reason = "expands sparse opaque binds across decoded and per-mip block images in one pass"
)]
pub(crate) unsafe fn expand_bind_sparse(
    in_infos: &[VkBindSparseInfo],
) -> Result<Option<ExpandedSparse>, VkResult> {
    if no_astc() {
        return Ok(None);
    }
    let mut any = false;
    for info in in_infos {
        if info.imageOpaqueBindCount > 0 && !info.pImageOpaqueBinds.is_null() {
            // SAFETY: `pImageOpaqueBinds` has `imageOpaqueBindCount` entries.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    info.pImageOpaqueBinds,
                    usize_from_u32(info.imageOpaqueBindCount),
                )
            };
            if slice.iter().any(|b| lookup_astc(b.image).is_some()) {
                any = true;
            }
        }
        if info.imageBindCount > 0 && !info.pImageBinds.is_null() {
            // SAFETY: `pImageBinds` has `imageBindCount` entries.
            let slice = unsafe {
                std::slice::from_raw_parts(info.pImageBinds, usize_from_u32(info.imageBindCount))
            };
            for b in slice {
                if let Some(ai) = lookup_astc(b.image) {
                    log_err!(
                        "vkQueueBindSparse: VkSparseImageMemoryBindInfo for {} image 0x{:x}: \
                         emulated compressed images have no sparse residency {} -> \
                         VK_ERROR_FORMAT_NOT_SUPPORTED",
                        ai.e.family.name(),
                        nd_to_u64(b.image),
                        ai.e.family.gap_tag()
                    );
                    return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
                }
            }
        }
    }
    if !any {
        return Ok(None);
    }

    let mut out_infos = in_infos.to_vec();
    let mut opaque_vecs: Vec<Vec<VkSparseImageOpaqueMemoryBindInfo>> = Vec::new();
    let mut bind_vecs: Vec<Vec<VkSparseMemoryBind>> = Vec::new();

    for (i, info) in in_infos.iter().enumerate() {
        if info.imageOpaqueBindCount == 0 || info.pImageOpaqueBinds.is_null() {
            continue;
        }
        // SAFETY: `pImageOpaqueBinds` has `imageOpaqueBindCount` entries.
        let slice = unsafe {
            std::slice::from_raw_parts(
                info.pImageOpaqueBinds,
                usize_from_u32(info.imageOpaqueBindCount),
            )
        };
        if !slice.iter().any(|b| lookup_astc(b.image).is_some()) {
            continue;
        }
        let mut new_opaque: Vec<VkSparseImageOpaqueMemoryBindInfo> = Vec::new();
        for b in slice {
            let Some(ai) = lookup_astc(b.image) else {
                new_opaque.push(*b);
                continue;
            };
            let src_binds: Vec<SparseBindRange> = if b.bindCount == 0 || b.pBinds.is_null() {
                Vec::new()
            } else {
                // SAFETY: `b.pBinds` has `b.bindCount` entries.
                unsafe { std::slice::from_raw_parts(b.pBinds, usize_from_u32(b.bindCount)) }
                    .iter()
                    .map(|m| SparseBindRange {
                        resource_offset: m.resourceOffset,
                        size: m.size,
                        memory: nd_to_u64(m.memory),
                        memory_offset: m.memoryOffset,
                        flags: m.flags,
                    })
                    .collect()
            };
            for part in 0..=usize_from_u32(ai.mips) {
                let split = split_sparse_opaque_binds(ai.off[part], ai.size[part], &src_binds);
                let vk_binds: Vec<VkSparseMemoryBind> = split
                    .into_iter()
                    .map(|r| VkSparseMemoryBind {
                        resourceOffset: r.resource_offset,
                        size: r.size,
                        memory: u64_to_nd(r.memory),
                        memoryOffset: r.memory_offset,
                        flags: r.flags,
                    })
                    .collect();
                let count = u32::try_from(vk_binds.len()).unwrap_or(u32::MAX);
                let ptr = if count == 0 {
                    std::ptr::null()
                } else {
                    vk_binds.as_ptr()
                };
                bind_vecs.push(vk_binds);
                new_opaque.push(VkSparseImageOpaqueMemoryBindInfo {
                    image: if part == 0 {
                        ai.image
                    } else {
                        ai.block[part - 1]
                    },
                    bindCount: count,
                    pBinds: ptr,
                });
            }
        }
        out_infos[i].imageOpaqueBindCount = u32::try_from(new_opaque.len()).unwrap_or(u32::MAX);
        out_infos[i].pImageOpaqueBinds = new_opaque.as_ptr();
        opaque_vecs.push(new_opaque);
    }

    Ok(Some(ExpandedSparse {
        infos: out_infos,
        _opaque_vecs: opaque_vecs,
        _bind_vecs: bind_vecs,
    }))
}

// ---- Refusal, barrier mirroring & compute decode ----

/// Log and return `true` if `image` is an emulated compressed image in an unimplemented command.
pub(crate) fn refuse(image: VkImage, what: &str) -> bool {
    let Some(ai) = lookup_astc(image) else {
        return false;
    };
    log_err!(
        "{what} names {} image 0x{:x} (VkFormat {}), which the compressed-format emulation does \
         not implement for this command; the command is dropped {}",
        ai.e.family.name(),
        nd_to_u64(image),
        ai.format,
        ai.e.family.gap_tag()
    );
    true
}

/// Mirror `VkImageMemoryBarrier` entries onto emulated images' per-mip block images.
pub(crate) fn expand_barriers(
    in_slice: &[VkImageMemoryBarrier],
) -> Option<Vec<VkImageMemoryBarrier>> {
    if in_slice.is_empty() || no_astc() {
        return None;
    }
    let mut extra = 0usize;
    for b in in_slice {
        if let Some(ai) = lookup_astc(b.image) {
            let (_, cnt) = range_mips(
                ai.mips,
                b.subresourceRange.baseMipLevel,
                b.subresourceRange.levelCount,
            );
            extra += usize_from_u32(cnt);
        }
    }
    if extra == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(in_slice.len() + extra);
    out.extend_from_slice(in_slice);
    for b in in_slice {
        if let Some(ai) = lookup_astc(b.image) {
            let (first, cnt) = range_mips(
                ai.mips,
                b.subresourceRange.baseMipLevel,
                b.subresourceRange.levelCount,
            );
            for m in first..first + cnt {
                let mut nb = *b;
                nb.image = ai.block[usize_from_u32(m)];
                nb.subresourceRange.baseMipLevel = 0;
                nb.subresourceRange.levelCount = 1;
                out.push(nb);
            }
        }
    }
    Some(out)
}

/// Mirror `VkImageMemoryBarrier2` entries onto emulated images' per-mip block images.
pub(crate) fn expand_barriers2(
    in_slice: &[VkImageMemoryBarrier2],
) -> Option<Vec<VkImageMemoryBarrier2>> {
    if in_slice.is_empty() || no_astc() {
        return None;
    }
    let mut extra = 0usize;
    for b in in_slice {
        if let Some(ai) = lookup_astc(b.image) {
            let (_, cnt) = range_mips(
                ai.mips,
                b.subresourceRange.baseMipLevel,
                b.subresourceRange.levelCount,
            );
            extra += usize_from_u32(cnt);
        }
    }
    if extra == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(in_slice.len() + extra);
    out.extend_from_slice(in_slice);
    for b in in_slice {
        if let Some(ai) = lookup_astc(b.image) {
            let (first, cnt) = range_mips(
                ai.mips,
                b.subresourceRange.baseMipLevel,
                b.subresourceRange.levelCount,
            );
            for m in first..first + cnt {
                let mut nb = *b;
                nb.image = ai.block[usize_from_u32(m)];
                nb.subresourceRange.baseMipLevel = 0;
                nb.subresourceRange.levelCount = 1;
                out.push(nb);
            }
        }
    }
    Some(out)
}

struct DecodeJob {
    ai: Arc<AstcImage>,
    mip: u32,
    base: u32,
    count: u32,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    layout: VkImageLayout,
}

#[expect(
    clippy::too_many_lines,
    reason = "allocates/updates per-(mip,layer) decoder image views and descriptor sets atomically"
)]
unsafe fn slot_get(
    d: &DeviceState,
    a: &mut AstcDevInner,
    ai: &AstcImage,
    mip: u32,
    base: u32,
    count: u32,
) -> Result<AstcSlot, VkResult> {
    {
        let slots = ai
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&s) = slots
            .iter()
            .find(|s| s.mip == mip && s.base == base && s.count == count)
        {
            return Ok(s);
        }
    }
    let id = VkComponentMapping {
        r: VK_COMPONENT_SWIZZLE_IDENTITY,
        g: VK_COMPONENT_SWIZZLE_IDENTITY,
        b: VK_COMPONENT_SWIZZLE_IDENTITY,
        a: VK_COMPONENT_SWIZZLE_IDENTITY,
    };
    let sv = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        image: ai.block[usize_from_u32(mip)],
        viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        format: ai.e.block,
        components: id,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: base,
            layerCount: count,
        },
    };
    let su = VkImageViewUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        pNext: std::ptr::null(),
        usage: VK_IMAGE_USAGE_STORAGE_BIT,
    };
    let dv = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: (&raw const su).cast(),
        flags: 0,
        image: ai.image,
        viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        format: ai.e.store,
        components: id,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: mip,
            levelCount: 1,
            baseArrayLayer: base,
            layerCount: count,
        },
    };
    let create_view = d.xl.CreateImageView.expect("CreateImageView");
    let destroy_view = d.cs.DestroyImageView.expect("DestroyImageView");
    let mut src: VkImageView = nd_null();
    let mut dst: VkImageView = nd_null();
    // SAFETY: creating block sampled view.
    let mut r = unsafe { create_view(d.handle, &raw const sv, std::ptr::null(), &raw mut src) };
    if r == VK_SUCCESS {
        // SAFETY: creating decoded storage view.
        r = unsafe { create_view(d.handle, &raw const dv, std::ptr::null(), &raw mut dst) };
    }
    let (set, pool) = if r == VK_SUCCESS {
        // SAFETY: caller holds `AstcDevice::lock`.
        match unsafe { set_alloc(d, a, ai.e.family) } {
            Ok(pair) => pair,
            Err(e) => {
                r = e;
                (nd_null(), nd_null())
            }
        }
    } else {
        (nd_null(), nd_null())
    };
    if r != VK_SUCCESS {
        if !nd_is_null(src) {
            // SAFETY: cleanup on failure.
            unsafe { destroy_view(d.handle, src, std::ptr::null()) };
        }
        if !nd_is_null(dst) {
            // SAFETY: cleanup on failure.
            unsafe { destroy_view(d.handle, dst, std::ptr::null()) };
        }
        return Err(r);
    }

    let di = VkDescriptorImageInfo {
        sampler: nd_null(),
        imageView: dst,
        imageLayout: VK_IMAGE_LAYOUT_GENERAL,
    };
    let si = VkDescriptorImageInfo {
        sampler: nd_null(),
        imageView: src,
        imageLayout: VK_IMAGE_LAYOUT_GENERAL,
    };
    let mut writes = [VkWriteDescriptorSet {
        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        pNext: std::ptr::null(),
        dstSet: set,
        dstBinding: 0,
        dstArrayElement: 0,
        descriptorCount: 1,
        descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        pImageInfo: std::ptr::null(),
        pBufferInfo: std::ptr::null(),
        pTexelBufferView: std::ptr::null(),
    }; 8];
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &raw const di;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[1].pImageInfo = &raw const si;

    let nw = if ai.e.family == CompressionFamily::Astc {
        for i in 0..ASTC_NUM_LUTS {
            writes[2 + i].dstBinding = u32::try_from(2 + i).unwrap_or(0);
            writes[2 + i].pTexelBufferView = &raw const a.lut_view[i];
        }
        writes[7].dstBinding = 7;
        writes[7].pTexelBufferView = &raw const a.part_view[usize::from(ai.e.decode_class)];
        8
    } else {
        2
    };
    // SAFETY: `writes`, `di`, `si`, and `a` views stay live across `UpdateDescriptorSets`.
    unsafe {
        d.cs.UpdateDescriptorSets.expect("UpdateDescriptorSets")(
            d.handle,
            nw,
            writes.as_ptr(),
            0,
            std::ptr::null(),
        );
    }
    let slot = AstcSlot {
        mip,
        base,
        count,
        src,
        dst,
        set,
        pool,
    };
    ai.slots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(slot);
    Ok(slot)
}

fn jobs_overlap_subresource(a: &DecodeJob, b: &DecodeJob) -> bool {
    if !Arc::ptr_eq(&a.ai, &b.ai) || a.mip != b.mip {
        return false;
    }
    let a_end = a.base.saturating_add(a.count);
    let b_end = b.base.saturating_add(b.count);
    a.base < b_end && b.base < a_end
}

fn pre_barriers_for(j: &DecodeJob) -> [VkImageMemoryBarrier; 2] {
    let ai = &j.ai;
    [
        VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: std::ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
            oldLayout: j.layout,
            newLayout: VK_IMAGE_LAYOUT_GENERAL,
            srcQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: ai.block[usize_from_u32(j.mip)],
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: j.base,
                layerCount: j.count,
            },
        },
        VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: std::ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            oldLayout: j.layout,
            newLayout: VK_IMAGE_LAYOUT_GENERAL,
            srcQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: ai.image,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: j.mip,
                levelCount: 1,
                baseArrayLayer: j.base,
                layerCount: j.count,
            },
        },
    ]
}

fn post_barriers_for(j: &DecodeJob) -> [VkImageMemoryBarrier; 2] {
    let ai = &j.ai;
    [
        VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: std::ptr::null(),
            srcAccessMask: 0,
            dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            oldLayout: VK_IMAGE_LAYOUT_GENERAL,
            newLayout: j.layout,
            srcQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: ai.block[usize_from_u32(j.mip)],
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: j.base,
                layerCount: j.count,
            },
        },
        VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: std::ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            oldLayout: VK_IMAGE_LAYOUT_GENERAL,
            newLayout: j.layout,
            srcQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex: HAL_SYS_VK_QUEUE_FAMILY_IGNORED,
            image: ai.image,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: j.mip,
                levelCount: 1,
                baseArrayLayer: j.base,
                layerCount: j.count,
            },
        },
    ]
}

/// Record one wave of disjoint-subresource decode jobs behind a single pair of
/// batched `TRANSFER <-> COMPUTE` image barriers, skipping redundant pipeline binds.
unsafe fn record_decode_wave(
    d: &DeviceState,
    cb: VkCommandBuffer,
    wave: &[(&DecodeJob, VkPipeline, VkPipelineLayout, AstcSlot)],
    pre_buf: &mut Vec<VkImageMemoryBarrier>,
    post_buf: &mut Vec<VkImageMemoryBarrier>,
) {
    pre_buf.clear();
    post_buf.clear();
    for &(j, _, _, _) in wave {
        pre_buf.extend_from_slice(&pre_barriers_for(j));
        post_buf.extend_from_slice(&post_barriers_for(j));
    }
    let barrier_fn = d.xl.CmdPipelineBarrier.expect("CmdPipelineBarrier");
    let pre_n = u32::try_from(pre_buf.len()).unwrap_or(u32::MAX);
    // SAFETY: batched pre-decode barriers transitioning all wave subresources to GENERAL.
    unsafe {
        barrier_fn(
            cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            pre_n,
            pre_buf.as_ptr(),
        );
    }

    let bind_pipe = d.cs.CmdBindPipeline.expect("CmdBindPipeline");
    let bind_sets = d.cs.CmdBindDescriptorSets.expect("CmdBindDescriptorSets");
    let push_fn = d.cs.CmdPushConstants.expect("CmdPushConstants");
    let dispatch_fn = d.cs.CmdDispatch.expect("CmdDispatch");
    let mut last_pipe: Option<u64> = None;

    for &(j, pipe, pl, ref s) in wave {
        let pipe_key = nd_to_u64(pipe);
        if last_pipe != Some(pipe_key) {
            // SAFETY: binding decoder compute pipeline.
            unsafe { bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe) };
            last_pipe = Some(pipe_key);
        }
        // SAFETY: binding decoder descriptor set 0.
        unsafe {
            bind_sets(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pl,
                0,
                1,
                &raw const s.set,
                0,
                std::ptr::null(),
            );
        }
        let ai = &j.ai;
        if ai.e.family == CompressionFamily::Astc {
            let pc = astc_push_constants(ai.e.bw, ai.e.bh, j.x, j.y, j.w, j.h);
            // SAFETY: pushing 20-byte ASTC push constants.
            unsafe {
                push_fn(
                    cb,
                    pl,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    ASTC_PUSH_SIZE,
                    pc.as_ptr().cast(),
                );
            }
            let g = astc_dispatch_groups(ai.e.bw, ai.e.bh, j.w, j.h, j.count);
            // SAFETY: dispatching ASTC decode workgroups.
            unsafe { dispatch_fn(cb, g[0], g[1], g[2]) };
        } else {
            let pc = etc2_push_constants(j.x, j.y, j.w, j.h);
            // SAFETY: pushing 16-byte ETC2/EAC push constants.
            unsafe {
                push_fn(
                    cb,
                    pl,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    ETC2_PUSH_SIZE,
                    pc.as_ptr().cast(),
                );
            }
            let g = etc2_dispatch_groups(j.w, j.h, j.count);
            // SAFETY: dispatching ETC2/EAC decode workgroups.
            unsafe { dispatch_fn(cb, g[0], g[1], g[2]) };
        }
    }

    let post_n = u32::try_from(post_buf.len()).unwrap_or(u32::MAX);
    // SAFETY: batched post-decode barriers restoring layouts and chaining into TRANSFER scope.
    unsafe {
        barrier_fn(
            cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            post_n,
            post_buf.as_ptr(),
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "validates queue capabilities, initializes decoder lazily, batches decode waves, and restores compute state"
)]
unsafe fn decode_jobs(d: &DeviceState, cb: VkCommandBuffer, jobs: &[DecodeJob], who: &str) {
    if jobs.is_empty() {
        return;
    }
    let e0 = jobs[0].ai.e;
    let family = cmd_get(cb).map_or(u32::MAX, |e| e.family);
    if family == u32::MAX
        || family >= d.astc_pd.nq
        || (d.astc_pd.qflags[usize_from_u32(family)] & VK_QUEUE_COMPUTE_BIT) == 0
    {
        log_err!(
            "{who}: {} image 0x{:x}: the compressed blocks were copied, but command buffer {cb:p} \
             belongs to queue family {}, which has no VK_QUEUE_COMPUTE_BIT (flags 0x{:x}); the \
             decode needs compute, the texels stay undecoded {}",
            e0.family.name(),
            nd_to_u64(jobs[0].ai.image),
            family.cast_signed(),
            if family < d.astc_pd.nq {
                d.astc_pd.qflags[usize_from_u32(family)]
            } else {
                0
            },
            e0.family.gap_tag()
        );
        return;
    }
    if cmdstate::is_conditional(cb) {
        log_err!(
            "{who}: {} image 0x{:x}: the upload is recorded inside conditional rendering (command \
             buffer {cb:p}); the decode dispatch obeys the app's predicate while the copy does \
             not, so a false predicate leaves the texels undecoded {}",
            e0.family.name(),
            nd_to_u64(jobs[0].ai.image),
            e0.family.gap_tag()
        );
    }
    let Some(ref astc_dev) = d.astc else {
        return;
    };
    let mut prepared: Vec<Option<(VkPipeline, VkPipelineLayout, AstcSlot)>> =
        Vec::with_capacity(jobs.len());
    {
        let mut a = astc_dev
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for j in jobs {
            let je = j.ai.e;
            let (pipe, pl) = if je.family == CompressionFamily::Astc {
                // SAFETY: caller holds `AstcDevice::lock`.
                let p = if unsafe { astc_decoder_init(d, &mut a) } == VK_SUCCESS {
                    // SAFETY: caller holds `AstcDevice::lock`.
                    unsafe { astc_decoder_pipeline(d, &mut a, usize::from(je.decode_class)) }
                } else {
                    nd_null()
                };
                (p, a.pl)
            } else {
                // SAFETY: caller holds `AstcDevice::lock`.
                let p = if unsafe { etc2_decoder_init(d, &mut a) } == VK_SUCCESS {
                    // SAFETY: caller holds `AstcDevice::lock`.
                    unsafe { etc2_decoder_pipeline(d, &mut a, usize::from(je.variant)) }
                } else {
                    nd_null()
                };
                (p, a.etc2_pl)
            };
            if nd_is_null(pipe) {
                prepared.push(None);
                continue;
            }
            // SAFETY: caller holds `AstcDevice::lock`.
            match unsafe { slot_get(d, &mut a, &j.ai, j.mip, j.base, j.count) } {
                Ok(slot) => prepared.push(Some((pipe, pl, slot))),
                Err(rs) => {
                    log_err!(
                        "{who}: {} image 0x{:x} mip {} layers {}+{}: decoder views/descriptor set \
                         -> {}; this region stays undecoded {}",
                        je.family.name(),
                        nd_to_u64(j.ai.image),
                        j.mip,
                        j.base,
                        j.count,
                        vkr(rs),
                        je.family.gap_tag()
                    );
                    prepared.push(None);
                }
            }
        }
    }

    // Partition active jobs into waves whose subresources do not overlap so
    // mipmap chains and array/cubemap uploads emit one pre-barrier and one
    // post-barrier instead of 2 barriers per region, while same-subresource
    // partial updates stay strictly ordered.
    let mut wave: Vec<(&DecodeJob, VkPipeline, VkPipelineLayout, AstcSlot)> =
        Vec::with_capacity(jobs.len());
    let mut pre_buf: Vec<VkImageMemoryBarrier> = Vec::with_capacity(jobs.len() * 2);
    let mut post_buf: Vec<VkImageMemoryBarrier> = Vec::with_capacity(jobs.len() * 2);
    let mut any = false;

    for (j, prep) in jobs.iter().zip(prepared.iter()) {
        if let Some((pipe, pl, slot)) = *prep
            && j.w > 0
            && j.h > 0
            && j.count > 0
        {
            if wave
                .iter()
                .any(|&(prev, _, _, _)| jobs_overlap_subresource(prev, j))
            {
                // SAFETY: `wave` entries hold valid ICD objects on `d.handle`.
                unsafe { record_decode_wave(d, cb, &wave, &mut pre_buf, &mut post_buf) };
                wave.clear();
            }
            wave.push((j, pipe, pl, slot));
            any = true;
            log_trace!(
                "{who}: {} image 0x{:x} mip {} layers {}+{} texels ({},{}) {}x{} decoded in \
                 command buffer {cb:p}",
                j.ai.e.family.name(),
                nd_to_u64(j.ai.image),
                j.mip,
                j.base,
                j.count,
                j.x,
                j.y,
                j.w,
                j.h
            );
        }
    }
    if !wave.is_empty() {
        // SAFETY: `wave` entries hold valid ICD objects on `d.handle`.
        unsafe { record_decode_wave(d, cb, &wave, &mut pre_buf, &mut post_buf) };
    }
    if any {
        // SAFETY: restoring app compute state after our decode dispatches.
        unsafe { cmdstate::restore(d, cb, who) };
    }
}

fn mip_ok(ai: &AstcImage, mip: u32, who: &str) -> bool {
    if mip < ai.mips {
        return true;
    }
    log_err!(
        "{who}: mip level {mip} of {} image 0x{:x}, which has {}; region skipped",
        ai.e.family.name(),
        nd_to_u64(ai.image),
        ai.mips
    );
    false
}

/// Intercept `vkCmdCopyBufferToImage` for emulated compressed images (`true` if handled).
///
/// # Safety
/// `r_ptr` must point to `n` valid `VkBufferImageCopy` regions.
pub(crate) unsafe fn cmd_copy_buffer_to_image(
    d: &DeviceState,
    cb: VkCommandBuffer,
    src: VkBuffer,
    dst: VkImage,
    layout: VkImageLayout,
    n: u32,
    r_ptr: *const VkBufferImageCopy,
) -> bool {
    const WHO: &str = "vkCmdCopyBufferToImage(compressed-format emulation)";
    let Some(ai) = lookup_astc(dst) else {
        return false;
    };
    let Some(copy_fn) = d.xl.CmdCopyBufferToImage else {
        return true;
    };
    let slice = if n == 0 || r_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `r_ptr` has `n` entries.
        unsafe { std::slice::from_raw_parts(r_ptr, usize_from_u32(n)) }
    };
    let mut jobs = Vec::with_capacity(slice.len());
    for reg in slice {
        let mip = reg.imageSubresource.mipLevel;
        if !mip_ok(&ai, mip, WHO) {
            continue;
        }
        let b = buffer_image_copy_to_blocks(ai.e.bw, ai.e.bh, reg);
        // SAFETY: copying compressed blocks into per-mip block image.
        unsafe {
            copy_fn(
                cb,
                src,
                ai.block[usize_from_u32(mip)],
                layout,
                1,
                &raw const b,
            );
        }
        jobs.push(DecodeJob {
            ai: Arc::clone(&ai),
            mip,
            base: reg.imageSubresource.baseArrayLayer,
            count: layers_of(
                ai.layers,
                reg.imageSubresource.baseArrayLayer,
                reg.imageSubresource.layerCount,
            ),
            x: reg.imageOffset.x,
            y: reg.imageOffset.y,
            w: reg.imageExtent.width,
            h: reg.imageExtent.height,
            layout,
        });
    }
    // SAFETY: recording compute decode passes into `cb`.
    unsafe { decode_jobs(d, cb, &jobs, WHO) };
    true
}

/// Intercept `vkCmdCopyImageToBuffer` for emulated compressed images (`true` if handled).
///
/// # Safety
/// `r_ptr` must point to `n` valid `VkBufferImageCopy` regions.
pub(crate) unsafe fn cmd_copy_image_to_buffer(
    d: &DeviceState,
    cb: VkCommandBuffer,
    src: VkImage,
    layout: VkImageLayout,
    dst: VkBuffer,
    n: u32,
    r_ptr: *const VkBufferImageCopy,
) -> bool {
    let Some(ai) = lookup_astc(src) else {
        return false;
    };
    let Some(copy_fn) = d.xl.CmdCopyImageToBuffer else {
        return true;
    };
    let slice = if n == 0 || r_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `r_ptr` has `n` entries.
        unsafe { std::slice::from_raw_parts(r_ptr, usize_from_u32(n)) }
    };
    for reg in slice {
        let mip = reg.imageSubresource.mipLevel;
        if !mip_ok(
            &ai,
            mip,
            "vkCmdCopyImageToBuffer(compressed-format emulation)",
        ) {
            continue;
        }
        let b = buffer_image_copy_to_blocks(ai.e.bw, ai.e.bh, reg);
        // SAFETY: copying compressed blocks back from per-mip block image.
        unsafe {
            copy_fn(
                cb,
                ai.block[usize_from_u32(mip)],
                layout,
                dst,
                1,
                &raw const b,
            );
        };
    }
    true
}

/// Intercept `vkCmdCopyImage` for emulated compressed images (`true` if handled).
///
/// # Safety
/// `r_ptr` must point to `n` valid `VkImageCopy` regions.
#[expect(
    clippy::too_many_arguments,
    reason = "exact Vulkan vkCmdCopyImage parameter list plus DeviceState"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "mirrors Vulkan vkCmdCopyImage parameter names"
)]
pub(crate) unsafe fn cmd_copy_image(
    d: &DeviceState,
    cb: VkCommandBuffer,
    src: VkImage,
    src_l: VkImageLayout,
    dst: VkImage,
    dst_l: VkImageLayout,
    n: u32,
    r_ptr: *const VkImageCopy,
) -> bool {
    const WHO: &str = "vkCmdCopyImage(compressed-format emulation)";
    let sa = lookup_astc(src);
    let da = lookup_astc(dst);
    if sa.is_none() && da.is_none() {
        return false;
    }
    let Some(copy_fn) = d.xl.CmdCopyImage else {
        return true;
    };
    let texels = match (&sa, &da) {
        (Some(s), Some(t)) => s.e.decode_class == t.e.decode_class,
        _ => false,
    };
    if texels {
        // SAFETY: copying decoded texels directly between images of the same decode class.
        unsafe { copy_fn(cb, src, src_l, dst, dst_l, n, r_ptr) };
    }
    let decode = da.is_some() && !texels;
    let slice = if n == 0 || r_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller guarantees `r_ptr` has `n` entries.
        unsafe { std::slice::from_raw_parts(r_ptr, usize_from_u32(n)) }
    };
    let mut jobs = Vec::new();
    for reg in slice {
        let mut b = *reg;
        let mut bs = src;
        let mut bd = dst;
        if let Some(ref s) = sa {
            if !mip_ok(s, reg.srcSubresource.mipLevel, WHO) {
                continue;
            }
            bs = s.block[usize_from_u32(reg.srcSubresource.mipLevel)];
            b.srcSubresource.mipLevel = 0;
            b.srcOffset = VkOffset3D {
                x: reg.srcOffset.x / i32::from(s.e.bw),
                y: reg.srcOffset.y / i32::from(s.e.bh),
                z: 0,
            };
            b.extent = VkExtent3D {
                width: div_up(reg.extent.width, u32::from(s.e.bw)),
                height: div_up(reg.extent.height, u32::from(s.e.bh)),
                depth: 1,
            };
        }
        if let Some(ref t) = da {
            if !mip_ok(t, reg.dstSubresource.mipLevel, WHO) {
                continue;
            }
            bd = t.block[usize_from_u32(reg.dstSubresource.mipLevel)];
            b.dstSubresource.mipLevel = 0;
            b.dstOffset = VkOffset3D {
                x: reg.dstOffset.x / i32::from(t.e.bw),
                y: reg.dstOffset.y / i32::from(t.e.bh),
                z: 0,
            };
        }
        // SAFETY: copying compressed block data.
        unsafe { copy_fn(cb, bs, src_l, bd, dst_l, 1, &raw const b) };
        if decode && let Some(ref t) = da {
            let mip = reg.dstSubresource.mipLevel;
            let mw = mip_dim(t.extent.width, mip);
            let mh = mip_dim(t.extent.height, mip);
            let x = reg.dstOffset.x.cast_unsigned();
            let y = reg.dstOffset.y.cast_unsigned();
            let mut w = if let Some(ref s) = sa {
                div_up(reg.extent.width, u32::from(s.e.bw)) * u32::from(t.e.bw)
            } else {
                reg.extent.width * u32::from(t.e.bw)
            };
            let mut h = if let Some(ref s) = sa {
                div_up(reg.extent.height, u32::from(s.e.bh)) * u32::from(t.e.bh)
            } else {
                reg.extent.height * u32::from(t.e.bh)
            };
            if x.saturating_add(w) > mw {
                w = mw.saturating_sub(x);
            }
            if y.saturating_add(h) > mh {
                h = mh.saturating_sub(y);
            }
            jobs.push(DecodeJob {
                ai: Arc::clone(t),
                mip,
                base: reg.dstSubresource.baseArrayLayer,
                count: layers_of(
                    t.layers,
                    reg.dstSubresource.baseArrayLayer,
                    reg.dstSubresource.layerCount,
                ),
                x: reg.dstOffset.x,
                y: reg.dstOffset.y,
                w,
                h,
                layout: dst_l,
            });
        }
    }
    // SAFETY: recording compute decode passes into `cb`.
    unsafe { decode_jobs(d, cb, &jobs, WHO) };
    true
}

fn check_regions2_plain(
    info_next: *const c_void,
    region_pnexts: impl Iterator<Item = *const c_void>,
    who: &str,
) -> bool {
    let ok = info_next.is_null() && region_pnexts.into_iter().all(<*const c_void>::is_null);
    if !ok {
        log_err!(
            "{who}: a pNext structure on the copy or a region is not implemented by the \
             compressed-format emulation; the command is dropped"
        );
    }
    ok
}

/// Intercept `vkCmdCopyBufferToImage2[KHR]` (`true` if handled).
///
/// # Safety
/// `info` and its `pRegions` slice must be valid.
pub(crate) unsafe fn cmd_copy_buffer_to_image2(
    d: &DeviceState,
    cb: VkCommandBuffer,
    info: &VkCopyBufferToImageInfo2,
) -> bool {
    if lookup_astc(info.dstImage).is_none() {
        return false;
    }
    let slice = if info.regionCount == 0 || info.pRegions.is_null() {
        &[]
    } else {
        // SAFETY: `pRegions` has `regionCount` entries.
        unsafe { std::slice::from_raw_parts(info.pRegions, usize_from_u32(info.regionCount)) }
    };
    if !check_regions2_plain(
        info.pNext,
        slice.iter().map(|s| s.pNext),
        "vkCmdCopyBufferToImage2",
    ) {
        return true;
    }
    let regs: Vec<VkBufferImageCopy> = slice
        .iter()
        .map(|s| VkBufferImageCopy {
            bufferOffset: s.bufferOffset,
            bufferRowLength: s.bufferRowLength,
            bufferImageHeight: s.bufferImageHeight,
            imageSubresource: s.imageSubresource,
            imageOffset: s.imageOffset,
            imageExtent: s.imageExtent,
        })
        .collect();
    // SAFETY: forwarding converted regions to `cmd_copy_buffer_to_image`.
    unsafe {
        cmd_copy_buffer_to_image(
            d,
            cb,
            info.srcBuffer,
            info.dstImage,
            info.dstImageLayout,
            info.regionCount,
            regs.as_ptr(),
        )
    }
}

/// Intercept `vkCmdCopyImageToBuffer2[KHR]` (`true` if handled).
///
/// # Safety
/// `info` and its `pRegions` slice must be valid.
pub(crate) unsafe fn cmd_copy_image_to_buffer2(
    d: &DeviceState,
    cb: VkCommandBuffer,
    info: &VkCopyImageToBufferInfo2,
) -> bool {
    if lookup_astc(info.srcImage).is_none() {
        return false;
    }
    let slice = if info.regionCount == 0 || info.pRegions.is_null() {
        &[]
    } else {
        // SAFETY: `pRegions` has `regionCount` entries.
        unsafe { std::slice::from_raw_parts(info.pRegions, usize_from_u32(info.regionCount)) }
    };
    if !check_regions2_plain(
        info.pNext,
        slice.iter().map(|s| s.pNext),
        "vkCmdCopyImageToBuffer2",
    ) {
        return true;
    }
    let regs: Vec<VkBufferImageCopy> = slice
        .iter()
        .map(|s| VkBufferImageCopy {
            bufferOffset: s.bufferOffset,
            bufferRowLength: s.bufferRowLength,
            bufferImageHeight: s.bufferImageHeight,
            imageSubresource: s.imageSubresource,
            imageOffset: s.imageOffset,
            imageExtent: s.imageExtent,
        })
        .collect();
    // SAFETY: forwarding converted regions to `cmd_copy_image_to_buffer`.
    unsafe {
        cmd_copy_image_to_buffer(
            d,
            cb,
            info.srcImage,
            info.srcImageLayout,
            info.dstBuffer,
            info.regionCount,
            regs.as_ptr(),
        )
    }
}

/// Intercept `vkCmdCopyImage2[KHR]` (`true` if handled).
///
/// # Safety
/// `info` and its `pRegions` slice must be valid.
pub(crate) unsafe fn cmd_copy_image2(
    d: &DeviceState,
    cb: VkCommandBuffer,
    info: &VkCopyImageInfo2,
) -> bool {
    if lookup_astc(info.srcImage).is_none() && lookup_astc(info.dstImage).is_none() {
        return false;
    }
    let slice = if info.regionCount == 0 || info.pRegions.is_null() {
        &[]
    } else {
        // SAFETY: `pRegions` has `regionCount` entries.
        unsafe { std::slice::from_raw_parts(info.pRegions, usize_from_u32(info.regionCount)) }
    };
    if !check_regions2_plain(info.pNext, slice.iter().map(|s| s.pNext), "vkCmdCopyImage2") {
        return true;
    }
    let regs: Vec<VkImageCopy> = slice
        .iter()
        .map(|s| VkImageCopy {
            srcSubresource: s.srcSubresource,
            srcOffset: s.srcOffset,
            dstSubresource: s.dstSubresource,
            dstOffset: s.dstOffset,
            extent: s.extent,
        })
        .collect();
    // SAFETY: forwarding converted regions to `cmd_copy_image`.
    unsafe {
        cmd_copy_image(
            d,
            cb,
            info.srcImage,
            info.srcImageLayout,
            info.dstImage,
            info.dstImageLayout,
            info.regionCount,
            regs.as_ptr(),
        )
    }
}

/// Tear down all per-device decoder resources and any leaked emulated images before
/// `vkDestroyDevice`.
#[expect(
    clippy::too_many_lines,
    reason = "destroys all leaked emulated images, pipelines, shader modules, LUTs, and descriptor pools in reverse order"
)]
pub(crate) fn device_teardown(d: &DeviceState) {
    let Some(ref astc_dev) = d.astc else {
        return;
    };
    let mut leaked = Vec::new();
    {
        let mut map = ASTC_IMAGES
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, ai| {
            if ai.dev.handle == d.handle {
                leaked.push(Arc::clone(ai));
                false
            } else {
                true
            }
        });
    }
    for ai in leaked {
        ASTC_IMAGE_COUNT.fetch_sub(1, Ordering::Release);
        log_warn!(
            "vkDestroyDevice: {} image 0x{:x} was not destroyed by the app; its HAL objects are \
             freed now",
            ai.e.family.name(),
            nd_to_u64(ai.image)
        );
        // SAFETY: freeing HAL-owned block images/views (leaving leaked app image to ICD device teardown).
        unsafe { destroy_parts(d, &ai, std::ptr::null(), false) };
    }

    let dev = d.handle;
    let mut a = astc_dev
        .lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(dp) = d.cs.DestroyPipeline {
        for p in &mut a.pipe {
            if !nd_is_null(*p) {
                // SAFETY: destroying ASTC pipeline.
                unsafe { dp(dev, *p, std::ptr::null()) };
                *p = nd_null();
            }
        }
        for p in &mut a.etc2_pipe {
            if !nd_is_null(*p) {
                // SAFETY: destroying ETC2 pipeline.
                unsafe { dp(dev, *p, std::ptr::null()) };
                *p = nd_null();
            }
        }
    }
    if let Some(ddp) = d.cs.DestroyDescriptorPool {
        for pool in a.pools.drain(..) {
            // SAFETY: destroying ASTC descriptor pool.
            unsafe { ddp(dev, pool, std::ptr::null()) };
        }
        for pool in a.etc2_pools.drain(..) {
            // SAFETY: destroying ETC2 descriptor pool.
            unsafe { ddp(dev, pool, std::ptr::null()) };
        }
    }
    if let Some(dpl) = d.cs.DestroyPipelineLayout {
        if !nd_is_null(a.etc2_pl) {
            // SAFETY: destroying ETC2 pipeline layout.
            unsafe { dpl(dev, a.etc2_pl, std::ptr::null()) };
            a.etc2_pl = nd_null();
        }
        if !nd_is_null(a.pl) {
            // SAFETY: destroying ASTC pipeline layout.
            unsafe { dpl(dev, a.pl, std::ptr::null()) };
            a.pl = nd_null();
        }
    }
    if let Some(ddsl) = d.cs.DestroyDescriptorSetLayout {
        if !nd_is_null(a.etc2_dsl) {
            // SAFETY: destroying ETC2 descriptor set layout.
            unsafe { ddsl(dev, a.etc2_dsl, std::ptr::null()) };
            a.etc2_dsl = nd_null();
        }
        if !nd_is_null(a.dsl) {
            // SAFETY: destroying ASTC descriptor set layout.
            unsafe { ddsl(dev, a.dsl, std::ptr::null()) };
            a.dsl = nd_null();
        }
    }
    if let Some(dsm) = d.cs.DestroyShaderModule {
        if !nd_is_null(a.etc2_sm) {
            // SAFETY: destroying ETC2 shader module.
            unsafe { dsm(dev, a.etc2_sm, std::ptr::null()) };
            a.etc2_sm = nd_null();
        }
        if !nd_is_null(a.sm) {
            // SAFETY: destroying ASTC shader module.
            unsafe { dsm(dev, a.sm, std::ptr::null()) };
            a.sm = nd_null();
        }
    }
    if let Some(dbv) = d.cs.DestroyBufferView {
        for v in &mut a.lut_view {
            if !nd_is_null(*v) {
                // SAFETY: destroying LUT buffer view.
                unsafe { dbv(dev, *v, std::ptr::null()) };
                *v = nd_null();
            }
        }
        for v in &mut a.part_view {
            if !nd_is_null(*v) {
                // SAFETY: destroying partition table buffer view.
                unsafe { dbv(dev, *v, std::ptr::null()) };
                *v = nd_null();
            }
        }
    }
    if !nd_is_null(a.lut_buf)
        && let Some(db) = d.cs.DestroyBuffer
    {
        // SAFETY: destroying LUT buffer.
        unsafe { db(dev, a.lut_buf, std::ptr::null()) };
        a.lut_buf = nd_null();
    }
    if !nd_is_null(a.lut_mem)
        && let Some(fm) = d.FreeMemory
    {
        // SAFETY: freeing LUT memory.
        unsafe { fm(dev, a.lut_mem, std::ptr::null()) };
        a.lut_mem = nd_null();
    }
}
