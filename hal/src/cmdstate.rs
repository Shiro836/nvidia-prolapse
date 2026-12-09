// SPDX-License-Identifier: MIT
//! Compute-state shadow boundary for compressed-texture decode dispatches.
//!
//! Intercepts compute bind-point and push-constant recording commands on devices emulating ASTC
//! LDR or ETC2/EAC, mirrors them into `hal_logic::cmdstate::CmdComputeState`, and replays the
//! shadowed state after each decode dispatch ([`restore`]). Also maps `VkCommandPool` handles to
//! their queue family index.

use std::{ffi::c_void, sync::atomic::Ordering};

use hal_logic::{
    cmdstate::{
        BoundCompute, CS_MAX_SETS, CmdComputeState, PushDescVariant, PushWritePayload,
        ShadowedCallKind, ShadowedPushWrite, WritePayloadKind, classify_write_type,
    },
    ext::InterceptKind,
};
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "Vulkan C typedefs vary across host (363) and Android NDK (335) headers"
    )
)]
use hal_sys::*;
use nv_rm_core::conv::usize_from_u32;

use crate::{
    diag::{guard_vk, guard_void, log_err},
    nd::{nd_is_null, nd_null, nd_to_u64, u64_to_nd},
    os::erase_vk_proc,
    state::{
        CmdEntry, DeviceState, InterceptEntry, cmd_fast_extract, cmd_fast_extract_entry, cmd_get,
        device_get, pool_put,
    },
};

fn with_cs(e: &CmdEntry, f: impl FnOnce(&mut CmdComputeState)) {
    let mut guard =
        e.cs.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = guard.get_or_insert_with(CmdComputeState::new);
    f(st);
}

unsafe fn copy_push_writes(
    n: u32,
    w_ptr: *const VkWriteDescriptorSet,
) -> Option<Vec<ShadowedPushWrite>> {
    let count = usize_from_u32(n);
    if count == 0 {
        return Some(Vec::new());
    }
    if w_ptr.is_null() {
        return None;
    }
    // SAFETY: caller guarantees `w_ptr` has `n` valid `VkWriteDescriptorSet` elements.
    let slice = unsafe { std::slice::from_raw_parts(w_ptr, count) };
    let mut out = Vec::with_capacity(count);
    for w in slice {
        let kind = classify_write_type(w.descriptorType)?;
        let dcount = usize_from_u32(w.descriptorCount);
        let payload = match kind {
            WritePayloadKind::InlineUniformBlock => {
                if w.pNext.is_null() {
                    return None;
                }
                // SAFETY: caller guarantees `w.pNext` points to a valid Vulkan struct.
                let base = unsafe { &*w.pNext.cast::<VkBaseInStructure>() };
                if base.sType != VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK
                    || !base.pNext.is_null()
                {
                    return None;
                }
                // SAFETY: matched `VkWriteDescriptorSetInlineUniformBlock`.
                let ib = unsafe { &*w.pNext.cast::<VkWriteDescriptorSetInlineUniformBlock>() };
                let bytes = if ib.dataSize == 0 {
                    Vec::new()
                } else {
                    if ib.pData.is_null() {
                        return None;
                    }
                    // SAFETY: `ib.pData` has `ib.dataSize` readable bytes.
                    unsafe {
                        std::slice::from_raw_parts(
                            ib.pData.cast::<u8>(),
                            usize_from_u32(ib.dataSize),
                        )
                    }
                    .to_vec()
                };
                PushWritePayload::InlineUniformBlock(bytes)
            }
            WritePayloadKind::Image => {
                if !w.pNext.is_null() {
                    return None;
                }
                let imgs = if dcount == 0 {
                    Vec::new()
                } else {
                    if w.pImageInfo.is_null() {
                        return None;
                    }
                    // SAFETY: `pImageInfo` has `descriptorCount` entries.
                    unsafe { std::slice::from_raw_parts(w.pImageInfo, dcount) }.to_vec()
                };
                PushWritePayload::Images(imgs)
            }
            WritePayloadKind::TexelBuffer => {
                if !w.pNext.is_null() {
                    return None;
                }
                let views = if dcount == 0 {
                    Vec::new()
                } else {
                    if w.pTexelBufferView.is_null() {
                        return None;
                    }
                    // SAFETY: `pTexelBufferView` has `descriptorCount` entries.
                    unsafe { std::slice::from_raw_parts(w.pTexelBufferView, dcount) }.to_vec()
                };
                PushWritePayload::TexelBufferViews(views)
            }
            WritePayloadKind::Buffer => {
                if !w.pNext.is_null() {
                    return None;
                }
                let bufs = if dcount == 0 {
                    Vec::new()
                } else {
                    if w.pBufferInfo.is_null() {
                        return None;
                    }
                    // SAFETY: `pBufferInfo` has `descriptorCount` entries.
                    unsafe { std::slice::from_raw_parts(w.pBufferInfo, dcount) }.to_vec()
                };
                PushWritePayload::Buffers(bufs)
            }
        };
        out.push(ShadowedPushWrite {
            dst_binding: w.dstBinding,
            dst_array_element: w.dstArrayElement,
            descriptor_count: w.descriptorCount,
            descriptor_type: w.descriptorType,
            payload,
        });
    }
    Some(out)
}

unsafe fn record_bind(
    e: &CmdEntry,
    layout: VkPipelineLayout,
    first: u32,
    count: u32,
    sets: *const VkDescriptorSet,
    ndyn: u32,
    dyn_off: *const u32,
) {
    let sets_slice = if count == 0 || sets.is_null() {
        &[]
    } else {
        // SAFETY: `sets` has `count` entries.
        unsafe { std::slice::from_raw_parts(sets, usize_from_u32(count)) }
    };
    let dyn_slice = if ndyn == 0 || dyn_off.is_null() {
        &[]
    } else {
        // SAFETY: `dyn_off` has `ndyn` entries.
        unsafe { std::slice::from_raw_parts(dyn_off, usize_from_u32(ndyn)) }
    };
    with_cs(e, |s| {
        s.record_bind_sets_from(
            nd_to_u64(layout),
            first,
            sets_slice.iter().map(|&set| nd_to_u64(set)),
            dyn_slice,
        );
    });
}

unsafe fn record_push_desc(
    e: &CmdEntry,
    variant: Option<PushDescVariant>,
    layout: VkPipelineLayout,
    set: u32,
    n: u32,
    w: *const VkWriteDescriptorSet,
) {
    let Some(var) = variant else {
        with_cs(e, |s| {
            s.mark_lost(
                "push descriptors without a vkCmdPushDescriptorSet entry point to replay them",
            );
        });
        return;
    };
    if nd_is_null(layout) {
        with_cs(e, |s| {
            s.mark_lost("push descriptors with a dynamic pipeline layout");
        });
        return;
    }
    // SAFETY: `w` has `n` valid `VkWriteDescriptorSet` entries.
    let Some(writes) = (unsafe { copy_push_writes(n, w) }) else {
        with_cs(e, |s| {
            s.mark_lost(
                "push descriptors of a type or with a pNext structure the shadow does not copy",
            );
        });
        return;
    };
    with_cs(e, |s| {
        s.record_push_desc(var, nd_to_u64(layout), set, writes);
    });
}

unsafe fn record_db_offsets(
    e: &CmdEntry,
    layout: VkPipelineLayout,
    first: u32,
    count: u32,
    idx: *const u32,
    off: *const VkDeviceSize,
) {
    let c = usize_from_u32(count);
    let indices = if c == 0 || idx.is_null() {
        &[]
    } else {
        // SAFETY: `idx` has `count` entries.
        unsafe { std::slice::from_raw_parts(idx, c) }
    };
    let offsets = if c == 0 || off.is_null() {
        &[]
    } else {
        // SAFETY: `off` has `count` entries.
        unsafe { std::slice::from_raw_parts(off, c) }
    };
    with_cs(e, |s| {
        s.record_db_offsets_slice(nd_to_u64(layout), first, indices, offsets);
    });
}

unsafe fn record_push(
    e: &CmdEntry,
    layout: VkPipelineLayout,
    stages: VkShaderStageFlags,
    offset: u32,
    size: u32,
    data: *const c_void,
) {
    let compute = (stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    let mut guard =
        e.cs.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !compute
        && !guard
            .as_ref()
            .is_some_and(CmdComputeState::has_compute_push)
    {
        return;
    }
    let st = guard.get_or_insert_with(CmdComputeState::new);
    let bytes = if size == 0 || data.is_null() {
        &[]
    } else {
        // SAFETY: `data` points to `size` readable push-constant bytes.
        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), usize_from_u32(size)) }
    };
    st.record_push_constants(nd_to_u64(layout), stages, offset, bytes);
    if compute {
        e.has_compute_push.store(true, Ordering::Relaxed);
    }
}

/// Re-record the app's compute pipeline, compute descriptor bindings, and push constants after
/// the HAL recorded an internal compute decode dispatch into `cb`.
#[expect(
    clippy::too_many_lines,
    reason = "sequential replay of all compute-state slots mirrors Vulkan command ordering"
)]
pub(crate) unsafe fn restore(d: &DeviceState, cb: VkCommandBuffer, who: &str) {
    let Some(e) = cmd_get(cb) else {
        return;
    };
    let guard =
        e.cs.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref s) = *guard else {
        return;
    };
    let bp = VK_PIPELINE_BIND_POINT_COMPUTE;
    match s.bound() {
        BoundCompute::None => {}
        BoundCompute::Pipeline(p) => {
            if let Some(f) = d.cs.CmdBindPipeline {
                // SAFETY: replaying app's previously bound compute pipeline.
                unsafe { f(cb, bp, u64_to_nd(p)) };
            }
        }
        BoundCompute::Shader(sh) => {
            if let Some(f) = d.cs.CmdBindShadersEXT {
                let st = VK_SHADER_STAGE_COMPUTE_BIT;
                let h: VkShaderEXT = u64_to_nd(sh);
                // SAFETY: replaying app's previously bound compute shader object.
                unsafe { f(cb, 1, &raw const st, &raw const h) };
            }
        }
    }
    for call in s.calls() {
        let layout: VkPipelineLayout = u64_to_nd(call.layout);
        match &call.kind {
            ShadowedCallKind::BindSets {
                sets,
                dynamic_offsets,
            } => {
                if let Some(f) = d.cs.CmdBindDescriptorSets {
                    let mut vk_sets = [nd_null::<VkDescriptorSet>(); CS_MAX_SETS];
                    let nsets = sets.len().min(CS_MAX_SETS);
                    for (dst, &src) in vk_sets.iter_mut().zip(sets.iter()).take(nsets) {
                        *dst = u64_to_nd(src);
                    }
                    let ndyn = u32::try_from(dynamic_offsets.len()).unwrap_or(u32::MAX);
                    // SAFETY: replaying shadowed compute descriptor set bindings.
                    unsafe {
                        f(
                            cb,
                            bp,
                            layout,
                            call.first,
                            call.count,
                            vk_sets.as_ptr(),
                            ndyn,
                            if ndyn == 0 {
                                std::ptr::null()
                            } else {
                                dynamic_offsets.as_ptr()
                            },
                        );
                    }
                }
            }
            ShadowedCallKind::PushDesc { variant, writes } => {
                let push_fn = match variant {
                    PushDescVariant::Core => d.cs.CmdPushDescriptorSet,
                    PushDescVariant::Khr => d.cs.CmdPushDescriptorSetKHR,
                };
                if let Some(f) = push_fn {
                    let mut inline_blocks: Vec<VkWriteDescriptorSetInlineUniformBlock> =
                        Vec::with_capacity(writes.len());
                    for w in writes {
                        if let PushWritePayload::InlineUniformBlock(ref data) = w.payload {
                            inline_blocks.push(VkWriteDescriptorSetInlineUniformBlock {
                                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
                                pNext: std::ptr::null(),
                                dataSize: u32::try_from(data.len()).unwrap_or(u32::MAX),
                                pData: data.as_ptr().cast(),
                            });
                        }
                    }
                    let mut ib_idx = 0usize;
                    let mut vk_writes: Vec<VkWriteDescriptorSet> = Vec::with_capacity(writes.len());
                    for w in writes {
                        let (p_next, p_img, p_buf, p_tbv) = match &w.payload {
                            PushWritePayload::Images(v) => (
                                std::ptr::null(),
                                v.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                            ),
                            PushWritePayload::Buffers(v) => (
                                std::ptr::null(),
                                std::ptr::null(),
                                v.as_ptr(),
                                std::ptr::null(),
                            ),
                            PushWritePayload::TexelBufferViews(v) => (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                v.as_ptr(),
                            ),
                            PushWritePayload::InlineUniformBlock(_) => {
                                let ptr: *const c_void = (&raw const inline_blocks[ib_idx]).cast();
                                ib_idx += 1;
                                (ptr, std::ptr::null(), std::ptr::null(), std::ptr::null())
                            }
                        };
                        vk_writes.push(VkWriteDescriptorSet {
                            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                            pNext: p_next,
                            dstSet: nd_null(),
                            dstBinding: w.dst_binding,
                            dstArrayElement: w.dst_array_element,
                            descriptorCount: w.descriptor_count,
                            descriptorType: w.descriptor_type,
                            pImageInfo: p_img,
                            pBufferInfo: p_buf,
                            pTexelBufferView: p_tbv,
                        });
                    }
                    let nw = u32::try_from(vk_writes.len()).unwrap_or(u32::MAX);
                    // SAFETY: `vk_writes`, `inline_blocks`, and `writes` payloads stay live across the call.
                    unsafe { f(cb, bp, layout, call.first, nw, vk_writes.as_ptr()) };
                }
            }
            ShadowedCallKind::DbOffsets { indices, offsets } => {
                if let Some(f) = d.cs.CmdSetDescriptorBufferOffsetsEXT {
                    // SAFETY: replaying shadowed descriptor buffer offsets.
                    unsafe {
                        f(
                            cb,
                            bp,
                            layout,
                            call.first,
                            call.count,
                            indices.as_ptr(),
                            offsets.as_ptr(),
                        );
                    }
                }
            }
            ShadowedCallKind::DbSamplers => {
                if let Some(f) = d.cs.CmdBindDescriptorBufferEmbeddedSamplersEXT {
                    // SAFETY: replaying shadowed embedded samplers.
                    unsafe { f(cb, bp, layout, call.first) };
                }
            }
        }
    }
    if let Some(push_fn) = d.cs.CmdPushConstants {
        for p in s.replay_pushes() {
            let sz = u32::try_from(p.data.len()).unwrap_or(u32::MAX);
            // SAFETY: replaying shadowed push constants.
            unsafe {
                push_fn(
                    cb,
                    u64_to_nd(p.layout),
                    p.stages,
                    p.offset,
                    sz,
                    p.data.as_ptr().cast(),
                );
            }
        }
    }
    if let Some(lost) = s.lost_reason() {
        log_err!(
            "{who}: command buffer {cb:p}: the app's compute state could not be fully restored \
             after the compressed-texture decode ({lost}); a later dispatch in this command \
             buffer that relies on it without rebinding reads disturbed state"
        );
    }
}

/// True while `cb` is recording inside `vkCmdBeginConditionalRenderingEXT..End`.
pub(crate) fn is_conditional(cb: VkCommandBuffer) -> bool {
    let Some(e) = cmd_get(cb) else {
        return false;
    };
    e.cs.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(CmdComputeState::is_conditional)
}

// ---- Intercepts ----

fn lookup_cmd(cb: VkCommandBuffer, fn_name: &str) -> Option<std::sync::Arc<CmdEntry>> {
    let e = cmd_get(cb);
    if e.is_none() {
        log_err!("{fn_name}({cb:p}): command buffer was not allocated through this HAL; dropped");
    }
    e
}

unsafe extern "C" fn cs_begin_command_buffer(
    cb: VkCommandBuffer,
    bi: *const VkCommandBufferBeginInfo,
) -> VkResult {
    guard_vk("vkBeginCommandBuffer", || {
        let Some(e) = cmd_get(cb) else {
            log_err!(
                "vkBeginCommandBuffer({cb:p}): command buffer was not allocated through this HAL \
                 -> VK_ERROR_OUT_OF_HOST_MEMORY"
            );
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        e.has_compute_push.store(false, Ordering::Relaxed);
        if let Some(ref mut s) = *e
            .cs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            s.reset();
        }
        let Some(f) = e.dev.cs.BeginCommandBuffer else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding `vkBeginCommandBuffer` to the ICD.
        unsafe { f(cb, bi) }
    })
}

unsafe extern "C" fn cs_create_command_pool(
    device: VkDevice,
    ci: *const VkCommandPoolCreateInfo,
    alloc: *const VkAllocationCallbacks,
    pool: *mut VkCommandPool,
) -> VkResult {
    guard_vk("vkCreateCommandPool", || {
        let Some(d) = device_get(device) else {
            log_err!("vkCreateCommandPool({device:p}): not a device created through this HAL");
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let Some(f) = d.cs.CreateCommandPool else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: forwarding `vkCreateCommandPool` to the ICD.
        let r = unsafe { f(device, ci, alloc, pool) };
        if r == VK_SUCCESS && !ci.is_null() && !pool.is_null() {
            // SAFETY: ICD wrote `*pool` and caller guarantees `ci` is valid.
            pool_put(unsafe { *pool }, unsafe { (*ci).queueFamilyIndex });
        }
        r
    })
}

unsafe extern "C" fn cs_cmd_bind_pipeline(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    p: VkPipeline,
) {
    guard_void("vkCmdBindPipeline", || {
        if bp != VK_PIPELINE_BIND_POINT_COMPUTE
            && let Some(Some(f)) = cmd_fast_extract(cb, |d| d.cs.CmdBindPipeline)
        {
            // SAFETY: forwarding non-compute pipeline bind directly to the ICD.
            unsafe { f(cb, bp, p) };
            return;
        }
        let Some(e) = lookup_cmd(cb, "vkCmdBindPipeline") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindPipeline {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, p) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            with_cs(&e, |s| s.bind_pipeline(nd_to_u64(p)));
        }
    });
}

unsafe extern "C" fn cs_cmd_bind_shaders_ext(
    cb: VkCommandBuffer,
    n: u32,
    st: *const VkShaderStageFlagBits,
    sh: *const VkShaderEXT,
) {
    guard_void("vkCmdBindShadersEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindShadersEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindShadersEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, n, st, sh) };
        }
        if !st.is_null() && n > 0 {
            let count = usize_from_u32(n);
            // SAFETY: `st` has `n` entries.
            let stages = unsafe { std::slice::from_raw_parts(st, count) };
            for (i, &stage) in stages.iter().enumerate() {
                if stage == VK_SHADER_STAGE_COMPUTE_BIT {
                    let shader = if sh.is_null() {
                        0
                    } else {
                        // SAFETY: `sh` has `n` entries when non-null and `i < n`.
                        let sh_ptr = unsafe { sh.add(i) };
                        // SAFETY: `sh_ptr` points to element `i` of the caller's `pShaders` array.
                        nd_to_u64(unsafe { *sh_ptr })
                    };
                    with_cs(&e, |s| s.bind_shader(shader));
                }
            }
        }
    });
}

unsafe extern "C" fn cs_cmd_bind_descriptor_sets(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    first: u32,
    count: u32,
    sets: *const VkDescriptorSet,
    ndyn: u32,
    dyn_off: *const u32,
) {
    guard_void("vkCmdBindDescriptorSets", || {
        if bp != VK_PIPELINE_BIND_POINT_COMPUTE
            && let Some(Some(f)) = cmd_fast_extract(cb, |d| d.cs.CmdBindDescriptorSets)
        {
            // SAFETY: forwarding non-compute descriptor bind directly to the ICD.
            unsafe { f(cb, bp, layout, first, count, sets, ndyn, dyn_off) };
            return;
        }
        let Some(e) = lookup_cmd(cb, "vkCmdBindDescriptorSets") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindDescriptorSets {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, layout, first, count, sets, ndyn, dyn_off) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            // SAFETY: `sets` and `dyn_off` are valid for the call.
            unsafe { record_bind(&e, layout, first, count, sets, ndyn, dyn_off) };
        }
    });
}

unsafe fn bind_sets2_shadow(e: &CmdEntry, info: *const VkBindDescriptorSetsInfo) {
    if info.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info` is valid.
    let i = unsafe { &*info };
    if (i.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0 {
        return;
    }
    if !i.pNext.is_null() {
        with_cs(e, |s| {
            s.mark_lost("vkCmdBindDescriptorSets2 with a pNext structure");
        });
        return;
    }
    // SAFETY: `i` arrays are valid for the call.
    unsafe {
        record_bind(
            e,
            i.layout,
            i.firstSet,
            i.descriptorSetCount,
            i.pDescriptorSets,
            i.dynamicOffsetCount,
            i.pDynamicOffsets,
        );
    }
}

unsafe extern "C" fn cs_cmd_bind_descriptor_sets2(
    cb: VkCommandBuffer,
    info: *const VkBindDescriptorSetsInfo,
) {
    guard_void("vkCmdBindDescriptorSets2", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindDescriptorSets2") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindDescriptorSets2 {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { bind_sets2_shadow(&e, info) };
    });
}

unsafe extern "C" fn cs_cmd_bind_descriptor_sets2_khr(
    cb: VkCommandBuffer,
    info: *const VkBindDescriptorSetsInfo,
) {
    guard_void("vkCmdBindDescriptorSets2KHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindDescriptorSets2KHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindDescriptorSets2KHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { bind_sets2_shadow(&e, info) };
    });
}

unsafe extern "C" fn cs_cmd_push_constants(
    cb: VkCommandBuffer,
    layout: VkPipelineLayout,
    st: VkShaderStageFlags,
    offset: u32,
    size: u32,
    data: *const c_void,
) {
    guard_void("vkCmdPushConstants", || {
        if (st & VK_SHADER_STAGE_COMPUTE_BIT) == 0
            && let Some((Some(f), false)) = cmd_fast_extract_entry(cb, |e| {
                (
                    e.dev.cs.CmdPushConstants,
                    e.has_compute_push.load(Ordering::Relaxed),
                )
            })
        {
            // SAFETY: forwarding non-compute push constants directly when no compute push state exists.
            unsafe { f(cb, layout, st, offset, size, data) };
            return;
        }
        let Some(e) = lookup_cmd(cb, "vkCmdPushConstants") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushConstants {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, layout, st, offset, size, data) };
        }
        // SAFETY: `data` has `size` readable bytes.
        unsafe { record_push(&e, layout, st, offset, size, data) };
    });
}

unsafe fn push2_shadow(e: &CmdEntry, info: *const VkPushConstantsInfo) {
    if info.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info` is valid.
    let i = unsafe { &*info };
    if !i.pNext.is_null() {
        let compute = (i.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        let has_prev =
            e.cs.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .is_some_and(CmdComputeState::has_compute_push);
        if compute || has_prev {
            with_cs(e, |s| {
                s.mark_lost("vkCmdPushConstants2 with a pNext structure");
            });
        }
        return;
    }
    // SAFETY: `i.pValues` has `i.size` readable bytes.
    unsafe { record_push(e, i.layout, i.stageFlags, i.offset, i.size, i.pValues) };
}

unsafe extern "C" fn cs_cmd_push_constants2(cb: VkCommandBuffer, info: *const VkPushConstantsInfo) {
    guard_void("vkCmdPushConstants2", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushConstants2") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushConstants2 {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { push2_shadow(&e, info) };
    });
}

unsafe extern "C" fn cs_cmd_push_constants2_khr(
    cb: VkCommandBuffer,
    info: *const VkPushConstantsInfo,
) {
    guard_void("vkCmdPushConstants2KHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushConstants2KHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushConstants2KHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { push2_shadow(&e, info) };
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    set: u32,
    n: u32,
    w: *const VkWriteDescriptorSet,
) {
    guard_void("vkCmdPushDescriptorSet", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSet") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSet {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, layout, set, n, w) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            let var = e.dev.cs.CmdPushDescriptorSet.map(|_| PushDescVariant::Core);
            // SAFETY: `w` has `n` valid entries.
            unsafe { record_push_desc(&e, var, layout, set, n, w) };
        }
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set_khr(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    set: u32,
    n: u32,
    w: *const VkWriteDescriptorSet,
) {
    guard_void("vkCmdPushDescriptorSetKHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSetKHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSetKHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, layout, set, n, w) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            let var = e
                .dev
                .cs
                .CmdPushDescriptorSetKHR
                .map(|_| PushDescVariant::Khr);
            // SAFETY: `w` has `n` valid entries.
            unsafe { record_push_desc(&e, var, layout, set, n, w) };
        }
    });
}

unsafe fn push_desc2_shadow(e: &CmdEntry, info: *const VkPushDescriptorSetInfo) {
    if info.is_null() {
        return;
    }
    // SAFETY: caller guarantees `info` is valid.
    let i = unsafe { &*info };
    if (i.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0 {
        return;
    }
    if !i.pNext.is_null() {
        with_cs(e, |s| {
            s.mark_lost("vkCmdPushDescriptorSet2 with a pNext structure");
        });
        return;
    }
    let var = if e.dev.cs.CmdPushDescriptorSet.is_some() {
        Some(PushDescVariant::Core)
    } else if e.dev.cs.CmdPushDescriptorSetKHR.is_some() {
        Some(PushDescVariant::Khr)
    } else {
        None
    };
    // SAFETY: `i.pDescriptorWrites` has `i.descriptorWriteCount` entries.
    unsafe {
        record_push_desc(
            e,
            var,
            i.layout,
            i.set,
            i.descriptorWriteCount,
            i.pDescriptorWrites,
        );
    }
}

unsafe extern "C" fn cs_cmd_push_descriptor_set2(
    cb: VkCommandBuffer,
    info: *const VkPushDescriptorSetInfo,
) {
    guard_void("vkCmdPushDescriptorSet2", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSet2") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSet2 {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { push_desc2_shadow(&e, info) };
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set2_khr(
    cb: VkCommandBuffer,
    info: *const VkPushDescriptorSetInfo,
) {
    guard_void("vkCmdPushDescriptorSet2KHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSet2KHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSet2KHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        // SAFETY: `info` is valid.
        unsafe { push_desc2_shadow(&e, info) };
    });
}

fn template_lost(e: &CmdEntry) {
    with_cs(e, |s| {
        s.mark_lost("push descriptors through a descriptor update template");
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set_with_template(
    cb: VkCommandBuffer,
    t: VkDescriptorUpdateTemplate,
    layout: VkPipelineLayout,
    set: u32,
    data: *const c_void,
) {
    guard_void("vkCmdPushDescriptorSetWithTemplate", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSetWithTemplate") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSetWithTemplate {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, t, layout, set, data) };
        }
        template_lost(&e);
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set_with_template_khr(
    cb: VkCommandBuffer,
    t: VkDescriptorUpdateTemplate,
    layout: VkPipelineLayout,
    set: u32,
    data: *const c_void,
) {
    guard_void("vkCmdPushDescriptorSetWithTemplateKHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSetWithTemplateKHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSetWithTemplateKHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, t, layout, set, data) };
        }
        template_lost(&e);
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set_with_template2(
    cb: VkCommandBuffer,
    info: *const VkPushDescriptorSetWithTemplateInfo,
) {
    guard_void("vkCmdPushDescriptorSetWithTemplate2", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSetWithTemplate2") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSetWithTemplate2 {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        template_lost(&e);
    });
}

unsafe extern "C" fn cs_cmd_push_descriptor_set_with_template2_khr(
    cb: VkCommandBuffer,
    info: *const VkPushDescriptorSetWithTemplateInfo,
) {
    guard_void("vkCmdPushDescriptorSetWithTemplate2KHR", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDescriptorSetWithTemplate2KHR") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDescriptorSetWithTemplate2KHR {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        template_lost(&e);
    });
}

unsafe extern "C" fn cs_cmd_set_descriptor_buffer_offsets_ext(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    first: u32,
    count: u32,
    idx: *const u32,
    off: *const VkDeviceSize,
) {
    guard_void("vkCmdSetDescriptorBufferOffsetsEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdSetDescriptorBufferOffsetsEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdSetDescriptorBufferOffsetsEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, layout, first, count, idx, off) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            // SAFETY: `idx` and `off` have `count` entries.
            unsafe { record_db_offsets(&e, layout, first, count, idx, off) };
        }
    });
}

unsafe extern "C" fn cs_cmd_set_descriptor_buffer_offsets2_ext(
    cb: VkCommandBuffer,
    info: *const VkSetDescriptorBufferOffsetsInfoEXT,
) {
    guard_void("vkCmdSetDescriptorBufferOffsets2EXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdSetDescriptorBufferOffsets2EXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdSetDescriptorBufferOffsets2EXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        if info.is_null() {
            return;
        }
        // SAFETY: caller guarantees `info` is valid.
        let i = unsafe { &*info };
        if (i.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0 {
            return;
        }
        if !i.pNext.is_null() {
            with_cs(&e, |s| {
                s.mark_lost("vkCmdSetDescriptorBufferOffsets2EXT with a pNext structure");
            });
            return;
        }
        // SAFETY: `i` arrays have `setCount` entries.
        unsafe {
            record_db_offsets(
                &e,
                i.layout,
                i.firstSet,
                i.setCount,
                i.pBufferIndices,
                i.pOffsets,
            );
        }
    });
}

unsafe extern "C" fn cs_cmd_bind_descriptor_buffer_embedded_samplers_ext(
    cb: VkCommandBuffer,
    bp: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    set: u32,
) {
    guard_void("vkCmdBindDescriptorBufferEmbeddedSamplersEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindDescriptorBufferEmbeddedSamplersEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindDescriptorBufferEmbeddedSamplersEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, bp, layout, set) };
        }
        if bp == VK_PIPELINE_BIND_POINT_COMPUTE {
            with_cs(&e, |s| s.record_db_samplers(nd_to_u64(layout), set));
        }
    });
}

unsafe extern "C" fn cs_cmd_bind_descriptor_buffer_embedded_samplers2_ext(
    cb: VkCommandBuffer,
    info: *const VkBindDescriptorBufferEmbeddedSamplersInfoEXT,
) {
    guard_void("vkCmdBindDescriptorBufferEmbeddedSamplers2EXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindDescriptorBufferEmbeddedSamplers2EXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        if info.is_null() {
            return;
        }
        // SAFETY: caller guarantees `info` is valid.
        let i = unsafe { &*info };
        if (i.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0 {
            return;
        }
        if !i.pNext.is_null() {
            with_cs(&e, |s| {
                s.mark_lost("vkCmdBindDescriptorBufferEmbeddedSamplers2EXT with a pNext structure");
            });
            return;
        }
        with_cs(&e, |s| s.record_db_samplers(nd_to_u64(i.layout), i.set));
    });
}

unsafe extern "C" fn cs_cmd_begin_conditional_rendering_ext(
    cb: VkCommandBuffer,
    info: *const VkConditionalRenderingBeginInfoEXT,
) {
    guard_void("vkCmdBeginConditionalRenderingEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBeginConditionalRenderingEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBeginConditionalRenderingEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        with_cs(&e, |s| s.set_conditional(true));
    });
}

unsafe extern "C" fn cs_cmd_end_conditional_rendering_ext(cb: VkCommandBuffer) {
    guard_void("vkCmdEndConditionalRenderingEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdEndConditionalRenderingEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdEndConditionalRenderingEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb) };
        }
        if let Some(ref mut s) = *e
            .cs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            s.set_conditional(false);
        }
    });
}

#[cfg(not(target_os = "android"))]
fn heap_lost(e: &CmdEntry) {
    with_cs(e, |s| {
        s.mark_lost(
            "descriptor heap state (VK_EXT_descriptor_heap), which the decode's descriptor-set \
             binding invalidates",
        );
    });
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn cs_cmd_bind_sampler_heap_ext(
    cb: VkCommandBuffer,
    info: *const VkBindHeapInfoEXT,
) {
    guard_void("vkCmdBindSamplerHeapEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindSamplerHeapEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindSamplerHeapEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        heap_lost(&e);
    });
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn cs_cmd_bind_resource_heap_ext(
    cb: VkCommandBuffer,
    info: *const VkBindHeapInfoEXT,
) {
    guard_void("vkCmdBindResourceHeapEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdBindResourceHeapEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdBindResourceHeapEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        heap_lost(&e);
    });
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn cs_cmd_push_data_ext(cb: VkCommandBuffer, info: *const VkPushDataInfoEXT) {
    guard_void("vkCmdPushDataEXT", || {
        let Some(e) = lookup_cmd(cb, "vkCmdPushDataEXT") else {
            return;
        };
        if let Some(f) = e.dev.cs.CmdPushDataEXT {
            // SAFETY: forwarding to ICD.
            unsafe { f(cb, info) };
        }
        heap_lost(&e);
    });
}

/// Look up a compute-state shadow intercept by Vulkan command name.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive flat dispatch table of all compute-state shadow intercepts"
)]
pub(crate) fn find_cs_entry(name: &str) -> Option<InterceptEntry> {
    macro_rules! cs_entry {
        ($cmd:literal, $fn_ident:ident, $ty:ty) => {
            if name == $cmd {
                let f: $ty = $fn_ident;
                // SAFETY: `$fn_ident` is a non-null `unsafe extern "C" fn` matching `$cmd`.
                let fn_ptr = unsafe { erase_vk_proc(f) };
                return Some(InterceptEntry {
                    fn_ptr,
                    kind: InterceptKind::Astc,
                    needs: Some($cmd),
                });
            }
        };
    }

    cs_entry!(
        "vkBeginCommandBuffer",
        cs_begin_command_buffer,
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult
    );
    cs_entry!(
        "vkCreateCommandPool",
        cs_create_command_pool,
        unsafe extern "C" fn(
            VkDevice,
            *const VkCommandPoolCreateInfo,
            *const VkAllocationCallbacks,
            *mut VkCommandPool,
        ) -> VkResult
    );
    cs_entry!(
        "vkCmdBindPipeline",
        cs_cmd_bind_pipeline,
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineBindPoint, VkPipeline)
    );
    cs_entry!(
        "vkCmdBindShadersEXT",
        cs_cmd_bind_shaders_ext,
        unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            *const VkShaderStageFlagBits,
            *const VkShaderEXT,
        )
    );
    cs_entry!(
        "vkCmdBindDescriptorSets",
        cs_cmd_bind_descriptor_sets,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineBindPoint,
            VkPipelineLayout,
            u32,
            u32,
            *const VkDescriptorSet,
            u32,
            *const u32,
        )
    );
    cs_entry!(
        "vkCmdBindDescriptorSets2",
        cs_cmd_bind_descriptor_sets2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBindDescriptorSetsInfo)
    );
    cs_entry!(
        "vkCmdBindDescriptorSets2KHR",
        cs_cmd_bind_descriptor_sets2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBindDescriptorSetsInfo)
    );
    cs_entry!(
        "vkCmdPushConstants",
        cs_cmd_push_constants,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineLayout,
            VkShaderStageFlags,
            u32,
            u32,
            *const c_void,
        )
    );
    cs_entry!(
        "vkCmdPushConstants2",
        cs_cmd_push_constants2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushConstantsInfo)
    );
    cs_entry!(
        "vkCmdPushConstants2KHR",
        cs_cmd_push_constants2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushConstantsInfo)
    );
    cs_entry!(
        "vkCmdPushDescriptorSet",
        cs_cmd_push_descriptor_set,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineBindPoint,
            VkPipelineLayout,
            u32,
            u32,
            *const VkWriteDescriptorSet,
        )
    );
    cs_entry!(
        "vkCmdPushDescriptorSetKHR",
        cs_cmd_push_descriptor_set_khr,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineBindPoint,
            VkPipelineLayout,
            u32,
            u32,
            *const VkWriteDescriptorSet,
        )
    );
    cs_entry!(
        "vkCmdPushDescriptorSet2",
        cs_cmd_push_descriptor_set2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushDescriptorSetInfo)
    );
    cs_entry!(
        "vkCmdPushDescriptorSet2KHR",
        cs_cmd_push_descriptor_set2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushDescriptorSetInfo)
    );
    cs_entry!(
        "vkCmdPushDescriptorSetWithTemplate",
        cs_cmd_push_descriptor_set_with_template,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkDescriptorUpdateTemplate,
            VkPipelineLayout,
            u32,
            *const c_void,
        )
    );
    cs_entry!(
        "vkCmdPushDescriptorSetWithTemplateKHR",
        cs_cmd_push_descriptor_set_with_template_khr,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkDescriptorUpdateTemplate,
            VkPipelineLayout,
            u32,
            *const c_void,
        )
    );
    cs_entry!(
        "vkCmdPushDescriptorSetWithTemplate2",
        cs_cmd_push_descriptor_set_with_template2,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushDescriptorSetWithTemplateInfo)
    );
    cs_entry!(
        "vkCmdPushDescriptorSetWithTemplate2KHR",
        cs_cmd_push_descriptor_set_with_template2_khr,
        unsafe extern "C" fn(VkCommandBuffer, *const VkPushDescriptorSetWithTemplateInfo)
    );
    cs_entry!(
        "vkCmdSetDescriptorBufferOffsetsEXT",
        cs_cmd_set_descriptor_buffer_offsets_ext,
        unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineBindPoint,
            VkPipelineLayout,
            u32,
            u32,
            *const u32,
            *const VkDeviceSize,
        )
    );
    cs_entry!(
        "vkCmdSetDescriptorBufferOffsets2EXT",
        cs_cmd_set_descriptor_buffer_offsets2_ext,
        unsafe extern "C" fn(VkCommandBuffer, *const VkSetDescriptorBufferOffsetsInfoEXT)
    );
    cs_entry!(
        "vkCmdBindDescriptorBufferEmbeddedSamplersEXT",
        cs_cmd_bind_descriptor_buffer_embedded_samplers_ext,
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, u32)
    );
    cs_entry!(
        "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT",
        cs_cmd_bind_descriptor_buffer_embedded_samplers2_ext,
        unsafe extern "C" fn(VkCommandBuffer, *const VkBindDescriptorBufferEmbeddedSamplersInfoEXT)
    );
    cs_entry!(
        "vkCmdBeginConditionalRenderingEXT",
        cs_cmd_begin_conditional_rendering_ext,
        unsafe extern "C" fn(VkCommandBuffer, *const VkConditionalRenderingBeginInfoEXT)
    );
    cs_entry!(
        "vkCmdEndConditionalRenderingEXT",
        cs_cmd_end_conditional_rendering_ext,
        unsafe extern "C" fn(VkCommandBuffer)
    );
    #[cfg(not(target_os = "android"))]
    {
        cs_entry!(
            "vkCmdBindSamplerHeapEXT",
            cs_cmd_bind_sampler_heap_ext,
            unsafe extern "C" fn(VkCommandBuffer, *const VkBindHeapInfoEXT)
        );
        cs_entry!(
            "vkCmdBindResourceHeapEXT",
            cs_cmd_bind_resource_heap_ext,
            unsafe extern "C" fn(VkCommandBuffer, *const VkBindHeapInfoEXT)
        );
        cs_entry!(
            "vkCmdPushDataEXT",
            cs_cmd_push_data_ext,
            unsafe extern "C" fn(VkCommandBuffer, *const VkPushDataInfoEXT)
        );
    }
    None
}
