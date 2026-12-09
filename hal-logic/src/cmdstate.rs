// SPDX-License-Identifier: MIT
//! Pure compute-state shadow state machine for compressed-texture decode dispatches.
//!
//! Tracks the last bound compute pipeline or shader object, the still-effective compute
//! descriptor-set bindings (owning sets `0..32` in recording order), push-constant updates since
//! the first compute-stage update, conditional rendering state, and any non-replayable state
//! reason. Completely independent of raw pointers and C heap bookkeeping.
//!
//! Single-command-buffer state (`CmdComputeState`); callers ensure Vulkan's external
//! synchronisation rules on command-buffer recording.

use hal_sys::{
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
    VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
    VK_SHADER_STAGE_COMPUTE_BIT, VkBufferView, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorType, VkDeviceSize, VkShaderStageFlags,
};
use nv_rm_core::conv::usize_from_u32;

/// Maximum number of descriptor set indices tracked by the shadow.
pub const CS_MAX_SETS: usize = 32;

/// Maximum distinct push-constant updates tracked per recording.
pub const CS_MAX_PUSH: usize = 32;

/// Bound compute shader or pipeline at the `VK_PIPELINE_BIND_POINT_COMPUTE` bind point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoundCompute {
    /// Nothing bound yet since `vkBeginCommandBuffer`.
    #[default]
    None,
    /// `vkCmdBindPipeline(COMPUTE, handle)`.
    Pipeline(u64),
    /// `vkCmdBindShadersEXT(COMPUTE, handle)`.
    Shader(u64),
}

/// Deep-copied payload of one `VkWriteDescriptorSet` for `vkCmdPushDescriptorSet` replay.
#[derive(Debug, Clone)]
pub enum PushWritePayload {
    /// Image descriptors (`SAMPLER`, `COMBINED_IMAGE_SAMPLER`, `SAMPLED_IMAGE`, `STORAGE_IMAGE`,
    /// `INPUT_ATTACHMENT`).
    Images(Vec<VkDescriptorImageInfo>),
    /// Texel buffer view descriptors (`UNIFORM_TEXEL_BUFFER`, `STORAGE_TEXEL_BUFFER`).
    TexelBufferViews(Vec<VkBufferView>),
    /// Buffer descriptors (`UNIFORM_BUFFER*`, `STORAGE_BUFFER*`).
    Buffers(Vec<VkDescriptorBufferInfo>),
    /// Inline uniform block bytes (`VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK`).
    InlineUniformBlock(Vec<u8>),
}

/// Owned representation of one `VkWriteDescriptorSet` entry.
#[derive(Debug, Clone)]
pub struct ShadowedPushWrite {
    /// Target binding index.
    pub dst_binding: u32,
    /// Starting array element.
    pub dst_array_element: u32,
    /// Descriptor count (or byte size for inline uniform blocks).
    pub descriptor_count: u32,
    /// Descriptor type.
    pub descriptor_type: VkDescriptorType,
    /// Deep-copied payload.
    pub payload: PushWritePayload,
}

/// Which `vkCmdPushDescriptorSet` entry-point variant recorded the push-descriptor call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushDescVariant {
    /// Core `vkCmdPushDescriptorSet` (Vulkan 1.4).
    Core,
    /// Extension `vkCmdPushDescriptorSetKHR`.
    Khr,
}

/// One live compute descriptor-binding call in recording order.
#[derive(Debug, Clone)]
pub enum ShadowedCallKind {
    /// `vkCmdBindDescriptorSets[2]`.
    BindSets {
        /// Non-dispatchable `VkDescriptorSet` handles as 64-bit keys.
        sets: Vec<u64>,
        /// Dynamic offsets.
        dynamic_offsets: Vec<u32>,
    },
    /// `vkCmdPushDescriptorSet[2][KHR]`.
    PushDesc {
        /// Which ICD entry point replays this push.
        variant: PushDescVariant,
        /// Deep-copied descriptor writes.
        writes: Vec<ShadowedPushWrite>,
    },
    /// `vkCmdSetDescriptorBufferOffsets[2]EXT`.
    DbOffsets {
        /// Buffer indices.
        indices: Vec<u32>,
        /// Byte offsets.
        offsets: Vec<VkDeviceSize>,
    },
    /// `vkCmdBindDescriptorBufferEmbeddedSamplers[2]EXT`.
    DbSamplers,
}

/// One live descriptor-set binding entry tracked by [`CmdComputeState`].
#[derive(Debug, Clone)]
pub struct ShadowedCall {
    /// Monotonic id used for ownership tracking across `owner[0..32]`.
    id: u64,
    /// `VkPipelineLayout` handle key.
    pub layout: u64,
    /// First descriptor set index.
    pub first: u32,
    /// Number of descriptor sets bound (`[first, first + count)`).
    pub count: u32,
    /// Number of set slots this call still owns.
    refs: u32,
    /// Call-specific payload.
    pub kind: ShadowedCallKind,
}

/// One recorded push-constant update.
#[derive(Debug, Clone)]
pub struct ShadowedPushConstant {
    /// `VkPipelineLayout` handle key.
    pub layout: u64,
    /// Shader stages updated.
    pub stages: VkShaderStageFlags,
    /// Byte offset.
    pub offset: u32,
    /// Copied push-constant bytes.
    pub data: Vec<u8>,
}

/// Category of `VkWriteDescriptorSet` supported by the push-descriptor deep copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritePayloadKind {
    /// Image info array.
    Image,
    /// Texel buffer view array.
    TexelBuffer,
    /// Buffer info array.
    Buffer,
    /// Inline uniform block (`pNext` struct).
    InlineUniformBlock,
}

/// Classify a `VkDescriptorType` for push-descriptor shadowing.
pub const fn classify_write_type(ty: VkDescriptorType) -> Option<WritePayloadKind> {
    match ty {
        VK_DESCRIPTOR_TYPE_SAMPLER
        | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => Some(WritePayloadKind::Image),
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
            Some(WritePayloadKind::TexelBuffer)
        }
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
        | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => Some(WritePayloadKind::Buffer),
        VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => Some(WritePayloadKind::InlineUniformBlock),
        _ => None,
    }
}

/// Per-command-buffer shadowed compute state.
///
/// Retains freed inner `Vec` buffers in pools across overwrites and `reset()`
/// so steady-state command recording performs zero heap allocations per bind
/// or push-constant update.
#[derive(Debug, Default)]
pub struct CmdComputeState {
    bound: BoundCompute,
    owner: [Option<u64>; CS_MAX_SETS],
    calls: Vec<ShadowedCall>,
    next_id: u64,
    pushes: Vec<ShadowedPushConstant>,
    push_compute: bool,
    conditional: bool,
    lost: Option<&'static str>,
    sets_pool: Vec<Vec<u64>>,
    dyn_pool: Vec<Vec<u32>>,
    db_idx_pool: Vec<Vec<u32>>,
    db_off_pool: Vec<Vec<VkDeviceSize>>,
    push_buf_pool: Vec<Vec<u8>>,
}

impl CmdComputeState {
    /// Create a fresh empty compute-state shadow.
    pub const fn new() -> Self {
        Self {
            bound: BoundCompute::None,
            owner: [None; CS_MAX_SETS],
            calls: Vec::new(),
            next_id: 1,
            pushes: Vec::new(),
            push_compute: false,
            conditional: false,
            lost: None,
            sets_pool: Vec::new(),
            dyn_pool: Vec::new(),
            db_idx_pool: Vec::new(),
            db_off_pool: Vec::new(),
            push_buf_pool: Vec::new(),
        }
    }

    fn recycle_call(&mut self, call: ShadowedCall) {
        match call.kind {
            ShadowedCallKind::BindSets {
                mut sets,
                mut dynamic_offsets,
            } => {
                if sets.capacity() > 0 {
                    sets.clear();
                    self.sets_pool.push(sets);
                }
                if dynamic_offsets.capacity() > 0 {
                    dynamic_offsets.clear();
                    self.dyn_pool.push(dynamic_offsets);
                }
            }
            ShadowedCallKind::DbOffsets {
                mut indices,
                mut offsets,
            } => {
                if indices.capacity() > 0 {
                    indices.clear();
                    self.db_idx_pool.push(indices);
                }
                if offsets.capacity() > 0 {
                    offsets.clear();
                    self.db_off_pool.push(offsets);
                }
            }
            ShadowedCallKind::PushDesc { .. } | ShadowedCallKind::DbSamplers => {}
        }
    }

    /// Clear all shadowed state on `vkBeginCommandBuffer`, retaining inner
    /// buffer capacities for zero-allocation reuse in the next recording.
    pub fn reset(&mut self) {
        self.bound = BoundCompute::None;
        self.owner = [None; CS_MAX_SETS];
        while let Some(call) = self.calls.pop() {
            self.recycle_call(call);
        }
        while let Some(mut push) = self.pushes.pop() {
            if push.data.capacity() > 0 {
                push.data.clear();
                self.push_buf_pool.push(push.data);
            }
        }
        self.push_compute = false;
        self.conditional = false;
        self.lost = None;
    }

    /// Currently bound compute pipeline or shader object.
    pub const fn bound(&self) -> BoundCompute {
        self.bound
    }

    /// Live compute descriptor-set calls in recording order.
    pub fn calls(&self) -> &[ShadowedCall] {
        &self.calls
    }

    /// Push-constant updates to replay (starting from the first compute-stage update).
    pub fn replay_pushes(&self) -> &[ShadowedPushConstant] {
        let first = self
            .pushes
            .iter()
            .position(|p| (p.stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0)
            .unwrap_or(self.pushes.len());
        &self.pushes[first..]
    }

    /// True if any compute-stage push constant has been recorded since `reset`.
    pub const fn has_compute_push(&self) -> bool {
        self.push_compute
    }

    /// True while inside `vkCmdBeginConditionalRenderingEXT..End`.
    pub const fn is_conditional(&self) -> bool {
        self.conditional
    }

    /// First non-replayable state reason recorded, if any.
    pub const fn lost_reason(&self) -> Option<&'static str> {
        self.lost
    }

    /// Record the first reason why compute state cannot be fully replayed.
    pub fn mark_lost(&mut self, reason: &'static str) {
        if self.lost.is_none() {
            self.lost = Some(reason);
        }
    }

    /// Record `vkCmdBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)`.
    pub fn bind_pipeline(&mut self, pipeline: u64) {
        self.bound = BoundCompute::Pipeline(pipeline);
    }

    /// Record `vkCmdBindShadersEXT(VK_SHADER_STAGE_COMPUTE_BIT, shader)`.
    pub fn bind_shader(&mut self, shader: u64) {
        self.bound = BoundCompute::Shader(shader);
    }

    /// Update conditional rendering active flag.
    pub fn set_conditional(&mut self, active: bool) {
        self.conditional = active;
    }

    fn insert_call(&mut self, layout: u64, first: u32, count: u32, kind: ShadowedCallKind) {
        let first_u = usize_from_u32(first);
        let count_u = usize_from_u32(count);
        if count == 0 || first_u >= CS_MAX_SETS || count_u > CS_MAX_SETS - first_u {
            self.mark_lost("a descriptor set index beyond 32");
            return;
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        for slot_idx in first_u..first_u + count_u {
            if let Some(old_id) = self.owner[slot_idx].replace(id)
                && let Some(pos) = self.calls.iter().position(|c| c.id == old_id)
            {
                self.calls[pos].refs -= 1;
                if self.calls[pos].refs == 0 {
                    let removed = self.calls.remove(pos);
                    self.recycle_call(removed);
                }
            }
        }
        self.calls.push(ShadowedCall {
            id,
            layout,
            first,
            count,
            refs: count,
            kind,
        });
    }

    /// Record `vkCmdBindDescriptorSets[2]` for the compute bind point without
    /// allocating when recycled scratch buffers are available.
    pub fn record_bind_sets_from<I>(
        &mut self,
        layout: u64,
        first: u32,
        sets_iter: I,
        dynamic_offsets: &[u32],
    ) where
        I: ExactSizeIterator<Item = u64>,
    {
        if layout == 0 {
            self.mark_lost(
                "a descriptor-set binding with a dynamic pipeline layout \
                 (VkPipelineLayoutCreateInfo in pNext)",
            );
            return;
        }
        let Ok(count) = u32::try_from(sets_iter.len()) else {
            self.mark_lost("a descriptor set index beyond 32");
            return;
        };
        let mut sets = self.sets_pool.pop().unwrap_or_default();
        sets.clear();
        sets.extend(sets_iter);
        let mut dyn_vec = if dynamic_offsets.is_empty() {
            Vec::new()
        } else {
            let mut v = self.dyn_pool.pop().unwrap_or_default();
            v.clear();
            v.extend_from_slice(dynamic_offsets);
            v
        };
        if dyn_vec.is_empty() && dyn_vec.capacity() > 0 {
            self.dyn_pool.push(dyn_vec);
            dyn_vec = Vec::new();
        }
        self.insert_call(
            layout,
            first,
            count,
            ShadowedCallKind::BindSets {
                sets,
                dynamic_offsets: dyn_vec,
            },
        );
    }

    /// Record `vkCmdBindDescriptorSets[2]` for the compute bind point.
    pub fn record_bind_sets(
        &mut self,
        layout: u64,
        first: u32,
        sets: &[u64],
        dynamic_offsets: &[u32],
    ) {
        self.record_bind_sets_from(layout, first, sets.iter().copied(), dynamic_offsets);
    }

    /// Record `vkCmdPushDescriptorSet[2]` for the compute bind point.
    pub fn record_push_desc(
        &mut self,
        variant: PushDescVariant,
        layout: u64,
        set: u32,
        writes: Vec<ShadowedPushWrite>,
    ) {
        if layout == 0 {
            self.mark_lost("push descriptors with a dynamic pipeline layout");
            return;
        }
        self.insert_call(
            layout,
            set,
            1,
            ShadowedCallKind::PushDesc { variant, writes },
        );
    }

    /// Record `vkCmdSetDescriptorBufferOffsets[2]EXT` for the compute bind point
    /// from slices, reusing pooled capacity.
    pub fn record_db_offsets_slice(
        &mut self,
        layout: u64,
        first: u32,
        indices: &[u32],
        offsets: &[VkDeviceSize],
    ) {
        if layout == 0 {
            self.mark_lost("descriptor buffer offsets with a dynamic pipeline layout");
            return;
        }
        let Ok(count) = u32::try_from(indices.len()) else {
            self.mark_lost("a descriptor set index beyond 32");
            return;
        };
        let mut idx_vec = self.db_idx_pool.pop().unwrap_or_default();
        idx_vec.clear();
        idx_vec.extend_from_slice(indices);
        let mut off_vec = self.db_off_pool.pop().unwrap_or_default();
        off_vec.clear();
        off_vec.extend_from_slice(offsets);
        self.insert_call(
            layout,
            first,
            count,
            ShadowedCallKind::DbOffsets {
                indices: idx_vec,
                offsets: off_vec,
            },
        );
    }

    /// Record `vkCmdSetDescriptorBufferOffsets[2]EXT` for the compute bind point.
    pub fn record_db_offsets(
        &mut self,
        layout: u64,
        first: u32,
        indices: &[u32],
        offsets: &[VkDeviceSize],
    ) {
        self.record_db_offsets_slice(layout, first, indices, offsets);
    }

    /// Record `vkCmdBindDescriptorBufferEmbeddedSamplers[2]EXT` for the compute bind point.
    pub fn record_db_samplers(&mut self, layout: u64, set: u32) {
        if layout == 0 {
            self.mark_lost("embedded descriptor buffer samplers with a dynamic pipeline layout");
            return;
        }
        self.insert_call(layout, set, 1, ShadowedCallKind::DbSamplers);
    }

    /// Record a `vkCmdPushConstants[2]` update.
    pub fn record_push_constants(
        &mut self,
        layout: u64,
        stages: VkShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) {
        let compute = (stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if !compute && !self.push_compute {
            return;
        }
        if layout == 0 {
            self.mark_lost("push constants with a dynamic pipeline layout");
            return;
        }
        self.push_compute |= compute;
        if let Some(pos) = self.pushes.iter().position(|p| {
            p.layout == layout
                && p.stages == stages
                && p.offset == offset
                && p.data.len() == data.len()
        }) {
            let mut existing = self.pushes.remove(pos);
            existing.data.copy_from_slice(data);
            self.pushes.push(existing);
            return;
        }
        if self.pushes.len() == CS_MAX_PUSH {
            self.mark_lost("more than 32 distinct push-constant updates");
            return;
        }
        let mut buf = self.push_buf_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(data);
        self.pushes.push(ShadowedPushConstant {
            layout,
            stages,
            offset,
            data: buf,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hal_sys::VK_SHADER_STAGE_VERTEX_BIT;

    #[test]
    fn overwritten_descriptor_set_calls_are_pruned() {
        let mut s = CmdComputeState::new();
        s.bind_pipeline(0x10);
        s.record_bind_sets(0x100, 0, &[1, 2], &[]);
        s.record_bind_sets(0x100, 2, &[3], &[]);
        assert_eq!(s.calls().len(), 2);
        // Overwrite sets 0 and 1 -> first call loses all refs and is dropped
        s.record_bind_sets(0x200, 0, &[10, 11], &[]);
        assert_eq!(s.calls().len(), 2);
        assert_eq!(s.calls()[0].first, 2);
        assert_eq!(s.calls()[1].first, 0);
        assert_eq!(s.calls()[1].layout, 0x200);
    }

    #[test]
    fn push_constants_ignore_graphics_until_compute_and_deduplicate() {
        let mut s = CmdComputeState::new();
        s.record_push_constants(1, VK_SHADER_STAGE_VERTEX_BIT, 0, &[1, 2, 3, 4]);
        assert!(s.replay_pushes().is_empty());

        s.record_push_constants(1, VK_SHADER_STAGE_COMPUTE_BIT, 0, &[5, 6, 7, 8]);
        s.record_push_constants(1, VK_SHADER_STAGE_VERTEX_BIT, 4, &[9, 10, 11, 12]);
        assert_eq!(s.replay_pushes().len(), 2);

        // Updating the earlier compute push moves it to the end; replay starts at the first compute entry.
        s.record_push_constants(1, VK_SHADER_STAGE_COMPUTE_BIT, 0, &[13, 14, 15, 16]);
        let p = s.replay_pushes();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].stages, VK_SHADER_STAGE_COMPUTE_BIT);
        assert_eq!(p[0].data, &[13, 14, 15, 16]);
    }
}
