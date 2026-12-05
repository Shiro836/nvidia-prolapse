// SPDX-License-Identifier: MIT
//! Vulkan `pNext` chain walking and copy-on-modify replacement (`chain_replace`).
//!
//! App-supplied `const` `pNext` chains are never mutated in place: only structs preceding the
//! replaced/removed node are copied into caller-owned 16-byte-aligned [`ChainStorage`], using
//! the per-target `hal_sys::stype_size` table, while the tail of the app's chain is shared.
//!
//! Stateless helpers; callable from any thread.

use std::ffi::c_void;

use hal_sys::{VkBaseInStructure, VkBaseOutStructure, VkStructureType};

use crate::diag::log_err;

/// Aligned scratch buffer holding copied prefix nodes of a rewritten `pNext` chain.
#[repr(C, align(16))]
pub(crate) struct ChainStorage<const N: usize> {
    buf: [u8; N],
}

impl<const N: usize> ChainStorage<N> {
    /// Allocate a zero-initialised scratch buffer on the stack.
    pub(crate) const fn new() -> Self {
        Self { buf: [0u8; N] }
    }
}

/// Find the first structure in a `const` `pNext` chain whose `sType == target`.
///
/// # Safety
/// `head` must be null or point to a valid Vulkan `VkBaseInStructure`-headed `pNext` chain
/// whose nodes stay valid for the call duration.
pub(crate) unsafe fn chain_find<T>(
    mut head: *const c_void,
    target: VkStructureType,
) -> Option<*const T> {
    while !head.is_null() {
        // SAFETY: caller guarantees each node in the chain begins with `VkBaseInStructure`.
        let node = unsafe { &*head.cast::<VkBaseInStructure>() };
        if node.sType == target {
            return Some(head.cast::<T>());
        }
        head = node.pNext.cast();
    }
    None
}

/// Find the first structure in a mutable `pNext` chain whose `sType == target`.
///
/// # Safety
/// `head` must be null or point to a valid mutable `VkBaseOutStructure`-headed `pNext` chain.
pub(crate) unsafe fn chain_find_mut<T>(
    mut head: *mut c_void,
    target: VkStructureType,
) -> Option<*mut T> {
    while !head.is_null() {
        // SAFETY: caller guarantees each node in the chain begins with `VkBaseOutStructure`.
        let node = unsafe { &mut *head.cast::<VkBaseOutStructure>() };
        if node.sType == target {
            return Some(head.cast::<T>());
        }
        head = node.pNext.cast();
    }
    None
}

/// Build a `pNext` chain equal to `head` with node `drop_node` removed (if non-null) and
/// caller-owned prefix `add_head` (whose tail `pNext` pointer slot is `add_tail_next`) prepended.
///
/// Copies only nodes strictly before `drop_node` into `storage`. Returns `None` (logged) when a
/// node before `drop_node` has an unknown `sType` or `storage` is too small.
///
/// # Safety
/// - `head` and `drop_node` must be null or valid pointers into the same `VkBaseInStructure` chain.
/// - `storage` must outlive the returned `pNext` pointer.
/// - If `add_head` is non-null, `add_tail_next` must be `Some` pointing to the writable `pNext`
///   field of the tail struct of `add_head`, which must also outlive the returned pointer.
pub(crate) unsafe fn chain_replace<const N: usize>(
    head: *const c_void,
    drop_node: *const c_void,
    add_head: *const c_void,
    add_tail_next: Option<&mut *const c_void>,
    storage: &mut ChainStorage<N>,
    who: &str,
) -> Option<*const c_void> {
    let rest: *const c_void = if drop_node.is_null() {
        head
    } else {
        // SAFETY: `drop_node` is non-null and valid per caller contract.
        unsafe { (*drop_node.cast::<VkBaseInStructure>()).pNext }.cast()
    };

    let mut first: *const c_void = std::ptr::null();
    let mut last: *mut VkBaseOutStructure = std::ptr::null_mut();
    let mut used: usize = 0;

    if !drop_node.is_null() {
        let mut cur = head;
        while !cur.is_null() && cur != drop_node {
            // SAFETY: `cur` walks nodes of the caller's valid `VkBaseInStructure` chain.
            let node = unsafe { &*cur.cast::<VkBaseInStructure>() };
            let sz = hal_sys::stype_size(node.sType);
            if sz == 0 {
                log_err!(
                    "{who}: structure sType {} is chained before the one the HAL must replace and \
                     is unknown to this build ({}); the call cannot be translated",
                    node.sType,
                    hal_logic::registry::REGISTRY_VERSION
                );
                return None;
            }
            used = (used + 15) & !15usize;
            if used.checked_add(sz).is_none_or(|end| end > N) {
                log_err!("{who}: pNext chain too long to copy ({N} bytes of storage)");
                return None;
            }
            let dst = storage.buf.as_mut_ptr();
            // SAFETY: `used` is 16-byte aligned and `used + sz <= N` inside `storage.buf`.
            let dst_node = unsafe { dst.add(used) };
            // SAFETY: `cur` holds a struct of `sz` bytes (`stype_size`) and `dst_node` does not overlap.
            unsafe { std::ptr::copy_nonoverlapping(cur.cast::<u8>(), dst_node, sz) };
            used += sz;
            #[expect(
                clippy::cast_ptr_alignment,
                reason = "ChainStorage is 16-byte aligned and used is rounded up to a 16-byte boundary"
            )]
            let copied = dst_node.cast::<VkBaseOutStructure>();
            if last.is_null() {
                first = copied.cast_const().cast();
            } else {
                // SAFETY: `last` points to the previous copied node inside `storage`.
                unsafe { (*last).pNext = copied };
            }
            last = copied;
            cur = node.pNext.cast();
        }
    }

    if last.is_null() {
        first = rest;
    } else {
        // SAFETY: `last` points to the final copied node inside `storage`; linking `rest` preserves
        // the caller's read-only tail without mutating any app struct.
        unsafe { (*last).pNext = rest.cast_mut().cast() };
    }

    if add_head.is_null() {
        Some(first)
    } else {
        if let Some(tail) = add_tail_next {
            *tail = first;
        }
        Some(add_head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hal_sys::{
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, VkExternalMemoryBufferCreateInfo,
        VkMemoryDedicatedAllocateInfo,
    };

    #[test]
    fn chain_replace_drops_middle_node_without_mutating_input() {
        let tail = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: 1,
        };
        let middle = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: (&raw const tail).cast(),
            image: crate::nd::nd_null(),
            buffer: crate::nd::nd_null(),
        };
        let head = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: (&raw const middle).cast(),
            handleTypes: 2,
        };
        let mut storage = ChainStorage::<512>::new();
        // SAFETY: `head -> middle -> tail` is a valid stack-allocated Vulkan chain.
        let out = unsafe {
            chain_replace(
                (&raw const head).cast(),
                (&raw const middle).cast(),
                std::ptr::null(),
                None,
                &mut storage,
                "test",
            )
        }
        .expect("replace succeeds");
        // Original chain must remain untouched.
        assert_eq!(head.pNext, (&raw const middle).cast());
        // New chain has copied head pointing straight to tail.
        // SAFETY: `out` points into `storage` at a valid `VkExternalMemoryBufferCreateInfo`.
        let new_head = unsafe { &*out.cast::<VkExternalMemoryBufferCreateInfo>() };
        assert_eq!(new_head.handleTypes, 2);
        assert_eq!(new_head.pNext, (&raw const tail).cast());
    }
}
