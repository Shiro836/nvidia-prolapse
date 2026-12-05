// SPDX-License-Identifier: MIT
//! Safe base-pointer recovery for `#[repr(C)]` Gallium objects (`pipe_screen`,
//! `pipe_context`, `pipe_resource`, `pipe_sampler_view`, `pipe_stream_output_target`,
//! `pipe_transfer`).
//!
//! Every Gallium object allocated by this driver embeds Mesa's C struct at offset 0 of a
//! `#[repr(C)]` Rust struct allocated via `Box::into_raw`. Unit tests below exercise this
//! recovery natively and under Miri without touching Mesa or RM symbols.

use core::ptr::NonNull;

/// Marker trait for a `#[repr(C)]` driver object whose first field is `Self::Base`.
///
/// # Safety
/// `Self` MUST be `#[repr(C)]` with `Self::Base` as its first field at offset 0, and every
/// pointer passed to [`from_base`], [`from_base_mut`], or [`take_from_base`] MUST originate
/// from `Box::into_raw(Box::new(Self { ... }))` in this driver.
pub(crate) unsafe trait BaseObject: Sized {
    /// Mesa C base struct at offset 0.
    type Base;
}

/// Allocates `obj` on the Rust heap and returns a pointer to its embedded Mesa base struct.
pub(crate) fn into_base_ptr<T: BaseObject>(obj: T) -> *mut T::Base {
    into_base_ptr_box(Box::new(obj))
}

/// Leaks an already heap-allocated `Box<T>` without moving it, returning its Mesa base pointer.
pub(crate) fn into_base_ptr_box<T: BaseObject>(boxed: Box<T>) -> *mut T::Base {
    Box::into_raw(boxed).cast::<T::Base>()
}

/// Recovers a shared reference to `T` from a non-null Mesa base pointer.
///
/// # Safety
/// `base` must be null or point to a live `T` created by [`into_base_ptr`] that is not
/// concurrently mutated for `'a`.
pub(crate) unsafe fn from_base<'a, T: BaseObject>(base: *const T::Base) -> Option<&'a T> {
    let nn = NonNull::new(base.cast_mut())?.cast::<T>();
    // SAFETY: `base` is live and points to offset 0 of a `#[repr(C)]` `T` (trait + caller).
    Some(unsafe { nn.as_ref() })
}

/// Recovers an exclusive reference to `T` from a non-null Mesa base pointer.
///
/// # Safety
/// `base` must be null or point to a live `T` created by [`into_base_ptr`] with exclusive
/// access for `'a` (Mesa serializes calls per context/object).
pub(crate) unsafe fn from_base_mut<'a, T: BaseObject>(base: *mut T::Base) -> Option<&'a mut T> {
    let mut nn = NonNull::new(base)?.cast::<T>();
    // SAFETY: `base` is live and points to offset 0 of a `#[repr(C)]` `T` (trait + caller).
    Some(unsafe { nn.as_mut() })
}

/// Reclaims ownership of `T` from a Mesa base pointer so it can be dropped.
///
/// # Safety
/// `base` must be null or point to a live `T` created by [`into_base_ptr`] that will not be
/// accessed again after this call.
pub(crate) unsafe fn take_from_base<T: BaseObject>(base: *mut T::Base) -> Option<Box<T>> {
    let nn = NonNull::new(base)?.cast::<T>();
    // SAFETY: `base` was produced by `Box::into_raw` of `T` and is never used again (caller).
    Some(unsafe { Box::from_raw(nn.as_ptr()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct DummyBase {
        tag: u32,
    }

    #[repr(C)]
    struct DummyObj {
        base: DummyBase,
        payload: u64,
    }

    // SAFETY: `#[repr(C)]` with `DummyBase` at offset 0.
    unsafe impl BaseObject for DummyObj {
        type Base = DummyBase;
    }

    #[test]
    fn null_pointers_yield_none() {
        // SAFETY: null pointer.
        assert!(unsafe { from_base::<DummyObj>(core::ptr::null()) }.is_none());
        // SAFETY: null pointer.
        assert!(unsafe { from_base_mut::<DummyObj>(core::ptr::null_mut()) }.is_none());
        // SAFETY: null pointer.
        assert!(unsafe { take_from_base::<DummyObj>(core::ptr::null_mut()) }.is_none());
    }

    #[test]
    fn roundtrip_box_into_base_and_take_back() {
        let ptr = into_base_ptr(DummyObj {
            base: DummyBase { tag: 42 },
            payload: 0x1234_5678,
        });
        // SAFETY: live pointer from `into_base_ptr`.
        let m = unsafe { from_base_mut::<DummyObj>(ptr) }.expect("valid ptr");
        assert_eq!(m.base.tag, 42);
        m.payload += 1;
        // SAFETY: live pointer, no concurrent mutable alias.
        let r = unsafe { from_base::<DummyObj>(ptr) }.expect("valid ptr");
        assert_eq!(r.payload, 0x1234_5679);
        // SAFETY: last use of pointer.
        let owned = unsafe { take_from_base::<DummyObj>(ptr) }.expect("valid ptr");
        assert_eq!(owned.payload, 0x1234_5679);
    }
}
