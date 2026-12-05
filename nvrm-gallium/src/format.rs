// SPDX-License-Identifier: MIT
//! Safe wrappers around Mesa's `util_format_description` and format glue helpers.

use core::ffi::CStr;

use nvrm_logic::state::{FormatChannelMeta, VaFormat, va_format};
use nvrm_sys::{
    UTIL_FORMAT_COLORSPACE_SRGB, UTIL_FORMAT_COLORSPACE_YUV, UTIL_FORMAT_COLORSPACE_ZS,
    nvrm_mesa_format_get_depth_only, nvrm_mesa_format_get_num_planes, pipe_format,
    util_format_description, util_format_is_pure_integer,
};

/// Returns Mesa's static format description for `fmt`.
pub(crate) fn desc(fmt: pipe_format) -> &'static util_format_description {
    // SAFETY: `util_format_description` returns a pointer to Mesa's static format table.
    let ptr = unsafe { util_format_description(fmt) };
    assert!(!ptr.is_null(), "util_format_description returned null");
    // SAFETY: static table entry lives for `'static` and is immutable.
    unsafe { &*ptr }
}

/// Bytes per format block (`util_format_get_blocksize`).
#[inline]
pub(crate) fn blocksize(fmt: pipe_format) -> u32 {
    desc(fmt).block.bits / 8
}

/// Block width in pixels (`util_format_get_blockwidth`).
#[inline]
pub(crate) fn blockwidth(fmt: pipe_format) -> u32 {
    desc(fmt).block.width
}

/// Block height in pixels (`util_format_get_blockheight`).
#[inline]
pub(crate) fn blockheight(fmt: pipe_format) -> u32 {
    desc(fmt).block.height
}

/// Number of horizontal blocks covering `width` pixels (`util_format_get_nblocksx`).
#[inline]
pub(crate) fn nblocksx(fmt: pipe_format, width: u32) -> u32 {
    width.div_ceil(blockwidth(fmt))
}

/// Number of vertical blocks covering `height` pixels (`util_format_get_nblocksy`).
#[inline]
pub(crate) fn nblocksy(fmt: pipe_format, height: u32) -> u32 {
    height.div_ceil(blockheight(fmt))
}

/// Row stride in bytes for `width` pixels (`util_format_get_stride`).
#[inline]
pub(crate) fn stride(fmt: pipe_format, width: u32) -> u32 {
    nblocksx(fmt, width) * blocksize(fmt)
}

/// Returns true if `fmt` has sRGB colorspace.
#[inline]
pub(crate) fn is_srgb(fmt: pipe_format) -> bool {
    desc(fmt).colorspace == UTIL_FORMAT_COLORSPACE_SRGB
}

/// Returns true if `fmt` has YUV colorspace.
#[inline]
pub(crate) fn is_yuv(fmt: pipe_format) -> bool {
    desc(fmt).colorspace == UTIL_FORMAT_COLORSPACE_YUV
}

/// Returns true if `fmt` is a depth, stencil, or combined depth-stencil format.
#[inline]
pub(crate) fn is_depth_or_stencil(fmt: pipe_format) -> bool {
    desc(fmt).colorspace == UTIL_FORMAT_COLORSPACE_ZS
}

/// Returns true if `fmt` has both depth and stencil channels.
#[inline]
pub(crate) fn is_depth_and_stencil(fmt: pipe_format) -> bool {
    has_depth(fmt) && has_stencil(fmt)
}

/// Returns true if `fmt` contains a depth channel (`util_format_has_depth`).
#[inline]
pub(crate) fn has_depth(fmt: pipe_format) -> bool {
    let d = desc(fmt);
    d.colorspace == UTIL_FORMAT_COLORSPACE_ZS && d.swizzle[0] != 6 // PIPE_SWIZZLE_NONE
}

/// Returns true if `fmt` contains a stencil channel (`util_format_has_stencil`).
#[inline]
pub(crate) fn has_stencil(fmt: pipe_format) -> bool {
    let d = desc(fmt);
    d.colorspace == UTIL_FORMAT_COLORSPACE_ZS && d.swizzle[1] != 6 // PIPE_SWIZZLE_NONE
}

/// Returns true if `fmt` is a pure integer format.
#[inline]
pub(crate) fn is_pure_integer(fmt: pipe_format) -> bool {
    // SAFETY: pure table lookup in Mesa.
    unsafe { util_format_is_pure_integer(fmt) }
}

/// Returns the depth-only plane format of a depth/stencil format.
#[inline]
pub(crate) fn depth_only(fmt: pipe_format) -> pipe_format {
    // SAFETY: pure lookup wrapper in `nvrm_mesa_glue.c`.
    unsafe { nvrm_mesa_format_get_depth_only(fmt) }
}

/// Returns the plane count of `fmt` (e.g. 2 for NV12/P010).
#[inline]
pub(crate) fn num_planes(fmt: pipe_format) -> u32 {
    // SAFETY: pure lookup wrapper in `nvrm_mesa_glue.c`.
    unsafe { nvrm_mesa_format_get_num_planes(fmt) }
}

/// Short human-readable name of `fmt` (e.g. `"r8g8b8a8_unorm"`).
pub(crate) fn short_name(fmt: pipe_format) -> &'static str {
    let ptr = desc(fmt).short_name;
    if ptr.is_null() {
        return "<unknown>";
    }
    // SAFETY: `short_name` points to a static NUL-terminated string in Mesa's format table.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .unwrap_or("<non-utf8>")
}

/// Translates `fmt` into `SET_VERTEX_ATTRIBUTE_A` fields using `nvrm-logic`.
pub(crate) fn get_va_format(fmt: pipe_format) -> Option<VaFormat> {
    let d = desc(fmt);
    let ch = &d.channel[0];
    let meta = FormatChannelMeta {
        layout: d.layout,
        is_array: d.is_array() != 0,
        nr_channels: d.nr_channels(),
        swizzle: d.swizzle,
        ch_type: ch.type_(),
        ch_size: ch.size(),
        ch_normalized: ch.normalized() != 0,
        ch_pure_integer: ch.pure_integer() != 0,
    };
    va_format(fmt, &meta)
}
