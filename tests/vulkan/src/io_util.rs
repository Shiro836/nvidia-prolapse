// SPDX-License-Identifier: MIT
//! Pure output, alignment, C-string buffer, and SPIR-V validation utilities.
//!
//! `#![forbid(unsafe_code)]`; stateless, safe to call from any thread.
#![forbid(unsafe_code)]

use std::ffi::c_char;
use std::fmt;
use std::io::{self, Write as _};

/// Little-endian SPIR-V magic word (SPIR-V specification §3.1).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Write one formatted line to stdout and flush immediately (matches C line-buffered output).
pub fn outln(args: fmt::Arguments<'_>) {
    let mut out = io::stdout().lock();
    if writeln!(out, "{args}").is_ok() && out.flush().is_err() {
        // Broken stdout pipe on a test harness is non-fatal to diagnostic formatting.
    }
}

/// Write formatted text without a trailing newline to stdout and flush.
pub fn out(args: fmt::Arguments<'_>) {
    let mut out = io::stdout().lock();
    if write!(out, "{args}").is_ok() && out.flush().is_err() {
        // Broken stdout pipe on a test harness is non-fatal to diagnostic formatting.
    }
}

/// Write one formatted line to stderr and flush immediately.
pub fn errln(args: fmt::Arguments<'_>) {
    let mut err = io::stderr().lock();
    if writeln!(err, "{args}").is_ok() && err.flush().is_err() {
        // Broken stderr pipe is non-fatal to diagnostic formatting.
    }
}

/// Print `FAIL: <msg>` to stderr and exit with status 1.
pub fn die(msg: impl fmt::Display) -> ! {
    errln(format_args!("FAIL: {msg}"));
    std::process::exit(1);
}

/// Round `value` up to a multiple of `alignment` (`1..=1 MiB`).
///
/// # Errors
/// Returns an error string if `alignment` is zero, exceeds 1 MiB, or overflows `u64`.
pub fn align_up(value: u64, alignment: u64) -> Result<u64, &'static str> {
    if alignment == 0 || alignment > (1_u64 << 20) {
        return Err("invalid or excessive reported alignment");
    }
    value
        .checked_next_multiple_of(alignment)
        .ok_or("alignment overflow")
}

/// Validate raw SPIR-V file bytes and decode little-endian `u32` words.
///
/// # Errors
/// Returns an error string if the byte length is out of bounds, not a multiple of 4, or lacks the
/// little-endian SPIR-V magic word.
pub fn validate_spirv(bytes: &[u8]) -> Result<Vec<u32>, &'static str> {
    if bytes.len() < 20 || bytes.len() > 16 * 1024 * 1024 || !bytes.len().is_multiple_of(4) {
        return Err("invalid SPIR-V file length");
    }
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err("invalid SPIR-V file length");
    }
    let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
    if words.first().copied() != Some(SPIRV_MAGIC) {
        return Err("shader is not little-endian SPIR-V");
    }
    Ok(words)
}

/// Decode a fixed-size NUL-terminated C `char` buffer (such as `VkPhysicalDeviceProperties::deviceName`)
/// into a lossy Rust `String`.
pub fn cbuf_to_string(buf: &[c_char]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..len].iter().map(|&c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Compare a fixed-size NUL-terminated C `char` buffer with an ASCII/UTF-8 Rust string slice.
pub fn cbuf_eq(buf: &[c_char], expected: &str) -> bool {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let expected_bytes = expected.as_bytes();
    if len != expected_bytes.len() {
        return false;
    }
    buf[..len]
        .iter()
        .zip(expected_bytes)
        .all(|(&c, &b)| c.to_ne_bytes()[0] == b)
}

/// Extract major version from a packed Vulkan version (`VK_VERSION_MAJOR`).
pub const fn vk_version_major(version: u32) -> u32 {
    version >> 22
}

/// Extract minor version from a packed Vulkan version (`VK_VERSION_MINOR`).
pub const fn vk_version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3ff
}

/// Extract patch version from a packed Vulkan version (`VK_VERSION_PATCH`).
pub const fn vk_version_patch(version: u32) -> u32 {
    version & 0xfff
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_handles_boundaries() {
        assert_eq!(align_up(0, 64), Ok(0));
        assert_eq!(align_up(64, 64), Ok(64));
        assert_eq!(align_up(65, 64), Ok(128));
        assert!(align_up(64, 0).is_err());
        assert!(align_up(64, (1 << 20) + 1).is_err());
        assert!(align_up(u64::MAX, 16).is_err());
    }

    #[test]
    fn validate_spirv_checks_magic_and_length() {
        let mut good = Vec::new();
        for w in [SPIRV_MAGIC, 0x0001_0000, 0, 1, 0] {
            good.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(validate_spirv(&good).unwrap().len(), 5);
        assert!(validate_spirv(&good[..16]).is_err());
        assert!(validate_spirv(&good[..19]).is_err());
        let mut bad_magic = good.clone();
        bad_magic[0] = 0;
        assert!(validate_spirv(&bad_magic).is_err());
    }

    #[test]
    fn cbuf_helpers_match_and_truncate_at_nul() {
        let raw: [c_char; 8] = [
            c_char::from_ne_bytes(*b"N"),
            c_char::from_ne_bytes(*b"V"),
            c_char::from_ne_bytes(*b"K"),
            0,
            c_char::from_ne_bytes(*b"X"),
            0,
            0,
            0,
        ];
        assert_eq!(cbuf_to_string(&raw), "NVK");
        assert!(cbuf_eq(&raw, "NVK"));
        assert!(!cbuf_eq(&raw, "NVKX"));
        assert!(!cbuf_eq(&raw, "NV"));
    }

    #[test]
    fn vk_version_unpacking() {
        let v = (1_u32 << 22) | (3_u32 << 12) | 0x0113;
        assert_eq!(
            (
                vk_version_major(v),
                vk_version_minor(v),
                vk_version_patch(v)
            ),
            (1, 3, 275)
        );
    }
}
