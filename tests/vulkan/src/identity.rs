// SPDX-License-Identifier: MIT
//! Process driver identity checks from `/proc/self/maps` (`--expect-driver MODE`).
//!
//! Pure text parsing (`#![forbid(unsafe_code)]`); no global state, usable from any thread.
#![forbid(unsafe_code)]

use std::fs;
use std::io;

use crate::io_util::outln;

/// Expected Vulkan driver stack mapped into the current process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectDriver {
    /// Source-built stack: no proprietary NVIDIA userspace library or glibc-compat shim mapped.
    NvidiaProlapse,
    /// Proprietary NVIDIA driver via glibc-compat shims (`libEGL_nvidia.so.*` and `libnvglibc.so`),
    /// with none of the source-built stack mapped.
    GlibcShim,
}

impl ExpectDriver {
    /// Parse `--expect-driver` CLI argument (`nvidia-prolapse` or `glibc-shim`).
    ///
    /// # Errors
    /// Returns an error message if `s` is neither `"nvidia-prolapse"` nor `"glibc-shim"`.
    pub fn parse(s: &str) -> Result<Self, &'static str> {
        match s {
            "nvidia-prolapse" => Ok(Self::NvidiaProlapse),
            "glibc-shim" => Ok(Self::GlibcShim),
            _ => Err("--expect-driver is nvidia-prolapse or glibc-shim"),
        }
    }

    /// Whether every descriptor opened during the run must be closed again after `dlclose`.
    ///
    /// In `glibc-shim`, libraries are loaded `RTLD_NODELETE`, so the driver and its fds intentionally
    /// outlive `dlclose`.
    pub const fn fds_checked(self) -> bool {
        match self {
            Self::NvidiaProlapse => true,
            Self::GlibcShim => false,
        }
    }

    /// Verify that `/proc/self/maps` text matches the expected driver stack.
    ///
    /// # Errors
    /// Returns a diagnostic describing the unexpected or missing mapping.
    pub fn check_maps_text(self, maps: &str) -> Result<(), String> {
        let mut icd = false;
        let mut shim = false;
        for line in maps.lines() {
            let proprietary = line.contains("libnvidia-")
                || line.contains("libEGL_nvidia")
                || line.contains("libnvglibc");
            let ours = line.contains("libvulkan_nouveau") || line.contains("libnv_bionic_native");
            let wrong = match self {
                Self::NvidiaProlapse => proprietary,
                Self::GlibcShim => ours,
            };
            if wrong {
                let desc = match self {
                    Self::NvidiaProlapse => "nvidia-prolapse (no NVIDIA userspace/shim)",
                    Self::GlibcShim => "glibc-shim (NVIDIA's driver, none of ours)",
                };
                return Err(format!(
                    "driver identity: {desc} expected, but this is mapped: {line}\n"
                ));
            }
            icd |= line.contains("libEGL_nvidia.so.");
            shim |= line.contains("libnvglibc.so");
        }
        if matches!(self, Self::GlibcShim) && !(icd && shim) {
            let missing = if icd {
                "the glibc-compat shim libnvglibc.so"
            } else {
                "NVIDIA's libEGL_nvidia.so.<version>"
            };
            return Err(format!(
                "driver identity: glibc-shim expected, but {missing} is not mapped"
            ));
        }
        Ok(())
    }

    /// Read `/proc/self/maps` and verify it matches `self`.
    ///
    /// # Errors
    /// Returns an error if `/proc/self/maps` cannot be read or does not match `self`.
    pub fn check_proc_maps(self) -> Result<(), String> {
        let maps = fs::read_to_string("/proc/self/maps")
            .map_err(|err| format!("driver identity: cannot open /proc/self/maps: {err}"))?;
        self.check_maps_text(&maps)
    }
}

/// Print `runtime-map:` lines from `/proc/self/maps` for libc, the RM library, and libvulkan.
///
/// # Errors
/// Returns any I/O error from reading `/proc/self/maps`.
pub fn print_runtime_maps() -> io::Result<()> {
    let maps = fs::read_to_string("/proc/self/maps")?;
    for line in maps.lines() {
        if line.contains("libc.so")
            || line.contains("libnv_bionic_native")
            || line.contains("libvulkan.so")
        {
            outln(format_args!("runtime-map: {line}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ExpectDriver;

    #[test]
    fn parses_valid_modes_and_rejects_unknown() {
        assert_eq!(
            ExpectDriver::parse("nvidia-prolapse"),
            Ok(ExpectDriver::NvidiaProlapse)
        );
        assert_eq!(
            ExpectDriver::parse("glibc-shim"),
            Ok(ExpectDriver::GlibcShim)
        );
        assert!(ExpectDriver::parse("venus").is_err());
        assert!(ExpectDriver::NvidiaProlapse.fds_checked());
        assert!(!ExpectDriver::GlibcShim.fds_checked());
    }

    #[test]
    fn checks_prolapse_maps() {
        let ok =
            "7f00 r-xp /usr/lib/libvulkan_nouveau.so\n7f01 r-xp /usr/lib/libnv_bionic_native.so\n";
        assert!(ExpectDriver::NvidiaProlapse.check_maps_text(ok).is_ok());

        let bad = "7f00 r-xp /usr/lib/libEGL_nvidia.so.620.73.04\n";
        let err = ExpectDriver::NvidiaProlapse
            .check_maps_text(bad)
            .unwrap_err();
        assert!(err.contains("driver identity: nvidia-prolapse"));
    }

    #[test]
    fn checks_glibc_shim_maps() {
        let ok =
            "7f00 r-xp /usr/lib/libEGL_nvidia.so.620.73.04\n7f01 r-xp /usr/lib/libnvglibc.so\n";
        assert!(ExpectDriver::GlibcShim.check_maps_text(ok).is_ok());

        let missing_shim = "7f00 r-xp /usr/lib/libEGL_nvidia.so.620.73.04\n";
        assert!(
            ExpectDriver::GlibcShim
                .check_maps_text(missing_shim)
                .unwrap_err()
                .contains("libnvglibc.so")
        );

        let mixed = "7f00 r-xp /usr/lib/libEGL_nvidia.so.620.73.04\n7f01 r-xp /usr/lib/libnvglibc.so\n7f02 r-xp /usr/lib/libvulkan_nouveau.so\n";
        assert!(
            ExpectDriver::GlibcShim
                .check_maps_text(mixed)
                .unwrap_err()
                .contains("libvulkan_nouveau.so")
        );
    }
}
