// SPDX-License-Identifier: MIT
//! Codec2 store capability probing, `media_codecs_c2.xml` formatting, and startup XML checks.
//!
//! Single source of truth for the Codec2 component list, interface size/bit-depth limits,
//! `nvc2-xmlgen` output, and service startup verification. Stateless; usable from any thread.

use std::fmt::Write as _;
use thiserror::Error;

/// Fixed `nv_video.h` ABI version required by this HAL.
pub const NV_VIDEO_ABI_VERSION: u32 = 2;

/// Exit status of `nvc2-xmlgen` when the GPU has no NVDEC class this decoder drives, or no
/// supported codec on that class. Capability gap, not an error.
pub const EXIT_NO_NVDEC: i32 = 3;

/// Supported hardware decode codecs, matching `enum NvVideoCodec` in `rm/video/nv_video.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Codec {
    /// H.264 / AVC (`NV_VIDEO_CODEC_H264`).
    H264 = 1,
    /// H.265 / HEVC (`NV_VIDEO_CODEC_HEVC`).
    Hevc = 2,
    /// VP9 (`NV_VIDEO_CODEC_VP9`).
    Vp9 = 3,
    /// AV1 (`NV_VIDEO_CODEC_AV1`).
    Av1 = 4,
}

impl Codec {
    /// Preference order in the Codec2 component store and `media_codecs_c2.xml`.
    pub const STORE_ORDER: [Self; 4] = [Self::Vp9, Self::Av1, Self::Hevc, Self::H264];

    /// Numeric `enum NvVideoCodec` discriminator.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::H264 => 1,
            Self::Hevc => 2,
            Self::Vp9 => 3,
            Self::Av1 => 4,
        }
    }

    /// Component name advertised by the store. Avoids Chrome's software prefixes
    /// (`omx.google.`, `c2.android.`, `*.sw.dec`; Chromium `MediaCodecUtil.java` `isSoftwareCodec`).
    pub const fn component_name(self) -> &'static str {
        match self {
            Self::Vp9 => "c2.nvprolapse.vp9.decoder",
            Self::Av1 => "c2.nvprolapse.av1.decoder",
            Self::Hevc => "c2.nvprolapse.hevc.decoder",
            Self::H264 => "c2.nvprolapse.avc.decoder",
        }
    }

    /// MIME type advertised by the store and `media_codecs_c2.xml`.
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Vp9 => "video/x-vnd.on2.vp9",
            Self::Av1 => "video/av01",
            Self::Hevc => "video/hevc",
            Self::H264 => "video/avc",
        }
    }

    /// Whether decoded pictures can be reordered relative to decode order (B-frames).
    pub const fn reorders(self) -> bool {
        matches!(self, Self::H264 | Self::Hevc)
    }

    /// Whether out-of-band codec configuration (av1C / avcC / hvcC / Annex-B parameter sets)
    /// is passed at session creation.
    pub const fn uses_csd_at_create(self) -> bool {
        matches!(self, Self::Av1 | Self::H264 | Self::Hevc)
    }
}

impl TryFrom<u32> for Codec {
    type Error = UnknownCodecError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::H264),
            2 => Ok(Self::Hevc),
            3 => Ok(Self::Vp9),
            4 => Ok(Self::Av1),
            other => Err(UnknownCodecError(other)),
        }
    }
}

/// Returned when an integer does not match any `enum NvVideoCodec` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("unknown nv_video codec id {0}")]
pub struct UnknownCodecError(pub u32);

/// Raw capability values returned by `nv_video_query_caps`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawCodecCaps {
    /// Non-zero when supported on this GPU.
    pub supported: bool,
    /// Maximum coded width in pixels.
    pub max_width: u32,
    /// Maximum coded height in pixels.
    pub max_height: u32,
    /// Minimum coded width in pixels.
    pub min_width: u32,
    /// Minimum coded height in pixels.
    pub min_height: u32,
    /// Bit `n` set means `n`-bit luma is supported.
    pub bit_depth_mask: u32,
    /// Non-zero when only 4:2:0 chroma subsampling is supported.
    pub chroma_420_only: bool,
    /// Codec-specific level indication (`0` = unspecified).
    pub max_level: u32,
}

/// Validated capability descriptor for a supported codec.
///
/// Guarantees `max_width > 0`, `max_height > 0`, `min_width <= max_width`,
/// `min_height <= max_height`, even-aligned bounds fit in `u32`, and 8-bit luma is supported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecCaps {
    max_width: u32,
    max_height: u32,
    min_width: u32,
    min_height: u32,
    bit_depth_mask: u32,
    chroma_420_only: bool,
    max_level: u32,
}

impl CodecCaps {
    /// Validate raw capabilities for a supported codec.
    ///
    /// # Errors
    /// Returns [`CapsError::UnusableCaps`] if the size range is invalid or 8-bit luma is absent.
    pub fn validate(codec: Codec, raw: RawCodecCaps) -> Result<Self, CapsError> {
        let usable = raw.max_width > 0
            && raw.max_height > 0
            && raw.min_width <= raw.max_width
            && raw.min_height <= raw.max_height
            && raw.min_width < u32::MAX
            && raw.min_height < u32::MAX
            && (raw.bit_depth_mask & (1u32 << 8)) != 0;
        if !usable {
            return Err(CapsError::UnusableCaps {
                codec_name: codec.component_name(),
            });
        }
        Ok(Self {
            max_width: raw.max_width,
            max_height: raw.max_height,
            min_width: raw.min_width,
            min_height: raw.min_height,
            bit_depth_mask: raw.bit_depth_mask,
            chroma_420_only: raw.chroma_420_only,
            max_level: raw.max_level,
        })
    }

    /// Maximum coded width in pixels.
    pub const fn max_width(&self) -> u32 {
        self.max_width
    }

    /// Maximum coded height in pixels.
    pub const fn max_height(&self) -> u32 {
        self.max_height
    }

    /// Minimum coded width in pixels.
    pub const fn min_width(&self) -> u32 {
        self.min_width
    }

    /// Minimum coded height in pixels.
    pub const fn min_height(&self) -> u32 {
        self.min_height
    }

    /// Supported luma bit-depth bitmask (bit `n` set = `n`-bit supported).
    pub const fn bit_depth_mask(&self) -> u32 {
        self.bit_depth_mask
    }

    /// Whether only 4:2:0 chroma subsampling is supported.
    pub const fn chroma_420_only(&self) -> bool {
        self.chroma_420_only
    }

    /// Codec-specific maximum level indication (`0` = unspecified).
    pub const fn max_level(&self) -> u32 {
        self.max_level
    }

    /// Whether 10-bit luma decoding is supported.
    pub const fn supports_10bit(&self) -> bool {
        (self.bit_depth_mask & (1u32 << 10)) != 0
    }

    /// Whether a specific luma bit depth is supported.
    pub const fn supports_bit_depth(&self, bit_depth: u32) -> bool {
        match 1u32.checked_shl(bit_depth) {
            Some(bit) => (self.bit_depth_mask & bit) != 0,
            None => false,
        }
    }

    /// Even-aligned size bounds `(min_w, min_h, max_w, max_h)` for 4:2:0 NV12/P010 output.
    pub const fn even_size_bounds(&self) -> (u32, u32, u32, u32) {
        let min_w = (self.min_width.saturating_add(1)) & !1u32;
        let min_h = (self.min_height.saturating_add(1)) & !1u32;
        let max_w = self.max_width & !1u32;
        let max_h = self.max_height & !1u32;
        (min_w, min_h, max_w, max_h)
    }

    /// Whether `max_width * max_height >= max_samples`.
    pub fn fits_samples(&self, max_samples: u64) -> bool {
        u64::from(self.max_width).saturating_mul(u64::from(self.max_height)) >= max_samples
    }
}

/// One advertised hardware decoder entry in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecEntry {
    /// Codec identifier.
    pub codec: Codec,
    /// Validated GPU capabilities for this codec.
    pub caps: CodecCaps,
}

impl CodecEntry {
    /// Component name advertised by the store.
    pub const fn name(&self) -> &'static str {
        self.codec.component_name()
    }

    /// MIME type advertised by the store.
    pub const fn mime(&self) -> &'static str {
        self.codec.mime()
    }
}

/// Metadata reported by `nv_video_device_open`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Backend ABI version (must equal [`NV_VIDEO_ABI_VERSION`]).
    pub abi_version: u32,
    /// PCI vendor ID.
    pub pci_vendor: u32,
    /// PCI device ID.
    pub pci_device: u32,
    /// GPU chipset ID.
    pub chipset: u32,
    /// NVDEC engine class (0 when no supported NVDEC class is present).
    pub nvdec_class: u32,
    /// Usable NVDEC engine count.
    pub nvdec_engines: u32,
    /// Human-readable GPU name.
    pub name: String,
}

/// Errors produced while probing device capabilities or validating ABI.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CapsError {
    /// `nv_video_query_caps` returned an error status.
    #[error("nv_video_query_caps({codec_name}) = {rc}: {detail}")]
    QueryFailed {
        /// Codec component name.
        codec_name: &'static str,
        /// Negative `NV_VIDEO_E_*` return code.
        rc: i32,
        /// Text from `nv_video_last_error()`.
        detail: String,
    },
    /// Backend reported `supported != 0` with invalid size bounds or without 8-bit support.
    #[error(
        "nv_video_query_caps({codec_name}) reports supported with an unusable size range or without 8-bit"
    )]
    UnusableCaps {
        /// Codec component name.
        codec_name: &'static str,
    },
    /// Backend ABI version differs from [`NV_VIDEO_ABI_VERSION`].
    #[error("nv_video backend ABI {got}, this service was built for {expected}")]
    AbiMismatch {
        /// Version reported by the backend library.
        got: u32,
        /// Version this component was compiled against.
        expected: u32,
    },
}

/// Query every codec in [`Codec::STORE_ORDER`] and return only those supported by the GPU.
///
/// Any query error or unusable capability fails the entire probe so the store never exposes a
/// partial codec list.
///
/// # Errors
/// Returns [`CapsError::QueryFailed`] if `query` fails or [`CapsError::UnusableCaps`] if a
/// supported codec reports an invalid size range or lacks 8-bit support.
pub fn supported_codecs<F>(mut query: F) -> Result<Vec<CodecEntry>, CapsError>
where
    F: FnMut(Codec) -> Result<RawCodecCaps, (i32, String)>,
{
    let mut entries = Vec::with_capacity(Codec::STORE_ORDER.len());
    for codec in Codec::STORE_ORDER {
        let raw = query(codec).map_err(|(rc, detail)| CapsError::QueryFailed {
            codec_name: codec.component_name(),
            rc,
            detail,
        })?;
        if !raw.supported {
            continue;
        }
        let caps = CodecCaps::validate(codec, raw)?;
        entries.push(CodecEntry { codec, caps });
    }
    Ok(entries)
}

/// Format `media_codecs_c2.xml` for `entries` (Android `Codec2InfoBuilder` / `MediaCodecsXmlParser`).
pub fn media_codecs_xml(entries: &[CodecEntry]) -> String {
    let mut xml = String::with_capacity(256 + entries.len().saturating_mul(256));
    xml.push_str("<?xml version=\"1.0\" encoding=\"utf-8\" ?>\n");
    xml.push_str(
        "<!-- Generated by nvc2-xmlgen from nv_video_query_caps() on this GPU. Do not edit:\n     \
         regenerate (the service refuses to start when this file and the live caps differ). -->\n",
    );
    xml.push_str("<MediaCodecs>\n    <Decoders>\n");
    for entry in entries {
        let (min_w, min_h, max_w, max_h) = entry.caps.even_size_bounds();
        // Writing into a String is infallible; explicit match avoids `let _` and `expect`.
        if let Err(err) = writeln!(
            xml,
            "        <MediaCodec name=\"{}\" type=\"{}\">\n\
             \x20           <Limit name=\"size\" min=\"{min_w}x{min_h}\" max=\"{max_w}x{max_h}\" />\n\
             \x20           <Limit name=\"alignment\" value=\"2x2\" />\n\
             \x20           <Limit name=\"block-size\" value=\"16x16\" />\n\
             \x20           <Feature name=\"adaptive-playback\" />\n\
             \x20       </MediaCodec>",
            entry.name(),
            entry.mime()
        ) {
            unreachable!("formatting into String failed: {err}");
        }
    }
    xml.push_str("    </Decoders>\n</MediaCodecs>\n");
    xml
}

/// Human-readable reason explaining why hardware video decode is unavailable on this GPU.
pub fn no_decoder_reason(gpu_name: &str, nvdec_class: u32) -> String {
    if nvdec_class == 0 {
        format!(
            "hardware video decode: not available on {gpu_name} (no NVDEC class this decoder \
             supports; supported from Turing): Android software decoders are used"
        )
    } else {
        format!(
            "hardware video decode: not available on {gpu_name} (NVDEC class 0x{nvdec_class:x}: \
             decode not supported on this GPU class by this decoder): Android software decoders \
             are used"
        )
    }
}

/// Format `media_codecs_c2.xml` for a GPU without any supported hardware decoder.
pub fn no_decoder_xml(gpu_name: &str, nvdec_class: u32) -> String {
    // `--` is forbidden inside an XML comment (XML 1.0 §2.5).
    let mut reason = no_decoder_reason(gpu_name, nvdec_class);
    while let Some(pos) = reason.find("--") {
        reason.remove(pos);
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\" ?>\n\
         <!-- Generated by nvc2-xmlgen from nv_video_device_open() on this GPU: no hardware decoders.\n\
         \x20    {reason}.\n\
         \x20    Do not edit: regenerate (the service checks this file against the GPU at every start). -->\n\
         <MediaCodecs>\n    <Decoders>\n    </Decoders>\n</MediaCodecs>\n"
    )
}

/// Parsed CLI mode for `nvc2-xmlgen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XmlGenMode {
    /// Print the generated XML to stdout.
    WriteStdout,
    /// Write the generated XML to the given path (`-o FILE`).
    WriteFile(String),
    /// Compare the generated XML against the file at the given path (`--check FILE`).
    CheckFile(String),
}

/// Usage error for `nvc2-xmlgen` CLI parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("usage: nvc2-xmlgen [-o FILE] | --check FILE")]
pub struct XmlGenUsageError;

/// Parse `nvc2-xmlgen` CLI arguments (excluding `argv[0]`).
///
/// # Errors
/// Returns [`XmlGenUsageError`] on an unrecognised option or missing option value.
pub fn parse_xmlgen_args<I, S>(args: I) -> Result<XmlGenMode, XmlGenUsageError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out_path: Option<String> = None;
    let mut check_path: Option<String> = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            "-o" => {
                let value = iter.next().ok_or(XmlGenUsageError)?;
                out_path = Some(value.as_ref().to_owned());
            }
            "--check" => {
                let value = iter.next().ok_or(XmlGenUsageError)?;
                check_path = Some(value.as_ref().to_owned());
            }
            _ => return Err(XmlGenUsageError),
        }
    }
    if let Some(path) = check_path {
        Ok(XmlGenMode::CheckFile(path))
    } else if let Some(path) = out_path {
        Ok(XmlGenMode::WriteFile(path))
    } else {
        Ok(XmlGenMode::WriteStdout)
    }
}

/// Planned output and exit code of `nvc2-xmlgen` for a probed GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlGenPlan {
    /// Expected `media_codecs_c2.xml` content.
    pub xml: String,
    /// Diagnostic line printed to stderr when no hardware decoders are available.
    pub no_nvdec_notice: Option<String>,
    /// Exit status (`0` when decoders are listed, [`EXIT_NO_NVDEC`] otherwise).
    pub exit_code: i32,
}

/// Produce the XML content and exit code for a probed GPU and its supported codec list.
pub fn plan_xmlgen(gpu_name: &str, nvdec_class: u32, entries: &[CodecEntry]) -> XmlGenPlan {
    if entries.is_empty() {
        XmlGenPlan {
            xml: no_decoder_xml(gpu_name, nvdec_class),
            no_nvdec_notice: Some(no_decoder_reason(gpu_name, nvdec_class)),
            exit_code: EXIT_NO_NVDEC,
        }
    } else {
        XmlGenPlan {
            xml: media_codecs_xml(entries),
            no_nvdec_notice: None,
            exit_code: 0,
        }
    }
}

/// Startup decision for the Android Codec2 HAL service after checking `/odm/etc/media_codecs_c2.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceStartupDecision {
    /// Register `IComponentStore/default` and serve `entries`.
    StartService,
    /// No supported NVDEC decoders and XML matches the no-decoder listing; log `reason` and exit 0.
    ExitNoNvdec {
        /// Reason logged before clean exit.
        reason: String,
    },
    /// On-disk XML is unreadable or differs from live GPU caps; log `error` and exit 1.
    Fail {
        /// Diagnostic message naming the mismatch and expected XML.
        error: String,
    },
}

/// Verify the on-disk `media_codecs_c2.xml` (`have` = `None` when unreadable) against the live GPU.
pub fn verify_service_startup_xml(
    xml_path: &str,
    have: Option<&str>,
    gpu_name: &str,
    nvdec_class: u32,
    entries: &[CodecEntry],
) -> ServiceStartupDecision {
    if entries.is_empty() {
        let want = no_decoder_xml(gpu_name, nvdec_class);
        let reason = no_decoder_reason(gpu_name, nvdec_class);
        if have == Some(want.as_str()) {
            ServiceStartupDecision::ExitNoNvdec { reason }
        } else {
            ServiceStartupDecision::Fail {
                error: format!(
                    "{xml_path} does not match this GPU ({reason}); re-run sudo \
                     waydroid-nvidia-setup on the host (expected:\n{want})"
                ),
            }
        }
    } else {
        let want = media_codecs_xml(entries);
        if have == Some(want.as_str()) {
            ServiceStartupDecision::StartService
        } else {
            ServiceStartupDecision::Fail {
                error: format!(
                    "{xml_path} does not match this GPU's decode caps; regenerate it on the host \
                     with nvc2-xmlgen (expected:\n{want})"
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turing_caps(codec: Codec) -> RawCodecCaps {
        match codec {
            Codec::Av1 => RawCodecCaps::default(),
            Codec::H264 => RawCodecCaps {
                supported: true,
                min_width: 33,
                min_height: 17,
                max_width: 4096,
                max_height: 4096,
                bit_depth_mask: 1 << 8,
                chroma_420_only: true,
                max_level: 0,
            },
            Codec::Vp9 | Codec::Hevc => RawCodecCaps {
                supported: true,
                min_width: 33,
                min_height: 17,
                max_width: 8192,
                max_height: 8192,
                bit_depth_mask: (1 << 8) | (1 << 10),
                chroma_420_only: true,
                max_level: 0,
            },
        }
    }

    #[test]
    fn supported_codecs_filters_and_formats_xml() {
        let entries = supported_codecs(|c| Ok(turing_caps(c))).unwrap();
        assert_eq!(entries.len(), 3);
        let xml = media_codecs_xml(&entries);
        assert!(!xml.contains("c2.nvprolapse.av1.decoder"));
        assert!(xml.contains("c2.nvprolapse.vp9.decoder"));
        assert!(xml.contains("min=\"34x18\" max=\"8192x8192\""));
        assert!(xml.contains("max=\"4096x4096\""));
    }

    #[test]
    fn unusable_caps_rejects_whole_store() {
        let err = supported_codecs(|c| {
            let mut raw = turing_caps(c);
            if c == Codec::Av1 {
                raw.supported = true;
            }
            Ok(raw)
        })
        .unwrap_err();
        assert!(err.to_string().contains("unusable"));
    }

    #[test]
    fn no_decoder_reason_and_xml_strip_double_dash() {
        assert_eq!(
            no_decoder_reason("stub", 0),
            "hardware video decode: not available on stub (no NVDEC class this decoder supports; \
             supported from Turing): Android software decoders are used"
        );
        assert_eq!(
            no_decoder_reason("stub", 0xc3b0),
            "hardware video decode: not available on stub (NVDEC class 0xc3b0: decode not \
             supported on this GPU class by this decoder): Android software decoders are used"
        );
        let xml = no_decoder_xml("GPU--Test", 0);
        // Comment body must not contain `--` beyond the opening/closing delimiters.
        let comment_start = xml.find("<!--").unwrap() + 4;
        let comment_end = xml.find("-->").unwrap();
        assert!(!xml[comment_start..comment_end].contains("--"));
        assert!(!xml.contains("<MediaCodec "));
    }

    #[test]
    fn xmlgen_plan_and_service_startup_match_rules() {
        let entries = supported_codecs(|c| Ok(turing_caps(c))).unwrap();
        let plan = plan_xmlgen("stub", 0xc4b0, &entries);
        assert_eq!(plan.exit_code, 0);
        assert!(plan.no_nvdec_notice.is_none());

        assert_eq!(
            verify_service_startup_xml(
                "/odm/etc/media_codecs_c2.xml",
                Some(&plan.xml),
                "stub",
                0xc4b0,
                &entries
            ),
            ServiceStartupDecision::StartService
        );
        assert!(matches!(
            verify_service_startup_xml(
                "/odm/etc/media_codecs_c2.xml",
                None,
                "stub",
                0xc4b0,
                &entries
            ),
            ServiceStartupDecision::Fail { .. }
        ));

        let none_plan = plan_xmlgen("stub", 0, &[]);
        assert_eq!(none_plan.exit_code, EXIT_NO_NVDEC);
        assert_eq!(
            verify_service_startup_xml(
                "/odm/etc/media_codecs_c2.xml",
                Some(&none_plan.xml),
                "stub",
                0,
                &[]
            ),
            ServiceStartupDecision::ExitNoNvdec {
                reason: no_decoder_reason("stub", 0)
            }
        );
        assert!(matches!(
            verify_service_startup_xml(
                "/odm/etc/media_codecs_c2.xml",
                Some(&plan.xml),
                "stub",
                0,
                &[]
            ),
            ServiceStartupDecision::Fail { .. }
        ));
    }

    #[test]
    fn xmlgen_arg_parsing() {
        assert_eq!(
            parse_xmlgen_args::<[&str; 0], _>([]),
            Ok(XmlGenMode::WriteStdout)
        );
        assert_eq!(
            parse_xmlgen_args(["-o", "a.xml"]),
            Ok(XmlGenMode::WriteFile("a.xml".to_owned()))
        );
        assert_eq!(
            parse_xmlgen_args(["--check", "a.xml"]),
            Ok(XmlGenMode::CheckFile("a.xml".to_owned()))
        );
        assert!(parse_xmlgen_args(["-o"]).is_err());
        assert!(parse_xmlgen_args(["--bogus"]).is_err());
    }
}
