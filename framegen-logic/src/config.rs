// SPDX-License-Identifier: MIT
//! Validated configuration types, ABI enum conversions, and runtime statistics for frame generation.
//!
//! Pure value types; no I/O, no locks, safe to share across threads.

use thiserror::Error;

/// Shared C ABI version matching `NV_FRAMEGEN_ABI_VERSION`.
pub const ABI_VERSION: u32 = 1;

/// Flag indicating the active foreground Android app is a non-game UI app (`NV_FG_FLAG_IS_UI_APP`).
pub const FLAG_IS_UI_APP: u32 = 1 << 0;

/// Maximum generated frames returned per real input frame (4x = 3 generated + 1 real).
pub const MAX_GEN_FRAMES: usize = 3;

/// Default auto-bypass threshold percentage (95% of `display_hz / multiplier`).
pub const DEFAULT_AUTO_BYPASS_PCT: u32 = 95;

/// Default SGSR 1 edge sharpness when config sharpness is zero.
pub const DEFAULT_SHARPNESS: f32 = 2.0;

/// Errors produced when validating raw C ABI configuration or frame inputs.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// Unknown `nv_fg_mode_t` discriminant.
    #[error("invalid framegen mode value: {0}")]
    InvalidMode(u32),
    /// Unknown `nv_fg_upscale_t` discriminant.
    #[error("invalid upscale mode value: {0}")]
    InvalidUpscale(u32),
    /// Unknown `nv_fg_hud_t` discriminant.
    #[error("invalid hud mode value: {0}")]
    InvalidHud(u32),
    /// Non-finite or negative sharpness parameter.
    #[error("sharpness must be finite and non-negative")]
    InvalidSharpness,
    /// Non-finite or negative display refresh rate.
    #[error("display_hz must be finite and non-negative")]
    InvalidDisplayHz,
    /// `auto_bypass_pct` exceeded 100.
    #[error("auto_bypass_pct {0} exceeds 100")]
    InvalidBypassPct(u32),
    /// Unknown frame flag bits set.
    #[error("unknown frame flags bits: 0x{0:x}")]
    UnknownFrameFlags(u32),
}

/// Requested frame generation mode (`nv_fg_mode_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FgMode {
    /// Frame generation disabled.
    Off,
    /// Automatic selection (Smooth Motion if available, else FFX Optical Flow) with hysteresis bypass.
    Auto,
    /// Explicit NVIDIA Smooth Motion 2x via host daemon (fails loudly if unavailable).
    SmoothMotion,
    /// Explicit FFX Optical Flow 2x (in-process compute).
    OpticalFlow,
    /// Explicit FFX Optical Flow 3x (2 interpolated + 1 real).
    X3,
    /// Explicit FFX Optical Flow 4x (3 interpolated + 1 real).
    X4,
}

impl FgMode {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Auto => 1,
            Self::SmoothMotion => 2,
            Self::OpticalFlow => 3,
            Self::X3 => 4,
            Self::X4 => 5,
        }
    }

    /// Target frame-rate multiplier for this mode (1 when off, 2..=4 when active).
    pub const fn multiplier(self) -> u32 {
        match self {
            Self::Off => 1,
            Self::Auto | Self::SmoothMotion | Self::OpticalFlow => 2,
            Self::X3 => 3,
            Self::X4 => 4,
        }
    }

    /// Whether this mode uses automatic hysteresis / UI-app bypass.
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Whether this mode may use the Smooth Motion daemon.
    pub const fn uses_smooth_motion(self) -> bool {
        matches!(self, Self::Auto | Self::SmoothMotion)
    }
}

impl TryFrom<u32> for FgMode {
    type Error = ConfigError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Off),
            1 => Ok(Self::Auto),
            2 => Ok(Self::SmoothMotion),
            3 => Ok(Self::OpticalFlow),
            4 => Ok(Self::X3),
            5 => Ok(Self::X4),
            other => Err(ConfigError::InvalidMode(other)),
        }
    }
}

/// Spatial upscaler selection (`nv_fg_upscale_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscaleMode {
    /// No spatial upscaling.
    Off,
    /// Qualcomm Snapdragon Game Super Resolution 1 (edge-directed Lanczos2).
    Sgsr1,
}

impl UpscaleMode {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Sgsr1 => 1,
        }
    }
}

impl TryFrom<u32> for UpscaleMode {
    type Error = ConfigError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Off),
            1 => Ok(Self::Sgsr1),
            other => Err(ConfigError::InvalidUpscale(other)),
        }
    }
}

/// In-window performance HUD mode (`nv_fg_hud_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudMode {
    /// HUD disabled (zero overlay dispatches unless a toast is active).
    Off,
    /// Single-line translucent pill in the top-right corner.
    Compact,
    /// Two-line translucent pill with GPU pass timings and scene-cut count.
    Detailed,
}

impl HudMode {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Compact => 1,
            Self::Detailed => 2,
        }
    }
}

impl TryFrom<u32> for HudMode {
    type Error = ConfigError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Off),
            1 => Ok(Self::Compact),
            2 => Ok(Self::Detailed),
            other => Err(ConfigError::InvalidHud(other)),
        }
    }
}

/// Per-frame output action (`NV_FG_ACTION_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameAction {
    /// Input frame passes straight through untouched (no output slot used).
    Passthrough,
    /// Input frame was processed (upscaled and/or HUD overlaid) into `real_slot` only.
    ProcessedOnly,
    /// One to three generated frames plus the real frame were emitted into output slots.
    Interpolated,
}

impl FrameAction {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::Passthrough => 0,
            Self::ProcessedOnly => 1,
            Self::Interpolated => 2,
        }
    }
}

/// Reason frame generation was bypassed for a frame (`NV_FG_BYPASS_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BypassReason {
    /// Frame generation was active.
    None,
    /// Frame generation mode is OFF.
    Off,
    /// Active foreground app is flagged as a UI app in AUTO mode.
    UiApp,
    /// Real frame rate exceeded the auto-bypass hysteresis threshold.
    HighFps,
    /// Optical flow scene-change detector triggered a hard-cut fallback.
    SceneCut,
    /// First frame after creation or reset (no previous frame history yet).
    Warmup,
    /// Frame was static / unchanged.
    Static,
}

impl BypassReason {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Off => 1,
            Self::UiApp => 2,
            Self::HighFps => 3,
            Self::SceneCut => 4,
            Self::Warmup => 5,
            Self::Static => 6,
        }
    }

    /// Short human-readable label for the HUD pill.
    pub const fn hud_label(self) -> &'static str {
        match self {
            Self::None => "Active",
            Self::Off => "Off",
            Self::UiApp => "UI App",
            Self::HighFps => "High FPS",
            Self::SceneCut => "Scene Cut",
            Self::Warmup => "Warmup",
            Self::Static => "Static",
        }
    }
}

impl TryFrom<u32> for BypassReason {
    type Error = ConfigError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Off),
            2 => Ok(Self::UiApp),
            3 => Ok(Self::HighFps),
            4 => Ok(Self::SceneCut),
            5 => Ok(Self::Warmup),
            6 => Ok(Self::Static),
            other => Err(ConfigError::InvalidMode(other)),
        }
    }
}

/// Active frame-generation backend (`NV_FG_BACKEND_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// No frame-generation backend active.
    None,
    /// Host NVIDIA Smooth Motion daemon.
    SmoothMotion,
    /// In-process AMD `FidelityFX` Optical Flow compute engine.
    OpticalFlow,
}

impl BackendKind {
    /// Raw ABI integer value.
    pub const fn as_raw(self) -> u32 {
        match self {
            Self::None => 0,
            Self::SmoothMotion => 1,
            Self::OpticalFlow => 2,
        }
    }

    /// Short tag shown in the HUD pill (`SM` / `OF` / `FG`).
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::None => "FG",
            Self::SmoothMotion => "SM",
            Self::OpticalFlow => "OF",
        }
    }
}

/// Validated per-frame flags passed to `nv_fg_process_frame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameFlags {
    /// Foreground window is a non-game UI app (`NV_FG_FLAG_IS_UI_APP`).
    pub is_ui_app: bool,
}

impl TryFrom<u32> for FrameFlags {
    type Error = ConfigError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        let unknown = raw & !FLAG_IS_UI_APP;
        if unknown != 0 {
            return Err(ConfigError::UnknownFrameFlags(unknown));
        }
        Ok(Self {
            is_ui_app: (raw & FLAG_IS_UI_APP) != 0,
        })
    }
}

/// Validated runtime configuration corresponding to `nv_fg_config_t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FgConfig {
    /// Frame generation mode.
    pub mode: FgMode,
    /// Spatial upscaler mode.
    pub upscale: UpscaleMode,
    /// HUD overlay mode.
    pub hud: HudMode,
    /// SGSR 1 edge sharpness (`0.0..=4.0`, default 2.0 when 0 is supplied).
    pub sharpness: f32,
    /// Display refresh rate in Hz (default 60.0 when 0 is supplied).
    pub display_hz: f32,
    /// Auto-bypass threshold percentage (default 95 when 0 is supplied).
    pub auto_bypass_pct: u32,
}

impl FgConfig {
    /// Validate raw ABI fields into a safe configuration.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any enum discriminant or float/percentage field is out of range.
    pub fn from_raw(
        mode: u32,
        upscale: u32,
        hud: u32,
        sharpness: f32,
        display_hz: f32,
        auto_bypass_pct: u32,
    ) -> Result<Self, ConfigError> {
        let mode = FgMode::try_from(mode)?;
        let upscale = UpscaleMode::try_from(upscale)?;
        let hud = HudMode::try_from(hud)?;
        if !sharpness.is_finite() || sharpness < 0.0 {
            return Err(ConfigError::InvalidSharpness);
        }
        if !display_hz.is_finite() || display_hz < 0.0 {
            return Err(ConfigError::InvalidDisplayHz);
        }
        if auto_bypass_pct > 100 {
            return Err(ConfigError::InvalidBypassPct(auto_bypass_pct));
        }
        Ok(Self {
            mode,
            upscale,
            hud,
            sharpness: if sharpness == 0.0 {
                DEFAULT_SHARPNESS
            } else {
                sharpness.min(4.0)
            },
            display_hz: if display_hz == 0.0 { 60.0 } else { display_hz },
            auto_bypass_pct: if auto_bypass_pct == 0 {
                DEFAULT_AUTO_BYPASS_PCT
            } else {
                auto_bypass_pct
            },
        })
    }
}

/// Live performance and backend statistics matching `nv_fg_stats_t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FgStats {
    /// Measured real source FPS from EMA frame interval.
    pub real_fps: f32,
    /// Effective presented FPS (`real_fps * active_multiplier`).
    pub presented_fps: f32,
    /// Last measured optical-flow / Smooth Motion GPU pass time in microseconds.
    pub flow_gpu_us: f32,
    /// Last measured SGSR 1 upscaler GPU pass time in microseconds.
    pub upscale_gpu_us: f32,
    /// Current active multiplier (1 when bypassed/off, 2..=4 when generating).
    pub active_multiplier: u32,
    /// Active backend kind.
    pub active_backend: BackendKind,
    /// Current bypass reason.
    pub bypass_reason: BypassReason,
    /// Total real frames processed.
    pub real_frames: u64,
    /// Total generated frames emitted.
    pub generated_frames: u64,
    /// Total scene cuts detected.
    pub scene_cuts: u64,
}

impl Default for FgStats {
    fn default() -> Self {
        Self {
            real_fps: 0.0,
            presented_fps: 0.0,
            flow_gpu_us: 0.0,
            upscale_gpu_us: 0.0,
            active_multiplier: 1,
            active_backend: BackendKind::None,
            bypass_reason: BypassReason::Off,
            real_frames: 0,
            generated_frames: 0,
            scene_cuts: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_discriminants_and_ranges() {
        assert_eq!(
            FgConfig::from_raw(99, 0, 0, 2.0, 120.0, 95),
            Err(ConfigError::InvalidMode(99))
        );
        assert_eq!(
            FgConfig::from_raw(1, 5, 0, 2.0, 120.0, 95),
            Err(ConfigError::InvalidUpscale(5))
        );
        assert_eq!(
            FgConfig::from_raw(1, 0, 3, 2.0, 120.0, 95),
            Err(ConfigError::InvalidHud(3))
        );
        assert_eq!(
            FgConfig::from_raw(1, 0, 0, f32::NAN, 120.0, 95),
            Err(ConfigError::InvalidSharpness)
        );
        assert_eq!(
            FgConfig::from_raw(1, 0, 0, 2.0, -60.0, 95),
            Err(ConfigError::InvalidDisplayHz)
        );
        assert_eq!(
            FgConfig::from_raw(1, 0, 0, 2.0, 120.0, 101),
            Err(ConfigError::InvalidBypassPct(101))
        );
        assert_eq!(
            FrameFlags::try_from(1 << 4),
            Err(ConfigError::UnknownFrameFlags(1 << 4))
        );
    }

    #[test]
    fn defaults_zero_optional_fields() {
        let cfg = FgConfig::from_raw(1, 1, 1, 0.0, 0.0, 0).expect("valid defaults");
        assert_eq!(cfg.mode, FgMode::Auto);
        assert_eq!(cfg.upscale, UpscaleMode::Sgsr1);
        assert_eq!(cfg.hud, HudMode::Compact);
        assert!((cfg.sharpness - DEFAULT_SHARPNESS).abs() < 1e-6);
        assert!((cfg.display_hz - 60.0).abs() < 1e-6);
        assert_eq!(cfg.auto_bypass_pct, DEFAULT_AUTO_BYPASS_PCT);
    }
}
