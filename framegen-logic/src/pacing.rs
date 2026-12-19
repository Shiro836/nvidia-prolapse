// SPDX-License-Identifier: MIT
//! Pacing state machine, hysteresis auto-bypass gate, multi-frame delay scheduler, and FFX
//! Optical Flow dispatch planner.
//!
//! Hysteresis thresholds and stall handling follow `openfg` (`src/layer/fg.cpp:482-643`):
//! - Intervals exceeding 500 ms reset the EMA and dwell timers (loading-screen stall guard).
//! - In `Auto`, `target = display_hz / multiplier`; generation starts after 1.0 s sustained
//!   below `target * 0.95` and stops after 1.0 s sustained above `target * 1.05` (with a 200 ms
//!   post-start grace window).
//! - Foreground UI apps (`is_ui_app`) bypass immediately in `Auto`.
//! - Explicit modes (`SmoothMotion`, `OpticalFlow`, `X3`, `X4`) honor the requested multiplier
//!   without auto-bypass.

use crate::config::{BypassReason, FgConfig, FgMode, FrameFlags, MAX_GEN_FRAMES};

/// Stall threshold above which a frame interval resets EMA and dwell timers (500 ms).
pub const STALL_CUTOFF_NS: u64 = 500_000_000;
/// Hysteresis dwell required before switching auto-generation on or off (1.0 s).
pub const HYSTERESIS_DWELL_NS: u64 = 1_000_000_000;
/// Post-start grace period ignoring startup jitter spikes (200 ms).
pub const JUST_STARTED_GRACE_NS: u64 = 200_000_000;
/// Consecutive Smooth Motion submits with zero generated frames before `Auto` mode falls back
/// to in-process FFX Optical Flow (older drivers shipping `libnvidia-present.so` without Smooth
/// Motion generation support).
pub const SM_NO_GEN_FALLBACK_THRESHOLD: u32 = 10;
/// Default fallback frame interval when no EMA sample exists yet (60 FPS = 16.666 ms).
const DEFAULT_INTERVAL_NS: u64 = 16_666_667;
/// Minimum clamped EMA interval (1 ms -> 1000 FPS cap to avoid divide-by-zero).
const MIN_INTERVAL_NS: f64 = 1_000_000.0;

/// Per-frame decision emitted by [`PacingState::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PacingDecision {
    /// Whether frame generation should run on this frame.
    pub generate: bool,
    /// Whether the caller should reset temporal optical-flow history (new generation session).
    pub reset_history: bool,
    /// Target multiplier (`1` when bypassed, `2..=4` when generating).
    pub multiplier: u32,
    /// Number of interpolated frames to generate (`0..=3`).
    pub gen_count: u32,
    /// Presentation delays (ns) for each generated frame (`gen_delays_ns[0] == 0`).
    pub gen_delays_ns: [u64; MAX_GEN_FRAMES],
    /// Interpolation fractions `t` in `(0.0, 1.0)` for each generated frame.
    pub interp_t: [f32; MAX_GEN_FRAMES],
    /// Presentation delay (ns) for the real frame `F_n` (always presented last).
    pub real_delay_ns: u64,
    /// Bypass reason when `generate == false`.
    pub bypass_reason: BypassReason,
    /// Current measured real FPS (0.0 until the first valid interval arrives).
    pub real_fps: f32,
}

/// Stateful per-context pacing and auto-bypass controller.
#[derive(Debug, Clone)]
pub struct PacingState {
    last_present_ns: Option<u64>,
    interval_ema_ns: f64,
    generating: bool,
    generation_started_ns: Option<u64>,
    below_since_ns: Option<u64>,
    above_since_ns: Option<u64>,
}

impl Default for PacingState {
    fn default() -> Self {
        Self::new()
    }
}

impl PacingState {
    /// Construct a fresh pacing controller with no history.
    pub const fn new() -> Self {
        Self {
            last_present_ns: None,
            interval_ema_ns: 0.0,
            generating: false,
            generation_started_ns: None,
            below_since_ns: None,
            above_since_ns: None,
        }
    }

    /// Clear dwell timers and temporal EMA (called on explicit history reset).
    pub fn reset(&mut self) {
        self.last_present_ns = None;
        self.interval_ema_ns = 0.0;
        self.below_since_ns = None;
        self.above_since_ns = None;
        self.generation_started_ns = None;
    }

    /// Current measured source FPS (`0.0` before the second frame).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "f64->f32 FPS metric display; bounded positive finite value"
    )]
    pub fn real_fps(&self) -> f32 {
        if self.interval_ema_ns <= 0.0 {
            0.0
        } else {
            (1_000_000_000.0 / self.interval_ema_ns.max(MIN_INTERVAL_NS)) as f32
        }
    }

    /// Compute `(start_fps, stop_fps)` hysteresis thresholds for `Auto` mode.
    pub fn auto_thresholds(config: &FgConfig) -> (f64, f64) {
        let mult = f64::from(config.mode.multiplier().max(1));
        let target = f64::from(config.display_hz) / mult;
        if config.auto_bypass_pct >= 95 {
            (target * 0.95, target * 1.05)
        } else {
            let start_scale = f64::from(config.auto_bypass_pct) / 100.0;
            let stop_scale = f64::from((config.auto_bypass_pct + 10).min(105)) / 100.0;
            (target * start_scale, target * stop_scale)
        }
    }

    /// Evaluate pacing and schedule delays for an incoming frame at `now_ns`.
    pub fn evaluate(
        &mut self,
        config: &FgConfig,
        now_ns: u64,
        flags: FrameFlags,
    ) -> PacingDecision {
        let mut stall_hit = false;
        if let Some(prev) = self.last_present_ns {
            let dt = now_ns.saturating_sub(prev);
            if dt > STALL_CUTOFF_NS {
                self.interval_ema_ns = 0.0;
                self.below_since_ns = None;
                self.above_since_ns = None;
                stall_hit = true;
            } else if dt > 0 {
                #[expect(
                    clippy::as_conversions,
                    clippy::cast_precision_loss,
                    reason = "dt <= 500_000_000 ns (29 bits), lossless in f64 (53-bit mantissa)"
                )]
                let dt_f = dt as f64;
                self.interval_ema_ns = if self.interval_ema_ns <= 0.0 {
                    dt_f
                } else {
                    self.interval_ema_ns * 0.9 + dt_f * 0.1
                };
            }
        }
        self.last_present_ns = Some(now_ns);

        if config.mode == FgMode::Off {
            self.generating = false;
            self.below_since_ns = None;
            self.above_since_ns = None;
            return self.build_decision(config, false, false, BypassReason::Off);
        }

        if !config.mode.is_auto() {
            let was_generating = self.generating;
            self.generating = true;
            self.below_since_ns = None;
            self.above_since_ns = None;
            if !was_generating {
                self.generation_started_ns = Some(now_ns);
            }
            return self.build_decision(config, true, !was_generating, BypassReason::None);
        }

        // AUTO mode: UI apps bypass immediately.
        if flags.is_ui_app {
            self.generating = false;
            self.below_since_ns = None;
            self.above_since_ns = None;
            self.generation_started_ns = None;
            return self.build_decision(config, false, false, BypassReason::UiApp);
        }

        if stall_hit || self.interval_ema_ns <= 0.0 {
            let bypass = if self.generating {
                BypassReason::None
            } else {
                BypassReason::HighFps
            };
            return self.build_decision(config, self.generating, false, bypass);
        }

        let fps = 1_000_000_000.0 / self.interval_ema_ns.max(MIN_INTERVAL_NS);
        let (start_fps, stop_fps) = Self::auto_thresholds(config);
        let mut reset_history = false;

        if self.generating {
            let just_started = self
                .generation_started_ns
                .is_some_and(|t0| now_ns.saturating_sub(t0) < JUST_STARTED_GRACE_NS);
            if just_started {
                self.above_since_ns = None;
            } else if fps > stop_fps {
                let since = *self.above_since_ns.get_or_insert(now_ns);
                if now_ns.saturating_sub(since) >= HYSTERESIS_DWELL_NS {
                    self.generating = false;
                    self.above_since_ns = None;
                    self.below_since_ns = None;
                    self.generation_started_ns = None;
                }
            } else {
                self.above_since_ns = None;
            }
        } else if fps < start_fps {
            let since = *self.below_since_ns.get_or_insert(now_ns);
            if now_ns.saturating_sub(since) >= HYSTERESIS_DWELL_NS {
                self.generating = true;
                self.generation_started_ns = Some(now_ns);
                self.below_since_ns = None;
                self.above_since_ns = None;
                reset_history = true;
            }
        } else {
            self.below_since_ns = None;
        }

        let bypass = if self.generating {
            BypassReason::None
        } else {
            BypassReason::HighFps
        };
        self.build_decision(config, self.generating, reset_history, bypass)
    }

    fn build_decision(
        &self,
        config: &FgConfig,
        generate: bool,
        reset_history: bool,
        bypass_reason: BypassReason,
    ) -> PacingDecision {
        let real_fps = self.real_fps();
        if !generate {
            return PacingDecision {
                generate: false,
                reset_history,
                multiplier: 1,
                gen_count: 0,
                gen_delays_ns: [0; MAX_GEN_FRAMES],
                interp_t: [0.0; MAX_GEN_FRAMES],
                real_delay_ns: 0,
                bypass_reason,
                real_fps,
            };
        }

        let mult = config.mode.multiplier();
        let effective_dt_ns = self.effective_interval_ns(config);
        let (gen_count, gen_delays_ns, interp_t, real_delay_ns) =
            schedule_for_multiplier(mult, effective_dt_ns);

        PacingDecision {
            generate: true,
            reset_history,
            multiplier: mult,
            gen_count,
            gen_delays_ns,
            interp_t,
            real_delay_ns,
            bypass_reason: BypassReason::None,
            real_fps,
        }
    }

    fn effective_interval_ns(&self, config: &FgConfig) -> u64 {
        if self.interval_ema_ns > 0.0 {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "interval_ema_ns is strictly in (0.0, 500_000_000.0]"
            )]
            let ns = self.interval_ema_ns.clamp(MIN_INTERVAL_NS, 500_000_000.0) as u64;
            ns
        } else if config.display_hz > 1.0 {
            let target_hz =
                f64::from(config.display_hz) / f64::from(config.mode.multiplier().max(1));
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "bounded positive interval derived from display_hz"
            )]
            let ns =
                (1_000_000_000.0 / target_hz.max(1.0)).clamp(MIN_INTERVAL_NS, 500_000_000.0) as u64;
            ns
        } else {
            DEFAULT_INTERVAL_NS
        }
    }
}

/// Action returned by [`SmoothMotionHealth::observe`] after one Smooth Motion frame reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmHealthAction {
    /// Keep using Smooth Motion normally.
    Continue,
    /// `Auto` mode hit the no-generation threshold and must fall back to FFX Optical Flow.
    FallbackToOpticalFlow,
    /// Explicit `SmoothMotion` mode hit the no-generation threshold for the first time (log error once).
    LogExplicitNoGenError,
}

/// Tracks consecutive Smooth Motion submits that emitted zero generated frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmoothMotionHealth {
    consecutive_no_gen: u32,
    explicit_error_logged: bool,
}

impl SmoothMotionHealth {
    /// Construct a fresh health tracker.
    pub const fn new() -> Self {
        Self {
            consecutive_no_gen: 0,
            explicit_error_logged: false,
        }
    }

    /// Clear consecutive no-generation count and explicit error latch.
    pub const fn reset(&mut self) {
        self.consecutive_no_gen = 0;
        self.explicit_error_logged = false;
    }

    /// Current consecutive count of submits that returned `gen_count == 0`.
    pub const fn consecutive_no_gen(&self) -> u32 {
        self.consecutive_no_gen
    }

    /// Observe one Smooth Motion reply and determine whether to continue, fall back (`Auto`),
    /// or log a one-shot error (explicit `SmoothMotion`).
    pub const fn observe(&mut self, gen_count: u32, explicit_sm: bool) -> SmHealthAction {
        if gen_count > 0 {
            self.consecutive_no_gen = 0;
            self.explicit_error_logged = false;
            return SmHealthAction::Continue;
        }
        self.consecutive_no_gen = self.consecutive_no_gen.saturating_add(1);
        if self.consecutive_no_gen >= SM_NO_GEN_FALLBACK_THRESHOLD {
            if explicit_sm {
                if !self.explicit_error_logged {
                    self.explicit_error_logged = true;
                    return SmHealthAction::LogExplicitNoGenError;
                }
            } else {
                return SmHealthAction::FallbackToOpticalFlow;
            }
        }
        SmHealthAction::Continue
    }
}

/// Pure delay and interpolation-fraction schedule for multiplier `N` (`2..=4`).
///
/// Guarantees `gen_delays_ns[0] == 0`, evenly spaced generated frames at `i * dt / N`,
/// and `real_delay_ns == (N - 1) * dt / N` so the real frame `F_n` is always presented last.
pub const fn schedule_for_multiplier(
    multiplier: u32,
    dt_ns: u64,
) -> (u32, [u64; MAX_GEN_FRAMES], [f32; MAX_GEN_FRAMES], u64) {
    match multiplier {
        2 => {
            let step = dt_ns / 2;
            (1, [0, 0, 0], [0.5, 0.0, 0.0], step)
        }
        3 => {
            let step = dt_ns / 3;
            (
                2,
                [0, step, 0],
                [1.0 / 3.0, 2.0 / 3.0, 0.0],
                step.saturating_mul(2),
            )
        }
        4 => {
            let step = dt_ns / 4;
            (
                3,
                [0, step, step.saturating_mul(2)],
                [0.25, 0.5, 0.75],
                step.saturating_mul(3),
            )
        }
        _ => (0, [0; MAX_GEN_FRAMES], [0.0; MAX_GEN_FRAMES], 0),
    }
}

/// 2D integer extent used by the FFX Optical Flow planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent2D {
    /// Width in pixels or blocks.
    pub width: u32,
    /// Height in pixels or blocks.
    pub height: u32,
}

/// Exact AMD `FidelityFX` Optical Flow 1.1.2 resource sizing and dispatch plan
/// (matching `openfg` `src/openfg/openfg.cpp:277-382` and `1189-1346`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfxPlan {
    /// Source full-resolution extent.
    pub src_extent: Extent2D,
    /// Whether perf half-res color downsampling is active.
    pub half_color: bool,
    /// Flow input extent (`src / 2` in perf mode, `src` in quality mode).
    pub ffx_extent: Extent2D,
    /// Output pixels per flow-resolution pixel (`2` in perf mode, `1` in quality mode).
    pub flow_scale: u32,
    /// Number of active coarse-to-fine pyramid levels (`<= 7`, 5 in perf mode).
    pub active_levels: u32,
    /// Per-level luma pyramid extents (all 7 mip slots allocated for SPD bindings).
    pub luma_extents: [Extent2D; 7],
    /// Per-level 8x8 block flow extents (all 7 slots allocated).
    pub flow_extents: [Extent2D; 7],
    /// Static UI mask extent (`ceil(src / 8)`).
    pub ui_mask_extent: Extent2D,
    /// Prepare-luma workgroup count.
    pub prepare_groups: [u32; 3],
    /// SPD luminance-pyramid workgroup count.
    pub pyramid_groups: [u32; 3],
    /// SCD histogram workgroup count.
    pub scd_histogram_groups: [u32; 3],
}

impl FfxPlan {
    /// Compute the FFX Optical Flow plan for a non-zero source extent.
    pub fn compute(width: u32, height: u32, perf_half_res: bool) -> Self {
        let w = width.max(8);
        let h = height.max(8);
        let src_extent = Extent2D {
            width: w,
            height: h,
        };
        let half_color = perf_half_res && w >= 64 && h >= 64;
        let ffx_extent = if half_color {
            Extent2D {
                width: w.div_ceil(2).max(1),
                height: h.div_ceil(2).max(1),
            }
        } else {
            src_extent
        };
        let flow_scale = if half_color { 2 } else { 1 };
        let mut luma_extents = [Extent2D {
            width: 1,
            height: 1,
        }; 7];
        let mut flow_extents = [Extent2D {
            width: 1,
            height: 1,
        }; 7];

        for level in 0u32..7 {
            let idx = nv_rm_core::conv::usize_from_u32(level);
            luma_extents[idx] = Extent2D {
                width: (ffx_extent.width >> level).max(1),
                height: (ffx_extent.height >> level).max(1),
            };
            flow_extents[idx] = if level == 0 {
                Extent2D {
                    width: ffx_extent.width.div_ceil(8).max(1),
                    height: ffx_extent.height.div_ceil(8).max(1),
                }
            } else {
                let prev = flow_extents[idx - 1];
                Extent2D {
                    width: prev.width.div_ceil(2).max(1),
                    height: prev.height.div_ceil(2).max(1),
                }
            };
        }

        // Cap active levels so the coarsest level has at least a 4x4 luma image.
        let desired_levels = if half_color { 5u32 } else { 7u32 };
        let mut active_levels = 1u32;
        for level in 1..desired_levels {
            let ext = luma_extents[nv_rm_core::conv::usize_from_u32(level)];
            if ext.width >= 4 && ext.height >= 4 {
                active_levels = level + 1;
            }
        }

        let prepare_groups = [
            ffx_extent.width.div_ceil(2).div_ceil(16),
            ffx_extent.height.div_ceil(2).div_ceil(16),
            1,
        ];
        let pyramid_groups = [
            (ffx_extent.width - 1) / 64 + 1,
            (ffx_extent.height - 1) / 64 + 1,
            1,
        ];
        let strata_width = (luma_extents[0].width / 4 / 3).max(1);
        let scd_histogram_groups = [strata_width.div_ceil(32), 16, 9];
        let ui_mask_extent = Extent2D {
            width: w.div_ceil(8),
            height: h.div_ceil(8),
        };

        Self {
            src_extent,
            half_color,
            ffx_extent,
            flow_scale,
            active_levels,
            luma_extents,
            flow_extents,
            ui_mask_extent,
            prepare_groups,
            pyramid_groups,
            scd_histogram_groups,
        }
    }

    /// Workgroup count for FFX optical-flow search pass at pyramid `level`.
    pub fn search_groups(&self, level: u32) -> [u32; 3] {
        let luma = self.luma_extents[nv_rm_core::conv::usize_from_u32(level)];
        let gx = (luma.width.div_ceil(4) * 16).div_ceil(64);
        let gy = luma.height.div_ceil(16);
        [gx, gy, 1]
    }

    /// Workgroup count for FFX optical-flow filter pass at pyramid `level`.
    pub fn filter_groups(&self, level: u32) -> [u32; 3] {
        let flow = self.flow_extents[nv_rm_core::conv::usize_from_u32(level)];
        [flow.width.div_ceil(16), flow.height.div_ceil(4), 1]
    }

    /// Workgroup count for FFX optical-flow scale pass writing into `dst_level`.
    pub fn scale_groups(&self, dst_level: u32) -> [u32; 3] {
        let next = self.flow_extents[nv_rm_core::conv::usize_from_u32(dst_level)];
        [next.width.div_ceil(4), next.height.div_ceil(4), 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto_cfg(display_hz: f32) -> FgConfig {
        FgConfig::from_raw(FgMode::Auto.as_raw(), 0, 0, 2.0, display_hz, 95).expect("valid")
    }

    #[test]
    fn auto_starts_after_one_second_below_threshold_and_stops_after_one_second_above() {
        let cfg = auto_cfg(120.0); // target = 60, start < 57, stop > 63
        let mut pacing = PacingState::new();
        let mut t = 1_000_000_000u64;

        // Feed 40 FPS (25 ms intervals) -> should start generating once dwell >= 1.0 s.
        let mut started_at = None;
        for i in 0..60 {
            let d = pacing.evaluate(&cfg, t, FrameFlags::default());
            if d.generate && started_at.is_none() {
                started_at = Some(i);
                assert!(d.reset_history);
                assert_eq!(d.gen_count, 1);
                assert_eq!(d.gen_delays_ns[0], 0);
                assert!(d.real_delay_ns > 10_000_000);
            }
            t += 25_000_000;
        }
        assert!(started_at.is_some(), "must start after 1s below threshold");
        assert!(
            started_at.expect("checked") >= 40,
            "must wait full 1.0 s dwell before starting"
        );

        // Now feed 100 FPS (10 ms intervals) -> must stop after EMA crosses >63 and dwells >= 1.0 s.
        let mut stopped = false;
        for _ in 0..200 {
            let d = pacing.evaluate(&cfg, t, FrameFlags::default());
            if !d.generate {
                stopped = true;
                assert_eq!(d.bypass_reason, BypassReason::HighFps);
                break;
            }
            t += 10_000_000;
        }
        assert!(stopped, "must stop after 1s above stop threshold");
    }

    #[test]
    fn stall_over_500ms_resets_ema_without_triggering_generation() {
        let cfg = auto_cfg(120.0);
        let mut pacing = PacingState::new();
        let mut t = 1_000_000_000u64;
        // Establish 90 FPS (high FPS, no generation).
        for _ in 0..20 {
            let d = pacing.evaluate(&cfg, t, FrameFlags::default());
            assert!(!d.generate);
            t += 11_000_000;
        }
        // Inject a 900 ms loading stall.
        t += 900_000_000;
        let d = pacing.evaluate(&cfg, t, FrameFlags::default());
        assert!(!d.generate);
        assert!((d.real_fps - 0.0).abs() < 1e-6);
    }

    #[test]
    fn ui_app_flag_bypasses_only_in_auto() {
        let auto = auto_cfg(120.0);
        let explicit =
            FgConfig::from_raw(FgMode::OpticalFlow.as_raw(), 0, 0, 2.0, 120.0, 95).expect("valid");
        let mut p1 = PacingState::new();
        let d1 = p1.evaluate(&auto, 1_000_000_000, FrameFlags { is_ui_app: true });
        assert!(!d1.generate);
        assert_eq!(d1.bypass_reason, BypassReason::UiApp);

        let mut p2 = PacingState::new();
        let d2 = p2.evaluate(&explicit, 1_000_000_000, FrameFlags { is_ui_app: true });
        assert!(d2.generate);
        assert_eq!(d2.multiplier, 2);
    }

    #[test]
    fn schedule_for_2x_3x_4x_paces_real_frame_last() {
        let (n2, d2, t2, r2) = schedule_for_multiplier(2, 30_000_000);
        assert_eq!((n2, d2, r2), (1, [0, 0, 0], 15_000_000));
        assert!((t2[0] - 0.5).abs() < 1e-6);

        let (n3, d3, t3, r3) = schedule_for_multiplier(3, 30_000_000);
        assert_eq!((n3, d3, r3), (2, [0, 10_000_000, 0], 20_000_000));
        assert!((t3[0] - 1.0 / 3.0).abs() < 1e-5);
        assert!((t3[1] - 2.0 / 3.0).abs() < 1e-5);

        let (n4, d4, t4, r4) = schedule_for_multiplier(4, 40_000_000);
        assert_eq!((n4, d4, r4), (3, [0, 10_000_000, 20_000_000], 30_000_000));
        assert!((t4[0] - 0.25).abs() < 1e-6);
        assert!((t4[1] - 0.5).abs() < 1e-6);
        assert!((t4[2] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn ffx_plan_matches_half_and_full_modes() {
        let perf = FfxPlan::compute(1920, 1080, true);
        assert!(perf.half_color);
        assert_eq!(
            perf.ffx_extent,
            Extent2D {
                width: 960,
                height: 540
            }
        );
        assert_eq!(perf.flow_scale, 2);
        assert_eq!(perf.active_levels, 5);
        assert_eq!(
            perf.flow_extents[0],
            Extent2D {
                width: 120,
                height: 68
            }
        );

        let qual = FfxPlan::compute(1920, 1080, false);
        assert!(!qual.half_color);
        assert_eq!(
            qual.ffx_extent,
            Extent2D {
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(qual.flow_scale, 1);
        assert_eq!(qual.active_levels, 7);
    }

    #[test]
    fn smooth_motion_health_falls_back_in_auto_after_threshold_and_resets() {
        let mut h = SmoothMotionHealth::new();
        for i in 1..SM_NO_GEN_FALLBACK_THRESHOLD {
            assert_eq!(h.observe(0, false), SmHealthAction::Continue);
            assert_eq!(h.consecutive_no_gen(), i);
        }
        // A generated frame clears the consecutive counter.
        assert_eq!(h.observe(1, false), SmHealthAction::Continue);
        assert_eq!(h.consecutive_no_gen(), 0);

        // An explicit reset clears the counter before reaching threshold.
        for _ in 0..(SM_NO_GEN_FALLBACK_THRESHOLD - 1) {
            assert_eq!(h.observe(0, false), SmHealthAction::Continue);
        }
        h.reset();
        assert_eq!(h.consecutive_no_gen(), 0);

        // Ten consecutive zero-gen replies in Auto trigger fallback.
        for _ in 0..(SM_NO_GEN_FALLBACK_THRESHOLD - 1) {
            assert_eq!(h.observe(0, false), SmHealthAction::Continue);
        }
        assert_eq!(h.observe(0, false), SmHealthAction::FallbackToOpticalFlow);
        assert_eq!(h.consecutive_no_gen(), SM_NO_GEN_FALLBACK_THRESHOLD);
    }

    #[test]
    fn smooth_motion_health_logs_once_in_explicit_mode_without_fallback() {
        let mut h = SmoothMotionHealth::new();
        for _ in 0..(SM_NO_GEN_FALLBACK_THRESHOLD - 1) {
            assert_eq!(h.observe(0, true), SmHealthAction::Continue);
        }
        assert_eq!(h.observe(0, true), SmHealthAction::LogExplicitNoGenError);
        // Subsequent zero-gen frames do not spam errors or switch backends.
        assert_eq!(h.observe(0, true), SmHealthAction::Continue);
        assert_eq!(h.observe(0, true), SmHealthAction::Continue);
        // After a real generated frame, a later stall logs once again.
        assert_eq!(h.observe(1, true), SmHealthAction::Continue);
        for _ in 0..(SM_NO_GEN_FALLBACK_THRESHOLD - 1) {
            assert_eq!(h.observe(0, true), SmHealthAction::Continue);
        }
        assert_eq!(h.observe(0, true), SmHealthAction::LogExplicitNoGenError);
    }
}
