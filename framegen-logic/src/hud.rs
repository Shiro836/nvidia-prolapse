// SPDX-License-Identifier: MIT
//! In-window HUD pill & 2.5 s toast formatter and crisp embedded 5x7 bitmap rasterizer.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`), producing a compact RGBA8 bitmap only when the
//! displayed text changes. The Vulkan engine uploads that bitmap once per text update and
//! dispatches `hud_overlay.comp` only over the pill rectangle (0 dispatches when inactive).

use std::fmt::Write as _;

use nv_rm_core::conv::usize_from_u32;

use crate::config::{BypassReason, FgConfig, FgStats, HudMode, UpscaleMode};

/// Default toast display lifetime (2.5 seconds).
pub const DEFAULT_TOAST_DURATION_NS: u64 = 2_500_000_000;
/// Maximum characters rendered on a single HUD/toast line.
pub const MAX_LINE_CHARS: usize = 64;
/// Maximum pill texture width in pixels (power-of-two friendly, bounded allocation).
pub const MAX_PILL_WIDTH: u32 = 640;
/// Maximum pill texture height in pixels.
pub const MAX_PILL_HEIGHT: u32 = 96;

/// Pixel scale applied to the 5x7 glyph bitmap (2x -> 10x14 px per glyph, razor sharp).
const GLYPH_SCALE: u32 = 2;
const GLYPH_W: u32 = 5;
const GLYPH_H: u32 = 7;
const GLYPH_ADVANCE: u32 = (GLYPH_W + 1) * GLYPH_SCALE;
const LINE_HEIGHT: u32 = (GLYPH_H + 3) * GLYPH_SCALE;
const PAD_X: u32 = 14;
const PAD_Y: u32 = 10;
const DOT_SPACE: u32 = 18;
const CORNER_RADIUS: u32 = 10;

/// Pre-rasterized RGBA8 pill bitmap ready for GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PillBitmap {
    /// Width in pixels (`<= MAX_PILL_WIDTH`).
    pub width: u32,
    /// Height in pixels (`<= MAX_PILL_HEIGHT`).
    pub height: u32,
    /// Tightly packed RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Active HUD/toast controller tracking toast expiry and text change detection.
#[derive(Debug, Clone, Default)]
pub struct HudController {
    toast_text: Option<String>,
    toast_until_ns: u64,
    last_rendered_key: String,
    last_update_ns: u64,
}

impl HudController {
    /// Construct a fresh HUD/toast controller.
    pub const fn new() -> Self {
        Self {
            toast_text: None,
            toast_until_ns: 0,
            last_rendered_key: String::new(),
            last_update_ns: 0,
        }
    }

    /// Schedule a transient toast message starting at `now_ns`.
    pub fn show_toast(&mut self, text: &str, now_ns: u64, duration_ms: u32) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped: String = trimmed.chars().take(MAX_LINE_CHARS).collect();
        let dur_ns = if duration_ms == 0 {
            DEFAULT_TOAST_DURATION_NS
        } else {
            u64::from(duration_ms).saturating_mul(1_000_000)
        };
        self.toast_text = Some(clipped);
        self.toast_until_ns = now_ns.saturating_add(dur_ns);
        self.last_rendered_key.clear();
    }

    /// Clear any active toast immediately.
    pub fn clear_toast(&mut self) {
        self.toast_text = None;
        self.toast_until_ns = 0;
        self.last_rendered_key.clear();
    }

    /// Return whether an overlay (HUD or non-expired toast) should be drawn at `now_ns`.
    pub fn is_visible(&self, hud: HudMode, now_ns: u64) -> bool {
        hud != HudMode::Off || self.active_toast(now_ns).is_some()
    }

    /// Active toast string if not yet expired.
    pub fn active_toast(&self, now_ns: u64) -> Option<&str> {
        if now_ns < self.toast_until_ns {
            self.toast_text.as_deref()
        } else {
            None
        }
    }

    /// If the overlay text changed (or at most every 250 ms for live HUD stats), render a fresh
    /// [`PillBitmap`]. Returns `Ok(None)` when the previously uploaded bitmap is still current,
    /// or `Ok(Some(bitmap))` when the GPU texture should be updated.
    pub fn update_if_needed(
        &mut self,
        config: &FgConfig,
        stats: &FgStats,
        now_ns: u64,
    ) -> Option<PillBitmap> {
        if !self.is_visible(config.hud, now_ns) {
            self.last_rendered_key.clear();
            return None;
        }

        // Toast always takes priority and updates immediately; live HUD refreshes at 4 Hz.
        let toast = self.active_toast(now_ns).map(str::to_owned);
        if toast.is_none()
            && !self.last_rendered_key.is_empty()
            && now_ns.saturating_sub(self.last_update_ns) < 250_000_000
        {
            return None;
        }

        let (lines, accent) = if let Some(ref toast_msg) = toast {
            (vec![toast_msg.clone()], [0x38, 0xbd, 0xf8, 0xff]) // cyan toast dot
        } else {
            let lines = format_hud_lines(config, stats);
            let accent = match stats.bypass_reason {
                BypassReason::None => [0x4a, 0xde, 0x80, 0xff], // green active
                BypassReason::HighFps | BypassReason::UiApp => [0xfb, 0xbf, 0x24, 0xff], // amber bypass
                BypassReason::SceneCut | BypassReason::Warmup | BypassReason::Static => {
                    [0x60, 0xa5, 0xfa, 0xff] // blue transition
                }
                BypassReason::Off => [0x94, 0xa3, 0xb8, 0xff], // slate off
            };
            (lines, accent)
        };

        let key = lines.join("\n");
        if key == self.last_rendered_key {
            return None;
        }
        self.last_rendered_key = key;
        self.last_update_ns = now_ns;
        let line_refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        Some(rasterize_pill(&line_refs, accent))
    }
}

/// Format HUD lines for compact (1 line) or detailed (2 lines) display.
pub fn format_hud_lines(config: &FgConfig, stats: &FgStats) -> Vec<String> {
    let mut line1 = String::with_capacity(64);
    let real = stats.real_fps.round();
    let pres = stats.presented_fps.round();
    let total_gpu_ms = (stats.flow_gpu_us + stats.upscale_gpu_us) / 1000.0;

    if stats.active_multiplier > 1 && stats.bypass_reason == BypassReason::None {
        let tag = stats.active_backend.short_tag();
        write!(
            line1,
            "{tag} {}x | {real:.0}->{pres:.0} FPS",
            stats.active_multiplier
        )
        .expect("writing to String cannot fail");
        if total_gpu_ms > 0.01 {
            write!(line1, " | {total_gpu_ms:.1}ms").expect("writing to String cannot fail");
        }
    } else if config.upscale == UpscaleMode::Sgsr1 {
        write!(line1, "SGSR1 | {real:.0} FPS").expect("writing to String cannot fail");
        if stats.bypass_reason != BypassReason::Off {
            write!(line1, " | {}", stats.bypass_reason.hud_label())
                .expect("writing to String cannot fail");
        }
    } else {
        write!(
            line1,
            "FG {} | {real:.0} FPS",
            stats.bypass_reason.hud_label()
        )
        .expect("writing to String cannot fail");
    }

    if config.hud == HudMode::Detailed {
        let mut line2 = String::with_capacity(64);
        let up = match config.upscale {
            UpscaleMode::Off => "Off",
            UpscaleMode::Sgsr1 => "SGSR1",
        };
        write!(
            line2,
            "Flow {:.2}ms | Up {up} {:.2}ms | Cuts {}",
            stats.flow_gpu_us / 1000.0,
            stats.upscale_gpu_us / 1000.0,
            stats.scene_cuts
        )
        .expect("writing to String cannot fail");
        vec![line1, line2]
    } else {
        vec![line1]
    }
}

/// Rasterize one or two text lines into a translucent dark-glass rounded RGBA8 pill.
pub fn rasterize_pill(lines: &[&str], accent: [u8; 4]) -> PillBitmap {
    let max_chars = lines
        .iter()
        .map(|l| l.chars().count().min(MAX_LINE_CHARS))
        .max()
        .unwrap_or(1);
    let max_chars_u32 = u32::try_from(max_chars).unwrap_or(1);
    let line_count = u32::try_from(lines.len().clamp(1, 2)).unwrap_or(1);

    let width = (PAD_X * 2 + DOT_SPACE + max_chars_u32 * GLYPH_ADVANCE).min(MAX_PILL_WIDTH);
    let height = (PAD_Y * 2 + line_count * LINE_HEIGHT).min(MAX_PILL_HEIGHT);
    let pixel_count = usize_from_u32(width) * usize_from_u32(height);
    let mut rgba = vec![0u8; pixel_count * 4];

    let r_i = i32::try_from(CORNER_RADIUS).unwrap_or(10);
    let w_i = i32::try_from(width).unwrap_or(1);
    let h_i = i32::try_from(height).unwrap_or(1);

    // Draw rounded translucent dark-glass background + 1px soft border.
    for y in 0..h_i {
        for x in 0..w_i {
            let dist_sq = rounded_box_dist_sq(x, y, w_i, h_i, r_i);
            let outer_r_sq = r_i * r_i;
            if dist_sq <= outer_r_sq {
                let inner_r_sq = (r_i - 1) * (r_i - 1);
                let is_border =
                    dist_sq > inner_r_sq || x == 0 || y == 0 || x == w_i - 1 || y == h_i - 1;
                let px = if is_border {
                    [0x3c, 0x46, 0x56, 0xd4]
                } else {
                    [0x0d, 0x11, 0x17, 0xc8]
                };
                put_pixel(&mut rgba, width, x, y, px);
            }
        }
    }

    // Draw circular status accent dot vertically centered on line 0.
    let dot_center_x = i32::try_from(PAD_X + 4).unwrap_or(18);
    let dot_center_y = i32::try_from(PAD_Y + (GLYPH_H * GLYPH_SCALE) / 2).unwrap_or(17);
    for dy in -4i32..=4 {
        for dx in -4i32..=4 {
            if dx * dx + dy * dy <= 16 {
                put_pixel(
                    &mut rgba,
                    width,
                    dot_center_x + dx,
                    dot_center_y + dy,
                    accent,
                );
            }
        }
    }

    // Render crisp 2x scaled 5x7 glyphs.
    let text_x0 = PAD_X + DOT_SPACE;
    for (row_idx, line) in lines.iter().take(2).enumerate() {
        let row_u32 = u32::try_from(row_idx).unwrap_or(0);
        let base_y = PAD_Y + row_u32 * LINE_HEIGHT;
        let color = if row_idx == 0 {
            [0xf8, 0xfa, 0xfc, 0xff]
        } else {
            [0xcb, 0xd5, 0xe1, 0xff]
        };
        for (col_idx, ch) in line.chars().take(MAX_LINE_CHARS).enumerate() {
            let col_u32 = u32::try_from(col_idx).unwrap_or(0);
            let gx = text_x0 + col_u32 * GLYPH_ADVANCE;
            if gx + GLYPH_W * GLYPH_SCALE >= width {
                break;
            }
            let glyph = glyph_5x7(ch);
            for (gy_row, &bits) in glyph.iter().enumerate() {
                let gy_u32 = u32::try_from(gy_row).unwrap_or(0);
                for bit_col in 0..GLYPH_W {
                    if (bits & (1u8 << (GLYPH_W - 1 - bit_col))) != 0 {
                        for sy in 0..GLYPH_SCALE {
                            for sx in 0..GLYPH_SCALE {
                                let px =
                                    i32::try_from(gx + bit_col * GLYPH_SCALE + sx).unwrap_or(0);
                                let py =
                                    i32::try_from(base_y + gy_u32 * GLYPH_SCALE + sy).unwrap_or(0);
                                put_pixel(&mut rgba, width, px, py, color);
                            }
                        }
                    }
                }
            }
        }
    }

    PillBitmap {
        width,
        height,
        rgba,
    }
}

const fn rounded_box_dist_sq(px: i32, py: i32, width: i32, height: i32, radius: i32) -> i32 {
    let dx = if px < radius {
        radius - px
    } else if px >= width - radius {
        px - (width - radius - 1)
    } else {
        0
    };
    let dy = if py < radius {
        radius - py
    } else if py >= height - radius {
        py - (height - radius - 1)
    } else {
        0
    };
    dx * dx + dy * dy
}

fn put_pixel(buf: &mut [u8], width: u32, x: i32, y: i32, rgba: [u8; 4]) {
    let (Ok(ux), Ok(uy)) = (u32::try_from(x), u32::try_from(y)) else {
        return;
    };
    if ux >= width {
        return;
    }
    let idx = (usize_from_u32(uy) * usize_from_u32(width) + usize_from_u32(ux)) * 4;
    if let Some(dst) = buf.get_mut(idx..idx + 4) {
        dst.copy_from_slice(&rgba);
    }
}

/// Embedded 5x7 ASCII bitmap font (MSB = leftmost of 5 bits per row).
const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0a, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        'a' => [0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e],
        'c' => [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e],
        'd' => [0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f],
        'e' => [0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e],
        'f' => [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0f, 0x11, 0x11, 0x0f, 0x01, 0x0e],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0c],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'm' => [0x00, 0x00, 0x1a, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e],
        'p' => [0x00, 0x00, 0x1e, 0x11, 0x1e, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0d, 0x13, 0x0f, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0e, 0x10, 0x0e, 0x01, 0x1e],
        't' => [0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a],
        'x' => [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0f, 0x01, 0x0e],
        'z' => [0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0c, 0x04, 0x08],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendKind, FgMode};

    #[test]
    fn formats_compact_and_detailed_hud_and_toast_expiry() {
        let cfg = FgConfig::from_raw(
            FgMode::Auto.as_raw(),
            UpscaleMode::Sgsr1.as_raw(),
            HudMode::Compact.as_raw(),
            2.0,
            120.0,
            95,
        )
        .expect("cfg");
        let stats = FgStats {
            real_fps: 60.0,
            presented_fps: 120.0,
            flow_gpu_us: 850.0,
            upscale_gpu_us: 50.0,
            active_multiplier: 2,
            active_backend: BackendKind::SmoothMotion,
            bypass_reason: BypassReason::None,
            real_frames: 100,
            generated_frames: 99,
            scene_cuts: 2,
        };
        let compact = format_hud_lines(&cfg, &stats);
        assert_eq!(compact.len(), 1);
        assert!(compact[0].contains("SM 2x"));
        assert!(compact[0].contains("60->120 FPS"));
        assert!(compact[0].contains("0.9ms"));

        let det_cfg = FgConfig {
            hud: HudMode::Detailed,
            ..cfg
        };
        let detailed = format_hud_lines(&det_cfg, &stats);
        assert_eq!(detailed.len(), 2);
        assert!(detailed[1].contains("Cuts 2"));

        let mut hud = HudController::new();
        assert!(!hud.is_visible(HudMode::Off, 100));
        hud.show_toast("Frame Gen: Auto (Smooth Motion)", 1_000_000_000, 0);
        assert!(hud.is_visible(HudMode::Off, 2_000_000_000));
        assert!(!hud.is_visible(HudMode::Off, 3_600_000_000));

        let bmp = hud
            .update_if_needed(
                &FgConfig {
                    hud: HudMode::Off,
                    ..cfg
                },
                &stats,
                1_500_000_000,
            )
            .expect("toast bitmap");
        assert!(bmp.width > 100 && bmp.width <= MAX_PILL_WIDTH);
        assert!(bmp.height > 20 && bmp.height <= MAX_PILL_HEIGHT);
        assert_eq!(
            bmp.rgba.len(),
            usize_from_u32(bmp.width) * usize_from_u32(bmp.height) * 4
        );
        // Repeating with identical toast returns None (cached).
        assert!(
            hud.update_if_needed(
                &FgConfig {
                    hud: HudMode::Off,
                    ..cfg
                },
                &stats,
                1_600_000_000,
            )
            .is_none()
        );
    }
}
