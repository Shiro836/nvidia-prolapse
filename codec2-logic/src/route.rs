// SPDX-License-Identifier: MIT
//! Runtime routing property (`persist.waydroid.nvidia_video_decode`) evaluation and transition
//! logging.
//!
//! Unset or `"on"` routes hardware decoding to `c2.nvprolapse.*`; `"off"` offers no components
//! so apps fall back to the image's software decoders; any other value offers nothing and emits
//! an error log once per distinct property value. Callers hold a lock around [`RouteTracker`].

/// Android system property controlling whether `c2.nvprolapse.*` decoders are offered.
pub const ROUTE_PROP: &str = "persist.waydroid.nvidia_video_decode";

/// Parsed state of [`ROUTE_PROP`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteDecision {
    /// Property is unset or `"on"`: advertise and instantiate hardware decoders.
    Enabled,
    /// Property is `"off"`: advertise no components.
    Disabled,
    /// Property holds an unrecognised value: advertise no components and report an error.
    Invalid,
}

impl RouteDecision {
    /// Parse the raw property value.
    pub fn parse(value: &str) -> Self {
        if value.is_empty() || value == "on" {
            Self::Enabled
        } else if value == "off" {
            Self::Disabled
        } else {
            Self::Invalid
        }
    }

    /// Whether hardware decoding is routed to this store.
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Severity of a route-change diagnostic emitted by [`RouteTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteLogLevel {
    /// Informational state transition (`ALOGI`).
    Info,
    /// Invalid property value (`ALOGE`).
    Error,
}

/// Tracks the last observed value of [`ROUTE_PROP`] so state changes are logged exactly once.
#[derive(Debug, Default)]
pub struct RouteTracker {
    last: Option<String>,
}

impl RouteTracker {
    /// Evaluate `value` and return `(routed_here, optional_log_entry)`.
    pub fn evaluate(&mut self, value: &str) -> (bool, Option<(RouteLogLevel, String)>) {
        let decision = RouteDecision::parse(value);
        let changed = self.last.as_deref() != Some(value);
        let log_entry = if changed {
            self.last = Some(value.to_owned());
            let entry = match decision {
                RouteDecision::Enabled => {
                    let display = if value.is_empty() { "(unset)" } else { value };
                    (
                        RouteLogLevel::Info,
                        format!(
                            "{ROUTE_PROP}={display}: hardware decode routed to c2.nvprolapse.*"
                        ),
                    )
                }
                RouteDecision::Disabled => (
                    RouteLogLevel::Info,
                    format!(
                        "{ROUTE_PROP}=off: offering no components; apps use the image's software decoders"
                    ),
                ),
                RouteDecision::Invalid => (
                    RouteLogLevel::Error,
                    format!(
                        "{ROUTE_PROP}=\"{value}\" is not on|off: offering no components until it is fixed"
                    ),
                ),
            };
            Some(entry)
        } else {
            None
        };
        (decision.is_enabled(), log_entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_tracker_parses_and_deduplicates_logs() {
        let mut tracker = RouteTracker::default();
        let (on, log) = tracker.evaluate("");
        assert!(on);
        assert_eq!(
            log,
            Some((
                RouteLogLevel::Info,
                "persist.waydroid.nvidia_video_decode=(unset): hardware decode routed to c2.nvprolapse.*"
                    .to_owned()
            ))
        );
        // Same value again produces no duplicate log.
        assert_eq!(tracker.evaluate(""), (true, None));

        let (on, log) = tracker.evaluate("off");
        assert!(!on);
        assert!(matches!(log, Some((RouteLogLevel::Info, _))));

        let (on, log) = tracker.evaluate("bogus");
        assert!(!on);
        assert!(matches!(log, Some((RouteLogLevel::Error, _))));
        assert_eq!(tracker.evaluate("bogus"), (false, None));

        let (on, log) = tracker.evaluate("on");
        assert!(on);
        assert!(matches!(log, Some((RouteLogLevel::Info, _))));
    }
}
