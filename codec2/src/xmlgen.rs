// SPDX-License-Identifier: MIT
//! Entry point for `nvc2-xmlgen`: probes the live GPU via `nv_video_query_caps()` and writes or
//! verifies `media_codecs_c2.xml`.
//!
//! Stateless; called once from `src/bin/nvc2-xmlgen.rs`.

use std::fs;
use std::io::{self, Write};

use codec2_logic::caps::{
    NV_VIDEO_ABI_VERSION, XmlGenMode, parse_xmlgen_args, plan_xmlgen, supported_codecs,
};

use crate::backend::VideoDevice;

/// Execute `nvc2-xmlgen` with CLI arguments `args` (excluding `argv[0]`) and return the process
/// exit code (`0` OK, `1` error/mismatch, `2` usage, `3` GPU has no supported NVDEC decoder).
#[expect(
    clippy::print_stderr,
    reason = "nvc2-xmlgen is a CLI tool whose documented contract writes diagnostics to stderr"
)]
pub fn run<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mode = match parse_xmlgen_args(args) {
        Ok(mode) => mode,
        Err(err) => {
            eprintln!("{err}");
            return 2;
        }
    };
    let dev = match VideoDevice::open() {
        Ok(dev) => dev,
        Err((rc, detail)) => {
            eprintln!("nvc2-xmlgen: nv_video_device_open failed ({rc}): {detail}");
            return 1;
        }
    };
    let info = dev.info().clone();
    if info.abi_version != NV_VIDEO_ABI_VERSION {
        eprintln!(
            "nvc2-xmlgen: backend ABI {}, built for {NV_VIDEO_ABI_VERSION}",
            info.abi_version
        );
        return 1;
    }
    let entries = if info.nvdec_class == 0 {
        Vec::new()
    } else {
        match supported_codecs(|codec| dev.query_caps(codec)) {
            Ok(entries) => entries,
            Err(err) => {
                eprintln!("nvc2-xmlgen: {err}");
                return 1;
            }
        }
    };
    drop(dev);

    let plan = plan_xmlgen(&info.name, info.nvdec_class, &entries);
    if let Some(notice) = &plan.no_nvdec_notice {
        eprintln!("nvc2-xmlgen: {notice}");
    }
    match mode {
        XmlGenMode::CheckFile(path) => {
            let Ok(have) = fs::read_to_string(&path) else {
                eprintln!("nvc2-xmlgen: cannot read {path}");
                return 1;
            };
            if have != plan.xml {
                eprint!(
                    "nvc2-xmlgen: {path} does not match the live caps of {}; regenerate it. \
                     Expected:\n{}",
                    info.name, plan.xml
                );
                return 1;
            }
            plan.exit_code
        }
        XmlGenMode::WriteFile(path) => {
            if fs::write(&path, &plan.xml).is_err() {
                eprintln!("nvc2-xmlgen: cannot write {path}");
                return 1;
            }
            plan.exit_code
        }
        XmlGenMode::WriteStdout => {
            if io::stdout().write_all(plan.xml.as_bytes()).is_err() {
                eprintln!("nvc2-xmlgen: cannot write stdout");
                return 1;
            }
            plan.exit_code
        }
    }
}
