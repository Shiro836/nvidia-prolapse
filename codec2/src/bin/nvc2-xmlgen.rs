// SPDX-License-Identifier: MIT
//! CLI entry point for `nvc2-xmlgen`.

use std::process::ExitCode;

fn main() -> ExitCode {
    let code = codec2::xmlgen::run(std::env::args().skip(1));
    let byte = u8::try_from(code).unwrap_or(1);
    ExitCode::from(byte)
}
