//! Agent Client Protocol front end over stdio JSON-RPC 2.0.
//!
//! It will translate `session/*` requests into `KernelCommand` values and kernel events into
//! `session/update` notifications. Stdout carries only protocol frames. Logs go to stderr.

use std::process::ExitCode;

/// Entry point of `vesperforge-harness acp`.
pub fn run() -> ExitCode {
    eprintln!("vesperforge-harness acp: this build does not include the ACP front end");
    ExitCode::from(2)
}
