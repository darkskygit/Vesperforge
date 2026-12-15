//! Vesperforge harness: a transport independent session kernel with web and stdio front ends.
//!
//! `kernel` and `ext` never depend on `front`. A front end translates its wire protocol into
//! `KernelCommand` values and renders kernel events. It keeps no state of its own.

pub mod builtin;
pub mod ext;
pub mod front;
#[doc(hidden)]
pub mod js_worker;
pub mod kernel;
pub mod sandbox;

mod jsonrpc_stdio;
