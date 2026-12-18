//! Local MCP server for computer-use decisions.
//!
//! A calling agent keeps its large model for planning and asks this server for the many small
//! choices on the way: which element, yes or no, what next. One decision is one forward pass of a
//! resident 2B model. The server acts alone only when the model is sure and the action can be
//! undone; everything else goes back to the caller with a machine-readable reason.

pub mod backend;
mod coordinate;
pub mod decide;
pub mod driver;
pub mod experience;
pub mod gate;
pub mod judge;
mod learning;
pub mod locate;
pub mod policy;
pub mod risk;
pub mod rpc;
pub mod state;
pub mod task;
pub mod tools;
pub mod trace;

pub use rpc::{run_stdio, serve, ServeArgs};
