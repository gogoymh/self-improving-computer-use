//! Operate real desktop apps through the accessibility tree, without taking the user's focus,
//! pointer or clipboard.
//!
//! macOS uses the Accessibility API, Windows UI Automation, Linux AT-SPI. What cannot be done that
//! way is refused with a reason instead of being done with synthetic mouse and keyboard events.
//! Logs are English, go to stderr and never contain screen text or typed text.

pub mod shared;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::Desktop;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::Desktop;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use crate::windows::Desktop;

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
compile_error!("sicu-desktop supports macOS, Windows and Linux");
