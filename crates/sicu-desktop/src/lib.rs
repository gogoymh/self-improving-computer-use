//! Desktop observations and actions for macOS Accessibility, Windows UI Automation and Linux
//! AT-SPI. Element actions preserve the user's focus and pointer. Opt-in foreground coordinate
//! input uses a paired macOS capture and Core Graphics events.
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
