//! Linux desktop driver. The accessibility bus is AT-SPI over D-Bus. This file reads whether that
//! bus is there. It does not synthesize pointer or keyboard events: an action that would take the
//! focus is refused. A runner without a session bus is reported in `diagnose`, not crashed.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sicu_core::gui::{refuse, Action, Driver, Observation};
use std::time::Duration;

pub struct Desktop {
    app: Option<String>,
}

impl Desktop {
    pub fn new() -> Result<Self> {
        Ok(Self { app: None })
    }

    /// Whether a session bus is there. AT-SPI is reached from that bus.
    fn session_bus() -> bool {
        zbus::blocking::Connection::session().is_ok()
    }

    pub fn enable_coordinate_input(&mut self) -> Result<()> {
        // Accept the shared flag. The coordinate protocol returns Unsupported on this build.
        Ok(())
    }

    /// Menu paths are not read on this build. The macOS driver returns them; here the caller gets
    /// the reason instead of an empty guess.
    pub fn menus(&self) -> Result<Vec<(Vec<String>, bool)>> {
        anyhow::bail!(
            "reading the AT-SPI menu bar of a live window was not confirmed on this build; \
             nothing was read"
        )
    }
}

impl Driver for Desktop {
    fn observe(&mut self, _timeout: Duration) -> Result<Observation> {
        anyhow::ensure!(
            Self::session_bus(),
            "AT-SPI is not available: there is no session bus. Nothing was read"
        );
        let app = self
            .app
            .as_deref()
            .context("no app was chosen: name one with open_app, target or --app")?;
        tracing::info!("desktop: session bus is up; the tree of '{app}' was not walked");
        anyhow::bail!(
            "reading the AT-SPI tree of a live window was not confirmed on this build; \
             nothing was read"
        )
    }

    fn act(&mut self, action: &Action, _timeout: Duration) -> Result<()> {
        refuse(format!(
            "a '{}' on Linux would be sent through AT-SPI and can take the focus; \
             that path was not confirmed on a runner, so nothing was pressed",
            action.kind()
        ))
    }

    fn target(&mut self, app: &str, _timeout: Duration) -> Result<()> {
        anyhow::ensure!(!app.trim().is_empty(), "app is missing");
        self.app = Some(app.to_string());
        Ok(())
    }

    fn diagnose(&mut self, _timeout: Duration) -> Result<Value> {
        let ready = Self::session_bus();
        let missing = if ready {
            json!([])
        } else {
            json!([{
                "permission": "AT-SPI",
                "fix": "Start a session bus and the AT-SPI registry (org.a11y.Bus). \
                        A CI runner without a desktop session does not have one."
            }])
        };
        Ok(json!({
            "platform": "linux",
            "api": "AT-SPI",
            "ready": ready,
            "pictures": false,
            "coordinate_input": false,
            "app": self.app,
            "missing": missing,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnosis_names_the_platform() {
        let mut desktop = Desktop::new().unwrap();
        let report = desktop.diagnose(Duration::from_secs(2)).unwrap();
        assert_eq!(report["platform"], "linux");
        assert_eq!(report["api"], "AT-SPI");
        assert!(report["ready"].is_boolean());
    }
}
