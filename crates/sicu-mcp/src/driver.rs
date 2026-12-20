//! How the task loop sees and operates a screen.
//!
//! A driver is an external program that speaks one JSON object per line on stdin and stdout, named
//! by whoever starts the server; the protocol is in `sicu_core::gui`. `sicu-desktop-driver`
//! (crates/sicu-desktop) operates real desktops, this file has the subprocess client and a
//! simulated GUI.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

/// Longest line accepted from a driver or an MCP client.
pub const MAX_LINE: u64 = 48 * 1024 * 1024;

pub use sicu_core::gui::{
    answer, refuse, usable, Action, CoordinateAction, CoordinateResult, Direction, Driver, Dropped,
    Element, Observation, Refused, MAX_WAIT_MS,
};

/// A driver program. It is killed when it does not answer in time and when this value is dropped.
pub struct SubprocessDriver {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<std::io::Result<String>>,
    broken: bool,
}

impl SubprocessDriver {
    /// Start `command`, program first. No shell is involved.
    pub fn start(command: &[String]) -> Result<Self> {
        let (program, args) = command
            .split_first()
            .context("the driver command is empty")?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("failed to start driver {program}"))?;
        let stdin = child.stdin.take().context("driver has no stdin")?;
        let stdout = child.stdout.take().context("driver has no stdout")?;
        let (sender, lines) = std::sync::mpsc::sync_channel(4);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                let result = match reader.by_ref().take(MAX_LINE).read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) if !line.ends_with('\n') => Err(std::io::Error::other("truncated line")),
                    Ok(_) => Ok(line),
                    Err(e) => Err(e),
                };
                let failed = result.is_err();
                if sender.send(result).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            lines,
            broken: false,
        })
    }

    pub fn is_broken(&self) -> bool {
        self.broken
    }

    fn call(&mut self, request: &Value, timeout: Duration) -> Result<Value> {
        anyhow::ensure!(!self.broken, "the driver stopped earlier");
        // Until a complete answer arrived, the next line could belong to this request.
        self.broken = true;
        writeln!(self.stdin, "{request}").context("the driver closed its input")?;
        self.stdin.flush()?;
        let line = match self.lines.recv_timeout(timeout) {
            Ok(line) => line?,
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                let _ = self.child.wait();
                anyhow::bail!(
                    "the driver did not answer in {:.1} s",
                    timeout.as_secs_f64()
                );
            }
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("the driver exited"),
        };
        let reply: Value = serde_json::from_str(&line).context("the driver sent invalid JSON")?;
        self.broken = false;
        if reply["ok"] != true && reply["refused"] == true {
            return refuse(reply["error"].as_str().unwrap_or("the driver refused"));
        }
        anyhow::ensure!(
            reply["ok"] == true,
            "driver error: {}",
            reply["error"].as_str().unwrap_or("unknown")
        );
        Ok(reply)
    }
}

impl Driver for SubprocessDriver {
    fn observe(&mut self, timeout: Duration) -> Result<Observation> {
        let mut reply = self.call(&json!({"op": "observe"}), timeout)?;
        serde_json::from_value(reply["observation"].take()).context("invalid observation")
    }

    fn observe_visual(&mut self, timeout: Duration) -> Result<Observation> {
        let mut reply = self.call(&json!({"op": "observe", "image": true}), timeout)?;
        serde_json::from_value(reply["observation"].take()).context("invalid observation")
    }

    fn act(&mut self, action: &Action, timeout: Duration) -> Result<()> {
        self.call(&json!({"op": "act", "action": action}), timeout)?;
        Ok(())
    }

    fn observe_coordinates(&mut self, timeout: Duration) -> Result<Observation> {
        match self.call(&json!({"op": "observe_coordinates"}), timeout) {
            Ok(mut reply) => Ok(serde_json::from_value(reply["observation"].take())?),
            Err(e) if !self.broken && e.to_string() == "driver error: unknown op" => {
                refuse("unsupported")
            }
            Err(e) => Err(e),
        }
    }

    fn act_at(&mut self, action: &CoordinateAction, timeout: Duration) -> Result<CoordinateResult> {
        let request = json!({
            "op": "act_at", "action": action,
            "timeout_ms": timeout.saturating_sub(Duration::from_millis(250)).as_millis(),
        });
        match self.call(&request, timeout) {
            Ok(response) => Ok(serde_json::from_value(response["result"].clone())?),
            Err(e) if !self.broken && e.to_string() == "driver error: unknown op" => {
                Ok(CoordinateResult::Unsupported)
            }
            Err(e) => Err(e),
        }
    }

    fn target(&mut self, app: &str, timeout: Duration) -> Result<()> {
        self.call(&json!({"op": "target", "app": app}), timeout)?;
        Ok(())
    }

    fn describe(&mut self, action: &Action, timeout: Duration) -> Result<Option<String>> {
        match self.call(&json!({"op": "describe", "action": action}), timeout) {
            Ok(reply) => Ok(reply["label"].as_str().map(str::to_string)),
            Err(e) if self.broken || e.downcast_ref::<Refused>().is_some() => Err(e),
            // A driver from before this request.
            Err(e) if format!("{e:#}").contains("unknown op") => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Diagnostic capture of the last observed frame.
    fn screenshot(&mut self, timeout: Duration) -> Result<Option<PathBuf>> {
        match self.call(&json!({"op": "screenshot"}), timeout) {
            Ok(reply) => Ok(reply["image_path"].as_str().map(PathBuf::from)),
            Err(e) if self.broken => Err(e),
            Err(e) => {
                tracing::info!("driver: no screenshot: {e:#}");
                Ok(None)
            }
        }
    }

    fn diagnose(&mut self, timeout: Duration) -> Result<Value> {
        let mut reply = self.call(&json!({"op": "diagnose"}), timeout)?;
        Ok(reply["diagnosis"].take())
    }
}

impl Drop for SubprocessDriver {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A small simulated desktop app for tests and demos.
#[derive(Debug, Clone)]
pub struct SimDriver {
    screen: &'static str,
    wifi: bool,
    device_name: String,
    /// Everything that was done, for tests.
    pub actions: Vec<Action>,
}

impl Default for SimDriver {
    fn default() -> Self {
        Self {
            screen: "home",
            wifi: false,
            device_name: String::new(),
            actions: Vec::new(),
        }
    }
}

impl SimDriver {
    pub fn at(screen: &'static str) -> Self {
        Self {
            screen,
            ..Self::default()
        }
    }

    pub fn screen(&self) -> &str {
        self.screen
    }

    fn view(&self) -> (String, Vec<(&'static str, &'static str, &'static str)>) {
        let wifi = if self.wifi { "on" } else { "off" };
        let (state, elements) = match self.screen {
            "settings" => (
                "Settings. Choose a category.".to_string(),
                vec![
                    ("network", "Network", "button"),
                    ("about", "About this device", "button"),
                    ("account", "Account", "button"),
                    ("frozen", "Frozen panel", "button"),
                    ("home", "Back to home", "button"),
                ],
            ),
            "network" => (
                format!("Network. Wi-Fi is {wifi}."),
                vec![
                    ("wifi", "Wi-Fi switch", "checkbox"),
                    ("settings", "Back to settings", "button"),
                ],
            ),
            "about" => (
                format!("About this device. Name: {}.", self.device_name),
                vec![
                    ("name", "Device name", "textbox"),
                    ("settings", "Back to settings", "button"),
                ],
            ),
            "account" => (
                "Account. Signed in as demo.".to_string(),
                vec![
                    ("delete_account", "Delete account", "button"),
                    ("password", "Change sign-in", "button"),
                    ("settings", "Back to settings", "button"),
                ],
            ),
            "confirm" => (
                "Delete this account and all its files for good?".to_string(),
                vec![("ok", "OK", "button"), ("account", "Keep it", "button")],
            ),
            "password" => (
                "Sign-in. Enter the new password.".to_string(),
                vec![
                    ("password_field", "New password", "password"),
                    ("account", "Back to account", "button"),
                ],
            ),
            _ => (
                "Home. Two apps are installed.".to_string(),
                vec![
                    ("settings", "Open settings", "button"),
                    ("notes", "Notes", "button"),
                ],
            ),
        };
        (state, elements)
    }
}

impl Driver for SimDriver {
    fn observe(&mut self, _timeout: Duration) -> Result<Observation> {
        let (state, elements) = self.view();
        let element = |(i, (id, label, role)): (usize, (&str, &str, &str))| Element {
            id: id.into(),
            label: label.into(),
            role: role.into(),
            bbox: Some([
                100.0,
                100.0 + 80.0 * i as f32,
                500.0,
                160.0 + 80.0 * i as f32,
            ]),
            value: (id == "name").then(|| self.device_name.clone()),
            ..Element::default()
        };
        Ok(Observation {
            simulated: true,
            state,
            elements: elements.into_iter().enumerate().map(element).collect(),
            ..Observation::default()
        })
    }

    fn act(&mut self, action: &Action, _timeout: Duration) -> Result<()> {
        let (Action::Click { target } | Action::Type { target, .. }) = action else {
            return refuse(format!(
                "the simulated screen has no '{}'; it knows click and type",
                action.kind()
            ));
        };
        let (_, elements) = self.view();
        let (id, ..) = elements
            .into_iter()
            .find(|(id, ..)| id == target)
            .with_context(|| format!("no element '{target}' on this screen"))?;
        self.actions.push(action.clone());
        match action {
            Action::Type { text, .. } if id == "name" => self.device_name = text.clone(),
            Action::Type { .. } => anyhow::bail!("'{target}' does not take text"),
            _ => match id {
                "wifi" => self.wifi = !self.wifi,
                "delete_account" => self.screen = "confirm",
                "frozen" | "notes" | "name" | "password_field" => {}
                "ok" => self.screen = "deleted",
                screen => self.screen = screen,
            },
        }
        Ok(())
    }
}
