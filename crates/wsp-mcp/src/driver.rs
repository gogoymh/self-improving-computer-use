//! How the task loop sees and operates a screen.
//!
//! A driver is an external program that speaks one JSON object per line on stdin and stdout, named
//! by whoever starts the server. The server ships no driver for a real desktop, only a simulated
//! GUI.

use crate::decide::Candidate;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

/// Longest line accepted from a driver or an MCP client.
pub const MAX_LINE: u64 = 48 * 1024 * 1024;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Element {
    pub id: String,
    #[serde(default)]
    pub label: String,
    /// `button`, `link`, `textbox`, `password`, `checkbox`, ...
    #[serde(default)]
    pub role: String,
    /// `[x1, y1, x2, y2]` in thousandths of the screen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
    /// The driver knows that this holds a secret or must not be touched.
    #[serde(default)]
    pub sensitive: bool,
    /// Current content, for example of a text field. Part of the change detection, never logged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

impl Element {
    pub fn accepts_text(&self) -> bool {
        let role = self.role.to_lowercase();
        ["text", "input", "search", "combobox", "password"]
            .iter()
            .any(|r| role.contains(r))
            && role != "text"
            && role != "statictext"
    }

    pub fn candidate(&self) -> Candidate {
        Candidate {
            id: self.id.clone(),
            label: self.label.clone(),
            bbox: self.bbox,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// What the screen says in words: window title, visible text.
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub elements: Vec<Element>,
    /// Optional screenshot file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<PathBuf>,
    /// The driver knows that the whole screen is private.
    #[serde(default)]
    pub sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    Click { target: String },
    Type { target: String, text: String },
}

pub trait Driver {
    fn observe(&mut self, timeout: Duration) -> Result<Observation>;
    fn act(&mut self, action: &Action, timeout: Duration) -> Result<()>;
}

/// Serve one request line of the JSONL protocol; used by driver programs written in Rust.
///
/// Requests: `{"op":"observe"}` and `{"op":"act","action":{"type":"click","target":"id"}}`.
/// Replies: `{"ok":true,"observation":{...}}`, `{"ok":true}` or `{"ok":false,"error":"..."}`.
pub fn answer(driver: &mut dyn Driver, line: &str) -> Value {
    let forever = Duration::MAX;
    let run = |driver: &mut dyn Driver| -> Result<Value> {
        let request: Value = serde_json::from_str(line)?;
        match request["op"].as_str() {
            Some("observe") => Ok(json!({"ok": true, "observation": driver.observe(forever)?})),
            Some("act") => {
                driver.act(&serde_json::from_value(request["action"].clone())?, forever)?;
                Ok(json!({"ok": true}))
            }
            _ => anyhow::bail!("unknown op"),
        }
    };
    run(driver).unwrap_or_else(|e| json!({"ok": false, "error": format!("{e:#}")}))
}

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
                anyhow::bail!(
                    "the driver did not answer in {:.1} s",
                    timeout.as_secs_f64()
                );
            }
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("the driver exited"),
        };
        let reply: Value = serde_json::from_str(&line).context("the driver sent invalid JSON")?;
        self.broken = false;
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

    fn act(&mut self, action: &Action, timeout: Duration) -> Result<()> {
        self.call(&json!({"op": "act", "action": action}), timeout)?;
        Ok(())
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
            state,
            elements: elements.into_iter().enumerate().map(element).collect(),
            ..Observation::default()
        })
    }

    fn act(&mut self, action: &Action, _timeout: Duration) -> Result<()> {
        let (Action::Click { target } | Action::Type { target, .. }) = action;
        let (_, elements) = self.view();
        let (id, ..) = elements
            .into_iter()
            .find(|(id, ..)| id == target)
            .with_context(|| format!("no element '{target}' on this screen"))?;
        self.actions.push(action.clone());
        match action {
            Action::Type { text, .. } if id == "name" => self.device_name = text.clone(),
            Action::Type { .. } => anyhow::bail!("'{target}' does not take text"),
            Action::Click { .. } => match id {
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
