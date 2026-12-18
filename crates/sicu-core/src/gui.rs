//! The screen-driver protocol: what a driver reports about a screen and what it is asked to do.
//!
//! A driver is a program that answers one JSON object per line. Requests:
//!
//! * `{"op":"observe"}` gives `{"ok":true,"observation":{...}}`
//! * `{"op":"observe","image":true}` asks for a paired image in the same response and frame.
//! * `{"op":"act","action":{"type":"click","target":"id"}}` gives `{"ok":true}`
//! * `{"op":"act_at","action":{...}}` operates on the most recent paired capture
//! * `{"op":"target","app":"TextEdit"}` chooses the app that the next observations show
//! * `{"op":"describe","action":{...}}` gives `{"ok":true,"label":"Move to Trash"}`, what an action
//!   without a target element would press
//! * `{"op":"screenshot"}` gives `{"ok":true,"image_path":"..."}` for the last observation
//! * `{"op":"diagnose"}` gives `{"ok":true,"diagnosis":{...}}`
//!
//! Every failure is `{"ok":false,"error":"..."}`. A driver that will not do something on purpose,
//! because it would take the focus or the pointer, adds `"refused":true`: nothing happened and it
//! can be asked further. Only the first two requests are required, and every field beyond `id` is
//! optional, so drivers written for the first version of the protocol keep working.

use crate::screen::bbox_from_1000;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;

fn yes() -> bool {
    true
}

fn is_true(b: &bool) -> bool {
    *b
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// `false` for a greyed-out element, which is never acted on.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub enabled: bool,
    /// Tooltip or accessibility help.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// State of a checkbox, switch or radio button.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
}

impl Default for Element {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            role: String::new(),
            bbox: None,
            sensitive: false,
            value: None,
            enabled: true,
            help: None,
            checked: None,
        }
    }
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

    /// A field that holds more than one line, where a line break is text and not "submit".
    pub fn is_multiline(&self) -> bool {
        let role = self.role.to_lowercase();
        role.contains("textarea") || role.contains("document") || role.contains("editor")
    }

    pub fn is_toggle(&self) -> bool {
        let role = self.role.to_lowercase();
        self.checked.is_some()
            || ["check", "switch", "radio", "toggle"]
                .iter()
                .any(|r| role.contains(r))
    }

    pub fn is_choice(&self) -> bool {
        let role = self.role.to_lowercase();
        ["popup", "combobox", "select", "listbox", "list"]
            .iter()
            .any(|r| role.contains(r))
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
    /// Stable identity of the captured window or surface, when the driver has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_id: Option<String>,
    /// Bounds of the captured view in the driver's desktop input units (x, y, width, height).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_bounds: Option<[f64; 4]>,
    /// In-memory PNG from this exact observation, on the same frame as the boxes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    /// Regions explicitly certified free of sensitive pixels by the trusted driver.
    /// Empty means the image is ineligible for retention.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub learning_regions: Vec<[f32; 4]>,
    /// The driver knows that the whole screen is private.
    #[serde(default)]
    pub sensitive: bool,
    /// Name of the app the elements belong to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    /// Title of the window the elements belong to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
    /// Text of the dialog, sheet or alert that waits for an answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    /// Not a real screen: nothing on it can do harm.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub simulated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    Click {
        target: String,
    },
    /// Insert text at the caret of a text area; replace the content of a one-line field.
    Type {
        target: String,
        text: String,
    },
    DoubleClick {
        target: String,
    },
    /// Open the context menu; its items are elements of the next observation.
    RightClick {
        target: String,
    },
    /// One key or chord, such as `escape` or `cmd+s`.
    PressKey {
        key: String,
    },
    Scroll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<String>,
        direction: Direction,
        /// Pages.
        #[serde(default = "one_page")]
        amount: f32,
    },
    /// Replace the whole content or position of a field, slider or stepper.
    SetValue {
        target: String,
        value: String,
    },
    /// Choose an entry of a pop-up button, combo box or list by its text.
    Select {
        target: String,
        option: String,
    },
    SetChecked {
        target: String,
        checked: bool,
    },
    /// Choose a menu-bar entry by its path, such as `["View", "Zoom In"]`.
    Menu {
        path: Vec<String>,
    },
    /// Observe and operate another window of the app, named by a part of its title.
    SwitchWindow {
        title: String,
    },
    /// Open an app in the background and make it the target.
    OpenApp {
        name: String,
    },
    Wait {
        ms: u64,
    },
    Back,
}

/// Pointer and keyboard input tied to a paired visual observation.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateAction {
    pub surface_id: String,
    pub bounds: [f64; 4],
    pub point: [f32; 2],
    pub input: CoordinateInput,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CoordinateInput {
    Click,
    DoubleClick,
    RightClick,
    Type { text: String },
    PressKey { key: String },
    Scroll { direction: Direction, amount: f32 },
    Drag { destination: [f32; 2] },
}

impl CoordinateInput {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::DoubleClick => "double_click",
            Self::RightClick => "right_click",
            Self::Type { .. } => "type",
            Self::PressKey { .. } => "press_key",
            Self::Scroll { .. } => "scroll",
            Self::Drag { .. } => "drag",
        }
    }
}

/// A driver must never map a point outside the paired capture. The final pixel is inside
/// the right/bottom edge. Bounds are in input units, so Retina/DPI scaling is applied once.
pub fn desktop_point(bounds: [f64; 4], point: [f32; 2]) -> Option<[f64; 2]> {
    let [x, y, width, height] = bounds;
    if !bounds.iter().all(|v| v.is_finite())
        || width < 1.0
        || height < 1.0
        || !point.iter().all(|v| (0.0..=1000.0).contains(v))
    {
        return None;
    }
    let [u, v] = point.map(|v| f64::from(v) / 1000.0);
    let mapped = [
        x + (u * width).min(width - 1.0),
        y + (v * height).min(height - 1.0),
    ];
    mapped.iter().all(|v| v.is_finite()).then_some(mapped)
}

/// A response may report a completed focus click even when keyboard input was withheld.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateResult {
    Executed,
    FocusFailed,
    PartialFocusFailed,
    ScreenChanged,
    PermissionDenied,
    SensitiveTarget,
    Unsupported,
    InvalidInput,
}

fn one_page() -> f32 {
    1.0
}

/// Longest wait a driver accepts in one action.
pub const MAX_WAIT_MS: u64 = 10_000;

impl Action {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Click { .. } => "click",
            Self::Type { .. } => "type",
            Self::DoubleClick { .. } => "double_click",
            Self::RightClick { .. } => "right_click",
            Self::PressKey { .. } => "press_key",
            Self::Scroll { .. } => "scroll",
            Self::SetValue { .. } => "set_value",
            Self::Select { .. } => "select",
            Self::SetChecked { .. } => "set_checked",
            Self::Menu { .. } => "menu",
            Self::SwitchWindow { .. } => "switch_window",
            Self::OpenApp { .. } => "open_app",
            Self::Wait { .. } => "wait",
            Self::Back => "back",
        }
    }

    /// The element the action is done to, if it is done to one.
    pub fn target(&self) -> Option<&str> {
        match self {
            Self::Click { target }
            | Self::Type { target, .. }
            | Self::DoubleClick { target }
            | Self::RightClick { target }
            | Self::SetValue { target, .. }
            | Self::Select { target, .. }
            | Self::SetChecked { target, .. } => Some(target),
            Self::Scroll { target, .. } => target.as_deref(),
            _ => None,
        }
    }
}

/// The driver would have had to take the user's focus, pointer or clipboard, or the app offers no
/// way to do this; nothing was done.
#[derive(Debug)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

pub fn refuse<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(anyhow::Error::new(Refused(why.to_string())))
}

pub trait Driver {
    fn observe(&mut self, timeout: Duration) -> Result<Observation>;
    fn act(&mut self, action: &Action, timeout: Duration) -> Result<()>;

    /// Paired capture suitable for coordinate input.
    fn observe_coordinates(&mut self, _timeout: Duration) -> Result<Observation> {
        refuse("unsupported")
    }

    fn act_at(
        &mut self,
        _action: &CoordinateAction,
        _timeout: Duration,
    ) -> Result<CoordinateResult> {
        Ok(CoordinateResult::Unsupported)
    }

    /// One observation paired with its image when capture is supported.
    fn observe_visual(&mut self, timeout: Duration) -> Result<Observation> {
        self.observe(timeout)
    }

    /// Observe and operate `app` from now on.
    fn target(&mut self, app: &str, _timeout: Duration) -> Result<()> {
        refuse(format!(
            "this driver cannot choose an app; '{app}' was asked for"
        ))
    }

    /// What an action without a target element would press, in the words of the screen: the title
    /// of the menu entry behind a shortcut, for example. `None` if the driver does not know.
    fn describe(&mut self, _action: &Action, _timeout: Duration) -> Result<Option<String>> {
        Ok(None)
    }

    /// A picture of what the last observation showed, if the driver can take one.
    fn screenshot(&mut self, _timeout: Duration) -> Result<Option<PathBuf>> {
        Ok(None)
    }

    /// What the driver can do here and which permissions are missing.
    fn diagnose(&mut self, _timeout: Duration) -> Result<Value> {
        refuse("this driver has no diagnosis")
    }
}

/// Serve one request line of the protocol; used by driver programs written in Rust.
pub fn answer(driver: &mut dyn Driver, line: &str) -> Value {
    let forever = Duration::MAX;
    let run = |driver: &mut dyn Driver| -> Result<Value> {
        let mut request: Value = serde_json::from_str(line)?;
        match request["op"].as_str() {
            Some("observe") => {
                let observation = if request["image"] == true {
                    driver.observe_visual(forever)?
                } else {
                    driver.observe(forever)?
                };
                Ok(json!({"ok": true, "observation": observation}))
            }
            Some("act") => {
                driver.act(&serde_json::from_value(request["action"].clone())?, forever)?;
                Ok(json!({"ok": true}))
            }
            Some("observe_coordinates") => {
                Ok(json!({"ok": true, "observation": driver.observe_coordinates(forever)?}))
            }
            Some("act_at") => {
                let action = serde_json::from_value(request["action"].take())
                    .map_err(|_| anyhow::anyhow!("invalid coordinate action"))?;
                let timeout = Duration::from_millis(
                    request["timeout_ms"].as_u64().unwrap_or(15_000).min(15_000),
                );
                Ok(json!({"ok": true, "result": driver.act_at(&action, timeout)?}))
            }
            Some("target") => {
                let app = request["app"].as_str().unwrap_or_default();
                anyhow::ensure!(!app.is_empty(), "app is missing");
                driver.target(app, forever)?;
                Ok(json!({"ok": true}))
            }
            Some("describe") => {
                let action = serde_json::from_value(request["action"].clone())?;
                Ok(json!({"ok": true, "label": driver.describe(&action, forever)?}))
            }
            Some("screenshot") => {
                Ok(json!({"ok": true, "image_path": driver.screenshot(forever)?}))
            }
            Some("diagnose") => Ok(json!({"ok": true, "diagnosis": driver.diagnose(forever)?})),
            _ => anyhow::bail!("unknown op"),
        }
    };
    run(driver).unwrap_or_else(|e| {
        let refused = e.downcast_ref::<Refused>().is_some();
        json!({"ok": false, "refused": refused, "error": format!("{e:#}")})
    })
}

/// Elements that [`usable`] left out, and why.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Dropped {
    /// Elements that share their id with a different element.
    pub duplicate_id: usize,
    pub disabled: usize,
    /// Boxes that are broken or not on the screen.
    pub off_screen: usize,
}

impl Dropped {
    pub fn any(&self) -> bool {
        self.duplicate_id + self.disabled + self.off_screen > 0
    }
}

impl std::fmt::Display for Dropped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ignored elements: {} with a shared id, {} disabled, {} off screen",
            self.duplicate_id, self.disabled, self.off_screen
        )
    }
}

/// The part of a box that is on the screen, if its centre is.
fn on_screen(b: [f32; 4]) -> Option<[f32; 4]> {
    let [x1, y1, x2, y2] = b;
    if b.iter().any(|v| !v.is_finite()) || x1 >= x2 || y1 >= y2 {
        return None;
    }
    let inside = |v: f32| (0.0..=1000.0).contains(&v);
    if !inside((x1 + x2) / 2.0) || !inside((y1 + y2) / 2.0) {
        return None;
    }
    let clipped = b.map(|v| v.clamp(0.0, 1000.0));
    bbox_from_1000(clipped).is_ok().then_some(clipped)
}

/// `observation` with only the elements that can be acted on unambiguously: one element per id,
/// enabled, with its centre on the screen. An id that two different elements share names neither
/// of them, so both go.
pub fn usable(mut observation: Observation) -> (Observation, Dropped) {
    let mut dropped = Dropped::default();
    let mut by_id: std::collections::HashMap<String, Vec<Element>> = Default::default();
    for e in &observation.elements {
        let same = by_id.entry(e.id.clone()).or_default();
        if !same.contains(e) {
            same.push(e.clone());
        }
    }
    let mut seen = std::collections::HashSet::new();
    observation.elements.retain_mut(|e| {
        if by_id[&e.id].len() > 1 {
            dropped.duplicate_id += 1;
            return false;
        }
        if !seen.insert(e.id.clone()) {
            return false; // the same element, listed twice
        }
        if !e.enabled {
            dropped.disabled += 1;
            return false;
        }
        if let Some(b) = e.bbox {
            let Some(visible) = on_screen(b) else {
                dropped.off_screen += 1;
                return false;
            };
            e.bbox = Some(visible);
        }
        true
    });
    (observation, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(id: &str, label: &str) -> Element {
        Element {
            id: id.into(),
            label: label.into(),
            ..Element::default()
        }
    }

    #[test]
    fn coordinate_mapping_uses_capture_origin_and_input_units() {
        let crop = [-1024.0, 160.0, 400.0, 200.0];
        assert_eq!(desktop_point(crop, [250.0, 750.0]), Some([-924.0, 310.0]));
        assert_eq!(desktop_point(crop, [1000.0, 1000.0]), Some([-625.0, 359.0]));
        assert_eq!(desktop_point(crop, [1001.0, 20.0]), None);
        assert_eq!(desktop_point(crop, [f32::NAN, 20.0]), None);
        assert_eq!(desktop_point([0.0; 4], [0.0; 2]), None);
    }

    #[test]
    fn first_version_messages_still_parse() {
        let e: Element = serde_json::from_value(json!({"id": "a"})).unwrap();
        assert_eq!(e, element("a", ""));
        assert_eq!(
            serde_json::to_value(Action::Click { target: "a".into() }).unwrap(),
            json!({"type": "click", "target": "a"})
        );
        let o: Observation = serde_json::from_value(json!({"state": "Home"})).unwrap();
        assert!(!o.simulated && o.dialog.is_none());
        let scroll: Action =
            serde_json::from_value(json!({"type": "scroll", "direction": "down"})).unwrap();
        assert_eq!(scroll.target(), None);
        assert_eq!(scroll.kind(), "scroll");
    }

    #[test]
    fn shared_ids_disabled_and_off_screen_elements_are_not_usable() {
        let boxed = |id: &str, b: [f32; 4]| Element {
            bbox: Some(b),
            ..element(id, id)
        };
        let (screen, dropped) = usable(Observation {
            elements: vec![
                element("1", "Open report"),
                element("1", "Erase disk"),
                Element {
                    enabled: false,
                    ..element("2", "Save")
                },
                boxed("left", [-50.0, 10.0, -10.0, 30.0]),
                boxed("nan", [f32::NAN, 1.0, 2.0, 3.0]),
                boxed("cut", [950.0, 10.0, 1040.0, 30.0]),
                element("twice", "Help"),
                element("twice", "Help"),
            ],
            ..Observation::default()
        });
        let ids: Vec<&str> = screen.elements.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["cut", "twice"]);
        assert_eq!(screen.elements[0].bbox, Some([950.0, 10.0, 1000.0, 30.0]));
        assert_eq!(
            dropped,
            Dropped {
                duplicate_id: 2,
                disabled: 1,
                off_screen: 2
            }
        );
    }
}
