//! Foreground input for one opt-in, paired window capture.

use super::*;
use sicu_core::gui::{
    desktop_point, CoordinateAction, CoordinateInput, CoordinateResult as Status,
};

const ON_SCREEN_ONLY: u32 = 1;
const LEFT_DOWN: u32 = 1;
const LEFT_UP: u32 = 2;
const RIGHT_DOWN: u32 = 3;
const RIGHT_UP: u32 = 4;
const LEFT_DRAGGED: u32 = 6;
const CLICK_COUNT: u32 = 1;
const HID_EVENT_TAP: u32 = 0;
const PIXEL_SCROLL: u32 = 0;

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
    fn CGEventCreateMouseEvent(source: CFTypeRef, kind: u32, point: Pair, button: u32)
        -> CFTypeRef;
    fn CGEventCreateKeyboardEvent(source: CFTypeRef, code: u16, down: bool) -> CFTypeRef;
    fn CGEventCreateScrollWheelEvent2(
        source: CFTypeRef,
        units: u32,
        wheels: u32,
        vertical: i32,
        horizontal: i32,
        third: i32,
    ) -> CFTypeRef;
    fn CGEventSetLocation(event: CFTypeRef, point: Pair);
    fn CGEventSetIntegerValueField(event: CFTypeRef, field: u32, value: i64);
    fn CGEventSetFlags(event: CFTypeRef, flags: u64);
    fn CGEventKeyboardSetUnicodeString(event: CFTypeRef, len: usize, string: *const u16);
    fn CGEventPost(tap: u32, event: CFTypeRef);
    fn AXUIElementCopyElementAtPosition(
        root: CFTypeRef,
        x: f32,
        y: f32,
        out: *mut CFTypeRef,
    ) -> i32;
}

pub(super) fn can_post() -> bool {
    unsafe { CGPreflightPostEventAccess() }
}

#[derive(PartialEq)]
pub(super) struct Capture {
    id: i64,
    bounds: [f64; 4],
    window: Ax,
    when: Instant,
}

struct Event(CFType);

impl Event {
    fn new(ptr: CFTypeRef) -> Option<Self> {
        (!ptr.is_null()).then(|| unsafe { Self(CFType::wrap_under_create_rule(ptr)) })
    }

    fn mouse(kind: u32, at: Pair, button: u32, count: i64) -> Option<Self> {
        let event =
            Self::new(unsafe { CGEventCreateMouseEvent(std::ptr::null(), kind, at, button) })?;
        unsafe { CGEventSetIntegerValueField(event.0.as_CFTypeRef(), CLICK_COUNT, count) };
        Some(event)
    }

    fn key(code: u16, flags: u64, text: &[u16]) -> Option<[Self; 2]> {
        let mut events = Vec::with_capacity(2);
        for down in [true, false] {
            let event =
                Self::new(unsafe { CGEventCreateKeyboardEvent(std::ptr::null(), code, down) })?;
            unsafe {
                CGEventSetFlags(event.0.as_CFTypeRef(), flags);
                if !text.is_empty() {
                    CGEventKeyboardSetUnicodeString(
                        event.0.as_CFTypeRef(),
                        text.len(),
                        text.as_ptr(),
                    );
                }
            }
            events.push(event);
        }
        events.try_into().ok()
    }

    fn scroll(at: Pair, vertical: i32, horizontal: i32) -> Option<Self> {
        let event = Self::new(unsafe {
            CGEventCreateScrollWheelEvent2(
                std::ptr::null(),
                PIXEL_SCROLL,
                2,
                vertical,
                horizontal,
                0,
            )
        })?;
        unsafe { CGEventSetLocation(event.0.as_CFTypeRef(), at) };
        Some(event)
    }

    fn post(&self) {
        unsafe { CGEventPost(HID_EVENT_TAP, self.0.as_CFTypeRef()) };
    }
}

fn click(at: Pair, right: bool, count: i64) -> Option<[Event; 2]> {
    let (down, up, button) = if right {
        (RIGHT_DOWN, RIGHT_UP, 1)
    } else {
        (LEFT_DOWN, LEFT_UP, 0)
    };
    Some([
        Event::mouse(down, at, button, count)?,
        Event::mouse(up, at, button, count)?,
    ])
}

fn inside([x, y, w, h]: [f64; 4], at: Pair) -> bool {
    at.a >= x && at.a < x + w && at.b >= y && at.b < y + h
}

fn at(bounds: [f64; 4], point: [f32; 2]) -> Option<Pair> {
    let [a, b] = desktop_point(bounds, point)?;
    Some(Pair { a, b })
}

fn hit(app: &Ax, at: Pair) -> Option<Ax> {
    let mut found = std::ptr::null();
    let error = unsafe {
        AXUIElementCopyElementAtPosition(app.0.as_CFTypeRef(), at.a as f32, at.b as f32, &mut found)
    };
    (!found.is_null() && error == 0).then(|| unsafe { Ax(CFType::wrap_under_create_rule(found)) })
}

fn secure(ax: &Ax) -> bool {
    ax.string("AXSubrole") == "AXSecureTextField" || ax.role() == "AXSecureTextField"
}

fn editable(ax: &Ax) -> bool {
    !secure(ax)
        && ax.number("AXEnabled") != Some(0.0)
        && matches!(
            ax.role().as_str(),
            "AXTextField" | "AXTextArea" | "AXComboBox"
        )
}

fn focused_at(app: &Ax, window: &Ax, point: Pair) -> bool {
    if app.element("AXFocusedWindow").as_ref() != Some(window) {
        return false;
    }
    let Some(focused) = app.element("AXFocusedUIElement") else {
        return false;
    };
    focused.frame().is_some_and(|bounds| inside(bounds, point))
        && editable(&focused)
        && hit(app, point).is_some_and(|node| {
            let mut node = Some(node);
            for _ in 0..8 {
                let Some(current) = node else { break };
                if secure(&current) {
                    return false;
                }
                if current == focused {
                    return true;
                }
                node = current.element("AXParent");
            }
            false
        })
}

fn chord_events(key: &str) -> Option<[Event; 2]> {
    let chord = parse_chord(key).ok()?;
    // Use only editable-field chords whose ordinary effects stay local. Global
    // shortcuts, submit, clipboard extraction and app-defined modifier chords are withheld.
    let code = match (
        chord.key.as_str(),
        chord.command,
        chord.control,
        chord.option,
        chord.shift,
    ) {
        ("a", true, false, false, false) => 0,
        ("z", true, false, false, _) => 6,
        ("escape", false, false, false, false) => 53,
        ("tab", false, false, false, _) => 48,
        ("delete", false, false, false, false) => 51,
        ("space", false, false, false, false) => 49,
        ("left", false, false, false, _) => 123,
        ("right", false, false, false, _) => 124,
        ("down", false, false, false, _) => 125,
        ("up", false, false, false, _) => 126,
        ("home", false, false, false, _) => 115,
        ("end", false, false, false, _) => 119,
        ("pageup", false, false, false, false) => 116,
        ("pagedown", false, false, false, false) => 121,
        (text, false, false, false, false)
            if text.chars().count() == 1 && !text.contains(char::is_control) =>
        {
            return Event::key(0, 0, &text.encode_utf16().collect::<Vec<_>>());
        }
        _ => return None,
    };
    let flags = (u64::from(chord.shift) << 17) | (u64::from(chord.command) << 20);
    Event::key(code, flags, &[])
}

impl Desktop {
    pub fn enable_coordinate_input(&mut self) -> Result<()> {
        self.coordinate_enabled = true;
        Ok(())
    }

    fn coordinate_permissions(&self) -> bool {
        self.coordinate_enabled
            && unsafe {
                AXIsProcessTrusted() != 0 && CGPreflightScreenCaptureAccess() && can_post()
            }
    }

    pub(super) fn observe_coordinate_window(&mut self, timeout: Duration) -> Result<Observation> {
        self.coordinate_capture = None;
        let when = Instant::now();
        if !self.coordinate_permissions() {
            return refuse("permission_denied");
        }
        let (app, pid) = self.root()?;
        let window = self.window(&app)?;
        if front_pid() != Some(pid) || app.element("AXFocusedWindow").as_ref() != Some(&window) {
            return refuse("screen_changed");
        }
        let view = self.observe_visual(timeout)?;
        if front_pid() != Some(pid) || app.element("AXFocusedWindow").as_ref() != Some(&window) {
            return refuse("screen_changed");
        }
        if let (Some(id), Some(bounds), Some(_)) =
            (&view.surface_id, view.capture_bounds, &view.image_base64)
        {
            if let Ok(id) = id.parse() {
                self.coordinate_capture = Some(Capture {
                    id,
                    bounds,
                    window,
                    when,
                });
            }
        }
        Ok(view)
    }

    pub(super) fn act_in_coordinate_window(
        &mut self,
        action: &CoordinateAction,
        timeout: Duration,
    ) -> Result<Status> {
        let captured = self.coordinate_capture.take();
        if !self.coordinate_permissions() {
            return Ok(Status::PermissionDenied);
        }
        let Some(captured) = captured else {
            return Ok(Status::ScreenChanged);
        };
        if captured.when.elapsed() > Duration::from_secs(8)
            || captured.id.to_string() != action.surface_id
            || captured.bounds != action.bounds
        {
            return Ok(Status::ScreenChanged);
        }
        let Some(point) = at(action.bounds, action.point) else {
            return Ok(Status::InvalidInput);
        };
        let Some((app, pid)) = self.app.as_ref().map(|app| (Ax::app(app.pid), app.pid)) else {
            return Ok(Status::ScreenChanged);
        };
        app.timeout(0.15);
        let active = || {
            front_pid() == Some(pid)
                && app.element("AXFocusedWindow").as_ref() == Some(&captured.window)
        };
        let limit = Instant::now() + timeout.min(Duration::from_secs(2));
        let topmost = |point: Pair, windows: &[(i64, [f64; 4])]| {
            windows.iter().find(|(_, bounds)| inside(*bounds, point))
                == Some(&(captured.id, captured.bounds))
        };
        // The server's z-order catches windows missing from the accessibility tree.
        // System-wide hit testing also accounts for non-interactive compositor surfaces.
        let system = unsafe { Ax(CFType::wrap_under_create_rule(AXUIElementCreateSystemWide())) };
        system.timeout(0.15);
        let visible_hit = |point| {
            let node = hit(&system, point)?;
            let mut owner = 0;
            let result = unsafe { AXUIElementGetPid(node.0.as_CFTypeRef(), &mut owner) };
            (result == 0 && owner == pid).then_some(node)
        };
        let windows = compositor_windows(None, ON_SCREEN_ONLY);
        if !topmost(point, &windows) || !active() {
            return Ok(Status::ScreenChanged);
        }
        let Some(node) = visible_hit(point) else {
            return Ok(Status::ScreenChanged);
        };
        if secure(&node) {
            return Ok(Status::SensitiveTarget);
        }

        let mut focus_click = None;
        let mut pause = Duration::ZERO;
        let mut open_button = false;
        let events: Option<Vec<_>> = match &action.input {
            CoordinateInput::Click => click(point, false, 1).map(Vec::from),
            CoordinateInput::RightClick => click(point, true, 1).map(Vec::from),
            CoordinateInput::DoubleClick => (|| {
                let mut events = Vec::from(click(point, false, 1)?);
                events.extend(click(point, false, 2)?);
                Some(events)
            })(),
            CoordinateInput::Type { text } => {
                if text.is_empty()
                    || text.len() > 4096
                    || text
                        .chars()
                        .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
                {
                    return Ok(Status::InvalidInput);
                }
                if !focused_at(&app, &captured.window, point) {
                    // Clicking a visual target to focus it is itself input. Require a
                    // writable control at the hit point before that click.
                    if !editable(&node) {
                        return Ok(Status::FocusFailed);
                    }
                    focus_click = click(point, false, 1);
                    if focus_click.is_none() {
                        return Ok(Status::PermissionDenied);
                    }
                }
                let mut events = Vec::new();
                for ch in text.chars() {
                    let mut utf16 = [0; 2];
                    let Some(pair) = Event::key(0, 0, ch.encode_utf16(&mut utf16)) else {
                        return Ok(Status::PermissionDenied);
                    };
                    events.extend(pair);
                }
                Some(events)
            }
            CoordinateInput::PressKey { key } => {
                let Some(events) = chord_events(key) else {
                    return Ok(Status::InvalidInput);
                };
                if !focused_at(&app, &captured.window, point) {
                    return Ok(Status::FocusFailed);
                }
                Some(Vec::from(events))
            }
            CoordinateInput::Scroll { direction, amount } => {
                if !(0.01..=5.0).contains(amount) {
                    return Ok(Status::InvalidInput);
                }
                let [x, y, w, h] = action.bounds;
                // Prefer the innermost scroll area's size when AX exposes it.
                let mut node = hit(&app, point);
                let mut panel = [x, y, w, h];
                for _ in 0..8 {
                    let Some(current) = node else { break };
                    if current.role() == "AXScrollArea" {
                        panel = current
                            .frame()
                            .and_then(|bounds| overlap(bounds, action.bounds))
                            .unwrap_or(panel);
                        break;
                    }
                    node = current.element("AXParent");
                }
                let pixels = |size: f64| (size * f64::from(*amount)).round().max(1.0) as i32;
                let (dy, dx) = match direction {
                    Direction::Up => (pixels(panel[3]), 0),
                    Direction::Down => (-pixels(panel[3]), 0),
                    Direction::Left => (0, pixels(panel[2])),
                    Direction::Right => (0, -pixels(panel[2])),
                };
                Event::scroll(point, dy, dx).map(|event| vec![event])
            }
            CoordinateInput::Drag { destination } => {
                let Some(end) = at(action.bounds, *destination) else {
                    return Ok(Status::InvalidInput);
                };
                const SEGMENTS: u32 = 12;
                let points = (1..=SEGMENTS).map(|n| {
                    let fraction = f64::from(n) / f64::from(SEGMENTS);
                    Pair {
                        a: point.a + (end.a - point.a) * fraction,
                        b: point.b + (end.b - point.b) * fraction,
                    }
                });
                for waypoint in points.clone() {
                    if !topmost(waypoint, &windows) {
                        return Ok(Status::ScreenChanged);
                    }
                }
                let Some(node) = visible_hit(end) else {
                    return Ok(Status::ScreenChanged);
                };
                if secure(&node) {
                    return Ok(Status::SensitiveTarget);
                }
                pause = Duration::from_millis(8);
                open_button = true;
                (|| {
                    let mut events = vec![Event::mouse(LEFT_DOWN, point, 0, 1)?];
                    for waypoint in points {
                        events.push(Event::mouse(LEFT_DRAGGED, waypoint, 0, 1)?);
                    }
                    events.push(Event::mouse(LEFT_UP, end, 0, 1)?);
                    Some(events)
                })()
            }
        };
        let Some(events) = events else {
            return Ok(Status::PermissionDenied);
        };
        if Instant::now() + Duration::from_millis(200) >= limit
            || !active()
            || !topmost(point, &compositor_windows(None, ON_SCREEN_ONLY))
            || !visible_hit(point).is_some_and(|node| !secure(&node))
        {
            return Ok(Status::ScreenChanged);
        }
        if let Some(click) = &focus_click {
            for event in click {
                event.post();
            }
            let focus_limit = limit.min(Instant::now() + Duration::from_millis(400));
            loop {
                if !active() || Instant::now() >= focus_limit {
                    return Ok(Status::PartialFocusFailed);
                }
                if focused_at(&app, &captured.window, point) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        if matches!(
            action.input,
            CoordinateInput::Type { .. } | CoordinateInput::PressKey { .. }
        ) && (!active() || Instant::now() >= limit || !focused_at(&app, &captured.window, point))
        {
            return Ok(if focus_click.is_some() {
                Status::PartialFocusFailed
            } else {
                Status::FocusFailed
            });
        }

        // Every down/up pair was allocated before dispatch. The pressed part of a
        // drag is bounded and completes before the subprocess timeout, even on MCP cancellation.
        for (index, event) in events.iter().enumerate() {
            if open_button && index != 0 {
                std::thread::sleep(pause);
            }
            event.post();
        }
        Ok(Status::Executed)
    }
}
