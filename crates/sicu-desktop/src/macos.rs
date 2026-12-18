//! macOS: the Accessibility API. Everything is done through accessibility actions and attributes
//! of the target app on the element path. Coordinate input is an opt-in foreground path.

#[path = "macos_coordinate.rs"]
mod coordinate;

use crate::shared::*;
use anyhow::{Context, Result};
use core_foundation::array::{CFArray, CFArrayRef};
use core_foundation::base::{CFType, CFTypeID, CFTypeRef, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::data::{CFData, CFDataRef};
use core_foundation::dictionary::{CFDictionary, CFDictionaryRef};
use core_foundation::number::CFNumber;
use core_foundation::runloop::{kCFRunLoopDefaultMode, CFRunLoop};
use core_foundation::string::{CFString, CFStringRef};
use objc2::{
    msg_send,
    rc::{Allocated, Retained},
    runtime::{AnyClass, AnyObject, Bool},
};
use objc2_app_kit::{
    NSApplicationActivationOptions, NSApplicationActivationPolicy, NSRunningApplication,
    NSWorkspace,
};
use serde_json::{json, Value};
use sicu_core::gui::{refuse, Action, Direction, Driver, Element, Observation, MAX_WAIT_MS};
use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Pair {
    a: f64,
    b: f64,
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> u8;
    fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
    fn AXUIElementCreateSystemWide() -> CFTypeRef;
    fn AXUIElementGetTypeID() -> CFTypeID;
    fn AXUIElementSetMessagingTimeout(element: CFTypeRef, seconds: f32) -> i32;
    fn AXUIElementCopyAttributeValue(e: CFTypeRef, name: CFStringRef, v: *mut CFTypeRef) -> i32;
    fn AXUIElementCopyMultipleAttributeValues(
        e: CFTypeRef,
        names: CFArrayRef,
        options: u32,
        values: *mut CFArrayRef,
    ) -> i32;
    fn AXUIElementCopyActionNames(e: CFTypeRef, names: *mut CFArrayRef) -> i32;
    fn AXUIElementPerformAction(e: CFTypeRef, action: CFStringRef) -> i32;
    fn AXUIElementSetAttributeValue(e: CFTypeRef, name: CFStringRef, value: CFTypeRef) -> i32;
    fn AXUIElementIsAttributeSettable(e: CFTypeRef, name: CFStringRef, out: *mut u8) -> i32;
    fn AXUIElementGetPid(e: CFTypeRef, pid: *mut i32) -> i32;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetValue(value: CFTypeRef, kind: u32, out: *mut c_void) -> u8;
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGWindowListCopyWindowInfo(options: u32, relative_to: u32) -> CFArrayRef;
    fn CGEventCreate(source: CFTypeRef) -> CFTypeRef;
    fn CGEventGetLocation(event: CFTypeRef) -> Pair;
    fn CFRelease(value: CFTypeRef);
    fn CFHash(value: CFTypeRef) -> usize;
}

#[link(name = "ScreenCaptureKit", kind = "framework")]
extern "C" {}

#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    fn CGImageDestinationCreateWithData(
        data: CFDataRef,
        kind: CFStringRef,
        count: usize,
        options: CFDictionaryRef,
    ) -> CFTypeRef;
    fn CGImageDestinationAddImage(dest: CFTypeRef, image: CFTypeRef, options: CFDictionaryRef);
    fn CGImageDestinationFinalize(dest: CFTypeRef) -> bool;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFDataCreateMutable(alloc: *const c_void, capacity: isize) -> CFDataRef;
}

fn encode_window_png(image: CFTypeRef) -> Option<String> {
    use base64::Engine as _;
    if image.is_null() {
        return None;
    }
    // SAFETY: the completion handler holds the image through this call. Both create calls
    // return owned CF objects and ImageIO finishes writing before we read the data.
    unsafe {
        let data = CFDataCreateMutable(std::ptr::null(), 0);
        if data.is_null() {
            return None;
        }
        let data = CFData::wrap_under_create_rule(data);
        let kind = CFString::new("public.png");
        let dest = CGImageDestinationCreateWithData(
            data.as_concrete_TypeRef(),
            kind.as_concrete_TypeRef(),
            1,
            std::ptr::null(),
        );
        if dest.is_null() {
            return None;
        }
        let dest = CFType::wrap_under_create_rule(dest);
        CGImageDestinationAddImage(dest.as_CFTypeRef(), image, std::ptr::null());
        CGImageDestinationFinalize(dest.as_CFTypeRef())
            .then(|| base64::engine::general_purpose::STANDARD.encode(data.bytes()))
    }
}

/// Capture only one window in memory. Older macOS versions lack SCScreenshotManager.
fn capture_window(id: u32, width: usize, height: usize, timeout: Duration) -> Option<String> {
    let manager = AnyClass::get(c"SCScreenshotManager")?;
    let shareable = AnyClass::get(c"SCShareableContent")?;
    let filter_class = AnyClass::get(c"SCContentFilter")?;
    let config_class = AnyClass::get(c"SCStreamConfiguration")?;
    let (send, recv) = std::sync::mpsc::channel();
    let content = block2::RcBlock::new(move |content: *mut AnyObject, _: *mut AnyObject| {
        // SAFETY: ScreenCaptureKit supplies these objects to the callbacks. The classes and
        // selectors below match its window, filter, configuration and capture APIs.
        let started = unsafe {
            (|| -> Option<()> {
                let content = content.as_ref()?;
                let windows: Retained<objc2_foundation::NSArray<AnyObject>> =
                    msg_send![content, windows];
                let window = windows.iter().find(|window| {
                    let number: u32 = msg_send![&**window, windowID];
                    number == id
                })?;
                let filter: Allocated<AnyObject> = msg_send![filter_class, alloc];
                let filter: Option<Retained<AnyObject>> =
                    msg_send![filter, initWithDesktopIndependentWindow: &*window];
                let filter = filter?;
                let cfg: Retained<AnyObject> = msg_send![config_class, new];
                let _: () = msg_send![&*cfg, setWidth: width];
                let _: () = msg_send![&*cfg, setHeight: height];
                let _: () = msg_send![&*cfg, setShowsCursor: Bool::NO];
                let _: () = msg_send![&*cfg, setIgnoreShadowsSingleWindow: Bool::YES];
                let _: () = msg_send![&*cfg, setScalesToFit: Bool::YES];
                let send = send.clone();
                let picture = block2::RcBlock::new(move |img: CFTypeRef, _: *mut AnyObject| {
                    let _ = send.send(encode_window_png(img));
                });
                let _: () = msg_send![manager, captureImageWithFilter: &*filter,
                    configuration: &*cfg, completionHandler: &*picture];
                Some(())
            })()
        };
        if started.is_none() {
            let _ = send.send(None);
        }
    });
    // SAFETY: the framework copies this completion block for its asynchronous request.
    unsafe {
        let _: () = msg_send![shareable, getShareableContentWithCompletionHandler: &*content];
    }
    recv.recv_timeout(timeout.min(Duration::from_secs(5)))
        .ok()
        .flatten()
}

const POINT: u32 = 1;
const SIZE: u32 = 2;
/// The app did not answer in time. It did get the request: a press that opens a menu or a modal
/// dialog answers only when that closes.
const CANNOT_COMPLETE: i32 = -25204;
const API_DISABLED: i32 = -25211;

fn ax_error(code: i32) -> &'static str {
    match code {
        -25200 => "failure",
        -25201 => "illegal argument",
        -25202 => "the element is gone",
        CANNOT_COMPLETE => "the app did not answer",
        -25205 => "attribute unsupported",
        -25206 => "action unsupported",
        API_DISABLED => "accessibility permission is missing",
        -25212 => "no value",
        _ => "accessibility error",
    }
}

/// One accessibility element.
#[derive(Clone, PartialEq)]
struct Ax(CFType);

impl Eq for Ax {}

impl std::hash::Hash for Ax {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // SAFETY: the element is alive; equal elements have equal hashes.
        state.write_usize(unsafe { CFHash(self.0.as_CFTypeRef()) });
    }
}

impl Ax {
    fn app(pid: i32) -> Self {
        // SAFETY: creates and returns an owned reference.
        let app = unsafe {
            Self(CFType::wrap_under_create_rule(
                AXUIElementCreateApplication(pid),
            ))
        };
        app.timeout(2.0);
        app
    }

    fn timeout(&self, seconds: f32) {
        // SAFETY: the element is alive.
        unsafe { AXUIElementSetMessagingTimeout(self.0.as_CFTypeRef(), seconds) };
    }

    fn get(&self, name: &str) -> Option<CFType> {
        let key = CFString::new(name);
        let mut out: CFTypeRef = std::ptr::null();
        // SAFETY: on success `out` is an owned reference.
        unsafe {
            let code = AXUIElementCopyAttributeValue(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                &mut out,
            );
            (code == 0 && !out.is_null()).then(|| CFType::wrap_under_create_rule(out))
        }
    }

    /// Several attributes in one round trip; missing ones are `None`.
    fn get_all(&self, names: &CFArray<CFString>, n: usize) -> Vec<Option<CFType>> {
        let mut out: CFArrayRef = std::ptr::null();
        // SAFETY: on success `out` is an owned array of `n` values; a missing one is an AXValue of
        // type error, or null.
        unsafe {
            let code = AXUIElementCopyMultipleAttributeValues(
                self.0.as_CFTypeRef(),
                names.as_concrete_TypeRef(),
                0,
                &mut out,
            );
            if code != 0 || out.is_null() {
                return vec![None; n];
            }
            let values: CFArray<CFType> = CFArray::wrap_under_create_rule(out);
            values.iter().map(|v| Some((*v).clone())).collect()
        }
    }

    fn string(&self, name: &str) -> String {
        self.get(name)
            .as_ref()
            .and_then(text_of)
            .unwrap_or_default()
    }

    fn element(&self, name: &str) -> Option<Ax> {
        self.get(name).filter(is_element).map(Ax)
    }

    fn elements(&self, name: &str) -> Vec<Ax> {
        self.get(name).as_ref().map(elements_of).unwrap_or_default()
    }

    fn role(&self) -> String {
        self.string("AXRole")
    }

    fn frame(&self) -> Option<[f64; 4]> {
        frame_of(self.get("AXPosition").as_ref(), self.get("AXSize").as_ref())
    }

    fn actions(&self) -> Vec<String> {
        let mut out: CFArrayRef = std::ptr::null();
        // SAFETY: on success `out` is an owned array of strings.
        unsafe {
            if AXUIElementCopyActionNames(self.0.as_CFTypeRef(), &mut out) != 0 || out.is_null() {
                return Vec::new();
            }
            let names: CFArray<CFString> = CFArray::wrap_under_create_rule(out);
            names.iter().map(|s| s.to_string()).collect()
        }
    }

    fn perform(&self, action: &str) -> Result<()> {
        let name = CFString::new(action);
        // SAFETY: both references are alive.
        let code =
            unsafe { AXUIElementPerformAction(self.0.as_CFTypeRef(), name.as_concrete_TypeRef()) };
        match code {
            0 | CANNOT_COMPLETE => Ok(()),
            code => anyhow::bail!("{action} failed: {} ({code})", ax_error(code)),
        }
    }

    fn settable(&self, name: &str) -> bool {
        let key = CFString::new(name);
        let mut out = 0u8;
        // SAFETY: `out` is a valid byte.
        let code = unsafe {
            AXUIElementIsAttributeSettable(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                &mut out,
            )
        };
        code == 0 && out != 0
    }

    fn set(&self, name: &str, value: &CFType) -> Result<()> {
        let key = CFString::new(name);
        // SAFETY: all references are alive.
        let code = unsafe {
            AXUIElementSetAttributeValue(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                value.as_CFTypeRef(),
            )
        };
        anyhow::ensure!(code == 0, "{name} was not set: {} ({code})", ax_error(code));
        Ok(())
    }

    /// The number in AXValue, also when it comes as a Boolean.
    fn number(&self, name: &str) -> Option<f64> {
        number_of(&self.get(name)?)
    }
}

fn is_element(v: &CFType) -> bool {
    // SAFETY: reads a type id.
    v.type_of() == unsafe { AXUIElementGetTypeID() }
}

fn elements_of(v: &CFType) -> Vec<Ax> {
    let Some(array) = v.downcast::<CFArray>() else {
        return Vec::new();
    };
    array
        .iter()
        // SAFETY: the array holds its items; each is retained by the wrapper.
        .map(|p| unsafe { CFType::wrap_under_get_rule(*p) })
        .filter(is_element)
        .map(Ax)
        .collect()
}

fn text_of(v: &CFType) -> Option<String> {
    v.downcast::<CFString>().map(|s| s.to_string())
}

fn number_of(v: &CFType) -> Option<f64> {
    if let Some(b) = v.downcast::<CFBoolean>() {
        return Some(f64::from(u8::from(bool::from(b))));
    }
    v.downcast::<CFNumber>()?.to_f64()
}

fn pair_of(v: &CFType, kind: u32) -> Option<Pair> {
    let mut out = Pair::default();
    // SAFETY: the type is checked, and `out` has the layout of CGPoint and CGSize.
    unsafe {
        (v.type_of() == AXValueGetTypeID()
            && AXValueGetValue(v.as_CFTypeRef(), kind, (&raw mut out).cast()) != 0)
            .then_some(out)
    }
}

fn frame_of(position: Option<&CFType>, size: Option<&CFType>) -> Option<[f64; 4]> {
    let (p, s) = (pair_of(position?, POINT)?, pair_of(size?, SIZE)?);
    Some([p.a, p.b, s.a, s.b])
}

/// What the pointer and the keyboard of the user are on. Nothing the driver does may change it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Attention {
    front: Option<i32>,
    pointer: Pair,
}

impl Attention {
    fn now() -> Self {
        // SAFETY: creates, reads and releases an event.
        let pointer = unsafe {
            let event = CGEventCreate(std::ptr::null());
            let at = if event.is_null() {
                Pair::default()
            } else {
                CGEventGetLocation(event)
            };
            if !event.is_null() {
                CFRelease(event);
            }
            at
        };
        Self {
            front: front_pid(),
            pointer,
        }
    }
}

/// NSWorkspace learns about apps from the run loop, which a command-line program must turn itself.
fn turn_run_loop() {
    // SAFETY: the constant is a valid mode.
    CFRunLoop::run_in_mode(unsafe { kCFRunLoopDefaultMode }, Duration::ZERO, false);
}

fn front_pid() -> Option<i32> {
    // SAFETY: creates an owned reference.
    let system = unsafe { Ax(CFType::wrap_under_create_rule(AXUIElementCreateSystemWide())) };
    system.timeout(1.0);
    if let Some(app) = system.element("AXFocusedApplication") {
        let mut pid = 0;
        // SAFETY: `pid` is a valid i32.
        if unsafe { AXUIElementGetPid(app.0.as_CFTypeRef(), &mut pid) } == 0 {
            return Some(pid);
        }
    }
    turn_run_loop();
    let front = NSWorkspace::sharedWorkspace().frontmostApplication()?;
    Some(front.processIdentifier())
}

struct Found {
    pid: i32,
    name: String,
}

fn running_app(wanted: &str) -> Option<Found> {
    turn_run_loop();
    let apps = NSWorkspace::sharedWorkspace().runningApplications();
    let mut fallback = None;
    for app in apps.iter() {
        let name = app
            .localizedName()
            .map(|s| s.to_string())
            .unwrap_or_default();
        let id = app
            .bundleIdentifier()
            .map(|s| s.to_string())
            .unwrap_or_default();
        let file = app
            .bundleURL()
            .and_then(|u| u.lastPathComponent())
            .map(|s| s.to_string())
            .unwrap_or_default();
        let pid = app.processIdentifier();
        if !same_app(wanted, &[&name, &id, &file, &pid.to_string()]) {
            continue;
        }
        let found = Found { pid, name };
        if app.activationPolicy() == NSApplicationActivationPolicy::Regular {
            return Some(found);
        }
        fallback.get_or_insert(found);
    }
    fallback
}

/// Windows of `pid` as the window server sees them: number and frame.
fn server_windows(pid: i32) -> Vec<(i64, [f64; 4])> {
    compositor_windows(Some(pid), 0)
}

fn compositor_windows(pid: Option<i32>, options: u32) -> Vec<(i64, [f64; 4])> {
    // SAFETY: returns an owned array of dictionaries, or null.
    let list: CFArray<CFDictionary> = unsafe {
        let list = CGWindowListCopyWindowInfo(options, 0);
        if list.is_null() {
            return Vec::new();
        }
        CFArray::wrap_under_create_rule(list)
    };
    let mut out = Vec::new();
    for info in list.iter() {
        // SAFETY: the dictionary has string keys and object values.
        let info: CFDictionary<CFString, CFType> =
            unsafe { CFDictionary::wrap_under_get_rule(info.as_concrete_TypeRef()) };
        let number = |d: &CFDictionary<CFString, CFType>, key: &str| {
            d.find(CFString::new(key)).and_then(|v| number_of(&v))
        };
        let owner = number(&info, "kCGWindowOwnerPID");
        if pid.is_some_and(|pid| owner != Some(f64::from(pid))) {
            continue;
        }
        if pid.is_none()
            && number(&info, "kCGWindowLayer") == Some(20.0)
            && owner
                .and_then(|pid| {
                    NSRunningApplication::runningApplicationWithProcessIdentifier(pid as i32)
                })
                .and_then(|app| app.bundleIdentifier())
                .is_some_and(|id| id.to_string() == "com.apple.dock")
        {
            // The Dock owns full-display backing surfaces at this level. Coordinate
            // dispatch also uses a system-wide AX hit test to reject actual Dock controls.
            continue;
        }
        let Some(bounds) = info.find(CFString::new("kCGWindowBounds")) else {
            continue;
        };
        // SAFETY: kCGWindowBounds is a dictionary of numbers.
        let bounds: CFDictionary<CFString, CFType> =
            unsafe { CFDictionary::wrap_under_get_rule(bounds.as_CFTypeRef() as CFDictionaryRef) };
        let side = |key: &str| number(&bounds, key).unwrap_or(0.0);
        if let Some(id) = number(&info, "kCGWindowNumber") {
            out.push((
                id as i64,
                [side("X"), side("Y"), side("Width"), side("Height")],
            ));
        }
    }
    out
}

fn role_name(role: &str, subrole: &str) -> Option<&'static str> {
    Some(match (role, subrole) {
        (_, "AXSecureTextField") => "password",
        (_, "AXSearchField") => "searchbox",
        (_, "AXSwitch") => "switch",
        (_, "AXTabButton") => "tab",
        ("AXButton", _) => "button",
        ("AXLink", _) => "link",
        ("AXTextField", _) => "textbox",
        ("AXTextArea", _) => "textarea",
        ("AXCheckBox", _) => "checkbox",
        ("AXRadioButton", _) => "radio",
        ("AXPopUpButton", _) => "popup",
        ("AXMenuButton", _) => "menubutton",
        ("AXComboBox", _) => "combobox",
        ("AXSlider", _) => "slider",
        ("AXIncrementor", _) => "stepper",
        ("AXDisclosureTriangle", _) => "disclosure",
        ("AXMenuItem", _) => "menuitem",
        ("AXRow", _) => "row",
        ("AXCell", _) => "cell",
        ("AXColorWell", _) => "colorwell",
        ("AXImage", _) => "image",
        _ => return None,
    })
}

const ATTRIBUTES: [&str; 13] = [
    "AXRole",
    "AXSubrole",
    "AXTitle",
    "AXDescription",
    "AXHelp",
    "AXValue",
    "AXEnabled",
    "AXPosition",
    "AXSize",
    "AXChildren",
    "AXPlaceholderValue",
    "AXRoleDescription",
    "AXVisibleChildren",
];

struct Handle {
    ax: Ax,
    role: String,
    label: String,
    sensitive: bool,
}

pub struct Desktop {
    app: Option<Found>,
    /// Part of the title of the window to show; the app's main window without one.
    window: Option<String>,
    attributes: CFArray<CFString>,
    /// Ids of elements seen before, so that an element keeps its id while it exists.
    known: std::collections::HashMap<Ax, String>,
    next_id: usize,
    handles: std::collections::HashMap<String, Handle>,
    /// The text field that was filled last: `return` confirms it.
    field: Option<Ax>,
    /// The element whose context menu is open.
    menu: Option<Ax>,
    /// Frame of the window or dialog last shown.
    shown: Option<[f64; 4]>,
    shots: PathBuf,
    coordinate_enabled: bool,
    coordinate_capture: Option<coordinate::Capture>,
}

impl Desktop {
    pub fn new() -> Result<Self> {
        let names: Vec<CFString> = ATTRIBUTES.iter().map(|a| CFString::new(a)).collect();
        Ok(Self {
            app: None,
            window: None,
            attributes: CFArray::from_CFTypes(&names),
            known: Default::default(),
            next_id: 0,
            handles: Default::default(),
            field: None,
            menu: None,
            shown: None,
            coordinate_enabled: false,
            coordinate_capture: None,
            shots: std::env::temp_dir().join(format!("sicu-desktop-{}", std::process::id())),
        })
    }

    fn trusted() -> Result<()> {
        // SAFETY: no arguments.
        anyhow::ensure!(
            unsafe { AXIsProcessTrusted() } != 0,
            "accessibility permission is missing: {ACCESSIBILITY_HELP}"
        );
        Ok(())
    }

    fn root(&self) -> Result<(Ax, i32)> {
        Self::trusted()?;
        let app = self
            .app
            .as_ref()
            .context("no app was chosen: name one with open_app, target or --app")?;
        // SAFETY: signal 0 only asks whether the process exists.
        anyhow::ensure!(
            NSRunningApplication::runningApplicationWithProcessIdentifier(app.pid).is_some(),
            "the app is no longer running"
        );
        Ok((Ax::app(app.pid), app.pid))
    }

    /// The window that is shown: the named one, or the app's focused, main or first window.
    fn window(&self, app: &Ax) -> Result<Ax> {
        let windows = app.elements("AXWindows");
        if let Some(wanted) = &self.window {
            let titles: Vec<String> = windows.iter().map(|w| w.string("AXTitle")).collect();
            return Ok(windows[pick(wanted, &titles, "window")?].clone());
        }
        // A modal window blocks the others.
        if let Some(modal) = windows.iter().find(|w| w.number("AXModal") == Some(1.0)) {
            return Ok(modal.clone());
        }
        app.element("AXFocusedWindow")
            .or_else(|| app.element("AXMainWindow"))
            .or_else(|| windows.first().cloned())
            .context("the app has no open window")
    }

    fn id_of(&mut self, ax: &Ax) -> String {
        if let Some(id) = self.known.get(ax) {
            return id.clone();
        }
        // Numbers are never used twice, so forgetting old elements cannot mix up two of them.
        if self.known.len() > 8 * MAX_ELEMENTS {
            self.known.clear();
        }
        self.next_id += 1;
        let id = format!("e{}", self.next_id);
        self.known.insert(ax.clone(), id.clone());
        id
    }

    /// Texts below an element, for rows and buttons that have no label of their own.
    fn inner_text(&self, ax: &Ax, budget: &mut usize, depth: usize, out: &mut Vec<String>) {
        if depth > 6 || *budget == 0 || out.len() >= 4 {
            return;
        }
        for child in ax.elements("AXChildren").iter().take(12) {
            if *budget == 0 || out.len() >= 4 {
                return;
            }
            *budget -= 1;
            let role = child.role();
            let text = if matches!(role.as_str(), "AXStaticText" | "AXTextField") {
                let value = child.string("AXValue");
                if value.is_empty() {
                    child.string("AXDescription")
                } else {
                    value
                }
            } else if role == "AXImage" {
                child.string("AXDescription")
            } else {
                String::new()
            };
            let text = clean(&text, 80);
            if text.is_empty() {
                self.inner_text(child, budget, depth + 1, out);
            } else if !out.contains(&text) {
                out.push(text);
            }
        }
    }

    /// Walk the tree below `root` in reading order.
    fn walk(&mut self, root: &Ax, frame: [f64; 4], into: &mut Vec<Element>, state: &mut StateText) {
        // The last part tells whether the element is inside of a row that already has its text.
        let mut stack = vec![(root.clone(), frame, 0usize, false)];
        let mut nodes = 0;
        while let Some((ax, clip, depth, in_row)) = stack.pop() {
            nodes += 1;
            if nodes > MAX_NODES || into.len() >= MAX_ELEMENTS {
                tracing::info!("desktop: the window has more elements than are reported");
                break;
            }
            let v = ax.get_all(&self.attributes, ATTRIBUTES.len());
            let get = |name: &str| {
                let i = ATTRIBUTES.iter().position(|a| *a == name)?;
                v.get(i)?.as_ref()
            };
            let text = |name: &str| get(name).and_then(text_of).unwrap_or_default();
            let (role, subrole) = (text("AXRole"), text("AXSubrole"));
            let own = frame_of(get("AXPosition"), get("AXSize"));
            // What lies outside of the window or of its scroll area cannot be seen.
            let visible = match own {
                Some(f) => overlap(f, clip),
                None => None,
            };
            let mut clip = clip;
            if own.is_some() && visible.is_none() && depth > 0 {
                continue;
            }
            if role == "AXScrollArea" {
                clip = visible.unwrap_or(clip);
            }
            if role == "AXStaticText" {
                let value = text("AXValue");
                state.add(&if value.is_empty() {
                    text("AXDescription")
                } else {
                    value
                });
                continue;
            }
            if role == "AXMenuBar" {
                continue;
            }
            let named = role_name(&role, &subrole);
            let mut in_row = in_row;
            if let (Some(kind), Some(seen)) = (named, visible) {
                // The window's own buttons have no title, only a description of what they are.
                let window_button = matches!(
                    subrole.as_str(),
                    "AXCloseButton" | "AXMinimizeButton" | "AXZoomButton" | "AXFullScreenButton"
                );
                let own_text = if window_button {
                    [text("AXRoleDescription"), String::new(), String::new()]
                } else {
                    [
                        text("AXTitle"),
                        text("AXDescription"),
                        text("AXPlaceholderValue"),
                    ]
                };
                let mut label = own_text
                    .into_iter()
                    .map(|t| clean(&t, MAX_LABEL))
                    .find(|t| !t.is_empty())
                    .unwrap_or_default();
                if label.is_empty() {
                    if let Some(title) = ax.element("AXTitleUIElement") {
                        label = clean(&title.string("AXValue"), MAX_LABEL);
                    }
                }
                if label.is_empty()
                    && matches!(kind, "row" | "cell" | "button" | "link" | "menubutton")
                {
                    let mut parts = Vec::new();
                    self.inner_text(&ax, &mut 40, 0, &mut parts);
                    label = clean(&parts.join(", "), MAX_LABEL);
                }
                let help = clean(&text("AXHelp"), MAX_LABEL);
                if label.is_empty() {
                    label = help.clone();
                }
                if label.is_empty()
                    && matches!(kind, "textbox" | "textarea" | "searchbox" | "combobox")
                {
                    label = clean(&text("AXRoleDescription"), MAX_LABEL);
                }
                let sensitive = kind == "password";
                let toggle = matches!(kind, "checkbox" | "switch" | "radio" | "tab");
                let value = match get("AXValue") {
                    _ if sensitive || toggle => None,
                    Some(v) => text_of(v)
                        .map(|t| {
                            clean(
                                &t,
                                if kind == "textarea" {
                                    MAX_CONTENT
                                } else {
                                    MAX_LABEL
                                },
                            )
                        })
                        .or_else(|| number_of(v).map(|n| format!("{}", (n * 1e4).round() / 1e4))),
                    None => None,
                }
                .filter(|v| !v.is_empty());
                // An unlabelled row or picture tells nothing; its content is still visited.
                let useful = !(label.is_empty() && matches!(kind, "row" | "cell" | "image"))
                    && !(kind == "image" && ax.actions().is_empty())
                    && !(in_row && matches!(kind, "row" | "cell" | "image" | "textbox"));
                in_row |= useful && kind == "row";
                if useful {
                    let id = self.id_of(&ax);
                    self.handles.insert(
                        id.clone(),
                        Handle {
                            ax: ax.clone(),
                            role: role.clone(),
                            label: label.clone(),
                            sensitive,
                        },
                    );
                    into.push(Element {
                        id,
                        role: kind.into(),
                        bbox: thousandths(seen, frame),
                        sensitive,
                        enabled: get("AXEnabled").and_then(number_of) != Some(0.0),
                        help: (!help.is_empty() && help != label).then_some(help),
                        checked: toggle
                            .then(|| get("AXValue").and_then(number_of))
                            .flatten()
                            .map(|n| n != 0.0),
                        value,
                        label,
                    });
                }
                // Text inside of text controls and buttons is their own value or label.
                if !matches!(
                    kind,
                    "row" | "cell" | "menubutton" | "popup" | "combobox" | "image"
                ) {
                    continue;
                }
            }
            // Long tables list every row as a child but know which ones are visible.
            let visible_children = get("AXVisibleChildren")
                .map(elements_of)
                .unwrap_or_default();
            let children = if visible_children.is_empty() {
                get("AXChildren").map(elements_of).unwrap_or_default()
            } else {
                visible_children
            };
            if depth < 60 {
                stack.extend(
                    children
                        .into_iter()
                        .rev()
                        .map(|c| (c, clip, depth + 1, in_row)),
                );
            }
        }
    }

    /// The open context or pop-up menu of `ax`, if there is one.
    fn open_menu(ax: &Ax) -> Option<Ax> {
        ax.element("AXShownMenuUIElement").or_else(|| {
            ax.elements("AXChildren")
                .into_iter()
                .find(|c| c.role() == "AXMenu")
        })
    }

    fn handle(&self, id: &str) -> Result<&Handle> {
        let h = self
            .handles
            .get(id)
            .with_context(|| format!("no element '{id}' in the last observation"))?;
        // The same object may have become another control since the observation.
        let role = h.ax.role();
        anyhow::ensure!(!role.is_empty(), "the element '{id}' is gone");
        anyhow::ensure!(role == h.role, "the element '{id}' changed its role");
        let title = [h.ax.string("AXTitle"), h.ax.string("AXDescription")]
            .into_iter()
            .map(|t| clean(&t, MAX_LABEL))
            .find(|t| !t.is_empty());
        anyhow::ensure!(
            title.is_none_or(|t| t == h.label),
            "the element '{id}' changed its label"
        );
        anyhow::ensure!(
            h.ax.number("AXEnabled") != Some(0.0),
            "the element '{id}' is disabled"
        );
        Ok(h)
    }

    fn press(ax: &Ax) -> Result<()> {
        let actions = ax.actions();
        for action in ["AXPress", "AXPick", "AXConfirm"] {
            if actions.iter().any(|a| a == action) {
                return ax.perform(action);
            }
        }
        if ax.settable("AXSelected") {
            return ax.set("AXSelected", &CFBoolean::true_value().as_CFType());
        }
        if matches!(ax.role().as_str(), "AXTextField" | "AXTextArea") && ax.settable("AXFocused") {
            return ax.set("AXFocused", &CFBoolean::true_value().as_CFType());
        }
        refuse("this element can only be clicked with the real pointer, which belongs to the user")
    }

    /// Set the text of a field and make sure that the app took it.
    fn set_text(&mut self, ax: &Ax, text: &str) -> Result<()> {
        if !ax.settable("AXValue") {
            return refuse("the app does not let the text of this field be set");
        }
        ax.set("AXValue", &CFString::new(text).as_CFType())?;
        let wanted = clean(text, 400);
        wait_for(Duration::from_millis(600), || {
            let now = ax.get("AXValue");
            let shown = now.as_ref().and_then(text_of);
            shown.is_some_and(|v| clean(&v, 400) == wanted)
        })
        .context("the field did not take the text")?;
        self.field = Some(ax.clone());
        Ok(())
    }

    fn type_text(&mut self, ax: &Ax, text: &str) -> Result<()> {
        // A text area keeps what it has: the text goes to the caret.
        if ax.role() == "AXTextArea" && ax.settable("AXSelectedText") {
            let before = ax.string("AXValue");
            ax.set("AXSelectedText", &CFString::new(text).as_CFType())?;
            let took = wait_for(Duration::from_millis(600), || {
                let now = ax.string("AXValue");
                now != before && now.contains(text)
            });
            if took.is_ok() {
                self.field = Some(ax.clone());
                return Ok(());
            }
            if ax.string("AXValue") != before {
                anyhow::bail!("the text area changed the text that was typed");
            }
            return self.set_text(ax, &format!("{before}{text}"));
        }
        self.set_text(ax, text)
    }

    fn set_value(&mut self, ax: &Ax, value: &str) -> Result<()> {
        let old = ax.get("AXValue");
        let numeric = old
            .as_ref()
            .is_some_and(|v| v.downcast::<CFNumber>().is_some());
        if !numeric {
            return self.set_text(ax, value);
        }
        let wanted: f64 = value
            .trim()
            .parse()
            .with_context(|| "this element takes a number".to_string())?;
        anyhow::ensure!(wanted.is_finite(), "this element takes a finite number");
        if !ax.settable("AXValue") {
            return refuse("the app does not let this value be set");
        }
        ax.set("AXValue", &CFNumber::from(wanted).as_CFType())?;
        let range = match (ax.number("AXMinValue"), ax.number("AXMaxValue")) {
            (Some(a), Some(b)) if b > a => b - a,
            _ => wanted.abs().max(1.0),
        };
        wait_for(Duration::from_millis(600), || {
            ax.number("AXValue")
                .is_some_and(|v| (v - wanted).abs() <= range * 0.02)
        })
        .context("the element did not take the value")
    }

    fn select(&mut self, ax: &Ax, option: &str) -> Result<()> {
        match ax.role().as_str() {
            "AXPopUpButton" | "AXMenuButton" => {
                ax.timeout(0.3); // the press answers only when the menu closes
                let pressed = ax.perform("AXPress");
                ax.timeout(2.0);
                pressed?;
                let mut menu = None;
                wait_for(Duration::from_millis(1500), || {
                    menu = Self::open_menu(ax);
                    menu.as_ref()
                        .is_some_and(|m| !m.elements("AXChildren").is_empty())
                })
                .context("the menu did not open")?;
                let menu = menu.context("the menu did not open")?;
                let items = menu.elements("AXChildren");
                let titles: Vec<String> = items.iter().map(|i| i.string("AXTitle")).collect();
                let chosen = pick(option, &titles, "option").and_then(|i| {
                    anyhow::ensure!(
                        items[i].number("AXEnabled") != Some(0.0),
                        "the option is disabled"
                    );
                    items[i].perform("AXPress")
                });
                if chosen.is_err() {
                    let _ = menu.perform("AXCancel");
                }
                chosen
            }
            "AXComboBox" => self.set_text(ax, option),
            _ => {
                let rows = match ax.elements("AXRows") {
                    rows if rows.is_empty() => ax.elements("AXChildren"),
                    rows => rows,
                };
                let names: Vec<String> = rows
                    .iter()
                    .map(|r| {
                        let mut parts = vec![r.string("AXTitle"), r.string("AXDescription")];
                        parts.retain(|p| !p.is_empty());
                        self.inner_text(r, &mut 40, 0, &mut parts);
                        parts.join(", ")
                    })
                    .collect();
                if rows.is_empty() {
                    return refuse("this element has no list of options");
                }
                Self::press(&rows[pick(option, &names, "option")?])
            }
        }
    }

    fn set_checked(ax: &Ax, checked: bool) -> Result<()> {
        let is = || ax.number("AXValue").map(|v| v != 0.0);
        let now = is().context("this element is neither on nor off")?;
        if now != checked {
            Self::press(ax)?;
            wait_for(Duration::from_millis(1000), || is() == Some(checked))
                .context("the element did not change")?;
        }
        Ok(())
    }

    fn scroll(&self, target: Option<&Ax>, direction: Direction, pages: f64) -> Result<()> {
        let area = match target {
            Some(ax) => {
                let mut at = Some(ax.clone());
                while let Some(a) = &at {
                    if a.role() == "AXScrollArea" {
                        break;
                    }
                    at = a.element("AXParent");
                }
                at
            }
            None => {
                let (app, _) = self.root()?;
                largest_scroll_area(&self.window(&app)?)
            }
        };
        let Some(area) = area else {
            return refuse("there is nothing to scroll here");
        };
        let vertical = matches!(direction, Direction::Up | Direction::Down);
        let pages = match direction {
            Direction::Up | Direction::Left => -pages,
            _ => pages,
        };
        let bar = area.element(if vertical {
            "AXVerticalScrollBar"
        } else {
            "AXHorizontalScrollBar"
        });
        let Some(bar) = bar else {
            return refuse("this area has no scroll bar in that direction");
        };
        let side = |f: [f64; 4]| if vertical { f[3] } else { f[2] };
        let seen = area.frame().map_or(1.0, side);
        let whole = area
            .elements("AXContents")
            .first()
            .and_then(Ax::frame)
            .map_or(seen * 4.0, side);
        let before = bar.number("AXValue").unwrap_or(0.0);
        let to = scrolled(before, seen / whole.max(1.0), pages);
        if (to - before).abs() < 1e-6 {
            anyhow::bail!("already at the end in that direction");
        }
        bar.set("AXValue", &CFNumber::from(to).as_CFType())
    }

    fn menu_items(&self) -> Result<Vec<Ax>> {
        let (app, _) = self.root()?;
        let bar = app
            .element("AXMenuBar")
            .context("the app has no menu bar")?;
        Ok(bar.elements("AXChildren"))
    }

    /// Every entry of the app's menu bar as a path, with whether it is enabled. The Apple menu is
    /// left out: it belongs to the system.
    pub fn menus(&self) -> Result<Vec<(Vec<String>, bool)>> {
        let mut out = Vec::new();
        let mut stack: Vec<(Ax, Vec<String>)> = self
            .menu_items()?
            .into_iter()
            .skip(1)
            .rev()
            .map(|a| (a, Vec::new()))
            .collect();
        while let Some((ax, above)) = stack.pop() {
            let title = clean(&ax.string("AXTitle"), MAX_LABEL);
            if title.is_empty() || above.len() > 4 || out.len() >= 2_000 {
                continue;
            }
            let mut path = above;
            path.push(title);
            let below: Vec<Ax> = ax
                .elements("AXChildren")
                .iter()
                .flat_map(|m| m.elements("AXChildren"))
                .collect();
            if below.is_empty() {
                out.push((path, ax.number("AXEnabled") != Some(0.0)));
            } else {
                stack.extend(below.into_iter().rev().map(|b| (b, path.clone())));
            }
        }
        Ok(out)
    }

    /// The menu-bar entry at `path`.
    fn menu_entry(&self, path: &[String]) -> Result<Ax> {
        anyhow::ensure!(path.len() >= 2, "a menu path has a menu and an entry");
        let mut level = self.menu_items()?;
        let mut found = None;
        for name in path {
            let titles: Vec<String> = level.iter().map(|i| i.string("AXTitle")).collect();
            let item = level[pick(name, &titles, "menu entry")?].clone();
            level = item
                .elements("AXChildren")
                .first()
                .map(|m| m.elements("AXChildren"))
                .unwrap_or_default();
            found = Some(item);
        }
        let entry = found.context("the menu path is empty")?;
        anyhow::ensure!(level.is_empty(), "the menu path ends at a submenu");
        Ok(entry)
    }

    /// The menu-bar entry with the shortcut `chord`.
    fn shortcut(&self, chord: &Chord) -> Result<Ax> {
        let mut wanted = 0u32; // Carbon menu modifiers: command is the default
        wanted |= u32::from(chord.shift);
        wanted |= u32::from(chord.option) << 1;
        wanted |= u32::from(chord.control) << 2;
        wanted |= u32::from(!chord.command) << 3;
        let mut stack: Vec<Ax> = self.menu_items()?;
        // The Apple menu belongs to the system, not to the app.
        if !stack.is_empty() {
            stack.remove(0);
        }
        stack.reverse();
        let mut visited = 0;
        while let Some(ax) = stack.pop() {
            visited += 1;
            if visited > 3_000 {
                break;
            }
            let key = ax.string("AXMenuItemCmdChar").to_lowercase();
            let modifiers = ax.number("AXMenuItemCmdModifiers").unwrap_or(0.0) as u32;
            if !key.is_empty() && key == chord.key && modifiers == wanted {
                return Ok(ax);
            }
            let mut below = ax.elements("AXChildren");
            below.reverse();
            stack.extend(below);
        }
        refuse(
            "no menu entry of the app has this shortcut, and keys are not sent to the focused app",
        )
    }

    fn press_key(&mut self, key: &str) -> Result<()> {
        let chord = parse_chord(key)?;
        if !chord.plain() {
            return Self::press_entry(&self.shortcut(&chord)?);
        }
        match chord.key.as_str() {
            "return" => match &self.field {
                Some(f) if f.actions().iter().any(|a| a == "AXConfirm") => f.perform("AXConfirm"),
                _ => refuse("return only confirms the text field that was filled last; click the button instead"),
            },
            "escape" => {
                if let Some(menu) = self.menu.take().as_ref().and_then(Self::open_menu) {
                    return menu.perform("AXCancel");
                }
                let (app, _) = self.root()?;
                let window = self.window(&app)?;
                let dialog = sheet_of(&window).unwrap_or(window);
                if let Some(cancel) = dialog.element("AXCancelButton") {
                    return cancel.perform("AXPress");
                }
                if dialog.actions().iter().any(|a| a == "AXCancel") {
                    return dialog.perform("AXCancel");
                }
                refuse("there is no open menu or dialog to cancel")
            }
            "pagedown" => self.scroll(None, Direction::Down, 1.0),
            "pageup" => self.scroll(None, Direction::Up, 1.0),
            "home" => self.scroll(None, Direction::Up, 1e6),
            "end" => self.scroll(None, Direction::Down, 1e6),
            _ => refuse("single keys go to the app with the user's focus; use type, click or scroll"),
        }
    }

    fn press_entry(entry: &Ax) -> Result<()> {
        anyhow::ensure!(
            entry.number("AXEnabled") != Some(0.0),
            "the menu entry is disabled"
        );
        entry.perform("AXPress")
    }

    fn back(&self) -> Result<Ax> {
        let (app, _) = self.root()?;
        let window = self.window(&app)?;
        let mut stack = vec![window];
        let mut visited = 0;
        while let Some(ax) = stack.pop() {
            visited += 1;
            if visited > 1_500 {
                break;
            }
            if ax.role() == "AXButton" {
                let names = [
                    ax.string("AXTitle"),
                    ax.string("AXDescription"),
                    ax.string("AXIdentifier"),
                    ax.string("AXHelp"),
                ];
                let is_back = names.iter().any(|n| {
                    let n = n.trim().to_lowercase();
                    [
                        "back",
                        "go back",
                        "뒤로",
                        "뒤로 가기",
                        "戻る",
                        "返回",
                        "zurück",
                        "retour",
                        "atrás",
                        "indietro",
                        "voltar",
                        "назад",
                    ]
                    .contains(&n.as_str())
                        || n.ends_with(".back")
                        || n == "backbutton"
                });
                if is_back {
                    return Ok(ax);
                }
            }
            stack.extend(ax.elements("AXChildren"));
        }
        for key in ["[", "left"] {
            let chord = Chord {
                command: true,
                key: key.into(),
                ..Chord::default()
            };
            if let Ok(entry) = self.shortcut(&chord) {
                return Ok(entry);
            }
        }
        refuse("this window has no back button")
    }

    fn open_app(&mut self, name: &str) -> Result<()> {
        if running_app(name).is_none() {
            let by_id = name.contains('.') && !name.contains('/') && !name.ends_with(".app");
            anyhow::ensure!(!name.starts_with('-'), "'{name}' is not an app name");
            let out = Command::new("/usr/bin/open")
                .args(["-g", if by_id { "-b" } else { "-a" }, name])
                .output()
                .context("failed to start /usr/bin/open")?;
            anyhow::ensure!(out.status.success(), "there is no app '{name}'");
            tracing::info!("desktop: opened an app in the background");
        }
        let mut found = None;
        wait_for(Duration::from_secs(10), || {
            found = running_app(name);
            found.is_some()
        })
        .with_context(|| format!("the app '{name}' did not start"))?;
        let found = found.context("the app did not start")?;
        let ax = Ax::app(found.pid);
        let _ = wait_for(Duration::from_secs(8), || {
            !ax.elements("AXWindows").is_empty()
        });
        self.choose(found);
        Ok(())
    }

    fn choose(&mut self, app: Found) {
        // Chromium and Electron build their tree only for a client that asks for it.
        let ax = Ax::app(app.pid);
        let _ = ax.set(
            "AXManualAccessibility",
            &CFBoolean::true_value().as_CFType(),
        );
        self.window = None;
        self.known.clear();
        self.handles.clear();
        self.field = None;
        self.menu = None;
        self.app = Some(app);
    }

    fn act_now(&mut self, action: &Action) -> Result<()> {
        if let Some(id) = action.target() {
            let h = self.handle(id)?;
            let writes = matches!(action, Action::Type { .. } | Action::SetValue { .. });
            if h.sensitive && writes {
                return refuse("password fields are left to the user");
            }
            let ax = h.ax.clone();
            return match action {
                Action::Click { .. } => Self::press(&ax),
                Action::Type { text, .. } => self.type_text(&ax, text),
                Action::SetValue { value, .. } => self.set_value(&ax, value),
                Action::Select { option, .. } => self.select(&ax, option),
                Action::SetChecked { checked, .. } => Self::set_checked(&ax, *checked),
                Action::Scroll {
                    direction, amount, ..
                } => self.scroll(Some(&ax), *direction, f64::from(*amount)),
                Action::DoubleClick { .. } => {
                    let mut at = Some(ax);
                    for _ in 0..3 {
                        let Some(a) = &at else { break };
                        if a.actions().iter().any(|n| n == "AXOpen") {
                            return a.perform("AXOpen");
                        }
                        at = a.element("AXParent");
                    }
                    refuse("this element offers no open action, and a double click needs the real pointer")
                }
                Action::RightClick { .. } => {
                    if !ax.actions().iter().any(|n| n == "AXShowMenu") {
                        return refuse("this element offers no context menu");
                    }
                    ax.timeout(0.3); // the action answers only when the menu closes
                    let shown = ax.perform("AXShowMenu");
                    ax.timeout(2.0);
                    shown?;
                    self.menu = Some(ax);
                    Ok(())
                }
                _ => anyhow::bail!("'{}' has no target", action.kind()),
            };
        }
        match action {
            Action::PressKey { key } => self.press_key(key),
            Action::Scroll {
                direction, amount, ..
            } => self.scroll(None, *direction, f64::from(*amount)),
            Action::Menu { path } => Self::press_entry(&self.menu_entry(path)?),
            Action::SwitchWindow { title } => {
                let (app, _) = self.root()?;
                let titles: Vec<String> = app
                    .elements("AXWindows")
                    .iter()
                    .map(|w| w.string("AXTitle"))
                    .collect();
                // Only the driver looks elsewhere; the windows on the screen stay as they are.
                self.window = Some(titles[pick(title, &titles, "window")?].clone());
                Ok(())
            }
            Action::OpenApp { name } => self.open_app(name),
            Action::Wait { ms } => {
                std::thread::sleep(Duration::from_millis((*ms).min(MAX_WAIT_MS)));
                Ok(())
            }
            Action::Back => Self::press_entry(&self.back()?),
            _ => anyhow::bail!("'{}' needs a target", action.kind()),
        }
    }
}

const ACCESSIBILITY_HELP: &str =
    "open System Settings > Privacy & Security > Accessibility and turn on the app that starts \
     the MCP server (your terminal or agent app), then start it again";
const CAPTURE_HELP: &str =
    "open System Settings > Privacy & Security > Screen & System Audio Recording and turn on the \
     app that starts the MCP server, then start it again; without it elements are chosen by name only";

fn wait_for(limit: Duration, mut done: impl FnMut() -> bool) -> Result<()> {
    let start = Instant::now();
    loop {
        if done() {
            return Ok(());
        }
        anyhow::ensure!(start.elapsed() < limit, "timed out");
        std::thread::sleep(Duration::from_millis(30));
    }
}

/// The sheet on a window, if one is open.
fn sheet_of(window: &Ax) -> Option<Ax> {
    window
        .elements("AXSheets")
        .into_iter()
        .chain(window.elements("AXChildren"))
        .find(|c| c.role() == "AXSheet")
}

fn largest_scroll_area(root: &Ax) -> Option<Ax> {
    let mut best: Option<(f64, Ax)> = None;
    let mut stack = vec![root.clone()];
    let mut visited = 0;
    while let Some(ax) = stack.pop() {
        visited += 1;
        if visited > 800 {
            break;
        }
        if ax.role() == "AXScrollArea" {
            let area = ax.frame().map_or(0.0, |f| f[2] * f[3]);
            let scrolls = ax.element("AXVerticalScrollBar").is_some()
                || ax.element("AXHorizontalScrollBar").is_some();
            if scrolls && best.as_ref().is_none_or(|(a, _)| area > *a) {
                best = Some((area, ax.clone()));
            }
            continue;
        }
        stack.extend(ax.elements("AXChildren"));
    }
    best.map(|(_, ax)| ax)
}

impl Driver for Desktop {
    fn observe(&mut self, _timeout: Duration) -> Result<Observation> {
        self.coordinate_capture = None;
        let start = Instant::now();
        let (app, _) = self.root()?;
        let window = self.window(&app)?;
        let title = clean(&window.string("AXTitle"), MAX_LABEL);
        let sheet = sheet_of(&window);
        let is_dialog = sheet.is_some()
            || window.number("AXModal") == Some(1.0)
            || matches!(
                window.string("AXSubrole").as_str(),
                "AXDialog" | "AXSystemDialog"
            );
        let root = sheet.unwrap_or(window);
        let mut frame = root.frame().context("the window has no size")?;
        self.handles.clear();
        let mut elements = Vec::new();
        let mut texts = StateText::default();
        texts.skip(&title);
        let menu = self.menu.as_ref().and_then(Self::open_menu);
        match &menu {
            // An open menu takes every click, so only its entries count.
            Some(menu) => {
                frame = menu.frame().unwrap_or(frame);
                self.walk(menu, frame, &mut elements, &mut texts);
                elements.retain(|e| !e.label.is_empty());
            }
            None => {
                self.menu = None;
                self.walk(&root, frame, &mut elements, &mut texts);
            }
        }
        self.shown = Some(frame);
        let text = texts.finish();
        let state = match (title.is_empty(), text.is_empty()) {
            (false, false) => format!("{title}. {text}"),
            (false, true) => title.clone(),
            _ => text.clone(),
        };
        tracing::info!(
            "desktop: observed {} elements in {} ms{}",
            elements.len(),
            start.elapsed().as_millis(),
            if menu.is_some() { " (menu)" } else { "" }
        );
        Ok(Observation {
            state,
            elements,
            app: self.app.as_ref().map(|a| a.name.clone()),
            window: (!title.is_empty()).then_some(title),
            dialog: is_dialog.then_some(text),
            ..Observation::default()
        })
    }

    fn observe_visual(&mut self, timeout: Duration) -> Result<Observation> {
        let mut before = self.observe(timeout)?;
        // SAFETY: no arguments.
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Ok(before);
        }
        let window_id = |desktop: &Desktop| {
            let (app, frame) = (desktop.app.as_ref()?, desktop.shown?);
            let mut hits = server_windows(app.pid)
                .into_iter()
                .filter(|(_, bounds)| bounds.iter().zip(frame).all(|(a, b)| (a - b).abs() <= 1.0));
            let (id, bounds) = hits.next()?;
            hits.next().is_none().then_some((id as u32, bounds))
        };
        let Some((id, frame)) = window_id(self) else {
            return Ok(before);
        };
        let scale = (2560.0 / frame[2].max(frame[3])).min(2.0);
        let image = capture_window(
            id,
            (frame[2] * scale).round() as usize,
            (frame[3] * scale).round() as usize,
            timeout,
        );
        let after = self.observe(timeout)?;
        if before == after && window_id(self) == Some((id, frame)) {
            before.image_base64 = image;
            before.surface_id = Some(id.to_string());
            before.capture_bounds = Some(frame);
            return Ok(before);
        }
        Ok(after)
    }

    fn observe_coordinates(&mut self, timeout: Duration) -> Result<Observation> {
        self.observe_coordinate_window(timeout)
    }

    fn act_at(
        &mut self,
        action: &sicu_core::gui::CoordinateAction,
        timeout: Duration,
    ) -> Result<sicu_core::gui::CoordinateResult> {
        self.act_in_coordinate_window(action, timeout)
    }

    fn act(&mut self, action: &Action, _timeout: Duration) -> Result<()> {
        self.coordinate_capture = None;
        let start = Instant::now();
        let before = Attention::now();
        let result = self.act_now(action);
        // An app that brings itself to the front gets sent back.
        let target = self.app.as_ref().map(|a| a.pid);
        let mut after = Attention::now();
        if after.front != before.front && after.front == target {
            if let Some(previous) = before
                .front
                .and_then(NSRunningApplication::runningApplicationWithProcessIdentifier)
            {
                previous.activateWithOptions(NSApplicationActivationOptions::empty());
                let _ = wait_for(Duration::from_millis(800), || front_pid() == before.front);
                after = Attention::now();
                tracing::warn!(
                    "desktop: the app came to the front; gave the focus back: {}",
                    after.front == before.front
                );
            }
        }
        tracing::info!(
            "desktop: {} {} in {} ms, focus kept {}",
            action.kind(),
            if result.is_ok() { "done" } else { "not done" },
            start.elapsed().as_millis(),
            after.front == before.front
        );
        result
    }

    fn target(&mut self, app: &str, _timeout: Duration) -> Result<()> {
        self.coordinate_capture = None;
        Self::trusted()?;
        let found = running_app(app)
            .with_context(|| format!("the app '{app}' is not running; use open_app"))?;
        self.choose(found);
        Ok(())
    }

    fn describe(&mut self, action: &Action, _timeout: Duration) -> Result<Option<String>> {
        let entry = match action {
            Action::PressKey { key } => {
                let chord = parse_chord(key)?;
                if chord.plain() {
                    return Ok(Some(chord.key));
                }
                self.shortcut(&chord)?
            }
            Action::Menu { path } => self.menu_entry(path)?,
            Action::Back => self.back()?,
            _ => return Ok(None),
        };
        let title = entry.string("AXTitle");
        Ok(Some(clean(
            &if title.is_empty() {
                entry.string("AXDescription")
            } else {
                title
            },
            MAX_LABEL,
        )))
    }

    fn screenshot(&mut self, _timeout: Duration) -> Result<Option<PathBuf>> {
        // SAFETY: no arguments.
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            tracing::info!("desktop: no screen recording permission, no picture");
            return Ok(None);
        }
        let (Some(app), Some(frame)) = (&self.app, self.shown) else {
            return Ok(None);
        };
        let near = |f: &[f64; 4]| f.iter().zip(frame).all(|(a, b)| (a - b).abs() <= 2.0);
        let Some((id, _)) = server_windows(app.pid).into_iter().find(|(_, f)| near(f)) else {
            tracing::info!("desktop: the window server has no window of this frame, no picture");
            return Ok(None);
        };
        std::fs::create_dir_all(&self.shots)?;
        #[cfg(unix)]
        std::fs::set_permissions(
            &self.shots,
            std::os::unix::fs::PermissionsExt::from_mode(0o700),
        )?;
        let path = self.shots.join("window.png");
        let status = Command::new("/usr/sbin/screencapture")
            .args(["-x", "-o", "-t", "png", "-l", &id.to_string()])
            .arg(&path)
            .status()
            .context("failed to start screencapture")?;
        Ok((status.success() && path.is_file()).then_some(path))
    }

    fn diagnose(&mut self, _timeout: Duration) -> Result<Value> {
        // SAFETY: no arguments.
        let (trusted, capture) =
            unsafe { (AXIsProcessTrusted() != 0, CGPreflightScreenCaptureAccess()) };
        let mut missing = Vec::new();
        if !trusted {
            missing.push(json!({"permission": "Accessibility", "fix": ACCESSIBILITY_HELP}));
        }
        if !capture {
            missing.push(json!({"permission": "Screen Recording", "fix": CAPTURE_HELP}));
        }
        let post = self.coordinate_enabled && coordinate::can_post();
        if self.coordinate_enabled && !post {
            missing.push(json!({"permission": "Post Events", "fix": ACCESSIBILITY_HELP}));
        }
        let attention = Attention::now();
        Ok(json!({
            "platform": "macos", "api": "Accessibility", "ready": trusted, "pictures": capture,
            "app": self.app.as_ref().map(|a| a.name.clone()), "missing": missing,
            "coordinate_input": post && trusted && capture,
            "front_pid": attention.front,
            "pointer": [attention.pointer.a, attention.pointer.b],
        }))
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.shots);
    }
}
