//! Windows desktop driver. UI Automation reads the tree. Actions that can bring a window forward
//! are refused: this build was not confirmed to give the focus back on a runner.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sicu_core::gui::{refuse, Action, Driver, Element, Observation};
use std::time::Duration;
use windows::core::BOOL;
use windows::Win32::Foundation::RECT;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationElement, TreeScope_Children, TreeScope_Descendants,
    UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
    UIA_EditControlTypeId, UIA_HyperlinkControlTypeId, UIA_ListItemControlTypeId,
    UIA_MenuItemControlTypeId, UIA_RadioButtonControlTypeId, UIA_TextControlTypeId,
    UIA_WindowControlTypeId,
};
use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};

pub struct Desktop {
    app: Option<String>,
    automation: Option<IUIAutomation>,
    next_id: usize,
}

impl Desktop {
    pub fn new() -> Result<Self> {
        Ok(Self {
            app: None,
            automation: None,
            next_id: 1,
        })
    }

    pub fn enable_coordinate_input(&mut self) -> Result<()> {
        // Accept the shared flag. The coordinate protocol returns Unsupported on this build.
        Ok(())
    }

    /// Menu paths are not read on this build. The macOS driver returns them; here the caller gets
    /// the reason instead of an empty guess.
    pub fn menus(&self) -> Result<Vec<(Vec<String>, bool)>> {
        anyhow::bail!(
            "reading the UI Automation menu bar was not confirmed on this build; nothing was read"
        )
    }

    fn automation(&mut self) -> Result<IUIAutomation> {
        if let Some(existing) = &self.automation {
            return Ok(existing.clone());
        }
        let created: IUIAutomation = unsafe {
            let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        }
        .context("UI Automation did not start")?;
        self.automation = Some(created.clone());
        Ok(created)
    }
}

fn role_of(kind: i32) -> &'static str {
    if kind == UIA_ButtonControlTypeId.0 {
        "button"
    } else if kind == UIA_EditControlTypeId.0 {
        "textbox"
    } else if kind == UIA_CheckBoxControlTypeId.0 {
        "checkbox"
    } else if kind == UIA_RadioButtonControlTypeId.0 {
        "radio"
    } else if kind == UIA_HyperlinkControlTypeId.0 {
        "link"
    } else if kind == UIA_ComboBoxControlTypeId.0 {
        "combobox"
    } else if kind == UIA_ListItemControlTypeId.0 || kind == UIA_MenuItemControlTypeId.0 {
        "menuitem"
    } else if kind == UIA_TextControlTypeId.0 {
        "statictext"
    } else if kind == UIA_WindowControlTypeId.0 {
        "window"
    } else {
        "group"
    }
}

fn label_of(element: &IUIAutomationElement) -> String {
    let name = unsafe { element.CurrentName() };
    crate::shared::clean(
        &name.map(|v| v.to_string()).unwrap_or_default(),
        crate::shared::MAX_LABEL,
    )
}

fn thousandths(rect: RECT) -> Option<[f32; 4]> {
    let (width, height) = unsafe {
        (
            GetSystemMetrics(SM_CXSCREEN).max(1),
            GetSystemMetrics(SM_CYSCREEN).max(1),
        )
    };
    let x = |v: i32| (v as f32) * 1000.0 / width as f32;
    let y = |v: i32| (v as f32) * 1000.0 / height as f32;
    Some([x(rect.left), y(rect.top), x(rect.right), y(rect.bottom)])
}

fn element_of(desktop: &mut Desktop, node: &IUIAutomationElement) -> Option<Element> {
    let is_password = unsafe { node.CurrentIsPassword() }
        .unwrap_or(BOOL(0))
        .as_bool();
    let label = label_of(node);
    if label.is_empty() && !is_password {
        return None;
    }
    let kind = unsafe { node.CurrentControlType() }
        .map(|id| id.0)
        .unwrap_or(0);
    let enabled = unsafe { node.CurrentIsEnabled() }
        .unwrap_or(BOOL(0))
        .as_bool();
    let bbox = unsafe { node.CurrentBoundingRectangle() }
        .ok()
        .and_then(thousandths);
    let id = desktop.next_id;
    desktop.next_id += 1;
    let role = if is_password {
        "password"
    } else {
        role_of(kind)
    };
    Some(Element {
        id: id.to_string(),
        label,
        role: role.into(),
        bbox,
        sensitive: is_password,
        enabled,
        ..Element::default()
    })
}

impl Driver for Desktop {
    fn observe(&mut self, _timeout: Duration) -> Result<Observation> {
        let wanted = self
            .app
            .clone()
            .context("no app was chosen: name one with open_app, target or --app")?;
        let automation = self.automation()?;
        let root = unsafe { automation.GetRootElement() }.context("the desktop has no root")?;
        let condition = unsafe { automation.CreateTrueCondition() }?;
        let children = unsafe { root.FindAll(TreeScope_Children, &condition) }?;
        let count = unsafe { children.Length() }.unwrap_or(0);
        let mut window = None;
        for index in 0..count {
            let child = unsafe { children.GetElement(index) }?;
            let name = label_of(&child);
            if crate::shared::same_app(&wanted, &[&name]) || name.eq_ignore_ascii_case(&wanted) {
                window = Some(child);
                break;
            }
        }
        let window = window.with_context(|| format!("no window named '{wanted}'"))?;
        let nested = unsafe { window.FindAll(TreeScope_Descendants, &condition) }?;
        let nested_count = unsafe { nested.Length() }
            .unwrap_or(0)
            .min(crate::shared::MAX_NODES as i32);
        let mut elements = Vec::new();
        let mut texts = crate::shared::StateText::default();
        for index in 0..nested_count {
            if elements.len() >= crate::shared::MAX_ELEMENTS {
                break;
            }
            let child = unsafe { nested.GetElement(index) }?;
            if let Some(element) = element_of(self, &child) {
                if !element.sensitive {
                    texts.add(&element.label);
                }
                elements.push(element);
            }
        }
        let title = label_of(&window);
        tracing::info!("desktop: observed {} elements", elements.len());
        Ok(Observation {
            state: texts.finish(),
            elements,
            app: Some(wanted),
            window: (!title.is_empty()).then_some(title),
            ..Observation::default()
        })
    }

    fn act(&mut self, action: &Action, _timeout: Duration) -> Result<()> {
        refuse(format!(
            "a '{}' through UI Automation can bring the window forward; \
             giving the focus back was not confirmed on a runner, so nothing was pressed",
            action.kind()
        ))
    }

    fn target(&mut self, app: &str, _timeout: Duration) -> Result<()> {
        anyhow::ensure!(!app.trim().is_empty(), "app is missing");
        self.app = Some(app.to_string());
        Ok(())
    }

    fn diagnose(&mut self, _timeout: Duration) -> Result<Value> {
        let ready = self.automation().is_ok();
        let missing = if ready {
            json!([])
        } else {
            json!([{
                "permission": "UI Automation",
                "fix": "UI Automation did not start. It is part of Windows; a locked-down \
                        session can block COM."
            }])
        };
        Ok(json!({
            "platform": "windows",
            "api": "UI Automation",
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
        assert_eq!(report["platform"], "windows");
        assert_eq!(report["api"], "UI Automation");
        assert!(report["ready"].is_boolean());
    }
}
