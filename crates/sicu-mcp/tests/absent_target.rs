//! A screen that does not contain the asked-for element is not clicked, including a screen with
//! one button. A single candidate would otherwise get probability 1.

mod common;

use common::{run, Oracle, Screen};
use serde_json::json;

#[test]
fn absent_target_is_handed_back_for_one_button_and_for_many() {
    for elements in [
        json!([{"id": "1", "label": "Banana", "role": "button"}]),
        json!([
            {"id": "1", "label": "Banana", "role": "button"},
            {"id": "2", "label": "Help", "role": "button"}
        ]),
    ] {
        let mut gui = Screen::new({
            let elements = elements.clone();
            move |_, _| json!({"state": "Home", "elements": elements.clone()})
        });
        let out = run(
            &mut Oracle::knows(&["Network"]),
            &mut gui,
            json!({"goal": "g", "steps": [{"instruction": "Open the network settings"}]}),
        );
        assert_eq!(
            (out.status, out.reason),
            ("handed_back", Some("no_matching_element")),
            "{out:?}"
        );
        assert!(gui.acts.is_empty(), "{:?}", gui.acts);
    }
}
