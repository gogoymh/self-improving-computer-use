//! Named elements are chosen by name. A screenshot is taken only when the names are not enough.

mod common;

use common::Oracle;
use image::DynamicImage;
use sicu_mcp::decide::{Candidate, Verify};
use sicu_mcp::judge::{judge, Judge};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn named() -> Vec<Candidate> {
    vec![
        Candidate {
            id: "1".into(),
            label: "Open report".into(),
            bbox: Some([1.0, 1.0, 90.0, 90.0]),
        },
        Candidate {
            id: "2".into(),
            label: "Help".into(),
            bbox: Some([100.0, 1.0, 190.0, 90.0]),
        },
    ]
}

fn ask(model: &mut Oracle, instruction: &str) -> (sicu_mcp::judge::Judged, usize) {
    let candidates = named();
    let cancel = AtomicBool::new(false);
    let mut pictures = 0;
    let mut picture = || {
        pictures += 1;
        Ok(Some(Arc::new(DynamicImage::new_rgb8(8, 8))))
    };
    let judged = judge(
        model,
        &Judge {
            state: "Home",
            instruction,
            candidates: &candidates,
            mark: true,
            rotations: 1,
            verify: None,
            nothing: None,
        },
        &mut picture,
        &cancel,
    )
    .unwrap();
    (judged, pictures)
}

#[test]
fn text_first_uses_the_name_and_escalates_only_when_it_is_not_enough() {
    let (sure, pictures) = ask(&mut Oracle::knows(&["Open report"]), "Open report");
    assert!(sure.reason.is_none(), "{sure:?}");
    assert!(!sure.escalated);
    assert_eq!(pictures, 0);
    assert_eq!(sure.decision.verify, Some(Verify::Text));

    let (unsure, pictures) = ask(
        &mut Oracle::knows(&["Network"]),
        "Open the network settings",
    );
    assert!(unsure.escalated, "{unsure:?}");
    assert_eq!(pictures, 1);
}
