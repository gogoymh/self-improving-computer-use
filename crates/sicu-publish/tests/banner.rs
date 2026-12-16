//! Guards the README / model-card banner against the dropped "Free" name.
//!
//! The banner lettering is outlined glyph paths (Archivo), so a text search
//! cannot see what it draws. These tests read the outlines themselves: every
//! contour is normalised to its first point, which makes a glyph match
//! wherever it sits on the line.

use std::path::{Path, PathBuf};

const BANNERS: [&str; 2] = ["assets/banner.svg", "artifacts/v1/assets/banner.svg"];

/// The "Free" line of the banner before WCD-45 (Archivo outlines, 0.1 px grid).
const FREE_LINE: &str = "M6.3 0.0L6.3 -57.7L50.6 -57.7L50.6 -45.9L21.4 -45.9L21.4 -33.5L47.1 -33.5L47.1 -22.0L21.4 -22.0L21.4 0.0ZM56.5 0.0L56.5 -44.3L67.9 -44.3L68.8 -37.4L69.4 -37.4Q70.4 -39.8 71.9 -41.6Q73.4 -43.3 75.5 -44.3Q77.6 -45.3 80.3 -45.3Q81.8 -45.3 83.0 -45.0Q84.3 -44.7 84.9 -44.4L84.9 -32.4L80.5 -32.4Q77.9 -32.4 75.9 -31.7Q74.0 -31.0 72.7 -29.5Q71.5 -28.1 70.9 -26.0Q70.3 -23.9 70.3 -21.1L70.3 0.0ZM109.0 1.0Q101.4 1.0 96.1 -1.5Q90.8 -3.9 88.0 -9.1Q85.2 -14.2 85.2 -22.1Q85.2 -30.0 88.0 -35.1Q90.7 -40.2 95.9 -42.8Q101.1 -45.3 108.4 -45.3Q115.7 -45.3 120.7 -42.8Q125.7 -40.4 128.3 -35.4Q130.9 -30.3 130.9 -22.4L130.9 -19.4L99.1 -19.4Q99.2 -15.9 100.1 -13.4Q101.1 -11.0 103.3 -9.7Q105.4 -8.5 108.8 -8.5Q111.0 -8.5 112.6 -9.0Q114.2 -9.5 115.3 -10.4Q116.4 -11.4 116.9 -12.8Q117.5 -14.1 117.5 -15.8L130.9 -15.8Q130.9 -11.8 129.4 -8.6Q127.9 -5.5 125.1 -3.3Q122.2 -1.2 118.2 -0.1Q114.1 1.0 109.0 1.0ZM99.2 -27.0L116.9 -27.0Q116.9 -29.2 116.3 -30.9Q115.7 -32.5 114.7 -33.6Q113.6 -34.7 112.2 -35.2Q110.7 -35.8 108.8 -35.8Q105.8 -35.8 103.8 -34.8Q101.8 -33.8 100.7 -31.8Q99.6 -29.9 99.2 -27.0ZM158.4 1.0Q150.9 1.0 145.5 -1.5Q140.2 -3.9 137.4 -9.1Q134.7 -14.2 134.7 -22.1Q134.7 -30.0 137.4 -35.1Q140.2 -40.2 145.4 -42.8Q150.5 -45.3 157.9 -45.3Q165.1 -45.3 170.1 -42.8Q175.2 -40.4 177.7 -35.4Q180.3 -30.3 180.3 -22.4L180.3 -19.4L148.5 -19.4Q148.6 -15.9 149.6 -13.4Q150.6 -11.0 152.7 -9.7Q154.8 -8.5 158.3 -8.5Q160.4 -8.5 162.0 -9.0Q163.6 -9.5 164.7 -10.4Q165.8 -11.4 166.4 -12.8Q166.9 -14.1 166.9 -15.8L180.3 -15.8Q180.3 -11.8 178.8 -8.6Q177.4 -5.5 174.5 -3.3Q171.7 -1.2 167.6 -0.1Q163.5 1.0 158.4 1.0ZM148.7 -27.0L166.3 -27.0Q166.3 -29.2 165.7 -30.9Q165.2 -32.5 164.1 -33.6Q163.1 -34.7 161.6 -35.2Q160.1 -35.8 158.2 -35.8Q155.2 -35.8 153.2 -34.8Q151.2 -33.8 150.1 -31.8Q149.0 -29.9 148.7 -27.0Z";

/// Outlines are rounded to 0.1 px, so a moved glyph can drift by one step.
const TOL: f32 = 0.25;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One outline: its command letters, its first point, and its points
/// relative to that first point.
#[derive(Debug, Clone)]
struct Contour {
    ops: String,
    origin: (f32, f32),
    rel: Vec<(f32, f32)>,
}

impl Contour {
    fn same_shape(&self, other: &Contour) -> bool {
        self.ops == other.ops
            && self.rel.len() == other.rel.len()
            && self
                .rel
                .iter()
                .zip(&other.rel)
                .all(|(a, b)| (a.0 - b.0).abs() <= TOL && (a.1 - b.1).abs() <= TOL)
    }
}

/// Split an absolute M/L/Q/Z path into contours (the banner writes nothing else).
fn contours(d: &str) -> Vec<Contour> {
    d.split('M')
        .filter(|c| !c.trim().is_empty())
        .map(|c| {
            let ops: String = c.chars().filter(|ch| "LQZ".contains(*ch)).collect();
            let nums: Vec<f32> = c
                .split(|ch: char| "LQZ ".contains(ch))
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap_or_else(|_| panic!("bad number {s:?}")))
                .collect();
            assert!(
                nums.len().is_multiple_of(2),
                "odd coordinate count in {c:?}"
            );
            let pts: Vec<(f32, f32)> = nums.chunks(2).map(|p| (p[0], p[1])).collect();
            let origin = pts[0];
            let rel = pts
                .iter()
                .map(|p| (p.0 - origin.0, p.1 - origin.1))
                .collect();
            Contour { ops, origin, rel }
        })
        .collect()
}

/// The lettering: the `d` of every `<path transform="translate(..)" d="..">`.
fn lettering(svg: &str) -> Vec<String> {
    svg.split("<path transform=\"translate(")
        .skip(1)
        .map(|rest| {
            let d = rest.split(" d=\"").nth(1).expect("lettering path has a d");
            d[..d.find('"').expect("closed d")].to_string()
        })
        .collect()
}

/// Where the banner draws "Free" / "free": an "F" outline anywhere, or the
/// "ree" run (r, then two e's of two contours each) at the spacing it was set with.
fn draws_free(svg: &str) -> Option<String> {
    let free = contours(FREE_LINE);
    let (f, r, e_outer, e_inner) = (&free[0], &free[1], &free[2], &free[3]);
    let offset = |a: &Contour, b: &Contour| (b.origin.0 - a.origin.0, b.origin.1 - a.origin.1);
    let near = |a: (f32, f32), b: (f32, f32)| {
        (a.0 - b.0).abs() <= TOL * 2.0 && (a.1 - b.1).abs() <= TOL * 2.0
    };
    let gap1 = offset(r, &free[2]);
    let gap2 = offset(r, &free[4]);
    for (line, d) in lettering(svg).iter().enumerate() {
        let cs = contours(d);
        for (i, c) in cs.iter().enumerate() {
            if c.same_shape(f) {
                return Some(format!("line {} contour {i} is the \"F\" glyph", line + 1));
            }
            if c.same_shape(r) && i + 4 < cs.len() {
                let run = &cs[i + 1..i + 5];
                if run[0].same_shape(e_outer)
                    && run[1].same_shape(e_inner)
                    && run[2].same_shape(e_outer)
                    && run[3].same_shape(e_inner)
                    && near(offset(c, &run[0]), gap1)
                    && near(offset(c, &run[2]), gap2)
                {
                    return Some(format!(
                        "line {} contours {i}..{} spell \"ree\"",
                        line + 1,
                        i + 5
                    ));
                }
            }
        }
    }
    None
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

#[test]
fn banners_never_draw_free() {
    let svgs: Vec<String> = BANNERS.iter().map(|b| read(b)).collect();
    assert_eq!(
        svgs[0], svgs[1],
        "the README and model-card banners must be the same file"
    );
    for (name, svg) in BANNERS.iter().zip(&svgs) {
        assert!(
            svg.contains("<title>Self-Improving Computer Use</title>"),
            "{name}: title must be the project name"
        );
        assert!(
            !svg.contains("Free"),
            "{name}: text, title or comment says \"Free\""
        );
        assert_eq!(draws_free(svg), None, "{name}: lettering draws \"Free\"");
    }
}

#[test]
fn banner_lettering_is_two_lines() {
    let svg = read(BANNERS[0]);
    let lines: Vec<usize> = lettering(&svg).iter().map(|d| contours(d).len()).collect();
    // Measured outline counts of "Self-Improving" and "Computer Use" in Archivo.
    assert_eq!(
        lines,
        vec![20, 15],
        "banner lettering must be the two lines Self-Improving / Computer Use"
    );
    let first = contours(&lettering(&svg)[0]);
    let second = contours(&lettering(&svg)[1]);
    // Both lines start at the same left margin and the first sits above the second.
    assert!(
        (first[0].origin.0 - 30.2).abs() <= TOL,
        "line 1 starts with the \"S\" outline"
    );
    assert!(
        (second[0].origin.0 - 32.8).abs() <= TOL,
        "line 2 starts with the \"C\" outline"
    );
}

#[test]
fn guard_catches_free_lettering_anywhere() {
    let wrap = |x: f32, y: f32, d: &str| {
        format!("<svg><path transform=\"translate({x} {y})\" d=\"{d}\"/></svg>")
    };
    // The banner as it was before WCD-45.
    assert!(draws_free(&wrap(53.7, 186.5, FREE_LINE)).is_some());

    // The same word moved along the line (coordinates re-rounded to 0.1 px),
    // and lowercase "free" without the "F" outline.
    let shifted = |dx: f32, dy: f32, skip_f: bool| {
        FREE_LINE
            .split('M')
            .filter(|c| !c.is_empty())
            .skip(usize::from(skip_f))
            .map(|c| {
                let mut out = String::from("M");
                let mut num = String::new();
                let mut is_x = true;
                let flush = |num: &mut String, out: &mut String, is_x: &mut bool| {
                    if !num.is_empty() {
                        let v: f32 = num.parse().unwrap();
                        let v = if *is_x { v + dx } else { v + dy };
                        out.push_str(&format!("{:.1}", (v * 10.0).round() / 10.0));
                        *is_x = !*is_x;
                        num.clear();
                    }
                };
                for ch in c.chars() {
                    if "LQZ ".contains(ch) {
                        flush(&mut num, &mut out, &mut is_x);
                        out.push(ch);
                    } else {
                        num.push(ch);
                    }
                }
                flush(&mut num, &mut out, &mut is_x);
                out
            })
            .collect::<String>()
    };
    let moved = shifted(317.46, -12.33, false);
    assert!(draws_free(&wrap(0.0, 0.0, &moved))
        .unwrap()
        .contains("\"F\""));
    let lower = shifted(-40.04, 3.77, true);
    assert!(draws_free(&wrap(0.0, 0.0, &lower))
        .unwrap()
        .contains("\"ree\""));

    // And the shipped banner passes.
    assert_eq!(draws_free(&read(BANNERS[0])), None);
}

#[test]
fn docs_and_card_never_say_free_name() {
    for rel in [
        "README.md",
        "artifacts/v1/README.md",
        "crates/sicu-publish/src/lib.rs",
    ] {
        let text = read(rel).to_lowercase();
        assert!(
            !text.contains("free self-improving"),
            "{rel}: the project name carries no \"Free\""
        );
        assert!(
            !rel.ends_with("README.md")
                || text
                    .contains("<img src=\"assets/banner.svg\" alt=\"self-improving computer use:"),
            "{rel}: banner alt text must start with the project name"
        );
    }
}

#[test]
fn manifest_hash_matches_banner() {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(root().join(BANNERS[1])).expect("read banner");
    let hash = hex::encode(Sha256::digest(&bytes));
    let manifest: serde_json::Value =
        serde_json::from_str(&read("artifacts/v1/MODEL_MANIFEST.json")).expect("manifest json");
    assert_eq!(
        manifest["files_sha256"]["assets/banner.svg"], hash,
        "MODEL_MANIFEST.json must hash the banner that ships"
    );
    assert_eq!(manifest["files_bytes"]["assets/banner.svg"], bytes.len());
}
