//! What the three platforms have in common.

use anyhow::Result;

/// Most elements reported for one screen.
pub const MAX_ELEMENTS: usize = 600;
/// Most nodes visited while looking for them.
pub const MAX_NODES: usize = 6_000;
/// Longest text taken from the screen as its description.
pub const MAX_STATE: usize = 1_500;
/// Longest label, value or help text of one element.
pub const MAX_LABEL: usize = 160;
/// Longest content reported for a text area.
pub const MAX_CONTENT: usize = 4_000;

/// One line of at most `max` characters, without control and invisible characters.
pub fn clean(text: &str, max: usize) -> String {
    let visible: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .filter(|c| !matches!(*c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}'))
        .collect();
    let line = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    let mut cut: String = line.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

/// The visible text of a screen, in reading order, each text once, up to [`MAX_STATE`].
#[derive(Default)]
pub struct StateText {
    parts: Vec<String>,
    length: usize,
    skip: String,
}

impl StateText {
    /// Leave out `text`, which is reported elsewhere: the window title.
    pub fn skip(&mut self, text: &str) {
        self.skip = clean(text, 400);
    }

    pub fn add(&mut self, text: &str) {
        let text = clean(text, 400);
        if text.is_empty()
            || text == self.skip
            || self.length >= MAX_STATE
            || self.parts.contains(&text)
        {
            return;
        }
        self.length += text.chars().count();
        self.parts.push(text);
    }

    pub fn finish(self) -> String {
        clean(&self.parts.join(". "), MAX_STATE)
    }
}

/// Whether `wanted` names an app called by any of `names`: the same name, ignoring case and an
/// `.app` or `.exe` ending.
pub fn same_app(wanted: &str, names: &[&str]) -> bool {
    let plain = |s: &str| {
        let s = s.trim().to_lowercase();
        let s = s.strip_suffix(".app").unwrap_or(&s);
        s.strip_suffix(".exe").unwrap_or(s).to_string()
    };
    let wanted = plain(wanted);
    !wanted.is_empty() && names.iter().any(|n| plain(n) == wanted)
}

/// Index of the one entry that matches `wanted`: an exact match ignoring case and a trailing
/// ellipsis, else the only entry that contains it. Several matches are an error, not a guess.
pub fn pick(wanted: &str, entries: &[String], what: &str) -> Result<usize> {
    let plain = |s: &str| {
        clean(s, 400)
            .to_lowercase()
            .trim_end_matches(['…', '.', ' '])
            .to_string()
    };
    let w = plain(wanted);
    anyhow::ensure!(!w.is_empty(), "{what} is empty");
    let exact: Vec<usize> = (0..entries.len())
        .filter(|&i| plain(&entries[i]) == w)
        .collect();
    let found = if exact.is_empty() {
        (0..entries.len())
            .filter(|&i| plain(&entries[i]).contains(&w))
            .collect()
    } else {
        exact
    };
    match found.as_slice() {
        [one] => Ok(*one),
        [] => anyhow::bail!("there is no {what} '{wanted}'"),
        more => anyhow::bail!("{} entries match {what} '{wanted}'", more.len()),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Chord {
    pub command: bool,
    pub control: bool,
    pub option: bool,
    pub shift: bool,
    /// Lower case: one character, or a name such as `escape`.
    pub key: String,
}

impl Chord {
    pub fn plain(&self) -> bool {
        !(self.command || self.control || self.option || self.shift)
    }
}

/// `cmd+shift+s`, `escape`, `Ctrl+P`.
pub fn parse_chord(text: &str) -> Result<Chord> {
    let mut chord = Chord::default();
    let lower = text.trim().to_lowercase();
    // "cmd++" is command and plus.
    let (mods, key) = match lower.strip_suffix("++") {
        Some(rest) => (rest.to_string(), "+".to_string()),
        None => match lower.rsplit_once('+') {
            Some((m, k)) if !k.is_empty() => (m.to_string(), k.trim().to_string()),
            _ => (String::new(), lower.clone()),
        },
    };
    for m in mods.split('+').map(str::trim).filter(|m| !m.is_empty()) {
        match m {
            "cmd" | "command" | "meta" | "super" | "win" => chord.command = true,
            "ctrl" | "control" => chord.control = true,
            "alt" | "option" | "opt" => chord.option = true,
            "shift" => chord.shift = true,
            _ => anyhow::bail!("unknown modifier '{m}' in key '{text}'"),
        }
    }
    chord.key = match key.as_str() {
        "esc" => "escape".into(),
        "enter" => "return".into(),
        "del" | "backspace" => "delete".into(),
        "pgdn" | "page_down" => "pagedown".into(),
        "pgup" | "page_up" => "pageup".into(),
        "arrowup" => "up".into(),
        "arrowdown" => "down".into(),
        "arrowleft" => "left".into(),
        "arrowright" => "right".into(),
        k => k.to_string(),
    };
    let named = [
        "escape", "return", "delete", "tab", "space", "up", "down", "left", "right", "home", "end",
        "pageup", "pagedown",
    ];
    anyhow::ensure!(
        chord.key.chars().count() == 1 || named.contains(&chord.key.as_str()),
        "unknown key '{text}'"
    );
    Ok(chord)
}

/// `inner` as thousandths of `frame`, both `[x, y, width, height]` in the same unit.
pub fn thousandths(inner: [f64; 4], frame: [f64; 4]) -> Option<[f32; 4]> {
    let [fx, fy, fw, fh] = frame;
    let [x, y, w, h] = inner;
    if fw <= 0.0 || fh <= 0.0 || w <= 0.0 || h <= 0.0 {
        return None;
    }
    Some([
        ((x - fx) / fw * 1000.0) as f32,
        ((y - fy) / fh * 1000.0) as f32,
        ((x + w - fx) / fw * 1000.0) as f32,
        ((y + h - fy) / fh * 1000.0) as f32,
    ])
}

/// The common part of two `[x, y, width, height]` rectangles, if its centre side lengths are real.
pub fn overlap(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let (x1, y1) = (a[0].max(b[0]), a[1].max(b[1]));
    let (x2, y2) = (
        (a[0] + a[2]).min(b[0] + b[2]),
        (a[1] + a[3]).min(b[1] + b[3]),
    );
    (x2 - x1 >= 1.0 && y2 - y1 >= 1.0).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// Where a scroll position `0..=1` goes when a page of `page` (a share of the whole) is turned.
pub fn scrolled(position: f64, page: f64, pages: f64) -> f64 {
    let page = page.clamp(0.01, 1.0);
    let range = (1.0 - page).max(1e-6);
    (position + pages * page / range).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_one_clean_line() {
        assert_eq!(clean(" a\n\tb\u{200b}c ", 10), "a bc");
        assert_eq!(clean("abcdef", 4), "abc…");
        let mut s = StateText::default();
        for t in ["Wi-Fi", "Wi-Fi", "", "On"] {
            s.add(t);
        }
        assert_eq!(s.finish(), "Wi-Fi. On");
        let mut long = StateText::default();
        for i in 0..1000 {
            long.add(&format!("text number {i}"));
        }
        assert!(long.finish().chars().count() <= MAX_STATE);
    }

    #[test]
    fn apps_and_entries_are_named_without_guessing() {
        assert!(same_app("textedit", &["TextEdit"]));
        assert!(same_app("Notepad.exe", &["notepad"]));
        assert!(!same_app("Text", &["TextEdit"]));
        assert!(!same_app("", &[""]));
        let menu: Vec<String> = ["Save", "Save As…", "Save All", "Print…"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(pick("save", &menu, "menu").unwrap(), 0);
        assert_eq!(pick("Save As...", &menu, "menu").unwrap(), 1);
        assert_eq!(pick("prin", &menu, "menu").unwrap(), 3);
        assert!(pick("Sav", &menu, "menu").is_err());
        assert!(pick("Close", &menu, "menu").is_err());
    }

    #[test]
    fn keys_are_parsed() {
        let c = parse_chord("Cmd+Shift+S").unwrap();
        assert!(c.command && c.shift && !c.control && c.key == "s");
        assert_eq!(parse_chord("Esc").unwrap().key, "escape");
        assert!(parse_chord("esc").unwrap().plain());
        assert_eq!(parse_chord("ctrl++").unwrap().key, "+");
        assert_eq!(parse_chord("enter").unwrap().key, "return");
        assert!(parse_chord("hyper+x").is_err());
        assert!(parse_chord("launch").is_err());
        assert!(parse_chord("").is_err());
    }

    #[test]
    fn boxes_are_relative_to_the_window() {
        let frame = [100.0, 50.0, 400.0, 200.0];
        assert_eq!(
            thousandths([200.0, 100.0, 40.0, 20.0], frame),
            Some([250.0, 250.0, 350.0, 350.0])
        );
        assert_eq!(thousandths([0.0, 0.0, 0.0, 5.0], frame), None);
        assert_eq!(
            overlap([0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 10.0, 10.0]),
            Some([5.0, 5.0, 5.0, 5.0])
        );
        assert_eq!(overlap([0.0, 0.0, 5.0, 5.0], [9.0, 9.0, 5.0, 5.0]), None);
        // A page that is a quarter of the document: four pages from top to bottom.
        assert!((scrolled(0.0, 0.25, 1.0) - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(scrolled(0.9, 0.25, 1.0), 1.0);
        assert_eq!(scrolled(0.1, 0.25, -1.0), 0.0);
    }
}
