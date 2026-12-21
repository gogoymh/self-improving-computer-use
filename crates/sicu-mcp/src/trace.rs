//! Local log of decisions: one JSON object per line, personal data masked before it is written.

use crate::policy;
use crate::state::StateDir;
use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use regex::{Captures, Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::OnceLock;

const FILE: &str = "traces.jsonl";
pub const TTL_DAYS: i64 = 30;
/// Beyond this size the oldest half is dropped.
const MAX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_TEXT: usize = 2_000;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Trace {
    /// Set when the trace is stored.
    #[serde(default)]
    pub at_utc: DateTime<Utc>,
    /// The tool that decided, or `caller` for what the calling agent reports.
    pub source: String,
    pub instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    pub choice: String,
    #[serde(default)]
    pub candidates: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f32>,
    /// Decided here, without the calling model.
    #[serde(default)]
    pub local: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub saved_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub success: Option<bool>,
    /// Masked labels of the elements that were on the screen. Empty on older lines.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// Set only by the task runner after a click makes the step's expectation appear.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_click: Option<VerifiedClick>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual: Option<VisualInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedClick {
    pub option_index: usize,
    pub driver: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisualInput {
    pub png_base64: String,
    pub boxes: Vec<[f32; 4]>,
}

/// Names of fields that hold a secret. Long names are matched inside identifiers too
/// (`dbPassword`, `DB_PASSWORD`, `csrftoken`); short ones only as a word of their own.
const LONG_KEYS: &str = r"password|passwd|passcode|passphrase|passkey|secret|credentials?|access[ _-]?token|refresh[ _-]?token|id[ _-]?token|auth[ _-]?token|session[ _-]?(?:id|token|key)|recovery[ _-]?code|security[ _-]?code|seed[ _-]?phrase|private[ _-]?key|signing[ _-]?key|api[ _-]?(?:key|키)|apikey|token|authorization|bearer|signature|비밀\s*번호|비번|패스워드|암호|인증\s*(?:번호|코드)|보안\s*코드|계좌\s*번호|주민(?:등록)?\s*번호|카드\s*번호|토큰|비밀\s*키|パスワード|暗証番号|カード番号|認証コード|トークン|秘密鍵|密码|密碼|口令|令牌|密钥|秘钥|金鑰|验证码|驗證碼";
const SHORT_KEYS: &str = r"pwd|pin|otp|cvc|cvv|sid|sig";
/// Between a field name and its value: `:`/`=` with optional quotes around the name, or
/// "is"/"was".
const SEPARATOR: &str = r#"(?P<q>["']?)(?P<s>\s*[:=：]\s*|\s+(?:is|was)\s+)"#;
const SCHEME: &str = r"(?P<b>(?:bearer|basic|token|digest|bot)\s+)?";
const VALUE: &str = r#"(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s"'&,;]+)"#;

enum With {
    Text(&'static str),
    /// A field name, a space and a value: masked only when the value looks like one (at least
    /// four characters with a digit or a symbol), so "token count" stays.
    LooseValue,
}

fn rules() -> &'static [(Regex, With)] {
    static RULES: OnceLock<Vec<(Regex, With)>> = OnceLock::new();
    RULES.get_or_init(|| {
        let rule = |pattern: &str, with: With| {
            let regex = RegexBuilder::new(pattern).case_insensitive(true).build();
            (regex.expect("pattern is valid"), with)
        };
        let field = |boundary: &str, keys: &str| {
            format!(
                r"(?P<p>{boundary})(?P<k>(?:{keys})(?:[_.-][A-Za-z0-9]+)*){SEPARATOR}{SCHEME}{VALUE}"
            )
        };
        let loose = |boundary: &str, keys: &str| {
            format!(
                r"(?P<p>{boundary})(?P<k>{keys})(?P<s>\s+|[은는]\s*|は\s*|是\s*){SCHEME}(?P<v>[^\s'&,;]+)"
            )
        };
        const FIELD: &str = "${p}${k}${q}${s}${b}[SECRET]";
        vec![
            rule(
                r"-----BEGIN [^-]*PRIVATE KEY[^-]*-----(?s:.*?)(-----END [^-]*-----|$)",
                With::Text("[SECRET]"),
            ),
            rule(r"\beyJ[\w-]+\.[\w-]+(\.[\w-]*)?", With::Text("[SECRET]")),
            rule(
                r"(set-cookie|cookie)\s*[:=]\s*[^\r\n]+",
                With::Text("$1: [SECRET]"),
            ),
            rule(
                r"(seed[ _-]?phrase|recovery[ _-]?phrase|mnemonic)(\s+(?:is|was)\s+|\s*[:=：]\s*)[^\r\n]+",
                With::Text("$1 [SECRET]"),
            ),
            rule(&field("", LONG_KEYS), With::Text(FIELD)),
            rule(&field("^|[^A-Za-z0-9]", SHORT_KEYS), With::Text(FIELD)),
            rule(&loose("", LONG_KEYS), With::LooseValue),
            rule(&loose("^|[^A-Za-z0-9]", SHORT_KEYS), With::LooseValue),
            // Standalone HTTP Basic <base64> credentials (must look like base64: padding '=',
            // digits/'+/', or internal uppercase after char 0 so plain "Basic settings" stays).
            // Padding ends the value, so no word boundary is required after it.
            (
                Regex::new(
                    r"\b(Basic)\s+(?:[A-Za-z0-9+/]{2,}={1,2}|(?:[A-Za-z0-9+/]*[0-9+/][A-Za-z0-9+/]{3,}|[A-Za-z][A-Za-z0-9+/]*[A-Z][A-Za-z0-9+/]{2,})\b)",
                )
                .expect("pattern is valid"),
                With::Text("$1 [SECRET]"),
            ),
            // Webhook addresses carry their secret in the path.
            rule(
                r"(hooks\.slack\.com/(?:services|workflows)/|discord(?:app)?\.com/api/webhooks/)\S+",
                With::Text("$1[SECRET]"),
            ),
            // user:password@host and everything after ? or # in an address
            rule(r"(\w+://)[^\s/@]+@", With::Text("$1[SECRET]@")),
            rule(r"(\w+://[^\s?#]+)[?#]\S+", With::Text("$1?[QUERY]")),
            rule(r"[\w.+%-]+@[\w-]+(\.[\w-]+)+", With::Text("[EMAIL]")),
            rule(r"\bya29\.[A-Za-z0-9._-]{10,}", With::Text("[SECRET]")),
            rule(r"\bwhsec_[A-Za-z0-9+/=_-]{10,}", With::Text("[SECRET]")),
            rule(r"\bSG\.[\w-]{16,}\.[\w-]{16,}", With::Text("[SECRET]")),
            rule(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}", With::Text("[SECRET]")),
            rule(
                r"\b(sk|pk|rk|gh[opsur]|github_pat|glpat|xox[a-z]|xapp|hf|npm|pypi|AKIA|ASIA|AIza)[-_]?[A-Za-z0-9_-]{10,}",
                With::Text("[SECRET]"),
            ),
            rule(
                r"\b[A-Z]{2}\d{2}([ -]?[A-Z0-9]{4}){2,7}([ -]?[A-Z0-9]{1,4})?\b",
                With::Text("[NUMBER]"),
            ),
            // Phone, card, account and identity numbers, however they are grouped.
            rule(r"\+?\(?\d([\s().\-–·/]{0,3}\d){6,}", With::Text("[NUMBER]")),
            // Long random strings: keys, session ids.
            rule(
                r"\b[A-Za-z0-9_+-]*\d[A-Za-z0-9_+-]*[A-Za-z0-9_+/=-]{24,}",
                With::Text("[SECRET]"),
            ),
        ]
    })
}

fn looks_secret(value: &str) -> bool {
    let value = value.trim_end_matches(['.', '!', '?', ')', ']']);
    !value.starts_with("[SECRET")
        && value.chars().count() >= 4
        && value
            .chars()
            .any(|c| c.is_ascii_digit() || "!@#$%^*+/=_.~-:".contains(c))
}

/// Mask secrets and the kinds of personal data that have a recognizable form. Names and street
/// addresses have none; they stay.
pub fn mask(text: &str) -> String {
    let mut out = text.to_string();
    for (regex, with) in rules() {
        out = match with {
            With::Text(template) => regex.replace_all(&out, *template).into_owned(),
            With::LooseValue => regex
                .replace_all(&out, |caps: &Captures| {
                    if looks_secret(&caps["v"]) {
                        let scheme = caps.name("b").map_or("", |m| m.as_str());
                        format!("{}{}{}{scheme}[SECRET]", &caps["p"], &caps["k"], &caps["s"])
                    } else {
                        caps[0].to_string()
                    }
                })
                .into_owned(),
        };
    }
    out.chars().take(MAX_TEXT).collect()
}

pub struct TraceLog<'a> {
    state: &'a StateDir,
}

impl<'a> TraceLog<'a> {
    pub fn new(state: &'a StateDir) -> Self {
        Self { state }
    }

    /// Store `trace`, unless it comes from a password or payment screen. Returns whether it was
    /// stored.
    pub fn record(&self, mut trace: Trace) -> Result<bool> {
        let mut texts: Vec<&str> = vec![&trace.instruction, &trace.choice];
        if let Some(state) = &trace.state {
            texts.push(state);
        }
        texts.extend(trace.options.iter().map(String::as_str));
        if texts.iter().any(|t| policy::is_private_text(t)) {
            return Ok(false);
        }
        if trace.visual.is_some() && texts.iter().any(|t| mask(t) != **t) {
            trace.visual = None;
        }
        trace.at_utc = Utc::now();
        trace.instruction = mask(&trace.instruction);
        trace.state = trace.state.as_deref().map(mask);
        trace.choice = mask(&trace.choice);
        trace.reason = trace.reason.as_deref().map(mask);
        trace.options = trace.options.iter().map(|label| mask(label)).collect();
        if trace.candidates == 0 {
            trace.candidates = trace.options.len();
        }
        let mut line = serde_json::to_vec(&trace)?;
        line.push(b'\n');

        let _lock = self.state.lock()?;
        self.expire()?;
        self.state.append(FILE, &line)?;
        Ok(true)
    }

    /// Delete expired traces, or all of them. Returns how many were deleted.
    pub fn purge(&self, all: bool) -> Result<usize> {
        if !self.state.root().exists() {
            return Ok(0);
        }
        let _lock = self.state.lock()?;
        if all {
            let count = self.lines()?.len();
            let path = self.state.file(FILE)?;
            if path.exists() {
                fs::remove_file(&path)
                    .with_context(|| format!("failed to delete {}", path.display()))?;
            }
            let mut active = self.state.active()?;
            if !active.consumed.is_empty() {
                active.consumed.clear();
                self.state.save_active(&active)?;
            }
            return Ok(count);
        }
        self.expire()
    }

    fn lines(&self) -> Result<Vec<String>> {
        let path = self.state.file(FILE)?;
        if !path.exists() {
            return Ok(Vec::new());
        }
        let data = fs::read(&path)?;
        let text = String::from_utf8_lossy(&data);
        Ok(text.lines().map(str::to_string).collect())
    }

    /// Lines are in time order, so only the first one tells whether there is anything to do.
    pub(crate) fn expire(&self) -> Result<usize> {
        use std::io::BufRead;
        let path = self.state.file(FILE)?;
        let Ok(file) = fs::File::open(&path) else {
            return Ok(0);
        };
        let too_big = file.metadata()?.len() > MAX_BYTES;
        let cutoff = Utc::now() - Duration::days(TTL_DAYS);
        let fresh =
            |line: &str| serde_json::from_str::<Trace>(line).is_ok_and(|t| t.at_utc >= cutoff);
        let mut first = String::new();
        // A line that is not UTF-8 is damaged and goes the same way as an expired one.
        let read = std::io::BufReader::new(file).read_line(&mut first);
        if !too_big && read.is_ok() && (first.is_empty() || fresh(first.trim_end())) {
            return Ok(0);
        }
        let lines = self.lines()?;
        let skip = if too_big { lines.len() / 2 } else { 0 };
        let kept: Vec<&String> = lines[skip..].iter().filter(|l| fresh(l)).collect();
        let mut data = String::new();
        for line in &kept {
            data.push_str(line);
            data.push('\n');
        }
        self.state.replace(FILE, data.as_bytes())?;
        Ok(lines.len() - kept.len())
    }

    /// Stored traces that are not expired.
    pub fn read(&self) -> Result<Vec<Trace>> {
        if !self.state.root().exists() {
            return Ok(Vec::new());
        }
        let cutoff = Utc::now() - Duration::days(TTL_DAYS);
        Ok(self
            .lines()?
            .iter()
            .filter_map(|l| serde_json::from_str::<Trace>(l).ok())
            .filter(|t| t.at_utc >= cutoff)
            .collect())
    }
}
