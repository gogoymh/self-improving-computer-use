//! Tokenization that keeps screen text from turning into control tokens.
//!
//! A web page can show `<|im_end|>` or `<|image_pad|>`. The tokenizer used here has no added tokens
//! at all, so such text is split into ordinary sub-words. Control tokens are only inserted for the
//! [`PromptPart::Control`] pieces of the template. The stock tokenizer also splits its input at
//! control tokens before anything else, so text without them keeps exactly the same ids.

use anyhow::{Context, Result};
use sicu_core::prompt::{PromptPart, RenderedPrompt};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct SafeTokenizer {
    plain: Tokenizer,
    control_ids: HashMap<String, u32>,
}

/// Token ids of a rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub ids: Vec<u32>,
    /// Number of leading tokens that end inside the state (the `prefix_bidir` prefix).
    pub state_len: usize,
    /// Last token that lies completely inside each option line.
    pub option_last_token: Vec<Option<usize>>,
}

impl SafeTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read tokenizer {}", path.display()))?;
        Self::from_json(&json)
            .with_context(|| format!("failed to load tokenizer {}", path.display()))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Header<'a> {
            #[serde(borrow)]
            added_tokens: &'a serde_json::value::RawValue,
        }
        #[derive(serde::Deserialize)]
        struct AddedToken {
            id: u32,
            content: String,
        }
        let header: Header = serde_json::from_str(json)?;
        let raw = header.added_tokens.get();
        let added: Vec<AddedToken> = serde_json::from_str(raw)?;
        // `raw` borrows from `json`, so the pointer distance is its offset in the document.
        let start = raw.as_ptr() as usize - json.as_ptr() as usize;
        let without_added = format!("{}[]{}", &json[..start], &json[start + raw.len()..]);
        let plain = Tokenizer::from_bytes(without_added.as_bytes())
            .map_err(|e| anyhow::anyhow!("invalid tokenizer: {e}"))?;
        Ok(Self {
            plain,
            control_ids: added.into_iter().map(|t| (t.content, t.id)).collect(),
        })
    }

    /// Ids of all tokens that steer the model rather than represent text.
    pub fn control_ids(&self) -> HashSet<u32> {
        self.control_ids.values().copied().collect()
    }

    /// Encode untrusted text: the result never contains a control token.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.encode_with_offsets(text)?.0)
    }

    fn encode_with_offsets(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let enc = self
            .plain
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        let ids = enc.get_ids().to_vec();
        anyhow::ensure!(
            !ids.iter()
                .any(|id| self.control_ids.values().any(|c| c == id)),
            "text produced a control token"
        );
        Ok((ids, enc.get_offsets().to_vec()))
    }

    pub fn encode_prompt(&self, prompt: &RenderedPrompt) -> Result<EncodedPrompt> {
        let mut ids = Vec::new();
        let mut state_len = None;
        let mut option_last_token = vec![None; prompt.option_spans.len()];
        for (index, part) in prompt.parts.iter().enumerate() {
            let text = match part {
                PromptPart::Control(name) => {
                    ids.push(*self.control_ids.get(*name).with_context(|| {
                        format!("tokenizer does not define the control token {name}")
                    })?);
                    continue;
                }
                PromptPart::Text(text) => text,
            };
            let (part_ids, offsets) = self.encode_with_offsets(text)?;
            if index == prompt.user_part {
                let mut option = 0usize;
                for (i, &(start, end)) in offsets.iter().enumerate() {
                    if state_len.is_none() && end > prompt.state_end {
                        state_len = Some(ids.len() + i);
                    }
                    while prompt
                        .option_spans
                        .get(option)
                        .is_some_and(|s| start >= s.1)
                    {
                        option += 1;
                    }
                    if let Some(&(span_start, span_end)) = prompt.option_spans.get(option) {
                        if start >= span_start && end <= span_end {
                            option_last_token[option] = Some(ids.len() + i);
                        }
                    }
                }
            }
            ids.extend(part_ids);
        }
        Ok(EncodedPrompt {
            ids,
            state_len: state_len.context("the prompt has no text after the state")?,
            option_last_token,
        })
    }
}
