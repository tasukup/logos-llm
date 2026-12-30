//! Full-scratch Byte-Level BPE Tokenizer compatible with Qwen2 / DeepSeek-R1-Distill-Qwen
//! `tokenizer.json` (zero external dependencies).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json::{self, JsonValue};

/// Supported chat prompt templates detected from the tokenizer vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    DeepSeekR1,
    QwenChatML,
}

impl ChatFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ChatFormat::DeepSeekR1 => "deepseek_r1",
            ChatFormat::QwenChatML => "qwen_chatml",
        }
    }
}

/// Full-scratch Byte-Level BPE tokenizer loaded from Hugging Face `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Token string -> token ID (includes base vocab and added tokens).
    token_to_id: HashMap<String, u32>,
    /// Token ID -> token string.
    id_to_token: HashMap<u32, String>,
    /// Added/special token strings sorted by descending byte length for greedy matching.
    added_tokens: Vec<(String, u32)>,
    /// BPE merge rules: `(left_id, right_id) -> (rank, merged_id)`.
    merges: HashMap<(u32, u32), (usize, u32)>,
    /// Byte -> GPT-2 printable Unicode char.
    byte_to_char: [char; 256],
    /// GPT-2 printable Unicode char -> byte.
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    /// Loads a tokenizer from a Hugging Face `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let text = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read tokenizer '{}': {e}", path.as_ref().display()))?;
        Self::from_json_str(&text)
    }

    /// Parses a tokenizer from a `tokenizer.json` string.
    pub fn from_json_str(input: &str) -> Result<Self, String> {
        let root = json::parse(input)?;
        let model = root
            .get("model")
            .ok_or_else(|| "tokenizer.json missing 'model'".to_string())?;

        let vocab_obj = model
            .get("vocab")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "tokenizer.json missing 'model.vocab'".to_string())?;

        let mut token_to_id = HashMap::with_capacity(vocab_obj.len() + 64);
        let mut id_to_token = HashMap::with_capacity(vocab_obj.len() + 64);

        for (tok, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("invalid vocab id for token '{tok}'"))?;
            token_to_id.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        let mut added_tokens = Vec::new();
        if let Some(added_arr) = root.get("added_tokens").and_then(JsonValue::as_array) {
            for item in added_arr {
                let Some(content) = item.get("content").and_then(JsonValue::as_str) else {
                    continue;
                };
                let Some(id) = item
                    .get("id")
                    .and_then(JsonValue::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    continue;
                };
                token_to_id.insert(content.to_string(), id);
                id_to_token.insert(id, content.to_string());
                added_tokens.push((content.to_string(), id));
            }
        }
        // Sort added tokens longest-first for greedy matching.
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let merges_arr = model
            .get("merges")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "tokenizer.json missing 'model.merges'".to_string())?;

        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right) = if let Some(s) = entry.as_str() {
                let Some((l, r)) = s.split_once(' ') else {
                    continue;
                };
                (l, r)
            } else if let Some(pair) = entry.as_array() {
                if pair.len() != 2 {
                    continue;
                }
                let (Some(l), Some(r)) = (pair[0].as_str(), pair[1].as_str()) else {
                    continue;
                };
                (l, r)
            } else {
                continue;
            };

            let (Some(&left_id), Some(&right_id)) = (token_to_id.get(left), token_to_id.get(right))
            else {
                continue;
            };
            let merged_str = format!("{left}{right}");
            if let Some(&merged_id) = token_to_id.get(&merged_str) {
                merges.insert((left_id, right_id), (rank, merged_id));
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        Ok(Self {
            token_to_id,
            id_to_token,
            added_tokens,
            merges,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Automatically detects whether this tokenizer belongs to DeepSeek-R1 or Qwen2.5 ChatML.
    pub fn detect_chat_format(&self) -> ChatFormat {
        if self.token_to_id.contains_key("<｜User｜>") {
            ChatFormat::DeepSeekR1
        } else {
            ChatFormat::QwenChatML
        }
    }

    /// Formats a prompt using the automatically detected chat template.
    pub fn format_chat_prompt(&self, system: Option<&str>, user: &str) -> String {
        match self.detect_chat_format() {
            ChatFormat::DeepSeekR1 => Self::format_deepseek_r1_prompt(system, user),
            ChatFormat::QwenChatML => Self::format_qwen_chatml_prompt(system, user),
        }
    }

    /// Formats a DeepSeek-R1-Distill-Qwen prompt with optional system prompt.
    pub fn format_deepseek_r1_prompt(system: Option<&str>, user: &str) -> String {
        let sys = system.unwrap_or("");
        format!("<｜begin▁of▁sentence｜>{sys}<｜User｜>{user}<｜Assistant｜><think>\n")
    }

    /// Formats a Qwen2.5-Instruct ChatML prompt with optional system prompt.
    pub fn format_qwen_chatml_prompt(system: Option<&str>, user: &str) -> String {
        let sys = system.filter(|s| !s.is_empty()).unwrap_or(
            "あなたは日本で生まれた「kurosawa」という名前のローカルLLMです（Rustフルスクラッチのlogos-llmエンジン上、Mac M4とIntel Macで動作しています）。オフライン環境で動作しているため、Web検索や最新情報の取得はできません。常に自然な日本語で、自分のことをkurosawaとして誠実かつ簡潔に答えてください。",
        );
        format!(
            "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        )
    }

    /// Encodes text into token IDs, honoring added/special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut cursor = 0;

        while cursor < text.len() {
            let rest = &text[cursor..];
            // Check for any added token at current position (longest match first).
            if let Some((tok_str, tok_id)) = self
                .added_tokens
                .iter()
                .find(|(s, _)| !s.is_empty() && rest.starts_with(s.as_str()))
            {
                ids.push(*tok_id);
                cursor += tok_str.len();
                continue;
            }

            // Advance until the next added token or end of string.
            let next_special = self.find_next_added_token(rest).unwrap_or(rest.len());
            let segment = &rest[..next_special];
            for piece in pre_tokenize_qwen2(segment) {
                self.encode_bpe_piece(piece, &mut ids);
            }
            cursor += next_special;
        }

        ids
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();

        for &id in ids {
            let Some(tok) = self.id_to_token.get(&id) else {
                continue;
            };
            if self.is_added_token(id) {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                out.push_str(tok);
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        pending_bytes.push(b);
                    } else {
                        if !pending_bytes.is_empty() {
                            out.push_str(&String::from_utf8_lossy(&pending_bytes));
                            pending_bytes.clear();
                        }
                        out.push(ch);
                    }
                }
            }
        }

        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        out
    }

    /// Creates a stateful UTF-8 streaming decoder for clean token-by-token Japanese/Unicode output.
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            pending: Vec::new(),
        }
    }

    fn is_added_token(&self, id: u32) -> bool {
        self.added_tokens.iter().any(|(_, tid)| *tid == id)
    }

    fn find_next_added_token(&self, s: &str) -> Option<usize> {
        let mut earliest: Option<usize> = None;
        for (tok, _) in &self.added_tokens {
            if tok.is_empty() {
                continue;
            }
            if let Some(idx) = s.find(tok.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(idx),
                    None => idx,
                });
            }
        }
        earliest
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Convert UTF-8 bytes to GPT-2 byte-level single-char tokens.
        let mut tokens: Vec<u32> = Vec::with_capacity(piece.len());
        let mut buf = [0u8; 4];
        for &b in piece.as_bytes() {
            let ch = self.byte_to_char[b as usize];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                tokens.push(id);
            }
        }

        if tokens.len() <= 1 {
            out.extend_from_slice(&tokens);
            return;
        }

        // Iteratively apply the lowest-rank (highest-priority) merge pair.
        loop {
            let mut best: Option<(usize, usize, u32)> = None; // (pos, rank, merged_id)
            for i in 0..tokens.len() - 1 {
                if let Some(&(rank, merged_id)) = self.merges.get(&(tokens[i], tokens[i + 1])) {
                    if best.is_none_or(|(_, best_rank, _)| rank < best_rank) {
                        best = Some((i, rank, merged_id));
                    }
                }
            }
            let Some((pos, _, merged_id)) = best else {
                break;
            };
            tokens[pos] = merged_id;
            tokens.remove(pos + 1);
            if tokens.len() <= 1 {
                break;
            }
        }

        out.extend_from_slice(&tokens);
    }
}

/// Builds the standard GPT-2 / Qwen2 byte <-> Unicode character bijection.
fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 256u32;

    for b in 0u16..=255 {
        let byte = b as u8;
        let is_direct =
            (b'!'..=b'~').contains(&byte) || (0xA1..=0xAC).contains(&byte) || byte >= 0xAE;
        let ch = if is_direct {
            char::from(byte)
        } else {
            let c = char::from_u32(next_extra).unwrap();
            next_extra += 1;
            c
        };
        byte_to_char[byte as usize] = ch;
        char_to_byte.insert(ch, byte);
    }

    (byte_to_char, char_to_byte)
}

/// Zero-dependency pre-tokenizer approximating the Qwen2 regex splitter:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pre_tokenize_qwen2(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // 1. English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = match_contraction(&text[i..]) {
            pieces.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 2. Single digit \p{N}
        if ch.is_numeric() {
            pieces.push(&text[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // 3. Optional non-(CR/LF/letter/number) followed by letters \p{L}+
        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        if ch != '\r' && ch != '\n' && i + ch_len < len {
            let next_ch = text[i + ch_len..].chars().next().unwrap();
            if next_ch.is_alphabetic() {
                let start = i;
                i += ch_len + next_ch.len_utf8();
                while i < len {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                pieces.push(&text[start..i]);
                continue;
            }
        }

        // 4. Optional single space + non-(ws/letter/number)+ + trailing CR/LF*
        let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        if is_punct(ch)
            || (ch == ' ' && i + 1 < len && is_punct(text[i + 1..].chars().next().unwrap()))
        {
            let start = i;
            if ch == ' ' {
                i += 1;
            }
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if is_punct(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < len && matches!(bytes[i], b'\r' | b'\n') {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5. Whitespace (grouping newlines or runs of spaces)
        if ch.is_whitespace() {
            let start = i;
            let mut end = i;
            let mut last_nl_end = None;
            while end < len {
                let c = text[end..].chars().next().unwrap();
                if !c.is_whitespace() {
                    break;
                }
                end += c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(end);
                }
            }
            if let Some(nl_end) = last_nl_end {
                pieces.push(&text[start..nl_end]);
                i = nl_end;
            } else if end < len && end - start > 1 {
                // Leave the last space for the next token (`\s+(?!\S)`)
                let last_ws_len = text[start..end].chars().next_back().unwrap().len_utf8();
                pieces.push(&text[start..end - last_ws_len]);
                i = end - last_ws_len;
            } else {
                pieces.push(&text[start..end]);
                i = end;
            }
            continue;
        }

        // Fallback: single char
        pieces.push(&text[i..i + ch_len]);
        i += ch_len;
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let rest = &s[1..];
    for suffix in ["re", "ve", "ll", "s", "t", "m", "d"] {
        if rest.len() >= suffix.len() && rest[..suffix.len()].eq_ignore_ascii_case(suffix) {
            return Some(1 + suffix.len());
        }
    }
    None
}

/// Stateful streaming UTF-8 decoder that buffers incomplete multi-byte sequences
/// (e.g., 3-byte Japanese characters split across BPE tokens) until valid UTF-8 is formed.
pub struct StreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    /// Pushes one token ID and returns any newly completed valid UTF-8 text.
    pub fn push(&mut self, id: u32) -> String {
        let Some(tok) = self.tokenizer.id_to_token.get(&id) else {
            return String::new();
        };
        let mut out = String::new();
        if self.tokenizer.is_added_token(id) {
            if !self.pending.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending));
                self.pending.clear();
            }
            out.push_str(tok);
            return out;
        }

        for ch in tok.chars() {
            if let Some(&b) = self.tokenizer.char_to_byte.get(&ch) {
                self.pending.push(b);
            } else {
                if !self.pending.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&self.pending));
                    self.pending.clear();
                }
                out.push(ch);
            }
        }

        // Flush longest valid UTF-8 prefix from `self.pending`.
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                out.push_str(s);
                self.pending.clear();
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                    self.pending.drain(..valid_up_to);
                }
                // If the error is definitely invalid (not just incomplete), flush replacement char.
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..err_len);
                }
            }
        }

        out
    }

    /// Flushes any remaining buffered bytes at the end of generation.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_bpe_roundtrip() {
        let json = r#"{
            "added_tokens": [
                {"id": 10, "content": "<think>", "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "i": 1, "hi": 2, "Ġ": 3, "!": 4
                },
                "merges": ["h i"]
            }
        }"#;
        let tok = Tokenizer::from_json_str(json).unwrap();
        let ids = tok.encode("<think>hi !");
        assert_eq!(ids, vec![10, 2, 3, 4]);
        assert_eq!(tok.decode(&ids), "<think>hi !");
    }
}
