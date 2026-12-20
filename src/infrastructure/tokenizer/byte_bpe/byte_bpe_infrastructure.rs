//! The byte-level BPE tokenizer of the Qwen family, built from the vocabulary stored in the GGUF.
//!
//! Text is cut by the pre-tokenizer pattern, mapped to the byte alphabet of GPT-2, and each
//! piece is merged by rank; a piece that is a whole vocabulary entry is taken as is
//! (`ignore_merges`). Qwen4 has no normalizer: unlike Qwen 3.5, its text is not put in NFC. Control and user-defined tokens are found in
//! the text only when the caller asks for it: message text never becomes a control token.

use std::collections::HashMap;

use fancy_regex::Regex;

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::infrastructure::tokenizer_infrastructure_interface::TokenizerInfrastructureInterface;
use crate::infrastructure::tokenizer::tokenizer_error_code::{TOKENIZER_INVALID_PATTERN, TOKENIZER_SPLIT, TOKENIZER_VOCABULARY};

/// The pre-tokenizer pattern of Qwen 3.5 and Qwen4 (`qwen35` and `qwen4` in llama.cpp).
const QWEN_SPLIT: &str =
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GGUF token types.
const TYPE_CONTROL: u64 = 3;
const TYPE_USER_DEFINED: u64 = 4;

pub struct ByteBpeInfrastructure {
    /// Byte-alphabet string of each token, to its id.
    ids: HashMap<String, u32>,
    /// The bytes each token stands for.
    bytes: Vec<Vec<u8>>,
    /// Control tokens, which text output leaves out.
    control: Vec<bool>,
    /// The token of each byte.
    byte_token: [u32; 256],
    /// (left, right) to (rank, merged token).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The strings of the control and user-defined tokens, longest first.
    specials: Vec<(String, u32)>,
    split: Regex,
    byte_char: [char; 256],
    eos: u32,
}

impl ByteBpeInfrastructure {
    /// GPT-2's map of the 256 bytes to printable characters.
    fn byte_chars() -> Result<[char; 256], AppError> {
        let mut map = ['\0'; 256];
        let mut extra = 0;
        for b in 0..256u32 {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            let code = if printable {
                b
            } else {
                extra += 1;
                255 + extra
            };
            map[b as usize] = char::from_u32(code).or_fail(TOKENIZER_VOCABULARY, || String::from("valid code point"))?;
        }
        Ok(map)
    }

    pub fn new(model: &str, pre: &str, tokens: &[String], types: &[u64], merges_in: &[String], eos: u32) -> Result<Self, AppError> {
        if model != "gpt2" {
            return Err(AppError::new(TOKENIZER_VOCABULARY, format!("unsupported tokenizer model {model}")));
        }
        if pre != "qwen4" {
            return Err(AppError::new(TOKENIZER_VOCABULARY, format!("unsupported pre-tokenizer {pre}")));
        }
        if types.len() != tokens.len() {
            return Err(AppError::new(TOKENIZER_VOCABULARY, "one type per token"));
        }

        let byte_char = Self::byte_chars()?;
        let mut char_byte = HashMap::new();
        for (b, &c) in byte_char.iter().enumerate() {
            char_byte.insert(c, b as u8);
        }

        let mut ids = HashMap::with_capacity(tokens.len());
        let mut bytes = Vec::with_capacity(tokens.len());
        let mut control = Vec::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (id, (text, &ty)) in tokens.iter().zip(types).enumerate() {
            let id = id as u32;
            ids.insert(text.to_owned(), id);
            let special = ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED;
            let mapped: Option<Vec<u8>> = text.chars().map(|c| char_byte.get(&c).copied()).collect();
            bytes.push(match mapped {
                Some(b) if !special => b,
                _ => text.as_bytes().to_vec(),
            });
            control.push(ty == TYPE_CONTROL);
            if special {
                specials.push((text.to_owned(), id));
            }
        }
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        let mut byte_token = [0u32; 256];
        for (b, c) in byte_char.iter().enumerate() {
            byte_token[b] = *ids.get(&c.to_string()).or_fail(TOKENIZER_VOCABULARY, || format!("no token for byte {b}"))?;
        }

        let mut merges = HashMap::new();
        for (rank, merge) in merges_in.iter().enumerate() {
            let (left, right) = merge.split_once(' ').or_fail(TOKENIZER_VOCABULARY, || format!("merge {merge:?}"))?;
            let joined = format!("{left}{right}");
            if let (Some(&l), Some(&r), Some(&m)) = (ids.get(left), ids.get(right), ids.get(&joined)) {
                merges.entry((l, r)).or_insert((rank as u32, m));
            }
        }

        Ok(Self {
            ids,
            bytes,
            control,
            byte_token,
            merges,
            specials,
            split: Regex::new(QWEN_SPLIT).or_fail(TOKENIZER_INVALID_PATTERN, || String::from("invalid tokenizer expression"))?,
            byte_char,
            eos,
        })
    }

    fn is_control(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    /// The tokens of `text`. With `special`, the strings of control and user-defined
    /// tokens in the text become those tokens.
    fn encode_text(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError> {
        let mut out = Vec::new();
        if !special {
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        }
        let mut rest = text;
        'scan: while !rest.is_empty() {
            for (start, _) in rest.char_indices() {
                let tail = &rest[start..];
                if !tail.starts_with('<') && !tail.starts_with('[') {
                    continue;
                }
                if let Some((s, id)) = self.specials.iter().find(|(s, _)| tail.starts_with(s.as_str())) {
                    self.encode_plain(&rest[..start], &mut out)?;
                    out.push(*id);
                    rest = &tail[s.len()..];
                    continue 'scan;
                }
            }
            self.encode_plain(rest, &mut out)?;
            break;
        }
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<(), AppError> {
        if text.is_empty() {
            return Ok(());
        }
        for piece in self.split.find_iter(text) {
            self.encode_piece(piece.or_fail(TOKENIZER_SPLIT, || String::from("cannot split input"))?.as_str(), out);
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped: String = piece.bytes().map(|b| self.byte_char[b as usize]).collect();
        if let Some(&id) = self.ids.get(&mapped) {
            out.push(id);
            return;
        }
        let mut symbols: Vec<u32> = piece.bytes().map(|b| self.byte_token[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(symbols[i], symbols[i + 1]))
                    && best.is_none_or(|(r, _, _)| rank < r)
                {
                    best = Some((rank, i, merged));
                }
            }
            let Some((_, i, merged)) = best else { break };
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        out.extend(symbols);
    }

    /// The bytes of `ids`; control tokens only with `control`.
    fn decode_ids(&self, ids: &[u32], control: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if control || !self.is_control(id) {
                out.extend_from_slice(&self.bytes[id as usize]);
            }
        }
        out
    }
}

impl TokenizerInfrastructureInterface for ByteBpeInfrastructure {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, AppError> {
        self.encode_text(text, special)
    }

    fn decode(&self, ids: &[u32], control: bool) -> Vec<u8> {
        self.decode_ids(ids, control)
    }

    fn token_id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    fn eos(&self) -> u32 {
        self.eos
    }
}
