use crate::bigint::Int;
use crate::encoding::EncodingMode;
use crate::error::{IogiiError, Location};
use crate::escape::is_raw_byte_str_literal;
use crate::types::BaseType;

pub const ALL_SYMBOLS: &[u8] = b"@!?`~#%^&*-_=+[]|;<>.,()'\"{}$/\\:";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenType {
    Comment,
    Int,
    Char,
    Str,
    Space,
    Newline,
    Id,
    Commas,
    Sym,
    Data,
    VirtualDuped0,
    VirtualDuped1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMode {
    RawMode,
    RawLineMode,
    AutoParseMode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataLiteral {
    Scalar(Int),
    List(Vec<DataLiteral>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataPayload {
    pub value: DataLiteral,
    pub base_type: BaseType,
    pub rank: usize,
}

pub type TokenId = usize;

#[derive(Clone, Debug)]
pub struct TokenData {
    pub text: String,
    pub raw_bytes: Vec<u8>,
    pub codes: Vec<u32>,
    pub raw_byte_str: bool,
    /// True when the token has Ruby `ASCII-8BIT` encoding (`"..."b` literal or invalid UTF-8 fallback).
    pub is_binary: bool,
    /// True when `codes` stores raw 0..=255 bytes rather than Unicode scalar values (`is_binary` or ISO-8859-1 mode).
    pub is_byte_coded: bool,
    pub ty: TokenType,
    pub char_no: Option<usize>,
    pub line_no: Option<usize>,
    pub surrounded_by_whitespace: bool,
    pub sets_var: Option<String>,
    pub data_payload: Option<DataPayload>,
    pub matching_bracket: Option<TokenId>,
    /// For dup/peek/mdup/mpeek tokens: list of virtual token IDs inserted.
    pub duped_virtual_tokens: Option<Vec<TokenId>>,
    /// For VirtualDuped0/1 tokens: AST node index of the dup/peek/mdup/mpeek node.
    pub duped_ast_node: Option<usize>,
    pub implicit_used: bool,
}

impl TokenData {
    pub fn new(text: String, ty: TokenType, char_no: Option<usize>, line_no: Option<usize>) -> Self {
        let raw_bytes = text.as_bytes().to_vec();
        let codes = text.chars().map(|c| c as u32).collect();
        Self {
            text,
            raw_bytes,
            codes,
            raw_byte_str: false,
            is_binary: false,
            is_byte_coded: false,
            ty,
            char_no,
            line_no,
            surrounded_by_whitespace: false,
            sets_var: None,
            data_payload: None,
            matching_bracket: None,
            duped_virtual_tokens: None,
            duped_ast_node: None,
            implicit_used: false,
        }
    }

    pub fn location(&self) -> Location {
        Location {
            line_no: self.line_no,
            char_no: self.char_no,
            token_str: self.text.clone(),
            token_bytes: self.raw_bytes.clone(),
        }
    }

    pub fn split(&self) -> Vec<TokenData> {
        let mut base_end = self.codes.len();
        while base_end > 0 && self.codes[base_end - 1] == b',' as u32 {
            base_end -= 1;
        }
        let trailing_comma_count = self.codes.len() - base_end;
        let base = &self.codes[..base_end];
        let mut c = self.char_no;
        let mut results: Vec<TokenData> = Vec::new();
        let mut i = 0;
        while i < base.len() {
            let ch = base[i];
            if (b'1' as u32..=b'9' as u32).contains(&ch) {
                let start = i;
                while i < base.len() && (b'0' as u32..=b'9' as u32).contains(&base[i]) {
                    i += 1;
                }
                let s: String = base[start..i].iter().map(|&u| u as u8 as char).collect();
                let len = i - start;
                results.push(TokenData::new(s, TokenType::Int, c, self.line_no));
                if let Some(col) = &mut c {
                    *col += len;
                }
            } else {
                let ty = if (b'0' as u32..=b'9' as u32).contains(&ch) {
                    TokenType::Int
                } else {
                    TokenType::Id
                };
                let (s, raw_bytes, is_byte_coded) = if self.is_byte_coded {
                    let b = ch as u8;
                    let slice = [b];
                    (
                        String::from_utf8_lossy(&slice).into_owned(),
                        vec![b],
                        true,
                    )
                } else {
                    let s = char::from_u32(ch)
                        .map(|chr| chr.to_string())
                        .unwrap_or_else(|| "\u{FFFD}".to_string());
                    let raw = s.as_bytes().to_vec();
                    (s, raw, false)
                };
                let mut td = TokenData::new(s, ty, c, self.line_no);
                td.raw_bytes = raw_bytes;
                td.is_binary = self.is_binary;
                td.is_byte_coded = is_byte_coded;
                td.codes = vec![ch];
                results.push(td);
                if let Some(col) = &mut c {
                    *col += 1;
                }
                i += 1;
            }
        }
        if trailing_comma_count > 0 {
            let trailing_commas = ",".repeat(trailing_comma_count);
            if let Some(last) = results.last_mut()
                && last
                    .codes
                    .iter()
                    .any(|&u| u <= 127 && (u as u8).is_ascii_alphabetic())
            {
                last.text.push_str(&trailing_commas);
                last.raw_bytes
                    .extend(std::iter::repeat_n(b',', trailing_comma_count));
                last.codes
                    .extend(std::iter::repeat_n(b',' as u32, trailing_comma_count));
            } else {
                results.push(TokenData::new(
                    trailing_commas,
                    TokenType::Commas,
                    c,
                    self.line_no,
                ));
            }
        }
        results
    }
}

#[derive(Default, Debug)]
pub struct TokenArena {
    pub tokens: Vec<TokenData>,
}

impl TokenArena {
    pub fn alloc(&mut self, data: TokenData) -> TokenId {
        let id = self.tokens.len();
        self.tokens.push(data);
        id
    }

    #[inline]
    pub fn get(&self, id: TokenId) -> &TokenData {
        &self.tokens[id]
    }

    #[inline]
    pub fn get_mut(&mut self, id: TokenId) -> &mut TokenData {
        &mut self.tokens[id]
    }
}

fn is_symbol(b: u8) -> bool {
    ALL_SYMBOLS.contains(&b)
}

fn is_ruby_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn is_id_start(b: u8) -> bool {
    !is_symbol(b) && !matches!(b, b' ' | b'\t' | b'\n' | b'\r') && !b.is_ascii_digit()
}

fn is_id_cont(b: u8) -> bool {
    !is_symbol(b) && !matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Match one token from the start of `code`. Returns `(TokenType, byte_len)`.
fn match_next_token(code: &[u8]) -> (TokenType, usize) {
    let b0 = code[0];

    // 1. :comment => /# .*|#\n/
    if b0 == b'#' {
        if code.len() >= 2 && code[1] == b' ' {
            let mut i = 2;
            while i < code.len() && code[i] != b'\n' {
                i += 1;
            }
            return (TokenType::Comment, i);
        }
        if code.len() >= 2 && code[1] == b'\n' {
            return (TokenType::Comment, 2);
        }
    }

    // 2. :int => /0|[0-9]+/
    if b0 == b'0' {
        return (TokenType::Int, 1);
    }
    if b0.is_ascii_digit() {
        let mut i = 1;
        while i < code.len() && code[i].is_ascii_digit() {
            i += 1;
        }
        return (TokenType::Int, i);
    }

    // 3. :char => /'(\\n|\\0|\\x[0-9a-fA-F][0-9a-fA-F]|[\0-\x7F])?/m
    if b0 == b'\'' {
        if code.len() >= 2 {
            if code[1] == b'\\' && code.len() >= 3 {
                if code[2] == b'n' || code[2] == b'0' {
                    return (TokenType::Char, 3);
                }
                if code[2] == b'x'
                    && code.len() >= 5
                    && code[3].is_ascii_hexdigit()
                    && code[4].is_ascii_hexdigit()
                {
                    return (TokenType::Char, 5);
                }
            }
            if code[1] <= 0x7F {
                return (TokenType::Char, 2);
            }
        }
        return (TokenType::Char, 1);
    }

    // 4. :str => /"(\\.|[^"])*("b?)?/m
    if b0 == b'"' {
        let mut i = 1;
        while i < code.len() && code[i] != b'"' {
            if code[i] == b'\\' && i + 1 < code.len() {
                i += 2;
            } else {
                i += 1;
            }
        }
        if i < code.len() && code[i] == b'"' {
            i += 1;
            if i < code.len() && code[i] == b'b' {
                i += 1;
            }
        }
        return (TokenType::Str, i);
    }

    // 5. :space => /[ \t]/
    if b0 == b' ' || b0 == b'\t' {
        return (TokenType::Space, 1);
    }

    // 6. :newline => /\r\n|\r|\n/
    if b0 == b'\r' {
        if code.len() >= 2 && code[1] == b'\n' {
            return (TokenType::Newline, 2);
        }
        return (TokenType::Newline, 1);
    }
    if b0 == b'\n' {
        return (TokenType::Newline, 1);
    }

    // 7. :id => /[^AllSymbols \t\n\r0-9][^AllSymbols \t\n\r]*,*/
    if is_id_start(b0) {
        let mut i = 1;
        while i < code.len() && is_id_cont(code[i]) {
            i += 1;
        }
        while i < code.len() && code[i] == b',' {
            i += 1;
        }
        return (TokenType::Id, i);
    }

    // 8. :commas => /,+$/
    if b0 == b',' {
        let mut i = 1;
        while i < code.len() && code[i] == b',' {
            i += 1;
        }
        return (TokenType::Commas, i);
    }

    // 9. :sym => /.,*/
    let mut i = 1;
    while i < code.len() && code[i] == b',' {
        i += 1;
    }
    (TokenType::Sym, i)
}

fn next_char_byte_len(rest: &[u8], encoding: EncodingMode) -> usize {
    if rest.is_empty() {
        return 0;
    }
    match encoding {
        EncodingMode::Bytes => 1,
        EncodingMode::Utf8 => match std::str::from_utf8(rest) {
            Ok(s) => s.chars().next().map_or(1, |c| c.len_utf8()),
            Err(e) => {
                if e.valid_up_to() > 0 {
                    let valid = std::str::from_utf8(&rest[..e.valid_up_to()]).unwrap();
                    valid.chars().next().map_or(1, |c| c.len_utf8())
                } else {
                    1
                }
            }
        },
    }
}

fn count_newlines_and_rindex(codes: &[u32]) -> (usize, Option<usize>) {
    let mut count = 0;
    let mut last_idx = None;
    let mut i = 0;
    while i < codes.len() {
        if codes[i] == '\r' as u32 {
            count += 1;
            if i + 1 < codes.len() && codes[i + 1] == '\n' as u32 {
                last_idx = Some(i + 1);
                i += 2;
            } else {
                last_idx = Some(i);
                i += 1;
            }
        } else if codes[i] == '\n' as u32 {
            count += 1;
            last_idx = Some(i);
            i += 1;
        } else {
            i += 1;
        }
    }
    (count, last_idx)
}

pub fn lex(
    source: &[u8],
    encoding: EncodingMode,
) -> Result<(TokenArena, Vec<TokenId>, InputMode), IogiiError> {
    let mut arena = TokenArena::default();
    let mut tokens: Vec<TokenId> = Vec::new();
    let mut line_no: usize = 1;
    let mut char_no: usize = 1;
    let mut prev_last_byte: Option<u8> = None;
    let mut pos: usize = 0;

    while pos < source.len() {
        let (ty, mut len) = match_next_token(&source[pos..]);
        if ty == TokenType::Char && len == 1 && pos + 1 < source.len() {
            // UTF-8 (or byte) char after '
            len += next_char_byte_len(&source[pos + 1..], encoding);
        }

        let slice = &source[pos..pos + len];
        let next_byte = source.get(pos + len).copied();
        pos += len;

        let is_raw_byte_str = ty == TokenType::Str && is_raw_byte_str_literal(slice);

        let (text, codes, is_binary, is_byte_coded): (String, Vec<u32>, bool, bool) =
            if is_raw_byte_str {
                let codes: Vec<u32> = slice.iter().map(|&b| b as u32).collect();
                let text = String::from_utf8_lossy(slice).into_owned();
                (text, codes, true, true)
            } else if encoding == EncodingMode::Bytes {
                let codes: Vec<u32> = slice.iter().map(|&b| b as u32).collect();
                let text = String::from_utf8_lossy(slice).into_owned();
                (text, codes, false, true)
            } else {
                match std::str::from_utf8(slice) {
                    Ok(s) => (
                        s.to_string(),
                        s.chars().map(|c| c as u32).collect(),
                        false,
                        false,
                    ),
                    Err(_) => {
                        if matches!(ty, TokenType::Str | TokenType::Char | TokenType::Comment) {
                            let codes: Vec<u32> = slice.iter().map(|&b| b as u32).collect();
                            let text = String::from_utf8_lossy(slice).into_owned();
                            (text, codes, true, true)
                        } else {
                            let loc = tokens.last().map(|&id| arena.get(id).location());
                            return Err(IogiiError::new(
                                "invalid byte sequence in UTF-8 after token",
                                loc,
                            ));
                        }
                    }
                }
            };

        let surrounded = prev_last_byte.is_none_or(is_ruby_whitespace)
            && next_byte.is_none_or(is_ruby_whitespace);

        let tok_line = line_no;
        let tok_char = char_no;

        let (nl_count, last_nl) = count_newlines_and_rindex(&codes);
        line_no += nl_count;
        if let Some(ridx) = last_nl {
            char_no = codes.len() - ridx;
        } else {
            char_no += codes.len();
        }

        if !matches!(
            ty,
            TokenType::Space | TokenType::Newline | TokenType::Comment
        ) {
            let mut td = TokenData::new(text, ty, Some(tok_char), Some(tok_line));
            td.raw_bytes = slice.to_vec();
            td.codes = codes;
            td.raw_byte_str = is_raw_byte_str;
            td.is_binary = is_binary;
            td.is_byte_coded = is_byte_coded;
            td.surrounded_by_whitespace = surrounded;
            let id = arena.alloc(td);
            tokens.push(id);
        }

        prev_last_byte = slice.last().copied();
    }

    let input_mode = if !tokens.is_empty() && arena.get(tokens[0]).text == "," {
        tokens.remove(0);
        InputMode::RawMode
    } else if !tokens.is_empty() && arena.get(*tokens.last().unwrap()).text == "'" {
        tokens.pop();
        InputMode::RawLineMode
    } else {
        InputMode::AutoParseMode
    };

    Ok((arena, tokens, input_mode))
}
