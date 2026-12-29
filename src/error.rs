use std::collections::HashSet;
use std::fmt;
use std::io::{IsTerminal, Write};

#[derive(Clone, Debug)]
pub struct Location {
    pub line_no: Option<usize>,
    pub char_no: Option<usize>,
    pub token_str: String,
    pub token_bytes: Vec<u8>,
}

impl Location {
    pub fn format(&self) -> String {
        let line = self
            .line_no
            .map_or_else(|| "?".to_string(), |n| n.to_string());
        let col = self
            .char_no
            .map_or_else(|| "?".to_string(), |n| n.to_string());
        format!("{}:{} ({}) ", line, col, self.token_str)
    }

    pub fn format_bytes(&self) -> Vec<u8> {
        let line = self
            .line_no
            .map_or_else(|| "?".to_string(), |n| n.to_string());
        let col = self
            .char_no
            .map_or_else(|| "?".to_string(), |n| n.to_string());
        let mut out = format!("{}:{} (", line, col).into_bytes();
        out.extend_from_slice(&self.token_bytes);
        out.extend_from_slice(b") ");
        out
    }
}

#[derive(Clone, Debug)]
pub struct IogiiError {
    pub message: String,
    pub message_bytes: Option<Box<[u8]>>,
    pub location: Option<Box<Location>>,
    pub raw_stack_overflow: bool,
}

impl IogiiError {
    pub fn new(message: impl Into<String>, location: Option<Location>) -> Self {
        Self {
            message: message.into(),
            message_bytes: None,
            location: location.map(Box::new),
            raw_stack_overflow: false,
        }
    }

    pub fn new_bytes(message_bytes: Vec<u8>, location: Option<Location>) -> Self {
        let message = String::from_utf8_lossy(&message_bytes).into_owned();
        Self {
            message,
            message_bytes: Some(message_bytes.into_boxed_slice()),
            location: location.map(Box::new),
            raw_stack_overflow: false,
        }
    }

    pub fn stack_overflow() -> Self {
        Self {
            message: "stack level too deep".to_string(),
            message_bytes: None,
            location: None,
            raw_stack_overflow: true,
        }
    }

    pub fn format(&self, color: bool) -> String {
        if self.raw_stack_overflow {
            return self.message.clone();
        }
        let prefix = if color {
            "\x1b[31mERROR: \x1b[0m"
        } else {
            "ERROR: "
        };
        match &self.location {
            Some(loc) => format!("{}{}{}", prefix, loc.format(), self.message),
            None => format!("{}{}", prefix, self.message),
        }
    }

    pub fn format_bytes(&self, color: bool) -> Vec<u8> {
        if self.raw_stack_overflow {
            return self.message.as_bytes().to_vec();
        }
        let prefix: &[u8] = if color {
            b"\x1b[31mERROR: \x1b[0m"
        } else {
            b"ERROR: "
        };
        let mut out = Vec::new();
        out.extend_from_slice(prefix);
        if let Some(loc) = &self.location {
            out.extend_from_slice(&loc.format_bytes());
        }
        if let Some(mb) = &self.message_bytes {
            out.extend_from_slice(mb);
        } else {
            out.extend_from_slice(self.message.as_bytes());
        }
        out
    }

    pub fn format_cli(&self, color: bool) -> String {
        if self.raw_stack_overflow {
            let prefix = if color {
                "\x1b[31mERROR: \x1b[0m"
            } else {
                "ERROR: "
            };
            return format!("{}Stack Overflow", prefix);
        }
        self.format(color)
    }

    pub fn format_cli_bytes(&self, color: bool) -> Vec<u8> {
        if self.raw_stack_overflow {
            let prefix: &[u8] = if color {
                b"\x1b[31mERROR: \x1b[0m"
            } else {
                b"ERROR: "
            };
            let mut out = Vec::from(prefix);
            out.extend_from_slice(b"Stack Overflow");
            return out;
        }
        self.format_bytes(color)
    }
}

impl fmt::Display for IogiiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format(false))
    }
}

impl std::error::Error for IogiiError {}

pub struct WarningSink {
    seen: HashSet<Vec<u8>>,
    pub captured: Option<String>,
    pub color: bool,
}

impl WarningSink {
    pub fn stderr() -> Self {
        Self {
            seen: HashSet::new(),
            captured: None,
            color: std::io::stderr().is_terminal(),
        }
    }

    pub fn capturing() -> Self {
        Self {
            seen: HashSet::new(),
            captured: Some(String::new()),
            color: false,
        }
    }

    pub fn warn(&mut self, msg: impl AsRef<str>, location: Option<Location>) {
        self.warn_bytes(msg.as_ref().as_bytes(), location);
    }

    pub fn warn_bytes(&mut self, msg_bytes: &[u8], location: Option<Location>) {
        let mut warning = location.map_or_else(Vec::new, |l| l.format_bytes());
        warning.extend_from_slice(msg_bytes);
        if !self.seen.insert(warning.clone()) {
            return;
        }
        let prefix: &[u8] = if self.color {
            b"\x1b[31mWARNING: \x1b[0m"
        } else {
            b"WARNING: "
        };
        let mut full = Vec::with_capacity(prefix.len() + warning.len() + 1);
        full.extend_from_slice(prefix);
        full.extend_from_slice(&warning);
        full.push(b'\n');
        if let Some(buf) = &mut self.captured {
            buf.push_str(&String::from_utf8_lossy(&full));
        } else {
            let _ = std::io::stderr().write_all(&full);
        }
    }
}
