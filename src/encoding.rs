use crate::bigint::Int;
use crate::error::IogiiError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodingMode {
    Utf8,
    Bytes, // ISO-8859-1 / ASCII fallback
}

#[cfg(unix)]
mod unix_locale {
    use std::ffi::{CStr, c_char, c_int};
    use std::sync::Mutex;

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const LC_CTYPE: c_int = 2;
    #[cfg(target_os = "linux")]
    const LC_CTYPE: c_int = 0;

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd"
    ))]
    const CODESET: c_int = 0;
    #[cfg(target_os = "netbsd")]
    const CODESET: c_int = 51;
    #[cfg(target_os = "linux")]
    const CODESET: c_int = 14;

    unsafe extern "C" {
        fn setlocale(category: c_int, locale: *const c_char) -> *const c_char;
        fn nl_langinfo(item: c_int) -> *const c_char;
    }

    static LOCALE_LOCK: Mutex<()> = Mutex::new(());

    /// Query POSIX locale codeset matching Ruby's `Encoding.default_external`
    /// plus `run.rb`'s check of whether U+03E8 (`[1000].pack('U')`) is representable.
    pub fn detect_utf8_from_libc() -> bool {
        let _guard = LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            // Reset to C first so an invalid locale in env cleanly falls back to C/US-ASCII.
            setlocale(LC_CTYPE, c"C".as_ptr());
            let loc_ptr = setlocale(LC_CTYPE, c"".as_ptr());
            if loc_ptr.is_null() {
                return false;
            }
            let cs_ptr = nl_langinfo(CODESET);
            if cs_ptr.is_null() {
                return false;
            }
            let cs = CStr::from_ptr(cs_ptr).to_string_lossy();
            let lower = cs.to_ascii_lowercase();
            if lower.contains("utf-8")
                || lower.contains("utf8")
                || lower.contains("utf-16")
                || lower.contains("utf-32")
                || lower.contains("gb18030")
            {
                return true;
            }
            // On macOS, bare valid locales like `en_US` or `fr_FR` return an empty
            // nl_langinfo(CODESET) while using UTF-8 (Ruby's locale_charmap maps this to UTF-8).
            #[cfg(target_os = "macos")]
            if lower.is_empty() {
                return true;
            }
            false
        }
    }
}

impl EncodingMode {
    pub fn from_env() -> Self {
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        ))]
        {
            if unix_locale::detect_utf8_from_libc() {
                EncodingMode::Utf8
            } else {
                EncodingMode::Bytes
            }
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        {
            let locale = std::env::var("LC_ALL")
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var("LC_CTYPE").ok().filter(|s| !s.is_empty()))
                .or_else(|| std::env::var("LANG").ok().filter(|s| !s.is_empty()));

            match locale {
                Some(loc) => {
                    let lower = loc.to_ascii_lowercase();
                    if lower.contains("utf-8") || lower.contains("utf8") {
                        EncodingMode::Utf8
                    } else {
                        EncodingMode::Bytes
                    }
                }
                None => EncodingMode::Bytes,
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            EncodingMode::Utf8 => "UTF-8",
            EncodingMode::Bytes => "ISO-8859-1",
        }
    }

    pub fn int_to_bytes(self, i: &Int) -> Result<Vec<u8>, IogiiError> {
        match self {
            EncodingMode::Utf8 => {
                // Match Ruby's `[i].pack("U")` which encodes 0..=0x7FFF_FFFF (RFC 2279 1..6 byte UTF-8)
                // and raises `char out of range %d` outside that range.
                if let Some(u) = i.to_u32()
                    && u <= 0x7FFF_FFFF
                {
                    let bytes = match u {
                        0x0000_0000..=0x0000_007F => vec![u as u8],
                        0x0000_0080..=0x0000_07FF => {
                            vec![(0xC0 | (u >> 6)) as u8, (0x80 | (u & 0x3F)) as u8]
                        }
                        0x0000_0800..=0x0000_FFFF => vec![
                            (0xE0 | (u >> 12)) as u8,
                            (0x80 | ((u >> 6) & 0x3F)) as u8,
                            (0x80 | (u & 0x3F)) as u8,
                        ],
                        0x0001_0000..=0x001F_FFFF => vec![
                            (0xF0 | (u >> 18)) as u8,
                            (0x80 | ((u >> 12) & 0x3F)) as u8,
                            (0x80 | ((u >> 6) & 0x3F)) as u8,
                            (0x80 | (u & 0x3F)) as u8,
                        ],
                        0x0020_0000..=0x03FF_FFFF => vec![
                            (0xF8 | (u >> 24)) as u8,
                            (0x80 | ((u >> 18) & 0x3F)) as u8,
                            (0x80 | ((u >> 12) & 0x3F)) as u8,
                            (0x80 | ((u >> 6) & 0x3F)) as u8,
                            (0x80 | (u & 0x3F)) as u8,
                        ],
                        _ => vec![
                            (0xFC | (u >> 30)) as u8,
                            (0x80 | ((u >> 24) & 0x3F)) as u8,
                            (0x80 | ((u >> 18) & 0x3F)) as u8,
                            (0x80 | ((u >> 12) & 0x3F)) as u8,
                            (0x80 | ((u >> 6) & 0x3F)) as u8,
                            (0x80 | (u & 0x3F)) as u8,
                        ],
                    };
                    return Ok(bytes);
                }
                Err(IogiiError::new(format!("char out of range {}", i), None))
            }
            EncodingMode::Bytes => Ok(vec![i.mod_256()]),
        }
    }

    pub fn bytes_to_codepoints(self, bytes: &[u8]) -> Vec<i64> {
        match self {
            EncodingMode::Bytes => bytes.iter().map(|&b| b as i64).collect(),
            EncodingMode::Utf8 => {
                let mut out = Vec::with_capacity(bytes.len());
                let mut i = 0;
                while i < bytes.len() {
                    match std::str::from_utf8(&bytes[i..]) {
                        Ok(s) => {
                            out.extend(s.chars().map(|c| c as i64));
                            break;
                        }
                        Err(e) => {
                            let valid_len = e.valid_up_to();
                            if valid_len > 0 {
                                let valid = std::str::from_utf8(&bytes[i..i + valid_len]).unwrap();
                                out.extend(valid.chars().map(|c| c as i64));
                                i += valid_len;
                            }
                            if i < bytes.len() {
                                out.push(bytes[i] as i64);
                                i += 1;
                            }
                        }
                    }
                }
                out
            }
        }
    }
}
