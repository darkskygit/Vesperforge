use std::ffi::OsString;

use crate::chat::CliResult;

/// Split a long option and preserve the original bytes of its value.
pub fn split_long_flag(raw: OsString) -> CliResult<(String, Option<OsString>)> {
    if let Some(s) = raw.to_str() {
        if s.starts_with("--")
            && let Some((name, val)) = s.split_once('=')
        {
            return Ok((name.to_owned(), Some(OsString::from(val))));
        }
        return Ok((s.to_owned(), None));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = raw.as_bytes();
        if bytes.starts_with(b"--")
            && let Some(eq) = bytes.iter().position(|&b| b == b'=')
            && let Ok(name) = std::str::from_utf8(&bytes[..eq])
        {
            let val = std::ffi::OsStr::from_bytes(&bytes[eq + 1..]).to_os_string();
            return Ok((name.to_owned(), Some(val)));
        }
    }
    Err("Expected a UTF-8 option name".into())
}
