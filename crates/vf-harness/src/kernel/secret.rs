use std::sync::atomic::{Ordering, compiler_fence};

/// A credential that lives only in process memory.
///
/// It implements neither `Serialize`, `Debug` nor `Display`, so it cannot reach the database, the
/// change log, a log line, model context or a plugin RPC payload by accident. Dropping it zeroes
/// its bytes.
pub struct Secret(String);

impl Secret {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    /// Returns the value for the one call that must send it, such as an HTTP auth header.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        // SAFETY: every byte becomes NUL, which keeps the string valid UTF-8 until it is freed.
        let bytes = unsafe { self.0.as_bytes_mut() };
        for byte in bytes.iter_mut() {
            // SAFETY: `byte` is a valid, aligned and exclusive pointer into the owned buffer.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        compiler_fence(Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::Secret;

    #[test]
    fn secret_exposes_value_only_through_expose() {
        let secret = Secret::new("sk-fictional-0000".to_owned());
        assert_eq!(secret.expose(), "sk-fictional-0000");
    }
}
