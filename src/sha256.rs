//! Shared SHA-256 for streamed and in-memory engine digests.

#[cfg(target_os = "macos")]
#[derive(Clone)]
pub struct Sha256 {
    // CC_SHA256_CTX contains 26 32-bit words.
    ctx: [u32; 26],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut u32) -> i32;
    fn CC_SHA256_Update(c: *mut u32, data: *const core::ffi::c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut u32) -> i32;
}

#[cfg(target_os = "macos")]
impl Sha256 {
    pub fn new() -> Self {
        let mut ctx = [0u32; 26];
        unsafe { CC_SHA256_Init(ctx.as_mut_ptr()) };
        Self { ctx }
    }

    pub fn update(&mut self, data: &[u8]) {
        for chunk in data.chunks(u32::MAX as usize) {
            unsafe {
                CC_SHA256_Update(
                    self.ctx.as_mut_ptr(),
                    chunk.as_ptr().cast(),
                    chunk.len() as u32,
                );
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), self.ctx.as_mut_ptr()) };
        out
    }
}

#[cfg(not(target_os = "macos"))]
#[derive(Clone)]
pub struct Sha256(sha2::Sha256);

#[cfg(not(target_os = "macos"))]
impl Sha256 {
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    pub fn finalize(self) -> [u8; 32] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}
