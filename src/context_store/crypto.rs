use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{self, Read};
use std::ptr;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EphemeralColdPolicy {
    Encrypted,
    MemoryOnly,
}

// CommonCrypto is provided by libSystem on macOS.
unsafe extern "C" {
    fn CC_SHA256(data: *const c_void, len: u32, digest: *mut u8) -> *mut u8;
    fn CCHmac(
        algorithm: u32,
        key: *const c_void,
        key_len: usize,
        data: *const c_void,
        data_len: usize,
        mac: *mut c_void,
    );
    fn CCCryptorCreateWithMode(
        operation: u32,
        mode: u32,
        algorithm: u32,
        padding: u32,
        iv: *const c_void,
        key: *const c_void,
        key_len: usize,
        tweak: *const c_void,
        tweak_len: usize,
        rounds: c_int,
        options: u32,
        cryptor: *mut *mut c_void,
    ) -> c_int;
    fn CCCryptorUpdate(
        cryptor: *mut c_void,
        input: *const c_void,
        input_len: usize,
        output: *mut c_void,
        output_capacity: usize,
        written: *mut usize,
    ) -> c_int;
    fn CCCryptorRelease(cryptor: *mut c_void) -> c_int;
}

const HMAC_SHA256: u32 = 2;
const AES: u32 = 0;
const CTR: u32 = 4;
const CTR_BIG_ENDIAN: u32 = 2;

pub(crate) fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut digest = [0; 32];
    let len = u32::try_from(bytes.len()).expect("SHA-256 input fits within a segment");
    // SAFETY: input and output live for the call and have the declared sizes.
    unsafe { CC_SHA256(bytes.as_ptr().cast(), len, digest.as_mut_ptr()) };
    digest
}

fn hmac(key: &[u8; 32], bytes: &[u8]) -> [u8; 32] {
    let mut digest = [0; 32];
    // SAFETY: both inputs and the 32-byte output live for the call.
    unsafe {
        CCHmac(
            HMAC_SHA256,
            key.as_ptr().cast(),
            key.len(),
            bytes.as_ptr().cast(),
            bytes.len(),
            digest.as_mut_ptr().cast(),
        )
    };
    digest
}

pub(super) fn random<const N: usize>() -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes)
}

struct Secret([u8; 32]);

impl Drop for Secret {
    fn drop(&mut self) {
        for byte in &mut self.0 {
            // SAFETY: byte is a live, uniquely borrowed location.
            unsafe { ptr::write_volatile(byte, 0) };
        }
    }
}

static PROCESS_KEY: OnceLock<Secret> = OnceLock::new();

pub(super) struct SegmentCrypto {
    encryption: Secret,
    authentication: Secret,
}

impl SegmentCrypto {
    pub fn new() -> io::Result<Self> {
        if PROCESS_KEY.get().is_none() {
            let _ = PROCESS_KEY.set(Secret(random()?));
        }
        let process_key = &PROCESS_KEY.get().unwrap().0;
        let mut salt = random::<33>()?;
        salt[32] = 0;
        let encryption = Secret(hmac(process_key, &salt));
        salt[32] = 1;
        let authentication = Secret(hmac(process_key, &salt));
        Ok(Self {
            encryption,
            authentication,
        })
    }

    pub fn digest(&self, bytes: &[u8]) -> [u8; 32] {
        hmac(&self.authentication.0, bytes)
    }

    /// Each segment has a unique key and consumes its counters in file order.
    /// A failed append seals the segment so a counter is never reused.
    pub fn apply(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        debug_assert!(offset.is_multiple_of(16));
        let counter = u128::from(offset / 16).to_be_bytes();
        let mut cryptor = ptr::null_mut();
        // SAFETY: CTR accepts a 16-byte counter, a 32-byte AES key, and exact
        // in-place input/output. The cryptor is released after every update.
        unsafe {
            let status = CCCryptorCreateWithMode(
                0,
                CTR,
                AES,
                0,
                counter.as_ptr().cast(),
                self.encryption.0.as_ptr().cast(),
                32,
                ptr::null(),
                0,
                0,
                CTR_BIG_ENDIAN,
                &mut cryptor,
            );
            if status != 0 {
                return Err(io::Error::other("cannot initialize segment encryption"));
            }
            let mut written = 0;
            let status = CCCryptorUpdate(
                cryptor,
                bytes.as_ptr().cast(),
                bytes.len(),
                bytes.as_mut_ptr().cast(),
                bytes.len(),
                &mut written,
            );
            CCCryptorRelease(cryptor);
            if status != 0 || written != bytes.len() {
                return Err(io::Error::other("cannot transform segment pages"));
            }
        }
        Ok(())
    }
}
