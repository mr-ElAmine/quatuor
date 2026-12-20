use std::fmt::Write;

use sha2::{Digest, Sha256};

pub fn digest_hex(hasher: Sha256) -> String {
    let mut hash = String::new();
    for byte in hasher.finalize() {
        write!(hash, "{byte:02x}").unwrap();
    }
    hash
}
