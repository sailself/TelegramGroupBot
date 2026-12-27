//! Hybrid cryptography for private 2026 annual-recap time capsules.
//!
//! Supports two modes:
//! - Standard server-key mode (`mode = "server"`): per-user SHA-256 subkey + ChaCha20-Poly1305.
//! - Passphrase mode (`mode = "passphrase"`): Argon2id + ChaCha20-Poly1305 (passphrase is processed
//!   transiently in memory only and never persisted to disk or logs).

use anyhow::{anyhow, bail, ensure, Result};
use argon2::{Algorithm, Argon2, Params, Version};
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use super::CapsuleRecord;

pub(crate) const CAPSULE_YEAR: i64 = 2026;
pub(crate) const CAPSULE_OPEN_AFTER: &str = "2027-12-25T00:00:00Z";
pub(crate) const MODE_SERVER: &str = "server";
pub(crate) const MODE_PASSPHRASE: &str = "passphrase";

const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const SALT_LEN: usize = 16;
const MIN_SALT_LEN: usize = 16;
const MAX_SALT_LEN: usize = 64;

const ARGON2_M_KIB: u32 = 19_456;
const ARGON2_T_COST: u32 = 2;
const ARGON2_P_COST: u32 = 1;
const ARGON2_PARAMS_LABEL: &str = "argon2id:v19:m=19456,t=2,p=1";
const MAX_ARGON2_M_KIB: u32 = 65_536;
const MAX_ARGON2_T_COST: u32 = 10;
const MAX_ARGON2_P_COST: u32 = 4;

const SUBKEY_DOMAIN: &[u8] = b"recap-capsule-subkey:v1:";

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_32(raw: &str) -> Option<Zeroizing<[u8; KEY_LEN]>> {
    if raw.len() != KEY_LEN * 2 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut key = Zeroizing::new([0u8; KEY_LEN]);
    let (pairs, _) = raw.as_bytes().as_chunks::<2>();
    for (dst, &[high, low]) in key.iter_mut().zip(pairs) {
        let hi = hex_nibble(high)?;
        let lo = hex_nibble(low)?;
        *dst = (hi << 4) | lo;
    }
    Some(key)
}

/// Parse a 32-byte master key encoded as 64 ASCII hex digits or base64.
/// Never logs the raw input value.
pub(crate) fn parse_master_key(raw: &str) -> Option<Zeroizing<[u8; KEY_LEN]>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(key) = decode_hex_32(trimmed) {
        return Some(key);
    }
    for engine in [&STANDARD, &STANDARD_NO_PAD, &URL_SAFE, &URL_SAFE_NO_PAD] {
        if let Ok(decoded) = engine.decode(trimmed) {
            let decoded = Zeroizing::new(decoded);
            if decoded.len() == KEY_LEN {
                let mut key = Zeroizing::new([0u8; KEY_LEN]);
                key.copy_from_slice(&decoded);
                return Some(key);
            }
            break;
        }
    }
    tracing::warn!("RECAP_CAPSULE_KEY is invalid; standard server-key capsule mode is disabled");
    None
}

pub(crate) fn server_key() -> Option<Zeroizing<[u8; KEY_LEN]>> {
    parse_master_key(&crate::config::CONFIG.db.recap_capsule_key)
}

pub(crate) fn server_key_available() -> bool {
    server_key().is_some()
}

fn derive_server_subkey(
    master: &[u8; KEY_LEN],
    year: i64,
    user_id: i64,
) -> Zeroizing<[u8; KEY_LEN]> {
    let mut hasher = Sha256::new();
    hasher.update(SUBKEY_DOMAIN);
    hasher.update(master);
    hasher.update(year.to_be_bytes());
    hasher.update(user_id.to_be_bytes());
    let mut digest = hasher.finalize();
    let mut subkey = Zeroizing::new([0u8; KEY_LEN]);
    subkey.copy_from_slice(&digest);
    digest.as_mut_slice().zeroize();
    subkey
}

fn capsule_aad(year: i64, user_id: i64, mode: &str) -> String {
    format!("recap-capsule:v1:{year}:{user_id}:{mode}")
}

fn encrypt_with_key(
    key: &[u8; KEY_LEN],
    aad: &str,
    plaintext: &str,
) -> Result<([u8; NONCE_LEN], Vec<u8>)> {
    let mut nonce = [0u8; NONCE_LEN];
    getrandom::fill(&mut nonce).map_err(|_| anyhow!("randomness unavailable"))?;
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: plaintext.as_bytes(),
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| anyhow!("failed to encrypt capsule"))?;
    Ok((nonce, ciphertext))
}

fn decrypt_with_key(
    key: &[u8; KEY_LEN],
    nonce: &[u8],
    aad: &str,
    ciphertext: &[u8],
) -> Result<Zeroizing<String>> {
    ensure!(nonce.len() == NONCE_LEN, "invalid capsule nonce length");
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let mut raw = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(nonce),
                Payload {
                    msg: ciphertext,
                    aad: aad.as_bytes(),
                },
            )
            .map_err(|_| anyhow!("failed to decrypt capsule"))?,
    );
    let bytes = std::mem::take(&mut *raw);
    match String::from_utf8(bytes) {
        Ok(text) => Ok(Zeroizing::new(text)),
        Err(err) => {
            let mut invalid = err.into_bytes();
            invalid.zeroize();
            Err(anyhow!("capsule plaintext is not valid UTF-8"))
        }
    }
}

fn parse_u32_field(part: &str, prefix: &str) -> Result<u32> {
    let value = part
        .strip_prefix(prefix)
        .ok_or_else(|| anyhow!("invalid capsule KDF parameter"))?;
    ensure!(
        !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()),
        "invalid capsule KDF parameter"
    );
    value
        .parse::<u32>()
        .map_err(|_| anyhow!("invalid capsule KDF parameter"))
}

fn parse_kdf_params(raw: &str) -> Result<(u32, u32, u32)> {
    let body = raw
        .strip_prefix("argon2id:v19:")
        .ok_or_else(|| anyhow!("unsupported capsule KDF parameters"))?;
    let mut parts = body.split(',');
    let (Some(m_part), Some(t_part), Some(p_part), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        bail!("invalid capsule KDF parameter format");
    };
    let m = parse_u32_field(m_part, "m=")?;
    let t = parse_u32_field(t_part, "t=")?;
    let p = parse_u32_field(p_part, "p=")?;
    ensure!(
        (1..=MAX_ARGON2_M_KIB).contains(&m)
            && (1..=MAX_ARGON2_T_COST).contains(&t)
            && (1..=MAX_ARGON2_P_COST).contains(&p),
        "capsule KDF parameters out of bounds"
    );
    Ok((m, t, p))
}

fn derive_passphrase_key(
    passphrase: &str,
    salt: &[u8],
    m_kib: u32,
    t_cost: u32,
    p_cost: u32,
) -> Result<Zeroizing<[u8; KEY_LEN]>> {
    let params = Params::new(m_kib, t_cost, p_cost, Some(KEY_LEN))
        .map_err(|_| anyhow!("invalid capsule KDF parameters"))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut key = Zeroizing::new([0u8; KEY_LEN]);
    argon2
        .hash_password_into(passphrase.as_bytes(), salt, &mut *key)
        .map_err(|_| anyhow!("failed to derive capsule key"))?;
    Ok(key)
}

pub(crate) fn seal_server(
    master: &[u8; KEY_LEN],
    year: i64,
    user_id: i64,
    plaintext: &str,
    now: DateTime<Utc>,
) -> Result<CapsuleRecord> {
    let subkey = derive_server_subkey(master, year, user_id);
    let aad = capsule_aad(year, user_id, MODE_SERVER);
    let (nonce, ciphertext) = encrypt_with_key(&subkey, &aad, plaintext)?;
    Ok(CapsuleRecord {
        year,
        user_id,
        mode: MODE_SERVER.to_owned(),
        kdf_salt: None,
        kdf_params: None,
        nonce: nonce.to_vec(),
        ciphertext,
        sealed_at: now.to_rfc3339(),
        open_after: CAPSULE_OPEN_AFTER.to_owned(),
        failed_unlocks: 0,
        locked_until: None,
    })
}

pub(crate) fn open_server(
    master: &[u8; KEY_LEN],
    record: &CapsuleRecord,
) -> Result<Zeroizing<String>> {
    ensure!(record.mode == MODE_SERVER, "unexpected capsule mode");
    let subkey = derive_server_subkey(master, record.year, record.user_id);
    let aad = capsule_aad(record.year, record.user_id, &record.mode);
    decrypt_with_key(&subkey, &record.nonce, &aad, &record.ciphertext)
}

/// CPU- and memory-intensive Argon2id derivation; always call from `spawn_blocking`.
pub(crate) fn seal_passphrase(
    passphrase: &str,
    year: i64,
    user_id: i64,
    plaintext: &str,
    now: DateTime<Utc>,
) -> Result<CapsuleRecord> {
    let mut salt = [0u8; SALT_LEN];
    getrandom::fill(&mut salt).map_err(|_| anyhow!("randomness unavailable"))?;
    let key = derive_passphrase_key(
        passphrase,
        &salt,
        ARGON2_M_KIB,
        ARGON2_T_COST,
        ARGON2_P_COST,
    )?;
    let aad = capsule_aad(year, user_id, MODE_PASSPHRASE);
    let (nonce, ciphertext) = encrypt_with_key(&key, &aad, plaintext)?;
    Ok(CapsuleRecord {
        year,
        user_id,
        mode: MODE_PASSPHRASE.to_owned(),
        kdf_salt: Some(salt.to_vec()),
        kdf_params: Some(ARGON2_PARAMS_LABEL.to_owned()),
        nonce: nonce.to_vec(),
        ciphertext,
        sealed_at: now.to_rfc3339(),
        open_after: CAPSULE_OPEN_AFTER.to_owned(),
        failed_unlocks: 0,
        locked_until: None,
    })
}

/// CPU- and memory-intensive Argon2id derivation; always call from `spawn_blocking`.
pub(crate) fn open_passphrase(
    passphrase: &str,
    record: &CapsuleRecord,
) -> Result<Zeroizing<String>> {
    ensure!(record.mode == MODE_PASSPHRASE, "unexpected capsule mode");
    ensure!(
        record.nonce.len() == NONCE_LEN,
        "invalid capsule nonce length"
    );
    let Some(salt) = record.kdf_salt.as_deref() else {
        bail!("missing capsule salt");
    };
    ensure!(
        (MIN_SALT_LEN..=MAX_SALT_LEN).contains(&salt.len()),
        "invalid capsule salt length"
    );
    let Some(params_label) = record.kdf_params.as_deref() else {
        bail!("missing capsule KDF parameters");
    };
    let (m, t, p) = parse_kdf_params(params_label)?;
    let key = derive_passphrase_key(passphrase, salt, m, t, p)?;
    let aad = capsule_aad(record.year, record.user_id, &record.mode);
    decrypt_with_key(&key, &record.nonce, &aad, &record.ciphertext)
}

pub(crate) fn can_open_normally(open_after: &str, now: DateTime<Utc>) -> bool {
    DateTime::parse_from_rfc3339(open_after)
        .map(|target| now >= target.with_timezone(&Utc))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_master() -> [u8; KEY_LEN] {
        let mut key = [0u8; KEY_LEN];
        for (i, byte) in key.iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        key
    }

    fn hex_encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    #[test]
    fn parse_master_key_supports_hex_and_base64_and_rejects_invalid() {
        let master = sample_master();
        let hex = hex_encode(&master);
        assert_eq!(parse_master_key(&hex).as_deref(), Some(&master));
        assert_eq!(
            parse_master_key(&format!("  {}  ", hex.to_ascii_uppercase())).as_deref(),
            Some(&master)
        );
        assert_eq!(
            parse_master_key(&STANDARD.encode(master)).as_deref(),
            Some(&master)
        );
        assert_eq!(
            parse_master_key(&STANDARD_NO_PAD.encode(master)).as_deref(),
            Some(&master)
        );
        assert_eq!(
            parse_master_key(&URL_SAFE.encode(master)).as_deref(),
            Some(&master)
        );
        assert_eq!(
            parse_master_key(&URL_SAFE_NO_PAD.encode(master)).as_deref(),
            Some(&master)
        );

        assert!(parse_master_key("").is_none());
        assert!(parse_master_key("   ").is_none());
        assert!(parse_master_key("not-a-valid-key!").is_none());
        assert!(parse_master_key(&hex_encode(&master[..31])).is_none());
        assert!(parse_master_key(&STANDARD.encode([1u8; 16])).is_none());
        let bad_hex = format!("{}zz", &hex[..62]);
        assert!(parse_master_key(&bad_hex).is_none());
    }

    #[test]
    fn server_seal_and_open_roundtrip_and_tamper_detection() {
        let master = sample_master();
        let now = DateTime::parse_from_rfc3339("2026-12-26T08:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let note = "写给 2027 年自己的话：保持好奇，好好吃饭！";

        let record = seal_server(&master, CAPSULE_YEAR, 1001, note, now).unwrap();
        let second = seal_server(&master, CAPSULE_YEAR, 1001, note, now).unwrap();

        assert_eq!(record.mode, MODE_SERVER);
        assert_eq!(record.kdf_salt, None);
        assert_eq!(record.kdf_params, None);
        assert_eq!(record.open_after, CAPSULE_OPEN_AFTER);
        assert_eq!(record.nonce.len(), NONCE_LEN);
        assert_ne!(record.nonce, second.nonce);
        assert!(!record
            .ciphertext
            .windows(note.len())
            .any(|w| w == note.as_bytes()));

        let opened = open_server(&master, &record).unwrap();
        assert_eq!(&*opened, note);

        let mut wrong_key = master;
        wrong_key[0] ^= 1;
        assert!(open_server(&wrong_key, &record).is_err());

        let mut bad_ct = record.clone();
        bad_ct.ciphertext[0] ^= 0x80;
        assert!(open_server(&master, &bad_ct).is_err());

        let mut bad_nonce = record.clone();
        bad_nonce.nonce[0] ^= 0x01;
        assert!(open_server(&master, &bad_nonce).is_err());

        let mut short_nonce = record.clone();
        short_nonce.nonce.pop();
        assert!(open_server(&master, &short_nonce).is_err());

        let mut bad_user = record.clone();
        bad_user.user_id = 1002;
        assert!(open_server(&master, &bad_user).is_err());

        let mut bad_year = record.clone();
        bad_year.year = 2027;
        assert!(open_server(&master, &bad_year).is_err());

        let mut bad_mode = record;
        bad_mode.mode = MODE_PASSPHRASE.to_owned();
        assert!(open_server(&master, &bad_mode).is_err());
    }

    #[test]
    fn passphrase_seal_and_open_roundtrip_and_tamper_detection() {
        let now = DateTime::parse_from_rfc3339("2026-12-26T08:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let note = "明年冬天一起去北海道看雪";
        let pass = "correct-horse-battery-staple";

        let record = seal_passphrase(pass, CAPSULE_YEAR, 42, note, now).unwrap();
        assert_eq!(record.mode, MODE_PASSPHRASE);
        assert_eq!(record.kdf_params.as_deref(), Some(ARGON2_PARAMS_LABEL));
        assert_eq!(record.kdf_salt.as_deref().map(<[u8]>::len), Some(SALT_LEN));
        assert_eq!(record.open_after, CAPSULE_OPEN_AFTER);
        assert!(!record
            .ciphertext
            .windows(note.len())
            .any(|w| w == note.as_bytes()));

        let opened = open_passphrase(pass, &record).unwrap();
        assert_eq!(&*opened, note);
        assert!(open_passphrase("wrong-passphrase", &record).is_err());

        let mut bad_salt = record.clone();
        bad_salt.kdf_salt.as_mut().unwrap()[0] ^= 0xff;
        assert!(open_passphrase(pass, &bad_salt).is_err());

        let mut short_salt = record.clone();
        short_salt.kdf_salt = Some(vec![1u8; 8]);
        assert!(open_passphrase(pass, &short_salt).is_err());

        let mut missing_salt = record.clone();
        missing_salt.kdf_salt = None;
        assert!(open_passphrase(pass, &missing_salt).is_err());

        let mut bad_ct = record.clone();
        bad_ct.ciphertext[0] ^= 0x04;
        assert!(open_passphrase(pass, &bad_ct).is_err());

        let mut bad_user = record.clone();
        bad_user.user_id = 43;
        assert!(open_passphrase(pass, &bad_user).is_err());

        let mut bad_mode = record.clone();
        bad_mode.mode = MODE_SERVER.to_owned();
        assert!(open_passphrase(pass, &bad_mode).is_err());

        for invalid_params in [
            "argon2id:v19:m=999999,t=2,p=1",
            "argon2id:v19:m=19456,t=11,p=1",
            "argon2id:v19:m=19456,t=2,p=5",
            "argon2id:v19:m=0,t=2,p=1",
            "argon2id:v19:m=+19456,t=2,p=1",
            "argon2i:v19:m=19456,t=2,p=1",
            "argon2id:v19:m=19456,t=2",
            "argon2id:v19:m=19456,t=2,p=1,x=0",
        ] {
            let mut tampered = record.clone();
            tampered.kdf_params = Some(invalid_params.to_owned());
            assert!(
                open_passphrase(pass, &tampered).is_err(),
                "expected rejection for params: {invalid_params}"
            );
        }
    }

    #[test]
    fn can_open_normally_checks_rfc3339_boundary() {
        let before = DateTime::parse_from_rfc3339("2027-12-24T23:59:59Z")
            .unwrap()
            .with_timezone(&Utc);
        let exact = DateTime::parse_from_rfc3339(CAPSULE_OPEN_AFTER)
            .unwrap()
            .with_timezone(&Utc);
        let after = DateTime::parse_from_rfc3339("2027-12-25T00:00:01Z")
            .unwrap()
            .with_timezone(&Utc);

        assert!(!can_open_normally(CAPSULE_OPEN_AFTER, before));
        assert!(can_open_normally(CAPSULE_OPEN_AFTER, exact));
        assert!(can_open_normally(CAPSULE_OPEN_AFTER, after));
        assert!(!can_open_normally("not-a-timestamp", after));
    }
}
