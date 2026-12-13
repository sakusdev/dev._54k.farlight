//! HMAC-SHA256 short-lived authentication token minting & verification for Plane B.
//!
//! Binary layout (little-endian):
//! ```text
//! [key_id: u32][uuid_hi: u64][uuid_lo: u64][world_ctx_id: u32][exp_unix_sec: u64]
//! [endpoint_len: u16][endpoint_utf8: [u8; endpoint_len]][hmac: [u8; 32]]
//! ```

use bytes::{BufMut, BytesMut};
use hmac::{Hmac, Mac};
use sha2::Sha256;
use thiserror::Error;

type HmacSha256 = Hmac<Sha256>;

/// Minimum token length: `4 + 8 + 8 + 4 + 8 + 2 + 32 = 66` bytes.
pub const MIN_TOKEN_LEN: usize = 4 + 8 + 8 + 4 + 8 + 2 + 32;
pub const HMAC_LEN: usize = 32;

/// Decoded authentication claims carried by a Plane B client token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthTokenClaims {
    pub key_id: u32,
    pub uuid_hi: u64,
    pub uuid_lo: u64,
    pub world_ctx_id: u32,
    pub exp_unix_sec: u64,
    pub endpoint: String,
}

impl AuthTokenClaims {
    pub fn player_uuid(&self) -> u128 {
        ((self.uuid_hi as u128) << 64) | (self.uuid_lo as u128)
    }

    pub fn from_uuid(
        key_id: u32,
        player_uuid: u128,
        world_ctx_id: u32,
        exp_unix_sec: u64,
        endpoint: impl Into<String>,
    ) -> Self {
        Self {
            key_id,
            uuid_hi: (player_uuid >> 64) as u64,
            uuid_lo: player_uuid as u64,
            world_ctx_id,
            exp_unix_sec,
            endpoint: endpoint.into(),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TokenError {
    #[error("token too short ({0} bytes, minimum {MIN_TOKEN_LEN})")]
    TooShort(usize),
    #[error("malformed token length: expected {expected} bytes, got {actual}")]
    MalformedLength { expected: usize, actual: usize },
    #[error("invalid UTF-8 endpoint string")]
    InvalidEndpointUtf8,
    #[error("unknown signing key id {0}")]
    UnknownKey(u32),
    #[error("invalid HMAC-SHA256 signature")]
    InvalidSignature,
    #[error("token expired at {exp_unix_sec} (now={now_unix_sec})")]
    Expired {
        exp_unix_sec: u64,
        now_unix_sec: u64,
    },
}

/// Mints a signed HMAC-SHA256 binary token for the given claims and shared secret.
pub fn mint_token(claims: &AuthTokenClaims, secret: &[u8]) -> Vec<u8> {
    let endpoint_bytes = claims.endpoint.as_bytes();
    let endpoint_len = endpoint_bytes.len().min(u16::MAX as usize);

    let mut buf = BytesMut::with_capacity(MIN_TOKEN_LEN + endpoint_len);
    buf.put_u32_le(claims.key_id);
    buf.put_u64_le(claims.uuid_hi);
    buf.put_u64_le(claims.uuid_lo);
    buf.put_u32_le(claims.world_ctx_id);
    buf.put_u64_le(claims.exp_unix_sec);
    buf.put_u16_le(endpoint_len as u16);
    buf.put_slice(&endpoint_bytes[..endpoint_len]);

    let mut mac =
        HmacSha256::new_from_slice(secret).expect("HMAC-SHA256 accepts keys of any length");
    mac.update(&buf);
    let tag = mac.finalize().into_bytes();
    buf.put_slice(&tag);
    buf.to_vec()
}

/// Verifies a binary token's structure, HMAC-SHA256 signature (constant-time), and expiration.
pub fn verify_token<'a, F>(
    token: &[u8],
    key_lookup: F,
    now_unix_sec: u64,
) -> Result<AuthTokenClaims, TokenError>
where
    F: FnOnce(u32) -> Option<&'a [u8]>,
{
    if token.len() < MIN_TOKEN_LEN {
        return Err(TokenError::TooShort(token.len()));
    }

    let key_id = u32::from_le_bytes(token[0..4].try_into().unwrap());
    let uuid_hi = u64::from_le_bytes(token[4..12].try_into().unwrap());
    let uuid_lo = u64::from_le_bytes(token[12..20].try_into().unwrap());
    let world_ctx_id = u32::from_le_bytes(token[20..24].try_into().unwrap());
    let exp_unix_sec = u64::from_le_bytes(token[24..32].try_into().unwrap());
    let endpoint_len = u16::from_le_bytes(token[32..34].try_into().unwrap()) as usize;

    let body_len = 34 + endpoint_len;
    let expected_total = body_len + HMAC_LEN;
    if token.len() != expected_total {
        return Err(TokenError::MalformedLength {
            expected: expected_total,
            actual: token.len(),
        });
    }

    let secret = key_lookup(key_id).ok_or(TokenError::UnknownKey(key_id))?;
    let mut mac =
        HmacSha256::new_from_slice(secret).expect("HMAC-SHA256 accepts keys of any length");
    mac.update(&token[..body_len]);
    mac.verify_slice(&token[body_len..])
        .map_err(|_| TokenError::InvalidSignature)?;

    if now_unix_sec > exp_unix_sec {
        return Err(TokenError::Expired {
            exp_unix_sec,
            now_unix_sec,
        });
    }

    let endpoint = std::str::from_utf8(&token[34..body_len])
        .map_err(|_| TokenError::InvalidEndpointUtf8)?
        .to_string();

    Ok(AuthTokenClaims {
        key_id,
        uuid_hi,
        uuid_lo,
        world_ctx_id,
        exp_unix_sec,
        endpoint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_mint_verify_and_tamper_detection() {
        let secret = [0x42u8; 32];
        let claims = AuthTokenClaims::from_uuid(
            7,
            0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210,
            2,
            2_000_000_000,
            "quic://lod.example.com:25580",
        );
        let token = mint_token(&claims, &secret);
        let verified = verify_token(
            &token,
            |id| if id == 7 { Some(&secret) } else { None },
            1_999_999_000,
        )
        .unwrap();
        assert_eq!(verified, claims);

        // Tamper with a single bit in the body
        let mut tampered = token.clone();
        tampered[20] ^= 0x01;
        assert_eq!(
            verify_token(&tampered, |_| Some(&secret), 1_999_999_000),
            Err(TokenError::InvalidSignature)
        );

        // Expired token
        assert_eq!(
            verify_token(&token, |_| Some(&secret), 2_000_000_001),
            Err(TokenError::Expired {
                exp_unix_sec: 2_000_000_000,
                now_unix_sec: 2_000_000_001,
            })
        );
    }
}
