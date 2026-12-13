//! Binary wire framing for Farlight Plane A and Plane B.
//!
//! Layout (all multi-byte integers are little-endian):
//! ```text
//! +-------------------+------------+------------+--------------+-------------------+
//! | payload_len (u32) | msg_id (u8)| flags (u8) | req_id (u32) | payload ([u8; N]) |
//! +-------------------+------------+------------+--------------+-------------------+
//! ```

use bytes::{Buf, BufMut, Bytes, BytesMut};
use thiserror::Error;

/// Fixed frame header size in bytes: `u32 + u8 + u8 + u32 = 10`.
pub const HEADER_LEN: usize = 10;

/// Maximum permitted wire payload length (64 MiB).
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

/// Flag bit 0: payload compressed with LZ4 (4-byte little-endian uncompressed size prefix).
pub const FLAG_LZ4: u8 = 1 << 0;
/// Flag bit 1: payload compressed with Zstd.
pub const FLAG_ZSTD: u8 = 1 << 1;
/// Flag bit 2: frame carries an [`ErrorPayload`] rather than a normal response.
pub const FLAG_ERROR: u8 = 1 << 2;

/// Compression algorithm applied to a frame's payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    #[default]
    None,
    Lz4,
    Zstd,
}

/// Errors encountered while framing, compressing, or decoding protocol messages.
#[derive(Debug, Error)]
pub enum FrameError {
    #[error("unexpected end of buffer: needed {needed} bytes, had {remaining}")]
    UnexpectedEof { needed: usize, remaining: usize },
    #[error("payload length {0} exceeds maximum {MAX_PAYLOAD_LEN}")]
    PayloadTooLarge(usize),
    #[error("invalid compression flags: both LZ4 and Zstd bits set (0x{0:02x})")]
    ConflictingCompressionFlags(u8),
    #[error("LZ4 decompression failed: {0}")]
    Lz4Decompress(String),
    #[error("Zstd compression/decompression failed: {0}")]
    Zstd(#[from] std::io::Error),
    #[error("invalid UTF-8 string in payload: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("invalid enum discriminant {value} for {kind}")]
    InvalidDiscriminant { kind: &'static str, value: u8 },
    #[error("protocol constraint violated: {0}")]
    ProtocolViolation(String),
    #[error("unknown message id: 0x{0:02x}")]
    UnknownMessageId(u8),
}

/// Decoded 10-byte frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub payload_len: u32,
    pub msg_id: u8,
    pub flags: u8,
    pub req_id: u32,
}

impl FrameHeader {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.payload_len);
        dst.put_u8(self.msg_id);
        dst.put_u8(self.flags);
        dst.put_u32_le(self.req_id);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        ensure_remaining(src, HEADER_LEN)?;
        let payload_len = src.get_u32_le();
        let msg_id = src.get_u8();
        let flags = src.get_u8();
        let req_id = src.get_u32_le();
        Ok(Self {
            payload_len,
            msg_id,
            flags,
            req_id,
        })
    }

    pub fn is_error(&self) -> bool {
        (self.flags & FLAG_ERROR) != 0
    }

    pub fn compression(&self) -> Result<Compression, FrameError> {
        let lz4 = (self.flags & FLAG_LZ4) != 0;
        let zstd = (self.flags & FLAG_ZSTD) != 0;
        match (lz4, zstd) {
            (false, false) => Ok(Compression::None),
            (true, false) => Ok(Compression::Lz4),
            (false, true) => Ok(Compression::Zstd),
            (true, true) => Err(FrameError::ConflictingCompressionFlags(self.flags)),
        }
    }
}

/// Complete decoded frame with uncompressed payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub msg_id: u8,
    pub flags: u8,
    pub req_id: u32,
    pub payload: Bytes,
}

impl Frame {
    pub fn new(msg_id: u8, req_id: u32, payload: impl Into<Bytes>) -> Self {
        Self {
            msg_id,
            flags: 0,
            req_id,
            payload: payload.into(),
        }
    }

    pub fn error(msg_id: u8, req_id: u32, err: &ErrorPayload) -> Self {
        let mut buf = BytesMut::new();
        err.encode(&mut buf);
        Self {
            msg_id,
            flags: FLAG_ERROR,
            req_id,
            payload: buf.freeze(),
        }
    }

    pub fn is_error(&self) -> bool {
        (self.flags & FLAG_ERROR) != 0
    }
}

/// Standard payload carried when `FLAG_ERROR` is set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorPayload {
    pub code: u32,
    pub message: String,
}

impl ErrorPayload {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.code);
        write_str_u16(dst, &self.message);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let code = read_u32(src)?;
        let message = read_str_u16(src)?;
        Ok(Self { code, message })
    }
}

/// Encodes a [`Frame`] into `dst` using the requested compression algorithm.
pub fn encode_frame(
    frame: &Frame,
    compression: Compression,
    dst: &mut BytesMut,
) -> Result<(), FrameError> {
    let mut flags = frame.flags & !(FLAG_LZ4 | FLAG_ZSTD);
    let wire_payload: Vec<u8> = match compression {
        Compression::None => frame.payload.to_vec(),
        Compression::Lz4 => {
            flags |= FLAG_LZ4;
            lz4_flex::compress_prepend_size(&frame.payload)
        }
        Compression::Zstd => {
            flags |= FLAG_ZSTD;
            zstd::bulk::compress(&frame.payload, 3)?
        }
    };

    if wire_payload.len() > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge(wire_payload.len()));
    }

    let header = FrameHeader {
        payload_len: wire_payload.len() as u32,
        msg_id: frame.msg_id,
        flags,
        req_id: frame.req_id,
    };

    dst.reserve(HEADER_LEN + wire_payload.len());
    header.encode(dst);
    dst.put_slice(&wire_payload);
    Ok(())
}

/// Attempts to decode one complete frame from a streaming `BytesMut` buffer.
///
/// Returns `Ok(None)` if not enough bytes have arrived yet, leaving `src` untouched.
pub fn try_decode_frame(src: &mut BytesMut) -> Result<Option<Frame>, FrameError> {
    if src.len() < HEADER_LEN {
        return Ok(None);
    }
    let mut peek: &[u8] = &src[..HEADER_LEN];
    let header = FrameHeader::decode(&mut peek)?;
    let payload_len = header.payload_len as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge(payload_len));
    }
    if src.len() < HEADER_LEN + payload_len {
        return Ok(None);
    }

    src.advance(HEADER_LEN);
    let wire_payload = src.split_to(payload_len);
    let payload = decompress_payload(&wire_payload, header.compression()?)?;

    Ok(Some(Frame {
        msg_id: header.msg_id,
        flags: header.flags & !(FLAG_LZ4 | FLAG_ZSTD),
        req_id: header.req_id,
        payload,
    }))
}

/// Decodes a single complete frame from a byte slice, advancing the slice past the frame.
pub fn decode_frame(src: &mut &[u8]) -> Result<Frame, FrameError> {
    let header = FrameHeader::decode(src)?;
    let payload_len = header.payload_len as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge(payload_len));
    }
    ensure_remaining(src, payload_len)?;
    let wire_payload = &src[..payload_len];
    *src = &src[payload_len..];
    let payload = decompress_payload(wire_payload, header.compression()?)?;
    Ok(Frame {
        msg_id: header.msg_id,
        flags: header.flags & !(FLAG_LZ4 | FLAG_ZSTD),
        req_id: header.req_id,
        payload,
    })
}

fn decompress_payload(wire: &[u8], compression: Compression) -> Result<Bytes, FrameError> {
    match compression {
        Compression::None => Ok(Bytes::copy_from_slice(wire)),
        Compression::Lz4 => {
            let decompressed = lz4_flex::decompress_size_prepended(wire)
                .map_err(|e| FrameError::Lz4Decompress(e.to_string()))?;
            if decompressed.len() > MAX_PAYLOAD_LEN {
                return Err(FrameError::PayloadTooLarge(decompressed.len()));
            }
            Ok(Bytes::from(decompressed))
        }
        Compression::Zstd => {
            let decompressed = zstd::stream::decode_all(wire)?;
            if decompressed.len() > MAX_PAYLOAD_LEN {
                return Err(FrameError::PayloadTooLarge(decompressed.len()));
            }
            Ok(Bytes::from(decompressed))
        }
    }
}

// ---------------------------------------------------------------------------
// Shared little-endian binary codec helpers for plane_a / plane_b / ir
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn ensure_remaining(src: &[u8], needed: usize) -> Result<(), FrameError> {
    if src.len() < needed {
        Err(FrameError::UnexpectedEof {
            needed,
            remaining: src.len(),
        })
    } else {
        Ok(())
    }
}

#[inline]
pub(crate) fn read_u8(src: &mut &[u8]) -> Result<u8, FrameError> {
    ensure_remaining(src, 1)?;
    Ok(src.get_u8())
}

#[inline]
pub(crate) fn read_bool(src: &mut &[u8]) -> Result<bool, FrameError> {
    Ok(read_u8(src)? != 0)
}

#[inline]
pub(crate) fn read_u16(src: &mut &[u8]) -> Result<u16, FrameError> {
    ensure_remaining(src, 2)?;
    Ok(src.get_u16_le())
}

#[inline]
pub(crate) fn read_i16(src: &mut &[u8]) -> Result<i16, FrameError> {
    ensure_remaining(src, 2)?;
    Ok(src.get_i16_le())
}

#[inline]
pub(crate) fn read_u32(src: &mut &[u8]) -> Result<u32, FrameError> {
    ensure_remaining(src, 4)?;
    Ok(src.get_u32_le())
}

#[inline]
pub(crate) fn read_i32(src: &mut &[u8]) -> Result<i32, FrameError> {
    ensure_remaining(src, 4)?;
    Ok(src.get_i32_le())
}

#[inline]
pub(crate) fn read_u64(src: &mut &[u8]) -> Result<u64, FrameError> {
    ensure_remaining(src, 8)?;
    Ok(src.get_u64_le())
}

#[inline]
pub(crate) fn read_i64(src: &mut &[u8]) -> Result<i64, FrameError> {
    ensure_remaining(src, 8)?;
    Ok(src.get_i64_le())
}

pub(crate) fn read_fixed_32(src: &mut &[u8]) -> Result<[u8; 32], FrameError> {
    ensure_remaining(src, 32)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&src[..32]);
    *src = &src[32..];
    Ok(out)
}

pub(crate) fn write_str_u16(dst: &mut BytesMut, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize) as u16;
    dst.put_u16_le(len);
    dst.put_slice(&bytes[..len as usize]);
}

pub(crate) fn read_str_u16(src: &mut &[u8]) -> Result<String, FrameError> {
    let len = read_u16(src)? as usize;
    ensure_remaining(src, len)?;
    let bytes = src[..len].to_vec();
    *src = &src[len..];
    Ok(String::from_utf8(bytes)?)
}

pub(crate) fn write_bytes_u32(dst: &mut BytesMut, data: &[u8]) {
    dst.put_u32_le(data.len() as u32);
    dst.put_slice(data);
}

pub(crate) fn read_bytes_u32(src: &mut &[u8]) -> Result<Vec<u8>, FrameError> {
    let len = read_u32(src)? as usize;
    if len > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge(len));
    }
    ensure_remaining(src, len)?;
    let out = src[..len].to_vec();
    *src = &src[len..];
    Ok(out)
}

pub(crate) fn write_u32_vec(dst: &mut BytesMut, items: &[u32]) {
    dst.put_u32_le(items.len() as u32);
    for &v in items {
        dst.put_u32_le(v);
    }
}

pub(crate) fn read_u32_vec(src: &mut &[u8]) -> Result<Vec<u32>, FrameError> {
    let len = read_u32(src)? as usize;
    ensure_remaining(src, len.saturating_mul(4))?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(src.get_u32_le());
    }
    Ok(out)
}

pub(crate) fn write_u64_vec(dst: &mut BytesMut, items: &[u64]) {
    dst.put_u32_le(items.len() as u32);
    for &v in items {
        dst.put_u64_le(v);
    }
}

pub(crate) fn read_u64_vec(src: &mut &[u8]) -> Result<Vec<u64>, FrameError> {
    let len = read_u32(src)? as usize;
    ensure_remaining(src, len.saturating_mul(8))?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(src.get_u64_le());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_framing_all_compressions() {
        let payload = b"farlight-terrain-payload-".repeat(64);
        for compression in [Compression::None, Compression::Lz4, Compression::Zstd] {
            let frame = Frame::new(0x11, 0xDEAD_BEEF, payload.clone());
            let mut buf = BytesMut::new();
            encode_frame(&frame, compression, &mut buf).unwrap();

            // Verify exact header fields in little-endian layout
            let expected_flag = match compression {
                Compression::None => 0,
                Compression::Lz4 => FLAG_LZ4,
                Compression::Zstd => FLAG_ZSTD,
            };
            assert_eq!(buf[4], 0x11);
            assert_eq!(buf[5], expected_flag);
            assert_eq!(u32::from_le_bytes(buf[6..10].try_into().unwrap()), 0xDEAD_BEEF);

            let decoded = try_decode_frame(&mut buf).unwrap().expect("complete frame");
            assert!(buf.is_empty());
            assert_eq!(decoded.msg_id, 0x11);
            assert_eq!(decoded.req_id, 0xDEAD_BEEF);
            assert_eq!(decoded.payload.as_ref(), payload.as_slice());
            assert!(!decoded.is_error());
        }
    }

    #[test]
    fn partial_stream_waits_for_full_frame() {
        let frame = Frame::new(0x01, 42, b"hello world".as_slice());
        let mut wire = BytesMut::new();
        encode_frame(&frame, Compression::None, &mut wire).unwrap();

        let mut partial = wire.split_to(HEADER_LEN + 3);
        assert!(try_decode_frame(&mut partial).unwrap().is_none());
        partial.extend_from_slice(&wire);
        let decoded = try_decode_frame(&mut partial).unwrap().unwrap();
        assert_eq!(decoded.req_id, 42);
        assert_eq!(decoded.payload.as_ref(), b"hello world");
    }

    #[test]
    fn error_flag_roundtrip() {
        let err = ErrorPayload {
            code: 503,
            message: "worker overloaded".to_string(),
        };
        let frame = Frame::error(0x10, 7, &err);
        let mut wire = BytesMut::new();
        encode_frame(&frame, Compression::Lz4, &mut wire).unwrap();
        let mut slice: &[u8] = &wire;
        let decoded = decode_frame(&mut slice).unwrap();
        assert!(decoded.is_error());
        let mut p: &[u8] = &decoded.payload;
        let decoded_err = ErrorPayload::decode(&mut p).unwrap();
        assert_eq!(decoded_err, err);
    }

    #[test]
    fn rejects_conflicting_compression_flags() {
        let mut wire = BytesMut::new();
        wire.put_u32_le(2);
        wire.put_u8(0x01);
        wire.put_u8(FLAG_LZ4 | FLAG_ZSTD);
        wire.put_u32_le(1);
        wire.put_slice(&[0u8, 0u8]);
        let res = try_decode_frame(&mut wire);
        assert!(matches!(res, Err(FrameError::ConflictingCompressionFlags(_))));
    }
}
