//! Plane B protocol messages (Minecraft client <-> Rust backend worker over QUIC)
//! and the 64-bit [`PackedLodQuad`] bitfield layout.

use bytes::{BufMut, BytesMut};

use crate::frame::{
    ensure_remaining, read_bytes_u32, read_fixed_32, read_i32, read_str_u16, read_u32, read_u64,
    read_u8, write_bytes_u32, write_str_u16, FrameError,
};

pub const MSG_CLIENT_AUTH: u8 = 0x40;
pub const MSG_CLIENT_AUTH_ACK: u8 = 0x41;
pub const MSG_LOD_TILE_REQUEST: u8 = 0x50;
pub const MSG_LOD_TILE_RESPONSE: u8 = 0x51;

/// `0x40` ClientAuth (MC Client -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientAuth {
    pub token: Vec<u8>,
    pub palette_hash: [u8; 32],
}

impl ClientAuth {
    pub fn encode(&self, dst: &mut BytesMut) {
        write_bytes_u32(dst, &self.token);
        dst.put_slice(&self.palette_hash);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let token = read_bytes_u32(src)?;
        let palette_hash = read_fixed_32(src)?;
        Ok(Self {
            token,
            palette_hash,
        })
    }
}

/// Authentication outcome returned in [`ClientAuthAck`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ClientAuthStatus {
    Ok = 0,
    InvalidToken = 1,
    Expired = 2,
    PaletteMismatch = 3,
}

impl TryFrom<u8> for ClientAuthStatus {
    type Error = FrameError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Ok),
            1 => Ok(Self::InvalidToken),
            2 => Ok(Self::Expired),
            3 => Ok(Self::PaletteMismatch),
            _ => Err(FrameError::InvalidDiscriminant {
                kind: "ClientAuthStatus",
                value,
            }),
        }
    }
}

/// `0x41` ClientAuthAck (Rust -> MC Client).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientAuthAck {
    pub status: ClientAuthStatus,
    pub world_ctx_id: u32,
    pub server_palette_hash: [u8; 32],
    pub message: String,
}

impl ClientAuthAck {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u8(self.status as u8);
        dst.put_u32_le(self.world_ctx_id);
        dst.put_slice(&self.server_palette_hash);
        write_str_u16(dst, &self.message);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let status = ClientAuthStatus::try_from(read_u8(src)?)?;
        let world_ctx_id = read_u32(src)?;
        let server_palette_hash = read_fixed_32(src)?;
        let message = read_str_u16(src)?;
        Ok(Self {
            status,
            world_ctx_id,
            server_palette_hash,
            message,
        })
    }
}

/// Unique key identifying a single LOD tile in storage and cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LodTileKey {
    pub world_ctx_id: u32,
    pub lod_level: u8,
    pub tile_x: i32,
    pub tile_z: i32,
}

/// `0x50` LodTileRequest (MC Client -> Rust).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodTileRequest {
    pub world_ctx_id: u32,
    pub lod_level: u8,
    pub tile_x: i32,
    pub tile_z: i32,
    /// Client's cached revision (`0` if uncached).
    pub known_revision: u64,
}

impl LodTileRequest {
    pub fn key(&self) -> LodTileKey {
        LodTileKey {
            world_ctx_id: self.world_ctx_id,
            lod_level: self.lod_level,
            tile_x: self.tile_x,
            tile_z: self.tile_z,
        }
    }

    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.world_ctx_id);
        dst.put_u8(self.lod_level);
        dst.put_i32_le(self.tile_x);
        dst.put_i32_le(self.tile_z);
        dst.put_u64_le(self.known_revision);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        Ok(Self {
            world_ctx_id: read_u32(src)?,
            lod_level: read_u8(src)?,
            tile_x: read_i32(src)?,
            tile_z: read_i32(src)?,
            known_revision: read_u64(src)?,
        })
    }
}

/// Status code for [`LodTileResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LodTileStatus {
    Ok = 0,
    NotModified = 1,
    NotFound = 2,
}

impl TryFrom<u8> for LodTileStatus {
    type Error = FrameError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Ok),
            1 => Ok(Self::NotModified),
            2 => Ok(Self::NotFound),
            _ => Err(FrameError::InvalidDiscriminant {
                kind: "LodTileStatus",
                value,
            }),
        }
    }
}

/// Axis-aligned quad face normal encoded in bits `[29..32]` of [`PackedLodQuad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LodFace {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl LodFace {
    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            0 => Some(Self::PosX),
            1 => Some(Self::NegX),
            2 => Some(Self::PosY),
            3 => Some(Self::NegY),
            4 => Some(Self::PosZ),
            5 => Some(Self::NegZ),
            _ => None,
        }
    }
}

/// UV-independent quantized LOD quad packed into 64 bits.
///
/// Exact bit layout:
/// - `[ 0.. 5]` `x`      (5 bits: 0..=31 tile-local X)
/// - `[ 5..10]` `z`      (5 bits: 0..=31 tile-local Z)
/// - `[10..19]` `y`      (9 bits: 0..=511 quantized Y)
/// - `[19..24]` `width`  (5 bits: 0..=31 representing greedy-mesh width 1..=32)
/// - `[24..29]` `height` (5 bits: 0..=31 representing greedy-mesh height 1..=32)
/// - `[29..32]` `face`   (3 bits: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z)
/// - `[32..48]` `state`  (16 bits: synchronized BlockState / Material ID)
/// - `[48..52]` `sky_l`  (4 bits: sky light 0..=15)
/// - `[52..56]` `blk_l`  (4 bits: block light 0..=15)
/// - `[56..64]` `flags`  (8 bits: AO / water / biome tint flags)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct PackedLodQuad(pub u64);

impl PackedLodQuad {
    pub const X_SHIFT: u32 = 0;
    pub const Z_SHIFT: u32 = 5;
    pub const Y_SHIFT: u32 = 10;
    pub const WIDTH_SHIFT: u32 = 19;
    pub const HEIGHT_SHIFT: u32 = 24;
    pub const FACE_SHIFT: u32 = 29;
    pub const STATE_SHIFT: u32 = 32;
    pub const SKY_L_SHIFT: u32 = 48;
    pub const BLK_L_SHIFT: u32 = 52;
    pub const FLAGS_SHIFT: u32 = 56;

    pub const X_MASK: u64 = 0x1F;
    pub const Z_MASK: u64 = 0x1F;
    pub const Y_MASK: u64 = 0x1FF;
    pub const WIDTH_MASK: u64 = 0x1F;
    pub const HEIGHT_MASK: u64 = 0x1F;
    pub const FACE_MASK: u64 = 0x07;
    pub const STATE_MASK: u64 = 0xFFFF;
    pub const LIGHT_MASK: u64 = 0x0F;
    pub const FLAGS_MASK: u64 = 0xFF;

    /// Packs all fields into a single `u64`.
    ///
    /// Note: `width` and `height` are stored as 0..=31 (representing 1..=32 voxels).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub const fn pack(
        x: u8,
        z: u8,
        y: u16,
        width: u8,
        height: u8,
        face: u8,
        state: u16,
        sky_l: u8,
        blk_l: u8,
        flags: u8,
    ) -> Self {
        let bits = ((x as u64 & Self::X_MASK) << Self::X_SHIFT)
            | ((z as u64 & Self::Z_MASK) << Self::Z_SHIFT)
            | ((y as u64 & Self::Y_MASK) << Self::Y_SHIFT)
            | ((width as u64 & Self::WIDTH_MASK) << Self::WIDTH_SHIFT)
            | ((height as u64 & Self::HEIGHT_MASK) << Self::HEIGHT_SHIFT)
            | ((face as u64 & Self::FACE_MASK) << Self::FACE_SHIFT)
            | ((state as u64 & Self::STATE_MASK) << Self::STATE_SHIFT)
            | ((sky_l as u64 & Self::LIGHT_MASK) << Self::SKY_L_SHIFT)
            | ((blk_l as u64 & Self::LIGHT_MASK) << Self::BLK_L_SHIFT)
            | ((flags as u64 & Self::FLAGS_MASK) << Self::FLAGS_SHIFT);
        Self(bits)
    }

    #[inline]
    pub const fn x(self) -> u8 {
        ((self.0 >> Self::X_SHIFT) & Self::X_MASK) as u8
    }

    #[inline]
    pub const fn z(self) -> u8 {
        ((self.0 >> Self::Z_SHIFT) & Self::Z_MASK) as u8
    }

    #[inline]
    pub const fn y(self) -> u16 {
        ((self.0 >> Self::Y_SHIFT) & Self::Y_MASK) as u16
    }

    /// Encoded width in `0..=31` (representing `1..=32` voxels).
    #[inline]
    pub const fn width(self) -> u8 {
        ((self.0 >> Self::WIDTH_SHIFT) & Self::WIDTH_MASK) as u8
    }

    /// Encoded height in `0..=31` (representing `1..=32` voxels).
    #[inline]
    pub const fn height(self) -> u8 {
        ((self.0 >> Self::HEIGHT_SHIFT) & Self::HEIGHT_MASK) as u8
    }

    #[inline]
    pub const fn face(self) -> u8 {
        ((self.0 >> Self::FACE_SHIFT) & Self::FACE_MASK) as u8
    }

    #[inline]
    pub const fn state(self) -> u16 {
        ((self.0 >> Self::STATE_SHIFT) & Self::STATE_MASK) as u16
    }

    #[inline]
    pub const fn sky_l(self) -> u8 {
        ((self.0 >> Self::SKY_L_SHIFT) & Self::LIGHT_MASK) as u8
    }

    #[inline]
    pub const fn blk_l(self) -> u8 {
        ((self.0 >> Self::BLK_L_SHIFT) & Self::LIGHT_MASK) as u8
    }

    #[inline]
    pub const fn flags(self) -> u8 {
        ((self.0 >> Self::FLAGS_SHIFT) & Self::FLAGS_MASK) as u8
    }
}

/// `0x51` LodTileResponse (Rust -> MC Client).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LodTileResponse {
    pub world_ctx_id: u32,
    pub lod_level: u8,
    pub tile_x: i32,
    pub tile_z: i32,
    pub status: LodTileStatus,
    pub revision: u64,
    pub quads: Vec<PackedLodQuad>,
}

impl LodTileResponse {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.world_ctx_id);
        dst.put_u8(self.lod_level);
        dst.put_i32_le(self.tile_x);
        dst.put_i32_le(self.tile_z);
        dst.put_u8(self.status as u8);
        dst.put_u64_le(self.revision);
        dst.put_u32_le(self.quads.len() as u32);
        for q in &self.quads {
            dst.put_u64_le(q.0);
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let world_ctx_id = read_u32(src)?;
        let lod_level = read_u8(src)?;
        let tile_x = read_i32(src)?;
        let tile_z = read_i32(src)?;
        let status = LodTileStatus::try_from(read_u8(src)?)?;
        let revision = read_u64(src)?;
        let count = read_u32(src)? as usize;
        ensure_remaining(src, count.saturating_mul(8))?;
        let mut quads = Vec::with_capacity(count);
        for _ in 0..count {
            quads.push(PackedLodQuad(read_u64(src)?));
        }
        Ok(Self {
            world_ctx_id,
            lod_level,
            tile_x,
            tile_z,
            status,
            revision,
            quads,
        })
    }
}

/// Typed envelope for all Plane B messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaneBMessage {
    ClientAuth(ClientAuth),
    ClientAuthAck(ClientAuthAck),
    LodTileRequest(LodTileRequest),
    LodTileResponse(LodTileResponse),
}

impl PlaneBMessage {
    pub fn msg_id(&self) -> u8 {
        match self {
            Self::ClientAuth(_) => MSG_CLIENT_AUTH,
            Self::ClientAuthAck(_) => MSG_CLIENT_AUTH_ACK,
            Self::LodTileRequest(_) => MSG_LOD_TILE_REQUEST,
            Self::LodTileResponse(_) => MSG_LOD_TILE_RESPONSE,
        }
    }

    pub fn encode(&self, dst: &mut BytesMut) {
        match self {
            Self::ClientAuth(m) => m.encode(dst),
            Self::ClientAuthAck(m) => m.encode(dst),
            Self::LodTileRequest(m) => m.encode(dst),
            Self::LodTileResponse(m) => m.encode(dst),
        }
    }

    pub fn decode(msg_id: u8, src: &mut &[u8]) -> Result<Self, FrameError> {
        match msg_id {
            MSG_CLIENT_AUTH => Ok(Self::ClientAuth(ClientAuth::decode(src)?)),
            MSG_CLIENT_AUTH_ACK => Ok(Self::ClientAuthAck(ClientAuthAck::decode(src)?)),
            MSG_LOD_TILE_REQUEST => Ok(Self::LodTileRequest(LodTileRequest::decode(src)?)),
            MSG_LOD_TILE_RESPONSE => Ok(Self::LodTileResponse(LodTileResponse::decode(src)?)),
            other => Err(FrameError::UnknownMessageId(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_lod_quad_exact_bitfield_layout() {
        let q = PackedLodQuad::pack(31, 17, 511, 29, 14, 5, 0xABCD, 15, 9, 0xE5);
        assert_eq!(q.x(), 31);
        assert_eq!(q.z(), 17);
        assert_eq!(q.y(), 511);
        assert_eq!(q.width(), 29);
        assert_eq!(q.height(), 14);
        assert_eq!(q.face(), 5);
        assert_eq!(q.state(), 0xABCD);
        assert_eq!(q.sky_l(), 15);
        assert_eq!(q.blk_l(), 9);
        assert_eq!(q.flags(), 0xE5);

        // Verify non-overlapping bit positions individually
        assert_eq!(PackedLodQuad::pack(1, 0, 0, 0, 0, 0, 0, 0, 0, 0).0, 1u64 << 0);
        assert_eq!(PackedLodQuad::pack(0, 1, 0, 0, 0, 0, 0, 0, 0, 0).0, 1u64 << 5);
        assert_eq!(PackedLodQuad::pack(0, 0, 1, 0, 0, 0, 0, 0, 0, 0).0, 1u64 << 10);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 1, 0, 0, 0, 0, 0, 0).0, 1u64 << 19);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 1, 0, 0, 0, 0, 0).0, 1u64 << 24);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 0, 1, 0, 0, 0, 0).0, 1u64 << 29);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 0, 0, 1, 0, 0, 0).0, 1u64 << 32);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 0, 0, 0, 1, 0, 0).0, 1u64 << 48);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 0, 0, 0, 0, 1, 0).0, 1u64 << 52);
        assert_eq!(PackedLodQuad::pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 1).0, 1u64 << 56);
    }

    #[test]
    fn lod_tile_response_roundtrip() {
        let resp = LodTileResponse {
            world_ctx_id: 3,
            lod_level: 2,
            tile_x: -14,
            tile_z: 88,
            status: LodTileStatus::Ok,
            revision: 42,
            quads: vec![
                PackedLodQuad::pack(0, 0, 64, 31, 31, LodFace::PosY as u8, 12, 15, 0, 0x01),
                PackedLodQuad::pack(4, 9, 128, 3, 7, LodFace::NegX as u8, 4096, 12, 5, 0x80),
            ],
        };
        let mut buf = BytesMut::new();
        resp.encode(&mut buf);
        let mut slice: &[u8] = &buf;
        let decoded = LodTileResponse::decode(&mut slice).unwrap();
        assert_eq!(decoded, resp);
        assert!(slice.is_empty());
    }
}
