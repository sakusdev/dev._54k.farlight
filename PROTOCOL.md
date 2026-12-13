# Farlight (`dev._54k.farlight`) Wire Protocol Specification (v1)

All multi-byte integers are **little-endian**. Strings are UTF-8 prefixed with `u16` byte length. Byte arrays are prefixed with `u32` byte length unless noted.

## 1. Common Frame Header (Plane A & Plane B)

```text
+------------------+------------+------------+--------------+-------------------+
| payload_len (u32)| msg_id (u8)| flags (u8) | req_id (u32) | payload ([u8; N]) |
+------------------+------------+------------+--------------+-------------------+
```

- `flags`:
  - `0x01` (bit 0): LZ4 block compression (payload starts with `u32` uncompressed byte length, followed by LZ4 block)
  - `0x02` (bit 1): Zstd frame compression
  - `0x04` (bit 2): Error response (payload is UTF-8 error string prefixed with `u16` length)

## 2. Plane A: MC Server <-> Rust Backend (Unix Domain Socket / TCP)

| `msg_id` | Name | Direction | Payload Layout |
| :--- | :--- | :--- | :--- |
| `0x01` | `Hello` | MC -> Rust | `proto_ver: u16 (1)`, `mc_ver: str`, `compression_caps: u8 (0x01=LZ4, 0x02=Zstd)` |
| `0x02` | `RegisterWorldContext` | MC -> Rust | `dimension_id: str`, `seed: i64`, `min_y: i32`, `height: i32`, `density_ir: bytes`, `biome_source_ir: bytes`, `surface_rules_ir: bytes`, `block_palette: u32 count + str[]`, `biome_palette: u32 count + str[]` |
| `0x03` | `WorldContextAck` | Rust -> MC | `world_ctx_id: u32`, `mode: u8 (0=Unsupported, 1=NoiseOnly, 2=FullOffload)`, `palette_hash: [u8; 32]` |
| `0x10` | `GenerateChunkBatch` | MC -> Rust | `world_ctx_id: u32`, `priority: u8 (0=Immediate, 1=Prefetch)`, `count: u16 (<=64)`, `items[count]`: `chunk_x: i32`, `chunk_z: i32`, `has_biomes: u8`, (`biomes: u32[1536]` if `has_biomes == 1`) |
| `0x11` | `ChunkPayload` | Rust -> MC | `world_ctx_id: u32`, `chunk_x: i32`, `chunk_z: i32`, `biome_included: u8`, `section_count: u16`, `sections[section_count]`, `hm_world_surface: u16 len + u64[]`, `hm_ocean_floor: u16 len + u64[]` |
| `0x20` | `BlockDeltaBatch` | MC -> Rust | `world_ctx_id: u32`, `count: u32`, `deltas[count]`: `x: i32`, `y: i32`, `z: i32`, `block_state_id: u32` |
| `0x30` | `RotateAuthKey` | MC -> Rust | `key_id: u32`, `hmac_secret: [u8; 32]`, `expires_at_unix_sec: u64` |

### `SectionPayload` Layout
- `section_y: i16`
- `is_empty: u8` (`1` = air-only, remaining fields omitted)
- `non_empty_block_count: u16`
- `block_palette: u16 len + u32[]`
- `bits_per_entry: u8` (`0` = SingleValue, `4..=8` = Indirect, `15` = Direct)
- `block_storage: u16 len + u64[]` (`SimpleBitStorage`-compatible)
- If `biome_included == 1`:
  - `biome_palette: u16 len + u32[]`
  - `biome_bits_per_entry: u8`
  - `biome_storage: u16 len + u64[]` (64 entries, 4x4x4)

## 3. Plane B: MC Client <-> Rust Backend (QUIC)

### Auth Token (HMAC-SHA256)
Raw token bytes:
`[key_id: u32][uuid_hi: u64][uuid_lo: u64][world_ctx_id: u32][exp_unix_sec: u64][endpoint: str][hmac_sha256: [u8; 32]]`

### Messages
- `0x40` `ClientAuth` (Control Stream, Client -> Rust): `token: u16 len + bytes`, `palette_hash: [u8; 32]`
- `0x41` `ClientAuthAck` (Control Stream, Rust -> Client): `ok: u8`, `reason: str`
- `0x50` `LodTileRequest` (Tile Stream, Client -> Rust): `world_ctx_id: u32`, `lod_level: u8 (0..=4)`, `tile_x: i32`, `tile_z: i32`, `known_revision: u64`
- `0x51` `LodTileResponse` (Tile Stream, Rust -> Client, Zstd flag `0x02`): `status: u8 (0=Ok, 1=NotModified, 2=NotFound)`, `revision: u64`, `quad_count: u32`, `quads: u64[quad_count]`

### `PackedLodQuad` (64-bit `u64`)
- `[ 0.. 5]` `x` (5 bit: 0..31)
- `[ 5..10]` `z` (5 bit: 0..31)
- `[10..19]` `y` (9 bit: 0..511)
- `[19..24]` `width` (5 bit: 0..31 representing 1..32)
- `[24..29]` `height` (5 bit: 0..31 representing 1..32)
- `[29..32]` `face` (3 bit: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z)
- `[32..48]` `state` (16 bit: synced BlockState/Material ID)
- `[48..52]` `sky_l` (4 bit: 0..15)
- `[52..56]` `blk_l` (4 bit: 0..15)
- `[56..64]` `flags` (8 bit: bits 0..2 AO, bit 2 water, bit 3 biome_tint, bit 4 translucent)
