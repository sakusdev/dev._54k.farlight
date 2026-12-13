use mc_proto::PackedLodQuad;

use crate::downsample::{VoxelCell, VoxelGrid};
use crate::{FLAG_AO_MASK, TILE_SIZE_XZ};

/// Cardinal face directions matching `PROTOCOL.md` (`0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FaceDir {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl FaceDir {
    pub const ALL: [FaceDir; 6] = [
        FaceDir::PosX,
        FaceDir::NegX,
        FaceDir::PosY,
        FaceDir::NegY,
        FaceDir::PosZ,
        FaceDir::NegZ,
    ];

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::PosX),
            1 => Some(Self::NegX),
            2 => Some(Self::PosY),
            3 => Some(Self::NegY),
            4 => Some(Self::PosZ),
            5 => Some(Self::NegZ),
            _ => None,
        }
    }

    #[inline]
    pub const fn normal(self) -> (isize, isize, isize) {
        match self {
            Self::PosX => (1, 0, 0),
            Self::NegX => (-1, 0, 0),
            Self::PosY => (0, 1, 0),
            Self::NegY => (0, -1, 0),
            Self::PosZ => (0, 0, 1),
            Self::NegZ => (0, 0, -1),
        }
    }
}

/// Unpacked representation of a 64-bit `PackedLodQuad` for testing and inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnpackedLodQuad {
    pub x: u8,
    pub z: u8,
    pub y: u16,
    /// Width in voxels (`1..=32`).
    pub width: u8,
    /// Height in voxels (`1..=32`).
    pub height: u8,
    pub face: u8,
    pub state: u16,
    pub sky_l: u8,
    pub blk_l: u8,
    pub flags: u8,
}

/// Packs quad fields into the exact 64-bit `PROTOCOL.md` `PackedLodQuad` layout:
/// - `[ 0.. 5]` `x` (5 bit: 0..31)
/// - `[ 5..10]` `z` (5 bit: 0..31)
/// - `[10..19]` `y` (9 bit: 0..511)
/// - `[19..24]` `width` (5 bit: 0..31 representing 1..32)
/// - `[24..29]` `height` (5 bit: 0..31 representing 1..32)
/// - `[29..32]` `face` (3 bit: 0..5)
/// - `[32..48]` `state` (16 bit)
/// - `[48..52]` `sky_l` (4 bit: 0..15)
/// - `[52..56]` `blk_l` (4 bit: 0..15)
/// - `[56..64]` `flags` (8 bit)
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pack_quad(
    x: u8,
    z: u8,
    y: u16,
    width: u8,
    height: u8,
    face: FaceDir,
    state: u16,
    sky_l: u8,
    blk_l: u8,
    flags: u8,
) -> PackedLodQuad {
    debug_assert!(x < 32, "x out of 5-bit range: {x}");
    debug_assert!(z < 32, "z out of 5-bit range: {z}");
    debug_assert!(y < 512, "y out of 9-bit range: {y}");
    debug_assert!((1..=32).contains(&width), "width out of 1..=32 range: {width}");
    debug_assert!((1..=32).contains(&height), "height out of 1..=32 range: {height}");

    let w_enc = (width.clamp(1, 32) - 1) as u64;
    let h_enc = (height.clamp(1, 32) - 1) as u64;

    let raw: u64 = ((x as u64) & 0x1F)
        | (((z as u64) & 0x1F) << 5)
        | (((y as u64) & 0x1FF) << 10)
        | ((w_enc & 0x1F) << 19)
        | ((h_enc & 0x1F) << 24)
        | (((face as u64) & 0x07) << 29)
        | ((state as u64) << 32)
        | (((sky_l as u64) & 0x0F) << 48)
        | (((blk_l as u64) & 0x0F) << 52)
        | ((flags as u64) << 56);

    PackedLodQuad(raw)
}

/// Unpacks a `PackedLodQuad` back into its constituent fields.
#[inline]
pub fn unpack_quad(quad: PackedLodQuad) -> UnpackedLodQuad {
    let raw = quad.0;
    UnpackedLodQuad {
        x: (raw & 0x1F) as u8,
        z: ((raw >> 5) & 0x1F) as u8,
        y: ((raw >> 10) & 0x1FF) as u16,
        width: (((raw >> 19) & 0x1F) as u8) + 1,
        height: (((raw >> 24) & 0x1F) as u8) + 1,
        face: ((raw >> 29) & 0x07) as u8,
        state: ((raw >> 32) & 0xFFFF) as u16,
        sky_l: ((raw >> 48) & 0x0F) as u8,
        blk_l: ((raw >> 52) & 0x0F) as u8,
        flags: ((raw >> 56) & 0xFF) as u8,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaskEntry {
    state: u16,
    sky_l: u8,
    blk_l: u8,
    flags: u8,
}

#[inline]
fn sample_grid(grid: &VoxelGrid, x: isize, y: isize, z: isize) -> VoxelCell {
    if x < 0
        || z < 0
        || y < 0
        || (x as usize) >= TILE_SIZE_XZ
        || (z as usize) >= TILE_SIZE_XZ
        || (y as usize) >= grid.height_voxels
    {
        VoxelCell::AIR
    } else {
        grid.get(x as usize, y as usize, z as usize)
    }
}

/// Computes a 2-bit ambient occlusion value (`0..=3`, where 3 = fully unoccluded)
/// by checking opaque neighbors adjacent to the face plane.
#[inline]
fn compute_face_ao(grid: &VoxelGrid, x: isize, y: isize, z: isize, face: FaceDir) -> u8 {
    let (nx, ny, nz) = face.normal();
    let fx = x + nx;
    let fy = y + ny;
    let fz = z + nz;

    let mut occluders = 0u8;
    let offsets: [(isize, isize, isize); 4] = match face {
        FaceDir::PosY | FaceDir::NegY => [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)],
        FaceDir::PosX | FaceDir::NegX => [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        FaceDir::PosZ | FaceDir::NegZ => [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)],
    };

    for (ox, oy, oz) in offsets {
        if sample_grid(grid, fx + ox, fy + oy, fz + oz).is_opaque() {
            occluders += 1;
        }
    }
    3u8.saturating_sub(occluders.min(3))
}

/// Runs 2D greedy meshing across all 6 face directions of a 3D `VoxelGrid`,
/// emitting `PackedLodQuad`s with width/height capped to `32` voxels per quad.
pub fn greedy_mesh_grid(grid: &VoxelGrid) -> Vec<PackedLodQuad> {
    let mut quads = Vec::new();
    let h = grid.height_voxels;
    if h == 0 {
        return quads;
    }

    // 1. Horizontal slices (+Y / -Y): U = X (32), V = Z (32), slice = Y (0..h)
    let mut mask_xz = [None::<MaskEntry>; TILE_SIZE_XZ * TILE_SIZE_XZ];
    for face in [FaceDir::PosY, FaceDir::NegY] {
        let dy = face.normal().1;
        for y in 0..h {
            mask_xz.fill(None);
            let mut any_visible = false;
            for z in 0..TILE_SIZE_XZ {
                for x in 0..TILE_SIZE_XZ {
                    let cell = grid.get(x, y, z);
                    if cell.is_air() {
                        continue;
                    }
                    let neighbor = sample_grid(grid, x as isize, y as isize + dy, z as isize);
                    if !neighbor.occludes(cell) {
                        let ao = compute_face_ao(grid, x as isize, y as isize, z as isize, face);
                        let flags = (cell.flags & !FLAG_AO_MASK) | (ao & FLAG_AO_MASK);
                        mask_xz[z * TILE_SIZE_XZ + x] = Some(MaskEntry {
                            state: cell.state,
                            sky_l: neighbor.sky_light.max(cell.sky_light).min(15),
                            blk_l: neighbor.block_light.max(cell.block_light).min(15),
                            flags,
                        });
                        any_visible = true;
                    }
                }
            }
            if !any_visible {
                continue;
            }
            greedy_merge_2d(&mut mask_xz, TILE_SIZE_XZ, TILE_SIZE_XZ, |u, v, w, d, entry| {
                quads.push(pack_quad(
                    u as u8,
                    v as u8,
                    y as u16,
                    w as u8,
                    d as u8,
                    face,
                    entry.state,
                    entry.sky_l,
                    entry.blk_l,
                    entry.flags,
                ));
            });
        }
    }

    // 2. X-normal slices (+X / -X): U = Z (32), V = Y (h), slice = X (0..32)
    let mut mask_zy = vec![None::<MaskEntry>; TILE_SIZE_XZ * h];
    for face in [FaceDir::PosX, FaceDir::NegX] {
        let dx = face.normal().0;
        for x in 0..TILE_SIZE_XZ {
            mask_zy.fill(None);
            let mut any_visible = false;
            for y in 0..h {
                for z in 0..TILE_SIZE_XZ {
                    let cell = grid.get(x, y, z);
                    if cell.is_air() {
                        continue;
                    }
                    let neighbor = sample_grid(grid, x as isize + dx, y as isize, z as isize);
                    if !neighbor.occludes(cell) {
                        let ao = compute_face_ao(grid, x as isize, y as isize, z as isize, face);
                        let flags = (cell.flags & !FLAG_AO_MASK) | (ao & FLAG_AO_MASK);
                        mask_zy[y * TILE_SIZE_XZ + z] = Some(MaskEntry {
                            state: cell.state,
                            sky_l: neighbor.sky_light.max(cell.sky_light).min(15),
                            blk_l: neighbor.block_light.max(cell.block_light).min(15),
                            flags,
                        });
                        any_visible = true;
                    }
                }
            }
            if !any_visible {
                continue;
            }
            greedy_merge_2d(&mut mask_zy, TILE_SIZE_XZ, h, |u, v, w, d, entry| {
                quads.push(pack_quad(
                    x as u8,
                    u as u8,
                    v as u16,
                    w as u8,
                    d as u8,
                    face,
                    entry.state,
                    entry.sky_l,
                    entry.blk_l,
                    entry.flags,
                ));
            });
        }
    }

    // 3. Z-normal slices (+Z / -Z): U = X (32), V = Y (h), slice = Z (0..32)
    let mut mask_xy = vec![None::<MaskEntry>; TILE_SIZE_XZ * h];
    for face in [FaceDir::PosZ, FaceDir::NegZ] {
        let dz = face.normal().2;
        for z in 0..TILE_SIZE_XZ {
            mask_xy.fill(None);
            let mut any_visible = false;
            for y in 0..h {
                for x in 0..TILE_SIZE_XZ {
                    let cell = grid.get(x, y, z);
                    if cell.is_air() {
                        continue;
                    }
                    let neighbor = sample_grid(grid, x as isize, y as isize, z as isize + dz);
                    if !neighbor.occludes(cell) {
                        let ao = compute_face_ao(grid, x as isize, y as isize, z as isize, face);
                        let flags = (cell.flags & !FLAG_AO_MASK) | (ao & FLAG_AO_MASK);
                        mask_xy[y * TILE_SIZE_XZ + x] = Some(MaskEntry {
                            state: cell.state,
                            sky_l: neighbor.sky_light.max(cell.sky_light).min(15),
                            blk_l: neighbor.block_light.max(cell.block_light).min(15),
                            flags,
                        });
                        any_visible = true;
                    }
                }
            }
            if !any_visible {
                continue;
            }
            greedy_merge_2d(&mut mask_xy, TILE_SIZE_XZ, h, |u, v, w, d, entry| {
                quads.push(pack_quad(
                    u as u8,
                    z as u8,
                    v as u16,
                    w as u8,
                    d as u8,
                    face,
                    entry.state,
                    entry.sky_l,
                    entry.blk_l,
                    entry.flags,
                ));
            });
        }
    }

    quads
}

/// Merges contiguous identical cells in a 2D slice mask into maximal rectangles up to `32x32`.
fn greedy_merge_2d<F>(
    mask: &mut [Option<MaskEntry>],
    u_len: usize,
    v_len: usize,
    mut emit: F,
) where
    F: FnMut(usize, usize, usize, usize, MaskEntry),
{
    for v in 0..v_len {
        let mut u = 0;
        while u < u_len {
            let Some(entry) = mask[v * u_len + u] else {
                u += 1;
                continue;
            };

            // Expand along U up to 32 (5-bit width limit).
            let mut w = 1;
            while u + w < u_len && w < 32 && mask[v * u_len + (u + w)] == Some(entry) {
                w += 1;
            }

            // Expand along V up to 32 (5-bit height limit).
            let mut d = 1;
            'outer: while v + d < v_len && d < 32 {
                let row = (v + d) * u_len;
                for du in 0..w {
                    if mask[row + u + du] != Some(entry) {
                        break 'outer;
                    }
                }
                d += 1;
            }

            emit(u, v, w, d, entry);

            for dv in 0..d {
                let row = (v + dv) * u_len;
                for du in 0..w {
                    mask[row + u + du] = None;
                }
            }

            u += w;
        }
    }
}
