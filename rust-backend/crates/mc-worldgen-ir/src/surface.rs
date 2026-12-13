//! `SurfaceRules` IR (rule sources and condition sources) and binary codec.

use bytes::{BufMut, BytesMut};

use crate::density::{
    read_f64, read_i32, read_str, read_u32, read_u8, write_str, IrError,
};

/// Vertical anchor matching `net.minecraft.world.level.levelgen.VerticalAnchor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerticalAnchor {
    Absolute(i32),
    AboveBottom(i32),
    BelowTop(i32),
}

impl VerticalAnchor {
    #[inline]
    pub const fn resolve(self, min_y: i32, height: u32) -> i32 {
        match self {
            Self::Absolute(y) => y,
            Self::AboveBottom(offset) => min_y + offset,
            Self::BelowTop(offset) => min_y + (height as i32) - 1 - offset,
        }
    }

    pub fn encode(&self, dst: &mut BytesMut) {
        match *self {
            Self::Absolute(v) => {
                dst.put_u8(0);
                dst.put_i32_le(v);
            }
            Self::AboveBottom(v) => {
                dst.put_u8(1);
                dst.put_i32_le(v);
            }
            Self::BelowTop(v) => {
                dst.put_u8(2);
                dst.put_i32_le(v);
            }
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, IrError> {
        let tag = read_u8(src)?;
        let val = read_i32(src)?;
        match tag {
            0 => Ok(Self::Absolute(val)),
            1 => Ok(Self::AboveBottom(val)),
            2 => Ok(Self::BelowTop(val)),
            other => Err(IrError::UnknownTag(other)),
        }
    }
}

/// Floor vs ceiling selection for `StoneDepth` conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CaveSurface {
    Floor = 0,
    Ceiling = 1,
}

impl CaveSurface {
    pub fn from_u8(v: u8) -> Result<Self, IrError> {
        match v {
            0 => Ok(Self::Floor),
            1 => Ok(Self::Ceiling),
            other => Err(IrError::UnknownTag(other)),
        }
    }
}

/// Declarative surface rule condition (`SurfaceRules.ConditionSource`).
#[derive(Debug, Clone, PartialEq)]
pub enum SurfaceCondition {
    IsBiome(Vec<u32>),
    YStartCheck {
        anchor: VerticalAnchor,
        surface_depth_multiplier: i32,
        add_stone_depth: bool,
    },
    Steep,
    NoiseThreshold {
        noise_idx: u32,
        min_threshold: f64,
        max_threshold: f64,
    },
    AbovePreliminarySurface,
    Water {
        offset: i32,
        surface_depth_multiplier: i32,
        add_stone_depth: bool,
    },
    StoneDepth {
        offset: i32,
        add_surface_depth: bool,
        secondary_depth_range: i32,
        surface_type: CaveSurface,
    },
    Hole,
    Temperature,
    VerticalGradient {
        random_name: String,
        true_at_and_below: VerticalAnchor,
        false_at_and_above: VerticalAnchor,
    },
    Not(Box<SurfaceCondition>),
}

/// Declarative surface rule (`SurfaceRules.RuleSource`).
#[derive(Debug, Clone, PartialEq)]
pub enum SurfaceRule {
    Sequence(Vec<SurfaceRule>),
    Condition {
        if_true: SurfaceCondition,
        then_run: Box<SurfaceRule>,
    },
    Block(u32),
    Bandlands,
}

const RULE_SEQUENCE: u8 = 0x01;
const RULE_CONDITION: u8 = 0x02;
const RULE_BLOCK: u8 = 0x03;
const RULE_BANDLANDS: u8 = 0x04;

const COND_IS_BIOME: u8 = 0x01;
const COND_Y_START_CHECK: u8 = 0x02;
const COND_STEEP: u8 = 0x03;
const COND_NOISE_THRESHOLD: u8 = 0x04;
const COND_ABOVE_PRELIMINARY_SURFACE: u8 = 0x05;
const COND_WATER: u8 = 0x06;
const COND_STONE_DEPTH: u8 = 0x07;
const COND_HOLE: u8 = 0x08;
const COND_TEMPERATURE: u8 = 0x09;
const COND_VERTICAL_GRADIENT: u8 = 0x0A;
const COND_NOT: u8 = 0x0B;

impl SurfaceRule {
    pub fn encode(&self, dst: &mut BytesMut) {
        match self {
            Self::Sequence(rules) => {
                dst.put_u8(RULE_SEQUENCE);
                dst.put_u32_le(rules.len() as u32);
                for r in rules {
                    r.encode(dst);
                }
            }
            Self::Condition { if_true, then_run } => {
                dst.put_u8(RULE_CONDITION);
                if_true.encode(dst);
                then_run.encode(dst);
            }
            Self::Block(state_id) => {
                dst.put_u8(RULE_BLOCK);
                dst.put_u32_le(*state_id);
            }
            Self::Bandlands => {
                dst.put_u8(RULE_BANDLANDS);
            }
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, IrError> {
        match read_u8(src)? {
            RULE_SEQUENCE => {
                let count = read_u32(src)? as usize;
                let mut rules = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    rules.push(Self::decode(src)?);
                }
                Ok(Self::Sequence(rules))
            }
            RULE_CONDITION => {
                let if_true = SurfaceCondition::decode(src)?;
                let then_run = Box::new(Self::decode(src)?);
                Ok(Self::Condition { if_true, then_run })
            }
            RULE_BLOCK => Ok(Self::Block(read_u32(src)?)),
            RULE_BANDLANDS => Ok(Self::Bandlands),
            other => Err(IrError::UnknownTag(other)),
        }
    }
}

impl SurfaceCondition {
    pub fn encode(&self, dst: &mut BytesMut) {
        match self {
            Self::IsBiome(biomes) => {
                dst.put_u8(COND_IS_BIOME);
                dst.put_u32_le(biomes.len() as u32);
                for &b in biomes {
                    dst.put_u32_le(b);
                }
            }
            Self::YStartCheck {
                anchor,
                surface_depth_multiplier,
                add_stone_depth,
            } => {
                dst.put_u8(COND_Y_START_CHECK);
                anchor.encode(dst);
                dst.put_i32_le(*surface_depth_multiplier);
                dst.put_u8(u8::from(*add_stone_depth));
            }
            Self::Steep => dst.put_u8(COND_STEEP),
            Self::NoiseThreshold {
                noise_idx,
                min_threshold,
                max_threshold,
            } => {
                dst.put_u8(COND_NOISE_THRESHOLD);
                dst.put_u32_le(*noise_idx);
                dst.put_f64_le(*min_threshold);
                dst.put_f64_le(*max_threshold);
            }
            Self::AbovePreliminarySurface => dst.put_u8(COND_ABOVE_PRELIMINARY_SURFACE),
            Self::Water {
                offset,
                surface_depth_multiplier,
                add_stone_depth,
            } => {
                dst.put_u8(COND_WATER);
                dst.put_i32_le(*offset);
                dst.put_i32_le(*surface_depth_multiplier);
                dst.put_u8(u8::from(*add_stone_depth));
            }
            Self::StoneDepth {
                offset,
                add_surface_depth,
                secondary_depth_range,
                surface_type,
            } => {
                dst.put_u8(COND_STONE_DEPTH);
                dst.put_i32_le(*offset);
                dst.put_u8(u8::from(*add_surface_depth));
                dst.put_i32_le(*secondary_depth_range);
                dst.put_u8(*surface_type as u8);
            }
            Self::Hole => dst.put_u8(COND_HOLE),
            Self::Temperature => dst.put_u8(COND_TEMPERATURE),
            Self::VerticalGradient {
                random_name,
                true_at_and_below,
                false_at_and_above,
            } => {
                dst.put_u8(COND_VERTICAL_GRADIENT);
                write_str(dst, random_name);
                true_at_and_below.encode(dst);
                false_at_and_above.encode(dst);
            }
            Self::Not(inner) => {
                dst.put_u8(COND_NOT);
                inner.encode(dst);
            }
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, IrError> {
        match read_u8(src)? {
            COND_IS_BIOME => {
                let count = read_u32(src)? as usize;
                let mut biomes = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    biomes.push(read_u32(src)?);
                }
                Ok(Self::IsBiome(biomes))
            }
            COND_Y_START_CHECK => Ok(Self::YStartCheck {
                anchor: VerticalAnchor::decode(src)?,
                surface_depth_multiplier: read_i32(src)?,
                add_stone_depth: read_u8(src)? != 0,
            }),
            COND_STEEP => Ok(Self::Steep),
            COND_NOISE_THRESHOLD => Ok(Self::NoiseThreshold {
                noise_idx: read_u32(src)?,
                min_threshold: read_f64(src)?,
                max_threshold: read_f64(src)?,
            }),
            COND_ABOVE_PRELIMINARY_SURFACE => Ok(Self::AbovePreliminarySurface),
            COND_WATER => Ok(Self::Water {
                offset: read_i32(src)?,
                surface_depth_multiplier: read_i32(src)?,
                add_stone_depth: read_u8(src)? != 0,
            }),
            COND_STONE_DEPTH => Ok(Self::StoneDepth {
                offset: read_i32(src)?,
                add_surface_depth: read_u8(src)? != 0,
                secondary_depth_range: read_i32(src)?,
                surface_type: CaveSurface::from_u8(read_u8(src)?)?,
            }),
            COND_HOLE => Ok(Self::Hole),
            COND_TEMPERATURE => Ok(Self::Temperature),
            COND_VERTICAL_GRADIENT => Ok(Self::VerticalGradient {
                random_name: read_str(src)?,
                true_at_and_below: VerticalAnchor::decode(src)?,
                false_at_and_above: VerticalAnchor::decode(src)?,
            }),
            COND_NOT => Ok(Self::Not(Box::new(Self::decode(src)?))),
            other => Err(IrError::UnknownTag(other)),
        }
    }
}
