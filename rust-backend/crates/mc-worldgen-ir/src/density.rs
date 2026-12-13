//! `DensityFunction` DAG IR and little-endian binary codec matching the Java exporter.

use bytes::{Buf, BufMut, BytesMut};
use thiserror::Error;

/// Index into `NoiseRouterIr::nodes`.
pub type NodeId = u32;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("unexpected EOF reading IR: needed {needed}, had {remaining}")]
    UnexpectedEof { needed: usize, remaining: usize },
    #[error("unknown IR tag 0x{0:02x}")]
    UnknownTag(u8),
    #[error("invalid UTF-8 string in IR: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("invalid node reference {0} (node count {1})")]
    InvalidNodeRef(u32, usize),
    #[error("invalid noise reference {0} (noise count {1})")]
    InvalidNoiseRef(u32, usize),
    #[error("cyclic DAG detected at node {0}")]
    CycleDetected(u32),
}

/// Parameters defining a vanilla `NormalNoise.NoiseParameters`.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseParameters {
    pub first_octave: i32,
    pub amplitudes: Vec<f64>,
}

/// Rarity mapper variant for `WeirdScaledSampler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WeirdRarityType {
    /// `RarityValueMapper.TYPE1` (spaghetti 3D caves)
    Type1 = 0,
    /// `RarityValueMapper.TYPE2` (noodle/spaghetti roughness)
    Type2 = 1,
}

impl WeirdRarityType {
    pub fn from_u8(v: u8) -> Result<Self, IrError> {
        match v {
            0 => Ok(Self::Type1),
            1 => Ok(Self::Type2),
            other => Err(IrError::UnknownTag(other)),
        }
    }

    #[inline]
    pub fn map(self, input: f64) -> f64 {
        match self {
            Self::Type1 => {
                if input < -0.5 {
                    0.75
                } else if input < 0.0 {
                    1.0
                } else if input < 0.5 {
                    1.5
                } else {
                    2.0
                }
            }
            Self::Type2 => {
                if input < -0.75 {
                    0.5
                } else if input < -0.5 {
                    0.75
                } else if input < 0.5 {
                    1.0
                } else if input < 0.75 {
                    2.0
                } else {
                    3.0
                }
            }
        }
    }
}

/// Control point in a cubic Hermite [`SplineNode`].
#[derive(Debug, Clone, PartialEq)]
pub struct SplinePoint {
    pub location: f32,
    pub value: SplineNode,
    pub derivative: f32,
}

/// Recursive `CubicSpline` IR node.
#[derive(Debug, Clone, PartialEq)]
pub enum SplineNode {
    Constant(f32),
    Multipoint {
        coordinate: NodeId,
        points: Vec<SplinePoint>,
    },
}

/// Complete set of vanilla 1.21.1 `DensityFunction` DAG nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum DensityNode {
    Constant(f64),
    Noise {
        noise_idx: u32,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedNoise {
        shift_x: NodeId,
        shift_y: NodeId,
        shift_z: NodeId,
        xz_scale: f64,
        y_scale: f64,
        noise_idx: u32,
    },
    ShiftA {
        noise_idx: u32,
    },
    ShiftB {
        noise_idx: u32,
    },
    Shift {
        noise_idx: u32,
    },
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Min(NodeId, NodeId),
    Max(NodeId, NodeId),
    Clamp {
        input: NodeId,
        min: f64,
        max: f64,
    },
    Abs(NodeId),
    Square(NodeId),
    Cube(NodeId),
    HalfNegative(NodeId),
    QuarterNegative(NodeId),
    Squeeze(NodeId),
    Interpolated(NodeId),
    FlatCache(NodeId),
    Cache2D(NodeId),
    CacheOnce(NodeId),
    CacheAllInCell(NodeId),
    YClampedGradient {
        from_y: i32,
        to_y: i32,
        from_value: f64,
        to_value: f64,
    },
    WeirdScaledSampler {
        input: NodeId,
        noise_idx: u32,
        rarity_type: WeirdRarityType,
    },
    RangeChoice {
        input: NodeId,
        min_inclusive: f64,
        max_exclusive: f64,
        when_in_range: NodeId,
        when_out_of_range: NodeId,
    },
    Spline(SplineNode),
    BlendedNoise {
        xz_scale: f64,
        y_scale: f64,
        xz_factor: f64,
        y_factor: f64,
        smear_scale_multiplier: f64,
    },
    EndIslands,
    BlendAlpha,
    BlendOffset,
    BlendDensity(NodeId),
}

// Binary wire tags matching Java `WorldGenContextExporter`
pub const TAG_CONSTANT: u8 = 0x01;
pub const TAG_NOISE: u8 = 0x02;
pub const TAG_SHIFTED_NOISE: u8 = 0x03;
pub const TAG_SHIFT_A: u8 = 0x04;
pub const TAG_SHIFT_B: u8 = 0x05;
pub const TAG_SHIFT: u8 = 0x06;
pub const TAG_ADD: u8 = 0x07;
pub const TAG_MUL: u8 = 0x08;
pub const TAG_MIN: u8 = 0x09;
pub const TAG_MAX: u8 = 0x0A;
pub const TAG_CLAMP: u8 = 0x0B;
pub const TAG_ABS: u8 = 0x0C;
pub const TAG_SQUARE: u8 = 0x0D;
pub const TAG_CUBE: u8 = 0x0E;
pub const TAG_HALF_NEGATIVE: u8 = 0x0F;
pub const TAG_QUARTER_NEGATIVE: u8 = 0x10;
pub const TAG_SQUEEZE: u8 = 0x11;
pub const TAG_INTERPOLATED: u8 = 0x12;
pub const TAG_FLAT_CACHE: u8 = 0x13;
pub const TAG_CACHE_2D: u8 = 0x14;
pub const TAG_CACHE_ONCE: u8 = 0x15;
pub const TAG_CACHE_ALL_IN_CELL: u8 = 0x16;
pub const TAG_Y_CLAMPED_GRADIENT: u8 = 0x17;
pub const TAG_WEIRD_SCALED_SAMPLER: u8 = 0x18;
pub const TAG_RANGE_CHOICE: u8 = 0x19;
pub const TAG_SPLINE: u8 = 0x1A;
pub const TAG_BLENDED_NOISE: u8 = 0x1B;
pub const TAG_END_ISLANDS: u8 = 0x1C;
pub const TAG_BLEND_ALPHA: u8 = 0x1D;
pub const TAG_BLEND_OFFSET: u8 = 0x1E;
pub const TAG_BLEND_DENSITY: u8 = 0x1F;

/// Complete exported `NoiseRouter` DAG plus noise parameter table.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseRouterIr {
    pub noises: Vec<(String, NoiseParameters)>,
    pub nodes: Vec<DensityNode>,
    pub barrier: NodeId,
    pub fluid_level_floodedness: NodeId,
    pub fluid_level_spread: NodeId,
    pub lava: NodeId,
    pub temperature: NodeId,
    pub vegetation: NodeId,
    pub continents: NodeId,
    pub erosion: NodeId,
    pub depth: NodeId,
    pub ridges: NodeId,
    pub initial_density_without_jaggedness: NodeId,
    pub final_density: NodeId,
    pub vein_toggle: NodeId,
    pub vein_ridged: NodeId,
    pub vein_gap: NodeId,
}

impl NoiseRouterIr {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.noises.len() as u32);
        for (name, params) in &self.noises {
            write_str(dst, name);
            dst.put_i32_le(params.first_octave);
            dst.put_u32_le(params.amplitudes.len() as u32);
            for &amp in &params.amplitudes {
                dst.put_f64_le(amp);
            }
        }

        dst.put_u32_le(self.nodes.len() as u32);
        for node in &self.nodes {
            encode_node(node, dst);
        }

        for root in self.root_ids() {
            dst.put_u32_le(root);
        }
    }

    pub fn decode(mut src: &[u8]) -> Result<Self, IrError> {
        let noise_count = read_u32(&mut src)? as usize;
        let mut noises = Vec::with_capacity(noise_count.min(1024));
        for _ in 0..noise_count {
            let name = read_str(&mut src)?;
            let first_octave = read_i32(&mut src)?;
            let amp_len = read_u32(&mut src)? as usize;
            let mut amplitudes = Vec::with_capacity(amp_len.min(64));
            for _ in 0..amp_len {
                amplitudes.push(read_f64(&mut src)?);
            }
            noises.push((
                name,
                NoiseParameters {
                    first_octave,
                    amplitudes,
                },
            ));
        }

        let node_count = read_u32(&mut src)? as usize;
        let mut nodes = Vec::with_capacity(node_count.min(65536));
        for _ in 0..node_count {
            nodes.push(decode_node(&mut src)?);
        }

        let router = Self {
            noises,
            nodes,
            barrier: read_u32(&mut src)?,
            fluid_level_floodedness: read_u32(&mut src)?,
            fluid_level_spread: read_u32(&mut src)?,
            lava: read_u32(&mut src)?,
            temperature: read_u32(&mut src)?,
            vegetation: read_u32(&mut src)?,
            continents: read_u32(&mut src)?,
            erosion: read_u32(&mut src)?,
            depth: read_u32(&mut src)?,
            ridges: read_u32(&mut src)?,
            initial_density_without_jaggedness: read_u32(&mut src)?,
            final_density: read_u32(&mut src)?,
            vein_toggle: read_u32(&mut src)?,
            vein_ridged: read_u32(&mut src)?,
            vein_gap: read_u32(&mut src)?,
        };
        router.validate()?;
        Ok(router)
    }

    pub fn root_ids(&self) -> [NodeId; 15] {
        [
            self.barrier,
            self.fluid_level_floodedness,
            self.fluid_level_spread,
            self.lava,
            self.temperature,
            self.vegetation,
            self.continents,
            self.erosion,
            self.depth,
            self.ridges,
            self.initial_density_without_jaggedness,
            self.final_density,
            self.vein_toggle,
            self.vein_ridged,
            self.vein_gap,
        ]
    }

    pub fn validate(&self) -> Result<(), IrError> {
        let n = self.nodes.len();
        let m = self.noises.len();
        let check_node = |id: NodeId| {
            if (id as usize) >= n {
                Err(IrError::InvalidNodeRef(id, n))
            } else {
                Ok(())
            }
        };
        let check_noise = |id: u32| {
            if (id as usize) >= m {
                Err(IrError::InvalidNoiseRef(id, m))
            } else {
                Ok(())
            }
        };

        for root in self.root_ids() {
            check_node(root)?;
        }
        for node in &self.nodes {
            match node {
                DensityNode::Constant(_)
                | DensityNode::YClampedGradient { .. }
                | DensityNode::BlendedNoise { .. }
                | DensityNode::EndIslands
                | DensityNode::BlendAlpha
                | DensityNode::BlendOffset => {}
                DensityNode::Noise { noise_idx, .. }
                | DensityNode::ShiftA { noise_idx }
                | DensityNode::ShiftB { noise_idx }
                | DensityNode::Shift { noise_idx } => check_noise(*noise_idx)?,
                DensityNode::ShiftedNoise {
                    shift_x,
                    shift_y,
                    shift_z,
                    noise_idx,
                    ..
                } => {
                    check_node(*shift_x)?;
                    check_node(*shift_y)?;
                    check_node(*shift_z)?;
                    check_noise(*noise_idx)?;
                }
                DensityNode::Add(a, b)
                | DensityNode::Mul(a, b)
                | DensityNode::Min(a, b)
                | DensityNode::Max(a, b) => {
                    check_node(*a)?;
                    check_node(*b)?;
                }
                DensityNode::Clamp { input, .. }
                | DensityNode::Abs(input)
                | DensityNode::Square(input)
                | DensityNode::Cube(input)
                | DensityNode::HalfNegative(input)
                | DensityNode::QuarterNegative(input)
                | DensityNode::Squeeze(input)
                | DensityNode::Interpolated(input)
                | DensityNode::FlatCache(input)
                | DensityNode::Cache2D(input)
                | DensityNode::CacheOnce(input)
                | DensityNode::CacheAllInCell(input)
                | DensityNode::BlendDensity(input) => check_node(*input)?,
                DensityNode::WeirdScaledSampler {
                    input, noise_idx, ..
                } => {
                    check_node(*input)?;
                    check_noise(*noise_idx)?;
                }
                DensityNode::RangeChoice {
                    input,
                    when_in_range,
                    when_out_of_range,
                    ..
                } => {
                    check_node(*input)?;
                    check_node(*when_in_range)?;
                    check_node(*when_out_of_range)?;
                }
                DensityNode::Spline(sp) => validate_spline(sp, n)?,
            }
        }
        Ok(())
    }
}

fn validate_spline(sp: &SplineNode, node_count: usize) -> Result<(), IrError> {
    if let SplineNode::Multipoint { coordinate, points } = sp {
        if (*coordinate as usize) >= node_count {
            return Err(IrError::InvalidNodeRef(*coordinate, node_count));
        }
        for p in points {
            validate_spline(&p.value, node_count)?;
        }
    }
    Ok(())
}

fn encode_spline(sp: &SplineNode, dst: &mut BytesMut) {
    match sp {
        SplineNode::Constant(v) => {
            dst.put_u8(0);
            dst.put_f32_le(*v);
        }
        SplineNode::Multipoint { coordinate, points } => {
            dst.put_u8(1);
            dst.put_u32_le(*coordinate);
            dst.put_u16_le(points.len() as u16);
            for p in points {
                dst.put_f32_le(p.location);
                dst.put_f32_le(p.derivative);
                encode_spline(&p.value, dst);
            }
        }
    }
}

fn decode_spline(src: &mut &[u8]) -> Result<SplineNode, IrError> {
    match read_u8(src)? {
        0 => Ok(SplineNode::Constant(read_f32(src)?)),
        1 => {
            let coordinate = read_u32(src)?;
            let count = read_u16(src)? as usize;
            let mut points = Vec::with_capacity(count);
            for _ in 0..count {
                let location = read_f32(src)?;
                let derivative = read_f32(src)?;
                let value = decode_spline(src)?;
                points.push(SplinePoint {
                    location,
                    value,
                    derivative,
                });
            }
            Ok(SplineNode::Multipoint { coordinate, points })
        }
        other => Err(IrError::UnknownTag(other)),
    }
}

fn encode_node(node: &DensityNode, dst: &mut BytesMut) {
    match node {
        DensityNode::Constant(v) => {
            dst.put_u8(TAG_CONSTANT);
            dst.put_f64_le(*v);
        }
        DensityNode::Noise {
            noise_idx,
            xz_scale,
            y_scale,
        } => {
            dst.put_u8(TAG_NOISE);
            dst.put_u32_le(*noise_idx);
            dst.put_f64_le(*xz_scale);
            dst.put_f64_le(*y_scale);
        }
        DensityNode::ShiftedNoise {
            shift_x,
            shift_y,
            shift_z,
            xz_scale,
            y_scale,
            noise_idx,
        } => {
            dst.put_u8(TAG_SHIFTED_NOISE);
            dst.put_u32_le(*shift_x);
            dst.put_u32_le(*shift_y);
            dst.put_u32_le(*shift_z);
            dst.put_f64_le(*xz_scale);
            dst.put_f64_le(*y_scale);
            dst.put_u32_le(*noise_idx);
        }
        DensityNode::ShiftA { noise_idx } => {
            dst.put_u8(TAG_SHIFT_A);
            dst.put_u32_le(*noise_idx);
        }
        DensityNode::ShiftB { noise_idx } => {
            dst.put_u8(TAG_SHIFT_B);
            dst.put_u32_le(*noise_idx);
        }
        DensityNode::Shift { noise_idx } => {
            dst.put_u8(TAG_SHIFT);
            dst.put_u32_le(*noise_idx);
        }
        DensityNode::Add(a, b) => {
            dst.put_u8(TAG_ADD);
            dst.put_u32_le(*a);
            dst.put_u32_le(*b);
        }
        DensityNode::Mul(a, b) => {
            dst.put_u8(TAG_MUL);
            dst.put_u32_le(*a);
            dst.put_u32_le(*b);
        }
        DensityNode::Min(a, b) => {
            dst.put_u8(TAG_MIN);
            dst.put_u32_le(*a);
            dst.put_u32_le(*b);
        }
        DensityNode::Max(a, b) => {
            dst.put_u8(TAG_MAX);
            dst.put_u32_le(*a);
            dst.put_u32_le(*b);
        }
        DensityNode::Clamp { input, min, max } => {
            dst.put_u8(TAG_CLAMP);
            dst.put_u32_le(*input);
            dst.put_f64_le(*min);
            dst.put_f64_le(*max);
        }
        DensityNode::Abs(a) => {
            dst.put_u8(TAG_ABS);
            dst.put_u32_le(*a);
        }
        DensityNode::Square(a) => {
            dst.put_u8(TAG_SQUARE);
            dst.put_u32_le(*a);
        }
        DensityNode::Cube(a) => {
            dst.put_u8(TAG_CUBE);
            dst.put_u32_le(*a);
        }
        DensityNode::HalfNegative(a) => {
            dst.put_u8(TAG_HALF_NEGATIVE);
            dst.put_u32_le(*a);
        }
        DensityNode::QuarterNegative(a) => {
            dst.put_u8(TAG_QUARTER_NEGATIVE);
            dst.put_u32_le(*a);
        }
        DensityNode::Squeeze(a) => {
            dst.put_u8(TAG_SQUEEZE);
            dst.put_u32_le(*a);
        }
        DensityNode::Interpolated(a) => {
            dst.put_u8(TAG_INTERPOLATED);
            dst.put_u32_le(*a);
        }
        DensityNode::FlatCache(a) => {
            dst.put_u8(TAG_FLAT_CACHE);
            dst.put_u32_le(*a);
        }
        DensityNode::Cache2D(a) => {
            dst.put_u8(TAG_CACHE_2D);
            dst.put_u32_le(*a);
        }
        DensityNode::CacheOnce(a) => {
            dst.put_u8(TAG_CACHE_ONCE);
            dst.put_u32_le(*a);
        }
        DensityNode::CacheAllInCell(a) => {
            dst.put_u8(TAG_CACHE_ALL_IN_CELL);
            dst.put_u32_le(*a);
        }
        DensityNode::YClampedGradient {
            from_y,
            to_y,
            from_value,
            to_value,
        } => {
            dst.put_u8(TAG_Y_CLAMPED_GRADIENT);
            dst.put_i32_le(*from_y);
            dst.put_i32_le(*to_y);
            dst.put_f64_le(*from_value);
            dst.put_f64_le(*to_value);
        }
        DensityNode::WeirdScaledSampler {
            input,
            noise_idx,
            rarity_type,
        } => {
            dst.put_u8(TAG_WEIRD_SCALED_SAMPLER);
            dst.put_u32_le(*input);
            dst.put_u32_le(*noise_idx);
            dst.put_u8(*rarity_type as u8);
        }
        DensityNode::RangeChoice {
            input,
            min_inclusive,
            max_exclusive,
            when_in_range,
            when_out_of_range,
        } => {
            dst.put_u8(TAG_RANGE_CHOICE);
            dst.put_u32_le(*input);
            dst.put_f64_le(*min_inclusive);
            dst.put_f64_le(*max_exclusive);
            dst.put_u32_le(*when_in_range);
            dst.put_u32_le(*when_out_of_range);
        }
        DensityNode::Spline(sp) => {
            dst.put_u8(TAG_SPLINE);
            encode_spline(sp, dst);
        }
        DensityNode::BlendedNoise {
            xz_scale,
            y_scale,
            xz_factor,
            y_factor,
            smear_scale_multiplier,
        } => {
            dst.put_u8(TAG_BLENDED_NOISE);
            dst.put_f64_le(*xz_scale);
            dst.put_f64_le(*y_scale);
            dst.put_f64_le(*xz_factor);
            dst.put_f64_le(*y_factor);
            dst.put_f64_le(*smear_scale_multiplier);
        }
        DensityNode::EndIslands => dst.put_u8(TAG_END_ISLANDS),
        DensityNode::BlendAlpha => dst.put_u8(TAG_BLEND_ALPHA),
        DensityNode::BlendOffset => dst.put_u8(TAG_BLEND_OFFSET),
        DensityNode::BlendDensity(a) => {
            dst.put_u8(TAG_BLEND_DENSITY);
            dst.put_u32_le(*a);
        }
    }
}

fn decode_node(src: &mut &[u8]) -> Result<DensityNode, IrError> {
    let tag = read_u8(src)?;
    match tag {
        TAG_CONSTANT => Ok(DensityNode::Constant(read_f64(src)?)),
        TAG_NOISE => Ok(DensityNode::Noise {
            noise_idx: read_u32(src)?,
            xz_scale: read_f64(src)?,
            y_scale: read_f64(src)?,
        }),
        TAG_SHIFTED_NOISE => Ok(DensityNode::ShiftedNoise {
            shift_x: read_u32(src)?,
            shift_y: read_u32(src)?,
            shift_z: read_u32(src)?,
            xz_scale: read_f64(src)?,
            y_scale: read_f64(src)?,
            noise_idx: read_u32(src)?,
        }),
        TAG_SHIFT_A => Ok(DensityNode::ShiftA {
            noise_idx: read_u32(src)?,
        }),
        TAG_SHIFT_B => Ok(DensityNode::ShiftB {
            noise_idx: read_u32(src)?,
        }),
        TAG_SHIFT => Ok(DensityNode::Shift {
            noise_idx: read_u32(src)?,
        }),
        TAG_ADD => Ok(DensityNode::Add(read_u32(src)?, read_u32(src)?)),
        TAG_MUL => Ok(DensityNode::Mul(read_u32(src)?, read_u32(src)?)),
        TAG_MIN => Ok(DensityNode::Min(read_u32(src)?, read_u32(src)?)),
        TAG_MAX => Ok(DensityNode::Max(read_u32(src)?, read_u32(src)?)),
        TAG_CLAMP => Ok(DensityNode::Clamp {
            input: read_u32(src)?,
            min: read_f64(src)?,
            max: read_f64(src)?,
        }),
        TAG_ABS => Ok(DensityNode::Abs(read_u32(src)?)),
        TAG_SQUARE => Ok(DensityNode::Square(read_u32(src)?)),
        TAG_CUBE => Ok(DensityNode::Cube(read_u32(src)?)),
        TAG_HALF_NEGATIVE => Ok(DensityNode::HalfNegative(read_u32(src)?)),
        TAG_QUARTER_NEGATIVE => Ok(DensityNode::QuarterNegative(read_u32(src)?)),
        TAG_SQUEEZE => Ok(DensityNode::Squeeze(read_u32(src)?)),
        TAG_INTERPOLATED => Ok(DensityNode::Interpolated(read_u32(src)?)),
        TAG_FLAT_CACHE => Ok(DensityNode::FlatCache(read_u32(src)?)),
        TAG_CACHE_2D => Ok(DensityNode::Cache2D(read_u32(src)?)),
        TAG_CACHE_ONCE => Ok(DensityNode::CacheOnce(read_u32(src)?)),
        TAG_CACHE_ALL_IN_CELL => Ok(DensityNode::CacheAllInCell(read_u32(src)?)),
        TAG_Y_CLAMPED_GRADIENT => Ok(DensityNode::YClampedGradient {
            from_y: read_i32(src)?,
            to_y: read_i32(src)?,
            from_value: read_f64(src)?,
            to_value: read_f64(src)?,
        }),
        TAG_WEIRD_SCALED_SAMPLER => Ok(DensityNode::WeirdScaledSampler {
            input: read_u32(src)?,
            noise_idx: read_u32(src)?,
            rarity_type: WeirdRarityType::from_u8(read_u8(src)?)?,
        }),
        TAG_RANGE_CHOICE => Ok(DensityNode::RangeChoice {
            input: read_u32(src)?,
            min_inclusive: read_f64(src)?,
            max_exclusive: read_f64(src)?,
            when_in_range: read_u32(src)?,
            when_out_of_range: read_u32(src)?,
        }),
        TAG_SPLINE => Ok(DensityNode::Spline(decode_spline(src)?)),
        TAG_BLENDED_NOISE => Ok(DensityNode::BlendedNoise {
            xz_scale: read_f64(src)?,
            y_scale: read_f64(src)?,
            xz_factor: read_f64(src)?,
            y_factor: read_f64(src)?,
            smear_scale_multiplier: read_f64(src)?,
        }),
        TAG_END_ISLANDS => Ok(DensityNode::EndIslands),
        TAG_BLEND_ALPHA => Ok(DensityNode::BlendAlpha),
        TAG_BLEND_OFFSET => Ok(DensityNode::BlendOffset),
        TAG_BLEND_DENSITY => Ok(DensityNode::BlendDensity(read_u32(src)?)),
        other => Err(IrError::UnknownTag(other)),
    }
}

pub(crate) fn ensure(src: &[u8], needed: usize) -> Result<(), IrError> {
    if src.len() < needed {
        Err(IrError::UnexpectedEof {
            needed,
            remaining: src.len(),
        })
    } else {
        Ok(())
    }
}

pub(crate) fn read_u8(src: &mut &[u8]) -> Result<u8, IrError> {
    ensure(src, 1)?;
    Ok(src.get_u8())
}

pub(crate) fn read_u16(src: &mut &[u8]) -> Result<u16, IrError> {
    ensure(src, 2)?;
    Ok(src.get_u16_le())
}

pub(crate) fn read_u32(src: &mut &[u8]) -> Result<u32, IrError> {
    ensure(src, 4)?;
    Ok(src.get_u32_le())
}

pub(crate) fn read_i32(src: &mut &[u8]) -> Result<i32, IrError> {
    ensure(src, 4)?;
    Ok(src.get_i32_le())
}

pub(crate) fn read_f32(src: &mut &[u8]) -> Result<f32, IrError> {
    ensure(src, 4)?;
    Ok(src.get_f32_le())
}

pub(crate) fn read_f64(src: &mut &[u8]) -> Result<f64, IrError> {
    ensure(src, 8)?;
    Ok(src.get_f64_le())
}

pub(crate) fn write_str(dst: &mut BytesMut, s: &str) {
    let bytes = s.as_bytes();
    dst.put_u16_le(bytes.len() as u16);
    dst.put_slice(bytes);
}

pub(crate) fn read_str(src: &mut &[u8]) -> Result<String, IrError> {
    let len = read_u16(src)? as usize;
    ensure(src, len)?;
    let bytes = src[..len].to_vec();
    *src = &src[len..];
    Ok(String::from_utf8(bytes)?)
}
