//! Optimizing compiler for `DensityFunction` DAGs:
//! 1. Constant folding (strict IEEE 754 evaluation of constant sub-expressions)
//! 2. Common Subexpression Elimination (CSE) via canonical structural hashing
//! 3. Topological lowering into a flat register-based bytecode program with cache hints.

use ahash::AHashMap;

use crate::density::{
    DensityNode, IrError, NodeId, NoiseRouterIr, SplineNode, SplinePoint, WeirdRarityType,
};

/// Caching hint attached to a bytecode instruction for the SIMD evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheHint {
    None,
    FlatCache,
    Cache2D,
    CacheOnce,
    CacheAllInCell,
    Interpolated,
}

/// Flat register-based bytecode instruction evaluated in topological order.
///
/// Instruction `i` writes its result into register `i`.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Constant(f64),
    Noise {
        noise_idx: u32,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedNoise {
        shift_x: u32,
        shift_y: u32,
        shift_z: u32,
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
    Add(u32, u32),
    Mul(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    Clamp {
        input: u32,
        min: f64,
        max: f64,
    },
    Abs(u32),
    Square(u32),
    Cube(u32),
    HalfNegative(u32),
    QuarterNegative(u32),
    Squeeze(u32),
    YClampedGradient {
        from_y: i32,
        to_y: i32,
        from_value: f64,
        to_value: f64,
    },
    WeirdScaledSampler {
        input: u32,
        noise_idx: u32,
        rarity_type: WeirdRarityType,
    },
    RangeChoice {
        input: u32,
        min_inclusive: f64,
        max_exclusive: f64,
        when_in_range: u32,
        when_out_of_range: u32,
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
    BlendDensity(u32),
}

/// Single flat instruction paired with its cache scope hint.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInst {
    pub op: Op,
    pub cache_hint: CacheHint,
}

/// Flat register bytecode program produced by [`compile_router`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProgram {
    pub instructions: Vec<CompiledInst>,
}

/// Optimized `NoiseRouter` with register indices for each of the 15 vanilla outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledRouter {
    pub program: CompiledProgram,
    pub barrier: u32,
    pub fluid_level_floodedness: u32,
    pub fluid_level_spread: u32,
    pub lava: u32,
    pub temperature: u32,
    pub vegetation: u32,
    pub continents: u32,
    pub erosion: u32,
    pub depth: u32,
    pub ridges: u32,
    pub initial_density_without_jaggedness: u32,
    pub final_density: u32,
    pub vein_toggle: u32,
    pub vein_ridged: u32,
    pub vein_gap: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CseKey {
    Constant(u64),
    Noise(u32, u64, u64),
    ShiftedNoise(u32, u32, u32, u64, u64, u32),
    ShiftA(u32),
    ShiftB(u32),
    Shift(u32),
    Add(u32, u32),
    Mul(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    Clamp(u32, u64, u64),
    Abs(u32),
    Square(u32),
    Cube(u32),
    HalfNegative(u32),
    QuarterNegative(u32),
    Squeeze(u32),
    YClampedGradient(i32, i32, u64, u64),
    WeirdScaledSampler(u32, u32, WeirdRarityType),
    RangeChoice(u32, u64, u64, u32, u32),
    BlendedNoise(u64, u64, u64, u64, u64),
    EndIslands,
    BlendAlpha,
    BlendOffset,
    BlendDensity(u32),
}

struct Compiler<'a> {
    nodes: &'a [DensityNode],
    /// Maps input DAG NodeId -> compiled register index.
    memo: Vec<Option<u32>>,
    /// Cycle detection stack.
    visiting: Vec<bool>,
    /// Structural CSE table (key, cache_hint) -> register index.
    cse: AHashMap<(CseKey, CacheHint), u32>,
    instructions: Vec<CompiledInst>,
}

impl<'a> Compiler<'a> {
    fn new(nodes: &'a [DensityNode]) -> Self {
        let len = nodes.len();
        Self {
            nodes,
            memo: vec![None; len],
            visiting: vec![false; len],
            cse: AHashMap::with_capacity(len),
            instructions: Vec::with_capacity(len),
        }
    }

    fn const_val(&self, reg: u32) -> Option<f64> {
        match self.instructions[reg as usize].op {
            Op::Constant(v) => Some(v),
            _ => None,
        }
    }

    fn emit(&mut self, op: Op, cache_hint: CacheHint) -> u32 {
        if let Some(key) = cse_key(&op) {
            if let Some(&existing) = self.cse.get(&(key.clone(), cache_hint)) {
                return existing;
            }
            let reg = self.instructions.len() as u32;
            self.instructions.push(CompiledInst { op, cache_hint });
            self.cse.insert((key, cache_hint), reg);
            reg
        } else {
            let reg = self.instructions.len() as u32;
            self.instructions.push(CompiledInst { op, cache_hint });
            reg
        }
    }

    fn compile_spline(&mut self, sp: &SplineNode) -> Result<SplineNode, IrError> {
        match sp {
            SplineNode::Constant(v) => Ok(SplineNode::Constant(*v)),
            SplineNode::Multipoint { coordinate, points } => {
                let coord_reg = self.compile_node(*coordinate, CacheHint::None)?;
                let mut out_points = Vec::with_capacity(points.len());
                for p in points {
                    out_points.push(SplinePoint {
                        location: p.location,
                        value: self.compile_spline(&p.value)?,
                        derivative: p.derivative,
                    });
                }
                Ok(SplineNode::Multipoint {
                    coordinate: coord_reg,
                    points: out_points,
                })
            }
        }
    }

    fn compile_node(&mut self, id: NodeId, inherited_hint: CacheHint) -> Result<u32, IrError> {
        let idx = id as usize;
        if idx >= self.nodes.len() {
            return Err(IrError::InvalidNodeRef(id, self.nodes.len()));
        }
        if inherited_hint == CacheHint::None {
            if let Some(reg) = self.memo[idx] {
                return Ok(reg);
            }
        }
        if self.visiting[idx] {
            return Err(IrError::CycleDetected(id));
        }
        self.visiting[idx] = true;

        let reg = match &self.nodes[idx] {
            DensityNode::Constant(v) => self.emit(Op::Constant(*v), CacheHint::None),
            DensityNode::Noise {
                noise_idx,
                xz_scale,
                y_scale,
            } => self.emit(
                Op::Noise {
                    noise_idx: *noise_idx,
                    xz_scale: *xz_scale,
                    y_scale: *y_scale,
                },
                inherited_hint,
            ),
            DensityNode::ShiftedNoise {
                shift_x,
                shift_y,
                shift_z,
                xz_scale,
                y_scale,
                noise_idx,
            } => {
                let sx = self.compile_node(*shift_x, CacheHint::None)?;
                let sy = self.compile_node(*shift_y, CacheHint::None)?;
                let sz = self.compile_node(*shift_z, CacheHint::None)?;
                self.emit(
                    Op::ShiftedNoise {
                        shift_x: sx,
                        shift_y: sy,
                        shift_z: sz,
                        xz_scale: *xz_scale,
                        y_scale: *y_scale,
                        noise_idx: *noise_idx,
                    },
                    inherited_hint,
                )
            }
            DensityNode::ShiftA { noise_idx } => self.emit(
                Op::ShiftA {
                    noise_idx: *noise_idx,
                },
                inherited_hint,
            ),
            DensityNode::ShiftB { noise_idx } => self.emit(
                Op::ShiftB {
                    noise_idx: *noise_idx,
                },
                inherited_hint,
            ),
            DensityNode::Shift { noise_idx } => self.emit(
                Op::Shift {
                    noise_idx: *noise_idx,
                },
                inherited_hint,
            ),
            DensityNode::Add(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None)?;
                let rb = self.compile_node(*b, CacheHint::None)?;
                match (self.const_val(ra), self.const_val(rb)) {
                    (Some(ca), Some(cb)) => self.emit(Op::Constant(ca + cb), CacheHint::None),
                    (Some(0.0), None) => rb,
                    (None, Some(0.0)) => ra,
                    _ => {
                        let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                        self.emit(Op::Add(lo, hi), inherited_hint)
                    }
                }
            }
            DensityNode::Mul(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None)?;
                let rb = self.compile_node(*b, CacheHint::None)?;
                match (self.const_val(ra), self.const_val(rb)) {
                    (Some(ca), Some(cb)) => self.emit(Op::Constant(ca * cb), CacheHint::None),
                    (Some(0.0), _) | (_, Some(0.0)) => {
                        self.emit(Op::Constant(0.0), CacheHint::None)
                    }
                    (Some(1.0), None) => rb,
                    (None, Some(1.0)) => ra,
                    _ => {
                        let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                        self.emit(Op::Mul(lo, hi), inherited_hint)
                    }
                }
            }
            DensityNode::Min(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None)?;
                let rb = self.compile_node(*b, CacheHint::None)?;
                if let (Some(ca), Some(cb)) = (self.const_val(ra), self.const_val(rb)) {
                    self.emit(Op::Constant(ca.min(cb)), CacheHint::None)
                } else {
                    let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                    self.emit(Op::Min(lo, hi), inherited_hint)
                }
            }
            DensityNode::Max(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None)?;
                let rb = self.compile_node(*b, CacheHint::None)?;
                if let (Some(ca), Some(cb)) = (self.const_val(ra), self.const_val(rb)) {
                    self.emit(Op::Constant(ca.max(cb)), CacheHint::None)
                } else {
                    let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                    self.emit(Op::Max(lo, hi), inherited_hint)
                }
            }
            DensityNode::Clamp { input, min, max } => {
                let r = self.compile_node(*input, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c.clamp(*min, *max)), CacheHint::None)
                } else {
                    self.emit(
                        Op::Clamp {
                            input: r,
                            min: *min,
                            max: *max,
                        },
                        inherited_hint,
                    )
                }
            }
            DensityNode::Abs(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c.abs()), CacheHint::None)
                } else {
                    self.emit(Op::Abs(r), inherited_hint)
                }
            }
            DensityNode::Square(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c * c), CacheHint::None)
                } else {
                    self.emit(Op::Square(r), inherited_hint)
                }
            }
            DensityNode::Cube(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c * c * c), CacheHint::None)
                } else {
                    self.emit(Op::Cube(r), inherited_hint)
                }
            }
            DensityNode::HalfNegative(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    let v = if c > 0.0 { c } else { c * 0.5 };
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::HalfNegative(r), inherited_hint)
                }
            }
            DensityNode::QuarterNegative(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    let v = if c > 0.0 { c } else { c * 0.25 };
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::QuarterNegative(r), inherited_hint)
                }
            }
            DensityNode::Squeeze(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                if let Some(c) = self.const_val(r) {
                    let cl = c.clamp(-1.0, 1.0);
                    let v = cl / 2.0 - cl * cl * cl / 24.0;
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::Squeeze(r), inherited_hint)
                }
            }
            DensityNode::Interpolated(a) => self.compile_node(*a, CacheHint::Interpolated)?,
            DensityNode::FlatCache(a) => self.compile_node(*a, CacheHint::FlatCache)?,
            DensityNode::Cache2D(a) => self.compile_node(*a, CacheHint::Cache2D)?,
            DensityNode::CacheOnce(a) => self.compile_node(*a, CacheHint::CacheOnce)?,
            DensityNode::CacheAllInCell(a) => self.compile_node(*a, CacheHint::CacheAllInCell)?,
            DensityNode::YClampedGradient {
                from_y,
                to_y,
                from_value,
                to_value,
            } => self.emit(
                Op::YClampedGradient {
                    from_y: *from_y,
                    to_y: *to_y,
                    from_value: *from_value,
                    to_value: *to_value,
                },
                inherited_hint,
            ),
            DensityNode::WeirdScaledSampler {
                input,
                noise_idx,
                rarity_type,
            } => {
                let r = self.compile_node(*input, CacheHint::None)?;
                self.emit(
                    Op::WeirdScaledSampler {
                        input: r,
                        noise_idx: *noise_idx,
                        rarity_type: *rarity_type,
                    },
                    inherited_hint,
                )
            }
            DensityNode::RangeChoice {
                input,
                min_inclusive,
                max_exclusive,
                when_in_range,
                when_out_of_range,
            } => {
                let ri = self.compile_node(*input, CacheHint::None)?;
                let rin = self.compile_node(*when_in_range, CacheHint::None)?;
                let rout = self.compile_node(*when_out_of_range, CacheHint::None)?;
                if let Some(c) = self.const_val(ri) {
                    if c >= *min_inclusive && c < *max_exclusive {
                        rin
                    } else {
                        rout
                    }
                } else {
                    self.emit(
                        Op::RangeChoice {
                            input: ri,
                            min_inclusive: *min_inclusive,
                            max_exclusive: *max_exclusive,
                            when_in_range: rin,
                            when_out_of_range: rout,
                        },
                        inherited_hint,
                    )
                }
            }
            DensityNode::Spline(sp) => {
                let compiled_sp = self.compile_spline(sp)?;
                self.emit(Op::Spline(compiled_sp), inherited_hint)
            }
            DensityNode::BlendedNoise {
                xz_scale,
                y_scale,
                xz_factor,
                y_factor,
                smear_scale_multiplier,
            } => self.emit(
                Op::BlendedNoise {
                    xz_scale: *xz_scale,
                    y_scale: *y_scale,
                    xz_factor: *xz_factor,
                    y_factor: *y_factor,
                    smear_scale_multiplier: *smear_scale_multiplier,
                },
                inherited_hint,
            ),
            DensityNode::EndIslands => self.emit(Op::EndIslands, inherited_hint),
            DensityNode::BlendAlpha => self.emit(Op::BlendAlpha, inherited_hint),
            DensityNode::BlendOffset => self.emit(Op::BlendOffset, inherited_hint),
            DensityNode::BlendDensity(a) => {
                let r = self.compile_node(*a, CacheHint::None)?;
                self.emit(Op::BlendDensity(r), inherited_hint)
            }
        };

        self.visiting[idx] = false;
        if inherited_hint == CacheHint::None {
            self.memo[idx] = Some(reg);
        }
        Ok(reg)
    }
}

fn cse_key(op: &Op) -> Option<CseKey> {
    Some(match *op {
        Op::Constant(v) => CseKey::Constant(v.to_bits()),
        Op::Noise {
            noise_idx,
            xz_scale,
            y_scale,
        } => CseKey::Noise(noise_idx, xz_scale.to_bits(), y_scale.to_bits()),
        Op::ShiftedNoise {
            shift_x,
            shift_y,
            shift_z,
            xz_scale,
            y_scale,
            noise_idx,
        } => CseKey::ShiftedNoise(
            shift_x,
            shift_y,
            shift_z,
            xz_scale.to_bits(),
            y_scale.to_bits(),
            noise_idx,
        ),
        Op::ShiftA { noise_idx } => CseKey::ShiftA(noise_idx),
        Op::ShiftB { noise_idx } => CseKey::ShiftB(noise_idx),
        Op::Shift { noise_idx } => CseKey::Shift(noise_idx),
        Op::Add(a, b) => CseKey::Add(a, b),
        Op::Mul(a, b) => CseKey::Mul(a, b),
        Op::Min(a, b) => CseKey::Min(a, b),
        Op::Max(a, b) => CseKey::Max(a, b),
        Op::Clamp { input, min, max } => CseKey::Clamp(input, min.to_bits(), max.to_bits()),
        Op::Abs(a) => CseKey::Abs(a),
        Op::Square(a) => CseKey::Square(a),
        Op::Cube(a) => CseKey::Cube(a),
        Op::HalfNegative(a) => CseKey::HalfNegative(a),
        Op::QuarterNegative(a) => CseKey::QuarterNegative(a),
        Op::Squeeze(a) => CseKey::Squeeze(a),
        Op::YClampedGradient {
            from_y,
            to_y,
            from_value,
            to_value,
        } => CseKey::YClampedGradient(from_y, to_y, from_value.to_bits(), to_value.to_bits()),
        Op::WeirdScaledSampler {
            input,
            noise_idx,
            rarity_type,
        } => CseKey::WeirdScaledSampler(input, noise_idx, rarity_type),
        Op::RangeChoice {
            input,
            min_inclusive,
            max_exclusive,
            when_in_range,
            when_out_of_range,
        } => CseKey::RangeChoice(
            input,
            min_inclusive.to_bits(),
            max_exclusive.to_bits(),
            when_in_range,
            when_out_of_range,
        ),
        Op::Spline(_) => return None,
        Op::BlendedNoise {
            xz_scale,
            y_scale,
            xz_factor,
            y_factor,
            smear_scale_multiplier,
        } => CseKey::BlendedNoise(
            xz_scale.to_bits(),
            y_scale.to_bits(),
            xz_factor.to_bits(),
            y_factor.to_bits(),
            smear_scale_multiplier.to_bits(),
        ),
        Op::EndIslands => CseKey::EndIslands,
        Op::BlendAlpha => CseKey::BlendAlpha,
        Op::BlendOffset => CseKey::BlendOffset,
        Op::BlendDensity(a) => CseKey::BlendDensity(a),
    })
}

/// Runs constant folding, CSE, and topological bytecode lowering over a [`NoiseRouterIr`].
pub fn compile_router(ir: &NoiseRouterIr) -> Result<CompiledRouter, IrError> {
    ir.validate()?;
    let mut compiler = Compiler::new(&ir.nodes);

    let barrier = compiler.compile_node(ir.barrier, CacheHint::None)?;
    let fluid_level_floodedness =
        compiler.compile_node(ir.fluid_level_floodedness, CacheHint::None)?;
    let fluid_level_spread = compiler.compile_node(ir.fluid_level_spread, CacheHint::None)?;
    let lava = compiler.compile_node(ir.lava, CacheHint::None)?;
    let temperature = compiler.compile_node(ir.temperature, CacheHint::None)?;
    let vegetation = compiler.compile_node(ir.vegetation, CacheHint::None)?;
    let continents = compiler.compile_node(ir.continents, CacheHint::None)?;
    let erosion = compiler.compile_node(ir.erosion, CacheHint::None)?;
    let depth = compiler.compile_node(ir.depth, CacheHint::None)?;
    let ridges = compiler.compile_node(ir.ridges, CacheHint::None)?;
    let initial_density_without_jaggedness =
        compiler.compile_node(ir.initial_density_without_jaggedness, CacheHint::None)?;
    let final_density = compiler.compile_node(ir.final_density, CacheHint::None)?;
    let vein_toggle = compiler.compile_node(ir.vein_toggle, CacheHint::None)?;
    let vein_ridged = compiler.compile_node(ir.vein_ridged, CacheHint::None)?;
    let vein_gap = compiler.compile_node(ir.vein_gap, CacheHint::None)?;

    Ok(CompiledRouter {
        program: CompiledProgram {
            instructions: compiler.instructions,
        },
        barrier,
        fluid_level_floodedness,
        fluid_level_spread,
        lava,
        temperature,
        vegetation,
        continents,
        erosion,
        depth,
        ridges,
        initial_density_without_jaggedness,
        final_density,
        vein_toggle,
        vein_ridged,
        vein_gap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizer_folds_constants_and_deduplicates_cse() {
        let ir = NoiseRouterIr {
            noises: vec![],
            nodes: vec![
                DensityNode::Constant(2.0),         // 0
                DensityNode::Constant(3.0),         // 1
                DensityNode::Add(0, 1),             // 2 -> folds to 5.0
                DensityNode::Square(2),             // 3 -> folds to 25.0
                DensityNode::YClampedGradient {     // 4
                    from_y: -64,
                    to_y: 320,
                    from_value: 1.0,
                    to_value: -1.0,
                },
                DensityNode::YClampedGradient {     // 5 -> identical to 4, CSE dedups
                    from_y: -64,
                    to_y: 320,
                    from_value: 1.0,
                    to_value: -1.0,
                },
                DensityNode::Add(4, 5),             // 6
            ],
            barrier: 0,
            fluid_level_floodedness: 0,
            fluid_level_spread: 0,
            lava: 0,
            temperature: 0,
            vegetation: 0,
            continents: 0,
            erosion: 0,
            depth: 0,
            ridges: 0,
            initial_density_without_jaggedness: 3,
            final_density: 6,
            vein_toggle: 0,
            vein_ridged: 0,
            vein_gap: 0,
        };

        let compiled = compile_router(&ir).unwrap();
        assert_eq!(
            compiled.program.instructions[compiled.initial_density_without_jaggedness as usize].op,
            Op::Constant(25.0)
        );
        // Add(4, 5) should reference the same register twice after CSE
        match compiled.program.instructions[compiled.final_density as usize].op {
            Op::Add(a, b) => assert_eq!(a, b),
            ref other => panic!("expected Add, got {other:?}"),
        }
    }
}
