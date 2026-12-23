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
    /// Trilinear cell-interpolation boundary (`DensityFunctions.Marker.Type.Interpolated`).
    /// Evaluated at 4x8x4 cell corners during the grid pass and trilinearly interpolated per block
    /// before post-interpolation ops (e.g., `mul(0.64)`, `squeeze`, `noodle` `range_choice`/`min`).
    Interpolated(u32),
}

/// Single flat instruction paired with its cache scope hint and Y-independence flag.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInst {
    pub op: Op,
    pub cache_hint: CacheHint,
    /// `true` iff this instruction and all of its transitive dependencies are independent of `y`,
    /// enabling once-per-column `(x, z)` evaluation instead of repeating at every Y level.
    pub is_2d: bool,
}

/// Flat register bytecode program produced by [`compile_router`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProgram {
    pub instructions: Vec<CompiledInst>,
}

/// Compile-time proven whole-cell fast-path structure for `final_density`.
#[derive(Debug, Clone, PartialEq)]
pub enum CellFastPath {
    None,
    /// `final_density = Squeeze(Mul(scale > 0, Interpolated(terrain_slot)))` (Nether & End).
    SimpleSqueeze { terrain_slot: usize, scale: f64 },
    /// `final_density = Min(Squeeze(Mul(scale > 0, Interpolated(terrain_slot))), RangeChoice(Interpolated(toggle_slot), min_inc, max_exc, Const(>0), _))` (Overworld).
    SqueezeWithNoodle {
        terrain_slot: usize,
        scale: f64,
        toggle_slot: usize,
        min_inclusive: f64,
        max_exclusive: f64,
    },
}

/// Optimized `NoiseRouter` with register indices for each of the 15 vanilla outputs
/// plus precomputed minimal dependency schedules for each evaluation stage.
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

    /// Register indices of outermost `Op::Interpolated(src)` nodes reachable from `final_density`.
    pub interp_nodes: Vec<u32>,
    /// Source register (`src`) for each entry in `interp_nodes` (same length & order).
    pub interp_sources: Vec<u32>,
    /// Maps any register index -> `Some(slot)` into `interp_nodes` if it is an `Op::Interpolated` boundary.
    pub interp_slot_of_reg: Vec<Option<usize>>,
    /// Compile-time proven whole-cell sky/solid/water fast path for `final_density`.
    pub cell_fast_path: CellFastPath,
    /// `true` if `router.erosion` is purely 2D (allows caching Deep Dark erosion bit alongside `prelim_surface`).
    pub erosion_is_2d: bool,

    /// 2D (Y-independent) instructions needed for the chunk terrain grid (`initial_density` + `interp_sources` or `final_density`).
    pub terrain_grid_2d: Vec<u32>,
    /// 3D (Y-dependent) instructions needed for the chunk terrain grid.
    pub terrain_grid_3d: Vec<u32>,
    /// Minimal 2D instructions needed to compute `initial_density_without_jaggedness` (plus 2D `erosion` if applicable).
    pub prelim_2d_ops: Vec<u32>,
    /// Minimal 3D instructions needed to compute `initial_density_without_jaggedness`.
    pub prelim_3d_ops: Vec<u32>,
    /// Minimal instructions needed for `barrier` noise (evaluated lazily at aquifer boundaries).
    pub barrier_ops: Vec<u32>,
    /// Minimal instructions needed for `fluid_level_floodedness` (evaluated lazily per Voronoi center).
    pub floodedness_ops: Vec<u32>,
    /// Minimal instructions needed for `fluid_level_spread` (evaluated lazily per Voronoi center).
    pub spread_ops: Vec<u32>,
    /// Minimal instructions needed for `lava` noise (evaluated lazily per Voronoi center).
    pub lava_ops: Vec<u32>,
    /// Minimal instructions needed for `OverworldBiomeBuilder.isDeepDarkRegion` (`erosion` + `depth`).
    pub deep_dark_ops: Vec<u32>,
    /// Minimal instructions needed for 6D biome sampling (`temperature`..`ridges`).
    pub biome_ops: Vec<u32>,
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
    Interpolated(u32),
}

struct Compiler<'a> {
    nodes: &'a [DensityNode],
    /// Maps `(force_y_zero as usize, input DAG NodeId)` -> compiled register index.
    memo: [Vec<Option<u32>>; 2],
    /// Cycle detection stack.
    visiting: Vec<bool>,
    /// Structural CSE table `(key, cache_hint)` -> register index.
    cse: AHashMap<(CseKey, CacheHint), u32>,
    instructions: Vec<CompiledInst>,
}

impl<'a> Compiler<'a> {
    fn new(nodes: &'a [DensityNode]) -> Self {
        let len = nodes.len();
        Self {
            nodes,
            memo: [vec![None; len], vec![None; len]],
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

    /// Sound Y-independence check: returns `true` ONLY if `op` does not depend on `y`
    /// AND every operand register it references is also `is_2d == true`.
    fn op_is_2d(&self, op: &Op) -> bool {
        match op {
            Op::Constant(_)
            | Op::ShiftA { .. }
            | Op::ShiftB { .. }
            | Op::EndIslands
            | Op::BlendAlpha
            | Op::BlendOffset => true,
            Op::Noise { y_scale, .. } => *y_scale == 0.0,
            Op::ShiftedNoise {
                shift_x,
                shift_y,
                shift_z,
                y_scale,
                ..
            } => {
                *y_scale == 0.0
                    && self.instructions[*shift_x as usize].is_2d
                    && self.instructions[*shift_y as usize].is_2d
                    && self.instructions[*shift_z as usize].is_2d
            }
            Op::Shift { .. }
            | Op::YClampedGradient { .. }
            | Op::WeirdScaledSampler { .. }
            | Op::BlendedNoise { .. }
            | Op::Interpolated(_) => false,
            Op::Add(a, b) | Op::Mul(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
                self.instructions[*a as usize].is_2d && self.instructions[*b as usize].is_2d
            }
            Op::Clamp { input, .. }
            | Op::Abs(input)
            | Op::Square(input)
            | Op::Cube(input)
            | Op::HalfNegative(input)
            | Op::QuarterNegative(input)
            | Op::Squeeze(input)
            | Op::BlendDensity(input) => self.instructions[*input as usize].is_2d,
            Op::RangeChoice {
                input,
                when_in_range,
                when_out_of_range,
                ..
            } => {
                self.instructions[*input as usize].is_2d
                    && self.instructions[*when_in_range as usize].is_2d
                    && self.instructions[*when_out_of_range as usize].is_2d
            }
            Op::Spline(sp) => self.spline_is_2d(sp),
        }
    }

    fn spline_is_2d(&self, sp: &SplineNode) -> bool {
        match sp {
            SplineNode::Constant(_) => true,
            SplineNode::Multipoint { coordinate, points } => {
                self.instructions[*coordinate as usize].is_2d
                    && points.iter().all(|p| self.spline_is_2d(&p.value))
            }
        }
    }

    fn emit(&mut self, op: Op, cache_hint: CacheHint) -> u32 {
        let is_2d = self.op_is_2d(&op);
        if let Some(key) = cse_key(&op) {
            if let Some(&existing) = self.cse.get(&(key.clone(), cache_hint)) {
                return existing;
            }
            let reg = self.instructions.len() as u32;
            self.instructions.push(CompiledInst { op, cache_hint, is_2d });
            self.cse.insert((key, cache_hint), reg);
            reg
        } else {
            let reg = self.instructions.len() as u32;
            self.instructions.push(CompiledInst { op, cache_hint, is_2d });
            reg
        }
    }

    fn compile_spline(
        &mut self,
        sp: &SplineNode,
        force_y_zero: bool,
    ) -> Result<SplineNode, IrError> {
        match sp {
            SplineNode::Constant(v) => Ok(SplineNode::Constant(*v)),
            SplineNode::Multipoint { coordinate, points } => {
                let coord_reg = self.compile_node(*coordinate, CacheHint::None, force_y_zero)?;
                let mut out_points = Vec::with_capacity(points.len());
                for p in points {
                    out_points.push(SplinePoint {
                        location: p.location,
                        value: self.compile_spline(&p.value, force_y_zero)?,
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

    fn compile_node(
        &mut self,
        id: NodeId,
        inherited_hint: CacheHint,
        force_y_zero: bool,
    ) -> Result<u32, IrError> {
        let idx = id as usize;
        if idx >= self.nodes.len() {
            return Err(IrError::InvalidNodeRef(id, self.nodes.len()));
        }
        let fy_slot = usize::from(force_y_zero);
        if inherited_hint == CacheHint::None {
            if let Some(reg) = self.memo[fy_slot][idx] {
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
                    y_scale: if force_y_zero { 0.0 } else { *y_scale },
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
                let sx = self.compile_node(*shift_x, CacheHint::None, force_y_zero)?;
                let sy = self.compile_node(*shift_y, CacheHint::None, force_y_zero)?;
                let sz = self.compile_node(*shift_z, CacheHint::None, force_y_zero)?;
                self.emit(
                    Op::ShiftedNoise {
                        shift_x: sx,
                        shift_y: sy,
                        shift_z: sz,
                        xz_scale: *xz_scale,
                        y_scale: if force_y_zero { 0.0 } else { *y_scale },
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
            DensityNode::Shift { noise_idx } => {
                if force_y_zero {
                    // Shift at y=0 samples (x*0.25, 0.0, z*0.25)*4.0, identical to ShiftA
                    self.emit(Op::ShiftA { noise_idx: *noise_idx }, inherited_hint)
                } else {
                    self.emit(Op::Shift { noise_idx: *noise_idx }, inherited_hint)
                }
            }
            DensityNode::Add(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                let rb = self.compile_node(*b, CacheHint::None, force_y_zero)?;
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
                let ra = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                let rb = self.compile_node(*b, CacheHint::None, force_y_zero)?;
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
                let ra = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                let rb = self.compile_node(*b, CacheHint::None, force_y_zero)?;
                if let (Some(ca), Some(cb)) = (self.const_val(ra), self.const_val(rb)) {
                    self.emit(Op::Constant(ca.min(cb)), CacheHint::None)
                } else {
                    let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                    self.emit(Op::Min(lo, hi), inherited_hint)
                }
            }
            DensityNode::Max(a, b) => {
                let ra = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                let rb = self.compile_node(*b, CacheHint::None, force_y_zero)?;
                if let (Some(ca), Some(cb)) = (self.const_val(ra), self.const_val(rb)) {
                    self.emit(Op::Constant(ca.max(cb)), CacheHint::None)
                } else {
                    let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                    self.emit(Op::Max(lo, hi), inherited_hint)
                }
            }
            DensityNode::Clamp { input, min, max } => {
                let r = self.compile_node(*input, CacheHint::None, force_y_zero)?;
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
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c.abs()), CacheHint::None)
                } else {
                    self.emit(Op::Abs(r), inherited_hint)
                }
            }
            DensityNode::Square(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c * c), CacheHint::None)
                } else {
                    self.emit(Op::Square(r), inherited_hint)
                }
            }
            DensityNode::Cube(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    self.emit(Op::Constant(c * c * c), CacheHint::None)
                } else {
                    self.emit(Op::Cube(r), inherited_hint)
                }
            }
            DensityNode::HalfNegative(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    let v = if c > 0.0 { c } else { c * 0.5 };
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::HalfNegative(r), inherited_hint)
                }
            }
            DensityNode::QuarterNegative(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    let v = if c > 0.0 { c } else { c * 0.25 };
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::QuarterNegative(r), inherited_hint)
                }
            }
            DensityNode::Squeeze(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if let Some(c) = self.const_val(r) {
                    let cl = c.clamp(-1.0, 1.0);
                    let v = cl / 2.0 - cl * cl * cl / 24.0;
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(Op::Squeeze(r), inherited_hint)
                }
            }
            DensityNode::Interpolated(a) => {
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                if self.const_val(r).is_some() {
                    r
                } else {
                    self.emit(Op::Interpolated(r), CacheHint::Interpolated)
                }
            }
            DensityNode::FlatCache(a) => {
                // Vanilla NoiseChunk.FlatCache always samples its wrapped expression at y = 0.
                self.compile_node(*a, CacheHint::FlatCache, true)?
            }
            DensityNode::Cache2D(a) => self.compile_node(*a, CacheHint::Cache2D, force_y_zero)?,
            DensityNode::CacheOnce(a) => {
                self.compile_node(*a, CacheHint::CacheOnce, force_y_zero)?
            }
            DensityNode::CacheAllInCell(a) => {
                self.compile_node(*a, CacheHint::CacheAllInCell, force_y_zero)?
            }
            DensityNode::YClampedGradient {
                from_y,
                to_y,
                from_value,
                to_value,
            } => {
                if force_y_zero {
                    let t = (0.0 - *from_y as f64) / (*to_y as f64 - *from_y as f64);
                    let v = if t < 0.0 {
                        *from_value
                    } else if t > 1.0 {
                        *to_value
                    } else {
                        *from_value + t * (*to_value - *from_value)
                    };
                    self.emit(Op::Constant(v), CacheHint::None)
                } else {
                    self.emit(
                        Op::YClampedGradient {
                            from_y: *from_y,
                            to_y: *to_y,
                            from_value: *from_value,
                            to_value: *to_value,
                        },
                        inherited_hint,
                    )
                }
            }
            DensityNode::WeirdScaledSampler {
                input,
                noise_idx,
                rarity_type,
            } => {
                let r = self.compile_node(*input, CacheHint::None, force_y_zero)?;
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
                let ri = self.compile_node(*input, CacheHint::None, force_y_zero)?;
                let rin = self.compile_node(*when_in_range, CacheHint::None, force_y_zero)?;
                let rout = self.compile_node(*when_out_of_range, CacheHint::None, force_y_zero)?;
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
                let compiled_sp = self.compile_spline(sp, force_y_zero)?;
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
                let r = self.compile_node(*a, CacheHint::None, force_y_zero)?;
                self.emit(Op::BlendDensity(r), inherited_hint)
            }
        };

        self.visiting[idx] = false;
        if inherited_hint == CacheHint::None {
            self.memo[fy_slot][idx] = Some(reg);
        }
        Ok(reg)
    }
}

fn push_spline_deps(sp: &SplineNode, out: &mut Vec<u32>) {
    if let SplineNode::Multipoint { coordinate, points } = sp {
        out.push(*coordinate);
        for p in points {
            push_spline_deps(&p.value, out);
        }
    }
}

fn push_op_deps(op: &Op, out: &mut Vec<u32>) {
    match op {
        Op::Constant(_)
        | Op::Noise { .. }
        | Op::ShiftA { .. }
        | Op::ShiftB { .. }
        | Op::Shift { .. }
        | Op::YClampedGradient { .. }
        | Op::BlendedNoise { .. }
        | Op::EndIslands
        | Op::BlendAlpha
        | Op::BlendOffset => {}
        Op::ShiftedNoise {
            shift_x,
            shift_y,
            shift_z,
            ..
        } => {
            out.push(*shift_x);
            out.push(*shift_y);
            out.push(*shift_z);
        }
        Op::Add(a, b) | Op::Mul(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
            out.push(*a);
            out.push(*b);
        }
        Op::Clamp { input, .. }
        | Op::Abs(input)
        | Op::Square(input)
        | Op::Cube(input)
        | Op::HalfNegative(input)
        | Op::QuarterNegative(input)
        | Op::Squeeze(input)
        | Op::WeirdScaledSampler { input, .. }
        | Op::BlendDensity(input)
        | Op::Interpolated(input) => out.push(*input),
        Op::RangeChoice {
            input,
            when_in_range,
            when_out_of_range,
            ..
        } => {
            out.push(*input);
            out.push(*when_in_range);
            out.push(*when_out_of_range);
        }
        Op::Spline(sp) => push_spline_deps(sp, out),
    }
}

/// Collects all transitive register dependencies of `roots` in ascending (topological) order.
/// When `stop_at_interp` is `true`, `Op::Interpolated(_)` nodes are recorded as leaves without
/// recursing into their inner source expression.
fn collect_reachable(insts: &[CompiledInst], roots: &[u32], stop_at_interp: bool) -> Vec<u32> {
    let mut visited = vec![false; insts.len()];
    let mut stack: Vec<u32> = roots.to_vec();
    let mut deps_buf = Vec::with_capacity(8);

    while let Some(r) = stack.pop() {
        let idx = r as usize;
        if idx >= insts.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
        if stop_at_interp && matches!(insts[idx].op, Op::Interpolated(_)) {
            continue;
        }
        deps_buf.clear();
        push_op_deps(&insts[idx].op, &mut deps_buf);
        for &d in &deps_buf {
            if !visited[d as usize] {
                stack.push(d);
            }
        }
    }

    visited
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.then_some(i as u32))
        .collect()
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
        Op::Interpolated(a) => CseKey::Interpolated(a),
    })
}

/// Runs constant folding, CSE, topological bytecode lowering, and per-stage liveness analysis
/// over a [`NoiseRouterIr`].
pub fn compile_router(ir: &NoiseRouterIr) -> Result<CompiledRouter, IrError> {
    ir.validate()?;
    let mut compiler = Compiler::new(&ir.nodes);

    let barrier = compiler.compile_node(ir.barrier, CacheHint::None, false)?;
    let fluid_level_floodedness =
        compiler.compile_node(ir.fluid_level_floodedness, CacheHint::None, false)?;
    let fluid_level_spread =
        compiler.compile_node(ir.fluid_level_spread, CacheHint::None, false)?;
    let lava = compiler.compile_node(ir.lava, CacheHint::None, false)?;
    let temperature = compiler.compile_node(ir.temperature, CacheHint::None, false)?;
    let vegetation = compiler.compile_node(ir.vegetation, CacheHint::None, false)?;
    let continents = compiler.compile_node(ir.continents, CacheHint::None, false)?;
    let erosion = compiler.compile_node(ir.erosion, CacheHint::None, false)?;
    let depth = compiler.compile_node(ir.depth, CacheHint::None, false)?;
    let ridges = compiler.compile_node(ir.ridges, CacheHint::None, false)?;
    let initial_density_without_jaggedness =
        compiler.compile_node(ir.initial_density_without_jaggedness, CacheHint::None, false)?;
    let final_density = compiler.compile_node(ir.final_density, CacheHint::None, false)?;
    let vein_toggle = compiler.compile_node(ir.vein_toggle, CacheHint::None, false)?;
    let vein_ridged = compiler.compile_node(ir.vein_ridged, CacheHint::None, false)?;
    let vein_gap = compiler.compile_node(ir.vein_gap, CacheHint::None, false)?;

    let insts = compiler.instructions;

    // Identify outermost `Op::Interpolated(src)` boundaries reachable from `final_density`.
    let post_interp_reachable = collect_reachable(&insts, &[final_density], true);
    let mut interp_nodes = Vec::new();
    let mut interp_sources = Vec::new();
    let mut interp_slot_of_reg = vec![None; insts.len()];
    for &r in &post_interp_reachable {
        if let Op::Interpolated(src) = insts[r as usize].op {
            let slot = interp_nodes.len();
            interp_nodes.push(r);
            interp_sources.push(src);
            interp_slot_of_reg[r as usize] = Some(slot);
        }
    }

    // Minimal grid-pass roots: `initial_density_without_jaggedness` + all `interp_sources`
    // (or `final_density` directly if the router contains no `Interpolated` markers).
    let mut grid_roots = Vec::with_capacity(interp_sources.len() + 2);
    grid_roots.push(initial_density_without_jaggedness);
    if interp_sources.is_empty() {
        grid_roots.push(final_density);
    } else {
        grid_roots.extend_from_slice(&interp_sources);
    }
    let grid_all = collect_reachable(&insts, &grid_roots, false);
    let mut terrain_grid_2d = Vec::new();
    let mut terrain_grid_3d = Vec::new();
    for r in grid_all {
        if insts[r as usize].is_2d {
            terrain_grid_2d.push(r);
        } else {
            terrain_grid_3d.push(r);
        }
    }

    let erosion_is_2d = insts[erosion as usize].is_2d;
    let prelim_roots: Vec<u32> = if erosion_is_2d {
        vec![initial_density_without_jaggedness, erosion]
    } else {
        vec![initial_density_without_jaggedness]
    };
    let prelim_all = collect_reachable(&insts, &prelim_roots, false);
    let mut prelim_2d_ops = Vec::new();
    let mut prelim_3d_ops = Vec::new();
    for r in prelim_all {
        if insts[r as usize].is_2d {
            prelim_2d_ops.push(r);
        } else {
            prelim_3d_ops.push(r);
        }
    }

    let cell_fast_path = detect_cell_fast_path(&insts, final_density, &interp_slot_of_reg);

    let barrier_ops = collect_reachable(&insts, &[barrier], false);
    let floodedness_ops = collect_reachable(&insts, &[fluid_level_floodedness], false);
    let spread_ops = collect_reachable(&insts, &[fluid_level_spread], false);
    let lava_ops = collect_reachable(&insts, &[lava], false);
    let deep_dark_ops = collect_reachable(&insts, &[erosion, depth], false);
    let biome_ops = collect_reachable(
        &insts,
        &[temperature, vegetation, continents, erosion, depth, ridges],
        false,
    );

    Ok(CompiledRouter {
        program: CompiledProgram {
            instructions: insts,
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
        interp_nodes,
        interp_sources,
        interp_slot_of_reg,
        cell_fast_path,
        erosion_is_2d,
        terrain_grid_2d,
        terrain_grid_3d,
        prelim_2d_ops,
        prelim_3d_ops,
        barrier_ops,
        floodedness_ops,
        spread_ops,
        lava_ops,
        deep_dark_ops,
        biome_ops,
    })
}

/// Detects vanilla `Squeeze(Mul(>0, Interpolated))` and `Min(Squeeze(Mul(>0, Interpolated)), noodle)`
/// shapes so the chunk block loop can skip entire 128-block sky/solid/ocean cells in O(1).
fn detect_cell_fast_path(
    insts: &[CompiledInst],
    final_density: u32,
    interp_slot_of_reg: &[Option<usize>],
) -> CellFastPath {
    let match_squeeze_mul = |r: u32| -> Option<(usize, f64)> {
        let Op::Squeeze(inner) = insts[r as usize].op else {
            return None;
        };
        match insts[inner as usize].op {
            Op::Mul(a, b) => match (&insts[a as usize].op, &insts[b as usize].op) {
                (Op::Constant(s), Op::Interpolated(_)) if *s > 0.0 => {
                    interp_slot_of_reg[b as usize].map(|slot| (slot, *s))
                }
                (Op::Interpolated(_), Op::Constant(s)) if *s > 0.0 => {
                    interp_slot_of_reg[a as usize].map(|slot| (slot, *s))
                }
                _ => None,
            },
            Op::Interpolated(_) => interp_slot_of_reg[inner as usize].map(|slot| (slot, 1.0)),
            _ => None,
        }
    };

    let match_noodle_guard = |r: u32| -> Option<(usize, f64, f64)> {
        let Op::RangeChoice {
            input,
            min_inclusive,
            max_exclusive,
            when_in_range,
            ..
        } = insts[r as usize].op
        else {
            return None;
        };
        let slot = interp_slot_of_reg[input as usize]?;
        if let Op::Constant(v) = insts[when_in_range as usize].op {
            if v > 1.0 {
                return Some((slot, min_inclusive, max_exclusive));
            }
        }
        None
    };

    if let Some((terrain_slot, scale)) = match_squeeze_mul(final_density) {
        return CellFastPath::SimpleSqueeze {
            terrain_slot,
            scale,
        };
    }

    if let Op::Min(a, b) = insts[final_density as usize].op {
        if let (Some((terrain_slot, scale)), Some((toggle_slot, min_inclusive, max_exclusive))) =
            (match_squeeze_mul(a), match_noodle_guard(b))
        {
            return CellFastPath::SqueezeWithNoodle {
                terrain_slot,
                scale,
                toggle_slot,
                min_inclusive,
                max_exclusive,
            };
        }
        if let (Some((terrain_slot, scale)), Some((toggle_slot, min_inclusive, max_exclusive))) =
            (match_squeeze_mul(b), match_noodle_guard(a))
        {
            return CellFastPath::SqueezeWithNoodle {
                terrain_slot,
                scale,
                toggle_slot,
                min_inclusive,
                max_exclusive,
            };
        }
    }

    CellFastPath::None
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
