//! 6-dimensional Climate RTree nearest-neighbor search matching vanilla `Climate.RTree`.

use bytes::{Buf, BufMut, BytesMut};
use thiserror::Error;

/// Number of climate parameter axes:
/// `[temperature, humidity, continentalness, erosion, depth, weirdness, offset]`.
pub const PARAM_DIMS: usize = 7;

/// Maximum children per internal RTree node (vanilla `Climate.RTree.CHILDREN_PER_NODE = 6`).
const CHILDREN_PER_NODE: usize = 6;

#[derive(Debug, Error)]
pub enum BiomeIrError {
    #[error("unexpected EOF reading biome source IR: needed {needed}, had {remaining}")]
    UnexpectedEof { needed: usize, remaining: usize },
    #[error("unknown biome source tag 0x{0:02x}")]
    UnknownTag(u8),
    #[error("empty biome RTree")]
    EmptyTree,
}

/// Quantizes a float climate coordinate into vanilla's fixed-point integer space
/// (`Climate.quantizeCoord(float) = (long)(val * 10000.0F)`).
#[inline]
pub fn quantize_coord(v: f32) -> i64 {
    (v * 10_000.0_f32) as i64
}

/// Closed interval `[min, max]` along one climate axis (`Climate.Parameter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClimateParameter {
    pub min: i64,
    pub max: i64,
}

impl ClimateParameter {
    #[inline]
    pub const fn new(min: i64, max: i64) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn point(v: f32) -> Self {
        let q = quantize_coord(v);
        Self { min: q, max: q }
    }

    #[inline]
    pub fn span(min: f32, max: f32) -> Self {
        Self {
            min: quantize_coord(min),
            max: quantize_coord(max),
        }
    }

    /// Distance from scalar `value` to interval `[min, max]` (`Climate.Parameter.distance`).
    #[inline]
    pub const fn distance(self, value: i64) -> i64 {
        let over = value - self.max;
        let under = self.min - value;
        if over > 0 {
            over
        } else if under > 0 {
            under
        } else {
            0
        }
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            min: if self.min < other.min {
                self.min
            } else {
                other.min
            },
            max: if self.max > other.max {
                self.max
            } else {
                other.max
            },
        }
    }
}

/// 6D hyper-box + offset associated with a biome (`Climate.ParameterPoint`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterPoint {
    pub params: [ClimateParameter; PARAM_DIMS],
    pub biome_id: u32,
}

impl ParameterPoint {
    pub const fn new(
        temperature: ClimateParameter,
        humidity: ClimateParameter,
        continentalness: ClimateParameter,
        erosion: ClimateParameter,
        depth: ClimateParameter,
        weirdness: ClimateParameter,
        offset: i64,
        biome_id: u32,
    ) -> Self {
        Self {
            params: [
                temperature,
                humidity,
                continentalness,
                erosion,
                depth,
                weirdness,
                ClimateParameter::new(offset, offset),
            ],
            biome_id,
        }
    }
}

/// 6D climate query point (`Climate.TargetPoint`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TargetPoint {
    pub temperature: i64,
    pub humidity: i64,
    pub continentalness: i64,
    pub erosion: i64,
    pub depth: i64,
    pub weirdness: i64,
}

impl TargetPoint {
    #[inline]
    pub fn from_floats(
        temperature: f32,
        humidity: f32,
        continentalness: f32,
        erosion: f32,
        depth: f32,
        weirdness: f32,
    ) -> Self {
        Self {
            temperature: quantize_coord(temperature),
            humidity: quantize_coord(humidity),
            continentalness: quantize_coord(continentalness),
            erosion: quantize_coord(erosion),
            depth: quantize_coord(depth),
            weirdness: quantize_coord(weirdness),
        }
    }

    #[inline]
    pub const fn as_array(&self) -> [i64; PARAM_DIMS] {
        [
            self.temperature,
            self.humidity,
            self.continentalness,
            self.erosion,
            self.depth,
            self.weirdness,
            0,
        ]
    }
}

#[derive(Debug, Clone)]
enum Node {
    Leaf {
        bounds: [ClimateParameter; PARAM_DIMS],
        biome_id: u32,
    },
    SubTree {
        bounds: [ClimateParameter; PARAM_DIMS],
        children: Vec<Node>,
    },
}

impl Node {
    #[inline]
    fn bounds(&self) -> &[ClimateParameter; PARAM_DIMS] {
        match self {
            Self::Leaf { bounds, .. } => bounds,
            Self::SubTree { bounds, .. } => bounds,
        }
    }

    #[inline]
    fn distance_sq(&self, target: &[i64; PARAM_DIMS]) -> i64 {
        let bounds = self.bounds();
        let mut sum: i64 = 0;
        for i in 0..PARAM_DIMS {
            let d = bounds[i].distance(target[i]);
            sum = sum.saturating_add(d.saturating_mul(d));
        }
        sum
    }

    fn search(&self, target: &[i64; PARAM_DIMS], best: &mut (i64, u32)) {
        match self {
            Self::Leaf { biome_id, .. } => {
                let d = self.distance_sq(target);
                if d < best.0 {
                    *best = (d, *biome_id);
                }
            }
            Self::SubTree { children, .. } => {
                for child in children {
                    let child_dist = child.distance_sq(target);
                    if child_dist < best.0 {
                        child.search(target, best);
                    }
                }
            }
        }
    }
}

/// 6D Climate RTree supporting exact vanilla nearest-neighbor biome queries.
#[derive(Debug, Clone)]
pub struct ClimateRTree {
    root: Node,
    leaf_count: usize,
}

impl ClimateRTree {
    /// Builds an RTree from a list of `(ParameterPoint, biome_id)` entries.
    pub fn build(points: Vec<ParameterPoint>) -> Result<Self, BiomeIrError> {
        if points.is_empty() {
            return Err(BiomeIrError::EmptyTree);
        }
        let leaf_count = points.len();
        let leaves: Vec<Node> = points
            .into_iter()
            .map(|p| Node::Leaf {
                bounds: p.params,
                biome_id: p.biome_id,
            })
            .collect();
        let root = build_recursive(leaves);
        Ok(Self { root, leaf_count })
    }

    pub fn len(&self) -> usize {
        self.leaf_count
    }

    pub fn is_empty(&self) -> bool {
        self.leaf_count == 0
    }

    /// Returns the nearest biome ID for `target` under vanilla's 7D squared distance metric.
    #[inline]
    pub fn search(&self, target: &TargetPoint) -> u32 {
        let arr = target.as_array();
        let mut best = (i64::MAX, 0u32);
        self.root.search(&arr, &mut best);
        best.1
    }

    pub fn encode(&self, dst: &mut BytesMut) {
        let mut leaves = Vec::with_capacity(self.leaf_count);
        collect_leaves(&self.root, &mut leaves);
        dst.put_u32_le(leaves.len() as u32);
        for leaf in leaves {
            for p in &leaf.params {
                dst.put_i64_le(p.min);
                dst.put_i64_le(p.max);
            }
            dst.put_u32_le(leaf.biome_id);
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, BiomeIrError> {
        let count = read_u32(src)? as usize;
        if count == 0 {
            return Err(BiomeIrError::EmptyTree);
        }
        let mut points = Vec::with_capacity(count.min(65536));
        for _ in 0..count {
            let mut params = [ClimateParameter::default(); PARAM_DIMS];
            for p in &mut params {
                p.min = read_i64(src)?;
                p.max = read_i64(src)?;
            }
            let biome_id = read_u32(src)?;
            points.push(ParameterPoint { params, biome_id });
        }
        Self::build(points)
    }
}

fn collect_leaves(node: &Node, out: &mut Vec<ParameterPoint>) {
    match node {
        Node::Leaf { bounds, biome_id } => out.push(ParameterPoint {
            params: *bounds,
            biome_id: *biome_id,
        }),
        Node::SubTree { children, .. } => {
            for c in children {
                collect_leaves(c, out);
            }
        }
    }
}

fn build_recursive(mut nodes: Vec<Node>) -> Node {
    if nodes.len() == 1 {
        return nodes.pop().unwrap();
    }
    if nodes.len() <= CHILDREN_PER_NODE {
        let bounds = union_bounds(&nodes);
        return Node::SubTree {
            bounds,
            children: nodes,
        };
    }

    // Choose split axis minimizing total bounding box cost (vanilla `Climate.RTree.build`)
    let mut best_axis = 0usize;
    let mut best_cost = i128::MAX;
    let bucket_size = ((nodes.len() as f64) / (CHILDREN_PER_NODE as f64)).ceil() as usize;

    for axis in 0..PARAM_DIMS {
        nodes.sort_by_key(|n| {
            let b = n.bounds()[axis];
            (b.min + b.max) / 2
        });
        let cost = bucket_cost(&nodes, bucket_size);
        if cost < best_cost {
            best_cost = cost;
            best_axis = axis;
        }
    }

    nodes.sort_by_key(|n| {
        let b = n.bounds()[best_axis];
        (b.min + b.max) / 2
    });

    let mut children = Vec::with_capacity(CHILDREN_PER_NODE);
    let mut iter = nodes.into_iter();
    while iter.len() > 0 {
        let chunk: Vec<Node> = iter.by_ref().take(bucket_size).collect();
        if !chunk.is_empty() {
            children.push(build_recursive(chunk));
        }
    }

    let bounds = union_bounds(&children);
    Node::SubTree { bounds, children }
}

fn union_bounds(nodes: &[Node]) -> [ClimateParameter; PARAM_DIMS] {
    let mut bounds = *nodes[0].bounds();
    for node in &nodes[1..] {
        let nb = node.bounds();
        for i in 0..PARAM_DIMS {
            bounds[i] = bounds[i].union(nb[i]);
        }
    }
    bounds
}

fn bucket_cost(nodes: &[Node], bucket_size: usize) -> i128 {
    let mut total: i128 = 0;
    for chunk in nodes.chunks(bucket_size) {
        let b = union_bounds(chunk);
        let mut span: i128 = 0;
        for p in &b {
            span += (p.max - p.min).unsigned_abs() as i128;
        }
        total += span;
    }
    total
}

pub(crate) fn ensure(src: &[u8], needed: usize) -> Result<(), BiomeIrError> {
    if src.len() < needed {
        Err(BiomeIrError::UnexpectedEof {
            needed,
            remaining: src.len(),
        })
    } else {
        Ok(())
    }
}

pub(crate) fn read_u8(src: &mut &[u8]) -> Result<u8, BiomeIrError> {
    ensure(src, 1)?;
    Ok(src.get_u8())
}

pub(crate) fn read_u32(src: &mut &[u8]) -> Result<u32, BiomeIrError> {
    ensure(src, 4)?;
    Ok(src.get_u32_le())
}

pub(crate) fn read_i64(src: &mut &[u8]) -> Result<i64, BiomeIrError> {
    ensure(src, 8)?;
    Ok(src.get_i64_le())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtree_finds_exact_nearest_biome() {
        let full = ClimateParameter::span(-1.0, 1.0);
        let points = vec![
            ParameterPoint::new(
                ClimateParameter::span(-1.0, -0.45),
                full,
                full,
                full,
                full,
                full,
                0,
                1, // snowy
            ),
            ParameterPoint::new(
                ClimateParameter::span(-0.45, 0.2),
                full,
                full,
                full,
                full,
                full,
                0,
                2, // plains
            ),
            ParameterPoint::new(
                ClimateParameter::span(0.2, 1.0),
                full,
                full,
                full,
                full,
                full,
                0,
                3, // desert
            ),
        ];
        let tree = ClimateRTree::build(points).unwrap();
        assert_eq!(tree.search(&TargetPoint::from_floats(-0.8, 0.0, 0.0, 0.0, 0.0, 0.0)), 1);
        assert_eq!(tree.search(&TargetPoint::from_floats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)), 2);
        assert_eq!(tree.search(&TargetPoint::from_floats(0.75, 0.0, 0.0, 0.0, 0.0, 0.0)), 3);
    }
}
