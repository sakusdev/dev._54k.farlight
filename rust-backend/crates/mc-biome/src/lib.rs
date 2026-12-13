//! Minecraft 1.21.1 6D Climate RTree biome lookup and TerraBlender 2D Zoom region selector.

pub mod rtree;
pub mod terrablender;

pub use rtree::{
    quantize_coord, BiomeIrError, ClimateParameter, ClimateRTree, ParameterPoint, TargetPoint,
};
pub use terrablender::{BiomeSource, RegionEntry, TerraBlenderSource, ZoomLayer};
