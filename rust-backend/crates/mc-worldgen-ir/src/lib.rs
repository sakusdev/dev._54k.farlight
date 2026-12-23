//! Worldgen Intermediate Representation (IR) for Minecraft 1.21.1 `DensityFunction` DAGs,
//! `SurfaceRules` trees, binary deserialization, and an optimizing bytecode compiler
//! (constant folding, CSE, cache annotation, flat instruction stream).

pub mod density;
pub mod optimizer;
pub mod surface;

pub use density::{
    DensityNode, IrError, NodeId, NoiseParameters, NoiseRouterIr, SplineNode, SplinePoint,
    WeirdRarityType,
};
pub use optimizer::{compile_router, CacheHint, CellFastPath, CompiledProgram, CompiledRouter, Op};
pub use surface::{CaveSurface, SurfaceCondition, SurfaceRule, VerticalAnchor};
