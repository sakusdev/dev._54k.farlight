//! SIMD-accelerated vanilla-faithful Minecraft 1.21.1 terrain generation engine.
//!
//! Includes:
//! - [`ImprovedNoise`] (scalar + 4-lane `wide::f64x4` SIMD)
//! - [`PerlinNoise`], [`NormalNoise`], and [`BlendedNoise`] with exact octave summation order
//! - [`NoiseBasedAquifer`] fluid/lava level & barrier evaluation
//! - [`NoiseChunkEvaluator`] running SoA 4-lane SIMD grid evaluation, trilinear interpolation,
//!   and declarative `SurfaceRules` application.

pub mod aquifer;
pub mod evaluator;
pub mod noise;
pub mod perlin;

pub use aquifer::{AquiferSampler, DisabledAquifer, FluidStatus, NoiseBasedAquifer, WAY_BELOW_MIN_Y};
pub use evaluator::{GeneratedChunk, NoiseChunkEvaluator, WorldGenConfig};
pub use noise::ImprovedNoise;
pub use perlin::{BlendedNoise, NormalNoise, PerlinNoise};
