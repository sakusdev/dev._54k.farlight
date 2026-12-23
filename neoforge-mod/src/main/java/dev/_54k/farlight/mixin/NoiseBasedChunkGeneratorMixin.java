package dev._54k.farlight.mixin;

import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.server.FarlightServerManager;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.structure.Structure;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;

/**
 * Intercepts {@link NoiseBasedChunkGenerator#fillFromNoise} and {@link NoiseBasedChunkGenerator#buildSurface}
 * to offload BIOMES/NOISE/SURFACE generation to the external Rust backend with automatic vanilla fallback.
 */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseBasedChunkGeneratorMixin {
    @Unique
    private static final ThreadLocal<Boolean> FARLIGHT_BYPASS_VANILLA_FALLBACK = ThreadLocal.withInitial(() -> Boolean.FALSE);

    @Shadow
    public abstract CompletableFuture<ChunkAccess> fillFromNoise(
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk
    );

    @Inject(method = "createBiomes", at = @At("HEAD"))
    private void farlight$prefetchOnCreateBiomes(
            RandomState randomState,
            Blender blender,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir
    ) {
        if (blender != Blender.empty() || hasTerrainAdaptingStructure(chunk)) {
            return;
        }
        NoiseBasedChunkGenerator self = (NoiseBasedChunkGenerator) (Object) this;
        FarlightServerManager.getInstance().prefetchBeforeNoise(self, chunk);
    }

    @Inject(method = "fillFromNoise", at = @At("HEAD"), cancellable = true)
    private void farlight$fillFromNoise(
            Blender blender,
            RandomState randomState,
            StructureManager structureManager,
            ChunkAccess chunk,
            CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir
    ) {
        if (Boolean.TRUE.equals(FARLIGHT_BYPASS_VANILLA_FALLBACK.get())) {
            return;
        }

        // Preserve exact vanilla chunk blending and structure terrain adaptation (Beardifier)
        // for villages, pillager outposts, ancient cities, mansions, trial chambers, etc.
        if (blender != Blender.empty() || hasTerrainAdaptingStructure(chunk)) {
            return;
        }

        NoiseBasedChunkGenerator self = (NoiseBasedChunkGenerator) (Object) this;
        CompletableFuture<ChunkAccess> offloaded = FarlightServerManager.getInstance()
                .tryOffloadFillFromNoise(self, chunk);
        if (offloaded == null) {
            return;
        }

        CompletableFuture<ChunkAccess> safeFuture = offloaded.exceptionallyCompose(throwable -> {
            FarlightMod.LOGGER.debug("Farlight fillFromNoise fallback to vanilla for chunk {}: {}",
                    chunk.getPos(), throwable.getMessage());
            FARLIGHT_BYPASS_VANILLA_FALLBACK.set(Boolean.TRUE);
            try {
                return this.fillFromNoise(blender, randomState, structureManager, chunk);
            } finally {
                FARLIGHT_BYPASS_VANILLA_FALLBACK.set(Boolean.FALSE);
            }
        });

        cir.setReturnValue(safeFuture);
    }

    @Inject(method = "buildSurface(Lnet/minecraft/server/level/WorldGenRegion;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/chunk/ChunkAccess;)V",
            at = @At("HEAD"), cancellable = true)
    private void farlight$skipBuildSurfaceWhenFullOffload(
            WorldGenRegion level,
            StructureManager structureManager,
            RandomState random,
            ChunkAccess chunk,
            CallbackInfo ci
    ) {
        NoiseBasedChunkGenerator self = (NoiseBasedChunkGenerator) (Object) this;
        FarlightServerManager.WorldContextState ctx = FarlightServerManager.getInstance().getContext(self);
        if (ctx != null && ctx.consumeFullOffloadCompleted(chunk.getPos().toLong())) {
            ci.cancel();
        }
    }

    @Unique
    private static boolean hasTerrainAdaptingStructure(ChunkAccess chunk) {
        for (Structure structure : chunk.getAllReferences().keySet()) {
            if (structure.terrainAdaptation() != TerrainAdjustment.NONE) {
                return true;
            }
        }
        return false;
    }
}
