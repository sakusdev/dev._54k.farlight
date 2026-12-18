package dev._54k.farlight.mixin;

import dev._54k.farlight.server.FarlightServerManager;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.chunk.LevelChunk;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Hooks {@link ServerLevel#tickChunk} and {@link ServerLevel#tickNonPassenger} to apply
 * distance-tiered simulation throttling for 64-128 chunk server view/simulation distance.
 */
@Mixin(ServerLevel.class)
public abstract class ServerLevelMixin {
    @Inject(method = "tickChunk", at = @At("HEAD"), cancellable = true)
    private void farlight$throttleDistantChunkTick(LevelChunk chunk, int randomTickSpeed, CallbackInfo ci) {
        ServerLevel self = (ServerLevel) (Object) this;
        if (!FarlightServerManager.getInstance().getTickOptimizer().shouldTickChunk(self, chunk)) {
            ci.cancel();
        }
    }

    @Inject(method = "tickNonPassenger", at = @At("HEAD"), cancellable = true)
    private void farlight$throttleDistantEntityTick(Entity entity, CallbackInfo ci) {
        ServerLevel self = (ServerLevel) (Object) this;
        if (!FarlightServerManager.getInstance().getTickOptimizer().shouldTickEntity(self, entity)) {
            ci.cancel();
        }
    }
}
