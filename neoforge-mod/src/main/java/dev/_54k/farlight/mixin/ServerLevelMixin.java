package dev._54k.farlight.mixin;

import dev._54k.farlight.server.FarlightServerManager;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Captures server-side block state mutations and forwards them to {@link FarlightServerManager}'s
 * lock-free {@code BlockDeltaTracker} for periodic {@code BlockDeltaBatch} LOD updates.
 */
@Mixin(ServerLevel.class)
public abstract class ServerLevelMixin {
    @Inject(method = "onBlockStateChange", at = @At("TAIL"))
    private void farlight$onBlockStateChange(
            BlockPos pos,
            BlockState oldState,
            BlockState newState,
            CallbackInfo ci
    ) {
        ServerLevel self = (ServerLevel) (Object) this;
        FarlightServerManager.getInstance().onBlockStateChange(self, pos, oldState, newState);
    }
}
