package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.net.PlaneAClient;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Lock-free block mutation tracker capturing {@code ServerLevel#onBlockStateChange},
 * deduplicating by {@link BlockPos}, and flushing {@code BlockDeltaBatch (0x20)}
 * every {@code blockDeltaFlushMs} (default 500ms).
 */
public final class BlockDeltaTracker {
    private static final int MAX_PENDING_ENTRIES = 65_536;

    private record PendingDelta(ResourceKey<Level> dimension, BlockPos pos, BlockState newState) {
    }

    private final ConcurrentLinkedQueue<PendingDelta> queue = new ConcurrentLinkedQueue<>();
    private volatile long lastFlushMs = System.currentTimeMillis();

    public void recordChange(ResourceKey<Level> dimension, BlockPos pos, BlockState oldState, BlockState newState) {
        if (oldState == newState) {
            return;
        }
        if (queue.size() >= MAX_PENDING_ENTRIES) {
            // Drop oldest entry under extreme burst to keep memory bounded
            queue.poll();
        }
        queue.offer(new PendingDelta(dimension, pos.immutable(), newState));
    }

    public void tickFlush(PlaneAClient client, FarlightServerManager manager) {
        long now = System.currentTimeMillis();
        long intervalMs = FarlightConfig.SERVER.blockDeltaFlushMs.get();
        if (now - lastFlushMs < intervalMs) {
            return;
        }
        lastFlushMs = now;
        flushNow(client, manager);
    }

    public void flushNow(PlaneAClient client, FarlightServerManager manager) {
        if (queue.isEmpty() || !client.isConnected()) {
            return;
        }

        // Deduplicate by (dimension, BlockPos) keeping the latest BlockState
        Map<ResourceKey<Level>, Map<BlockPos, BlockState>> byDimension = new HashMap<>();
        PendingDelta entry;
        while ((entry = queue.poll()) != null) {
            byDimension
                    .computeIfAbsent(entry.dimension(), k -> new LinkedHashMap<>())
                    .put(entry.pos(), entry.newState());
        }

        for (Map.Entry<ResourceKey<Level>, Map<BlockPos, BlockState>> dimEntry : byDimension.entrySet()) {
            FarlightServerManager.WorldContextState ctx = manager.getContext(dimEntry.getKey());
            if (ctx == null || !ctx.isRegistered()) {
                continue;
            }
            Map<BlockPos, BlockState> deduped = dimEntry.getValue();
            List<PlaneAClient.BlockDelta> batch = new ArrayList<>(deduped.size());
            for (Map.Entry<BlockPos, BlockState> posEntry : deduped.entrySet()) {
                int stateId = ctx.palette().getBlockStateId(posEntry.getValue());
                if (stateId >= 0) {
                    BlockPos p = posEntry.getKey();
                    batch.add(new PlaneAClient.BlockDelta(p.getX(), p.getY(), p.getZ(), stateId));
                }
            }
            if (!batch.isEmpty()) {
                client.sendBlockDeltaBatch(ctx.worldCtxId(), batch);
            }
        }
    }

    public void clear() {
        queue.clear();
    }
}
