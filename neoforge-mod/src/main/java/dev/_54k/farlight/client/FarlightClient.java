package dev._54k.farlight.client;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.client.compat.SodiumCompat;
import dev._54k.farlight.client.lod.LodQuadTree;
import dev._54k.farlight.client.lod.MaterialDictionaryBuilder;
import dev._54k.farlight.client.net.PlaneBQuicClient;
import dev._54k.farlight.client.render.LodSsboRenderer;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.renderer.culling.Frustum;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.bus.api.SubscribeEvent;
import net.neoforged.fml.common.EventBusSubscriber;
import net.neoforged.fml.event.lifecycle.FMLClientSetupEvent;
import net.neoforged.neoforge.client.event.ClientPlayerNetworkEvent;
import net.neoforged.neoforge.client.event.ClientTickEvent;
import net.neoforged.neoforge.client.event.RegisterClientReloadListenersEvent;
import net.neoforged.neoforge.client.event.RenderLevelStageEvent;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Main NeoForge 1.21.1 client entry point for the Farlight mod.
 *
 * <p>Coordinates {@link MaterialDictionaryBuilder} resource reload registration,
 * {@link PlaneBQuicClient} streaming lifecycle, {@link LodQuadTree} tick scheduling,
 * {@link LodSsboRenderer} solid/translucent render passes, and {@link SodiumCompat} detection.</p>
 */
@EventBusSubscriber(modid = FarlightMod.MOD_ID, value = Dist.CLIENT)
public final class FarlightClient {
    private static final Logger LOGGER = LoggerFactory.getLogger(FarlightClient.class);

    private static final MaterialDictionaryBuilder MATERIAL_DICTIONARY = new MaterialDictionaryBuilder();
    private static final PlaneBQuicClient QUIC_CLIENT = new PlaneBQuicClient();
    private static final LodQuadTree LOD_QUAD_TREE = new LodQuadTree();
    private static final LodSsboRenderer LOD_RENDERER = new LodSsboRenderer();

    private static volatile Frustum lastCapturedFrustum;
    private static int tickCounter = 0;

    private FarlightClient() {}

    public static MaterialDictionaryBuilder getMaterialDictionary() {
        return MATERIAL_DICTIONARY;
    }

    public static PlaneBQuicClient getQuicClient() {
        return QUIC_CLIENT;
    }

    public static LodQuadTree getLodQuadTree() {
        return LOD_QUAD_TREE;
    }

    public static LodSsboRenderer getLodRenderer() {
        return LOD_RENDERER;
    }

    /**
     * Called by {@link dev._54k.farlight.client.net.ClientPayloadHandler} upon receiving {@code LodAuthSyncPayload}.
     */
    public static void onAuthSyncReceived(byte[] token, byte[] paletteHash, String quicEndpoint, int worldCtxId) {
        LOD_QUAD_TREE.setWorldCtxId(worldCtxId);
        QUIC_CLIENT.updateAuth(token, paletteHash, quicEndpoint, worldCtxId);
    }

    @EventBusSubscriber(modid = FarlightMod.MOD_ID, bus = EventBusSubscriber.Bus.MOD, value = Dist.CLIENT)
    public static final class ModBusEvents {
        private ModBusEvents() {}

        @SubscribeEvent
        public static void onClientSetup(FMLClientSetupEvent event) {
            SodiumCompat.init();
            LOGGER.info("Farlight client initialized (renderer bridge: {})", SodiumCompat.getActiveRendererName());
        }

        @SubscribeEvent
        public static void onRegisterReloadListeners(RegisterClientReloadListenersEvent event) {
            event.registerReloadListener(MATERIAL_DICTIONARY);
            LOGGER.debug("Registered Farlight MaterialDictionaryBuilder reload listener");
        }
    }

    @SubscribeEvent
    public static void onRenderLevelStage(RenderLevelStageEvent event) {
        if (!FarlightConfig.CLIENT.lodEnabled.get()) {
            return;
        }
        Minecraft mc = Minecraft.getInstance();
        ClientLevel level = mc.level;
        if (level == null) {
            return;
        }

        RenderLevelStageEvent.Stage stage = event.getStage();
        if (stage == RenderLevelStageEvent.Stage.AFTER_SOLID_BLOCKS) {
            lastCapturedFrustum = event.getFrustum();
            LOD_RENDERER.renderPass(
                    level,
                    event.getCamera(),
                    event.getModelViewMatrix(),
                    event.getProjectionMatrix(),
                    event.getFrustum(),
                    MATERIAL_DICTIONARY,
                    0 // Solid/opaque LOD pass
            );
        } else if (stage == RenderLevelStageEvent.Stage.AFTER_TRIPWIRE_BLOCKS) {
            // Immediately precedes AFTER_TRANSLUCENT_BLOCKS in NeoForge 1.21.1 pipeline
            LOD_RENDERER.renderPass(
                    level,
                    event.getCamera(),
                    event.getModelViewMatrix(),
                    event.getProjectionMatrix(),
                    event.getFrustum(),
                    MATERIAL_DICTIONARY,
                    1 // Translucent/water LOD pass
            );
        }
    }

    @SubscribeEvent
    public static void onClientTickPost(ClientTickEvent.Post event) {
        if (!FarlightConfig.CLIENT.lodEnabled.get()) {
            return;
        }
        // Run quadtree scheduling every 5 ticks (~250ms) to minimize CPU overhead
        if (++tickCounter % 5 != 0) {
            return;
        }
        Minecraft mc = Minecraft.getInstance();
        ClientLevel level = mc.level;
        LocalPlayer player = mc.player;
        if (level == null || player == null) {
            return;
        }
        LOD_QUAD_TREE.tick(level, player, lastCapturedFrustum, QUIC_CLIENT, LOD_RENDERER);
    }

    @SubscribeEvent
    public static void onLoggingOut(ClientPlayerNetworkEvent.LoggingOut event) {
        LOGGER.info("Client logging out; shutting down Plane B QUIC stream and clearing LOD caches");
        QUIC_CLIENT.shutdown();
        LOD_QUAD_TREE.clear(LOD_RENDERER);
        lastCapturedFrustum = null;
        tickCounter = 0;
    }
}
