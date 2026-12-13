package dev._54k.farlight;

import com.mojang.logging.LogUtils;
import dev._54k.farlight.client.net.ClientPayloadHandler;
import dev._54k.farlight.proto.LodAuthSyncPayload;
import dev._54k.farlight.server.FarlightServerManager;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.network.event.RegisterPayloadHandlersEvent;
import net.neoforged.neoforge.network.registration.PayloadRegistrar;
import org.slf4j.Logger;

/**
 * Main entrypoint for the Farlight NeoForge mod.
 */
@Mod(FarlightMod.MOD_ID)
public final class FarlightMod {
    public static final String MOD_ID = "farlight";
    public static final Logger LOGGER = LogUtils.getLogger();

    public FarlightMod(IEventBus modEventBus, ModContainer modContainer) {
        modContainer.registerConfig(ModConfig.Type.SERVER, FarlightConfig.SERVER_SPEC);
        modContainer.registerConfig(ModConfig.Type.CLIENT, FarlightConfig.CLIENT_SPEC);

        modEventBus.addListener(this::onRegisterPayloadHandlers);

        // Register server-side lifecycle & tick hooks on the NeoForge game event bus
        FarlightServerManager.registerEvents(NeoForge.EVENT_BUS);

        LOGGER.info("Farlight initialized (mod_id={})", MOD_ID);
    }

    private void onRegisterPayloadHandlers(RegisterPayloadHandlersEvent event) {
        PayloadRegistrar registrar = event.registrar("1").optional();
        registrar.playToClient(
                LodAuthSyncPayload.TYPE,
                LodAuthSyncPayload.STREAM_CODEC,
                ClientPayloadHandler::handleLodAuthSync
        );
    }
}
