package dev._54k.farlight;

import com.mojang.logging.LogUtils;
import dev._54k.farlight.server.FarlightServerManager;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.neoforge.common.NeoForge;
import org.slf4j.Logger;

/**
 * Main entrypoint for the Farlight server-side NeoForge 1.21.1 performance & worldgen offload mod.
 * Requires no client-side installation (no LOD / Plane B networking).
 */
@Mod(FarlightMod.MOD_ID)
public final class FarlightMod {
    public static final String MOD_ID = "farlight";
    public static final Logger LOGGER = LogUtils.getLogger();

    public FarlightMod(IEventBus modEventBus, ModContainer modContainer) {
        modContainer.registerConfig(ModConfig.Type.SERVER, FarlightConfig.SERVER_SPEC);

        // Register server-side lifecycle, worldgen offload, and 64-128 chunk simulation tick hooks
        FarlightServerManager.registerEvents(NeoForge.EVENT_BUS);

        LOGGER.info("Farlight server-side mod initialized (mod_id={})", MOD_ID);
    }
}
