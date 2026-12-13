package dev._54k.farlight.client.net;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.client.FarlightClient;
import dev._54k.farlight.proto.LodAuthSyncPayload;
import net.neoforged.neoforge.network.handling.IPayloadContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Handles {@link LodAuthSyncPayload} sent from the NeoForge server upon login and token rotation.
 */
public final class ClientPayloadHandler {
    private static final Logger LOGGER = LoggerFactory.getLogger(ClientPayloadHandler.class);

    private ClientPayloadHandler() {}

    /**
     * Entry point for NeoForge {@code PayloadRegistrar.playToClient(...)} registration.
     */
    public static void handleLodAuthSync(LodAuthSyncPayload payload, IPayloadContext context) {
        context.enqueueWork(() -> {
            if (!FarlightConfig.CLIENT.lodEnabled.get()) {
                LOGGER.debug("Received LodAuthSyncPayload while client LOD is disabled; ignoring");
                return;
            }
            LOGGER.info("Received Farlight Plane B auth sync: endpoint={}, worldCtxId={}",
                    payload.quicEndpoint(), payload.worldCtxId());
            FarlightClient.onAuthSyncReceived(
                    payload.token(),
                    payload.paletteHash(),
                    payload.quicEndpoint(),
                    payload.worldCtxId()
            );
        });
    }
}
