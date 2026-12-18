package dev._54k.farlight.server;

import com.mojang.brigadier.CommandDispatcher;
import dev._54k.farlight.net.PlaneAClient;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;

import java.util.Locale;

/**
 * Registers {@code /farlight status} for live TPS/MSPT, throttling ratio, and Plane A worker diagnostics.
 */
public final class FarlightCommand {
    private FarlightCommand() {
    }

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher) {
        dispatcher.register(Commands.literal("farlight")
                .requires(src -> src.hasPermission(2))
                .then(Commands.literal("status").executes(ctx -> {
                    CommandSourceStack src = ctx.getSource();
                    FarlightServerManager mgr = FarlightServerManager.getInstance();
                    ServerTickOptimizer opt = mgr.getTickOptimizer();
                    PlaneAClient client = mgr.getPlaneAClient();

                    String backendState = (client == null)
                            ? "DISABLED"
                            : (client.isConnected() ? "CONNECTED" : "DISCONNECTED (vanilla fallback)");

                    long cExec = opt.getLastChunkTicksExecuted();
                    long cSkip = opt.getLastChunkTicksSkipped();
                    long cTotal = Math.max(1L, cExec + cSkip);
                    double cSavedPct = (cSkip * 100.0) / cTotal;

                    long eExec = opt.getLastEntityTicksExecuted();
                    long eSkip = opt.getLastEntityTicksSkipped();
                    long eTotal = Math.max(1L, eExec + eSkip);
                    double eSavedPct = (eSkip * 100.0) / eTotal;

                    StringBuilder sb = new StringBuilder();
                    sb.append(String.format(Locale.ROOT,
                            "[Farlight] TPS: %.1f | MSPT: %.2f ms | Adaptive: x%d%n",
                            opt.getEstimatedTps(), opt.getEmaMspt(), opt.getAdaptiveMultiplier()));
                    sb.append(String.format(Locale.ROOT,
                            "  Chunk ticks/s: %d run, %d throttled (%.1f%% saved)%n",
                            cExec, cSkip, cSavedPct));
                    sb.append(String.format(Locale.ROOT,
                            "  Entity ticks/s: %d run, %d throttled (%.1f%% saved)%n",
                            eExec, eSkip, eSavedPct));
                    sb.append(String.format(Locale.ROOT,
                            "  Plane A Rust worker: %s%n", backendState));

                    for (FarlightServerManager.WorldContextState w : mgr.getRegisteredContexts()) {
                        sb.append(String.format(Locale.ROOT,
                                "  - %s: ctx=%d mode=%s%n",
                                w.dimension().location(), w.worldCtxId(), w.mode()));
                    }

                    src.sendSuccess(() -> Component.literal(sb.toString().trim()), false);
                    return 1;
                })));
    }
}
