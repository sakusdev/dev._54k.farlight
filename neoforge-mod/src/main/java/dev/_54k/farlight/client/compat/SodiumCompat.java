package dev._54k.farlight.client.compat;

import net.neoforged.fml.ModList;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.reflect.Method;

/**
 * Reflection-based compatibility bridge for Sodium / Embeddium.
 *
 * <p>Avoids any hard compile-time dependency on Sodium while detecting its presence and
 * coordinating terrain render pass integration and loaded-chunk visibility queries.</p>
 */
public final class SodiumCompat {
    private static final Logger LOGGER = LoggerFactory.getLogger(SodiumCompat.class);

    private static volatile boolean initialized = false;
    private static volatile boolean sodiumLoaded = false;
    private static volatile boolean embeddiumLoaded = false;
    private static volatile String activeRendererName = "Vanilla";

    private static Class<?> sodiumWorldRendererClass;
    private static Method sodiumInstanceNullableMethod;

    private SodiumCompat() {}

    /**
     * Probes {@link ModList} and resolves optional Sodium reflection handles safely.
     */
    public static void init() {
        if (initialized) {
            return;
        }
        synchronized (SodiumCompat.class) {
            if (initialized) {
                return;
            }
            ModList modList = ModList.get();
            sodiumLoaded = modList != null && modList.isLoaded("sodium");
            embeddiumLoaded = modList != null && modList.isLoaded("embeddium");

            if (sodiumLoaded) {
                activeRendererName = "Sodium";
                probeSodiumClass("net.caffeinemc.mods.sodium.client.render.SodiumWorldRenderer");
            } else if (embeddiumLoaded) {
                activeRendererName = "Embeddium";
                probeSodiumClass("me.jellysquid.mods.sodium.client.render.SodiumWorldRenderer");
                if (sodiumWorldRendererClass == null) {
                    probeSodiumClass("org.embeddedt.embeddium.impl.render.SodiumWorldRenderer");
                }
            } else {
                activeRendererName = "Vanilla";
            }

            LOGGER.info("Farlight renderer compatibility bridge initialized: {}", activeRendererName);
            initialized = true;
        }
    }

    private static void probeSodiumClass(String className) {
        try {
            Class<?> clazz = Class.forName(className);
            Method instanceMethod = clazz.getMethod("instanceNullable");
            sodiumWorldRendererClass = clazz;
            sodiumInstanceNullableMethod = instanceMethod;
            LOGGER.debug("Resolved SodiumWorldRenderer reflection hook: {}", className);
        } catch (Throwable t) {
            LOGGER.debug("Optional Sodium class {} unavailable ({}); falling back to RenderLevelStageEvent",
                    className, t.getClass().getSimpleName());
        }
    }

    public static boolean isSodiumPresent() {
        if (!initialized) {
            init();
        }
        return sodiumLoaded || embeddiumLoaded;
    }

    public static String getActiveRendererName() {
        if (!initialized) {
            init();
        }
        return activeRendererName;
    }

    /**
     * Checks whether Sodium's active world renderer instance is currently bound and ready.
     */
    public static boolean isSodiumWorldRendererActive() {
        if (!isSodiumPresent() || sodiumInstanceNullableMethod == null) {
            return false;
        }
        try {
            return sodiumInstanceNullableMethod.invoke(null) != null;
        } catch (Throwable t) {
            return false;
        }
    }

    /**
     * Hook invoked before Farlight submits its GPU SSBO draw calls so GL state aligns cleanly
     * with Sodium's terrain pass (which may leave custom VAO/UBO/depth states bound).
     */
    public static void beforeLodRenderPass() {
        // When Sodium is active, LodSsboRenderer explicitly saves and restores VAO, program,
        // depth mask, blend, and cull state around glMultiDrawArraysIndirect.
    }

    /**
     * Hook invoked after Farlight completes its LOD render pass.
     */
    public static void afterLodRenderPass() {
        // Reserved for future Sodium terrain shader / chunk graph synchronization.
    }
}
