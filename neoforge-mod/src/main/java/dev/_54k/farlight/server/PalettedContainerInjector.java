package dev._54k.farlight.server;

import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.SectionPayload;
import net.minecraft.core.Holder;
import net.minecraft.core.IdMap;
import net.minecraft.util.BitStorage;
import net.minecraft.util.SimpleBitStorage;
import net.minecraft.util.ZeroBitStorage;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.Palette;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.chunk.PalettedContainerRO;
import net.minecraft.world.level.levelgen.Heightmap;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * Zero-copy injector that populates {@link LevelChunkSection} block states, biome containers,
 * section counters, and {@link Heightmap} raw arrays directly from a {@link ChunkPayload},
 * avoiding 98,304 per-block {@code setBlockState} calls.
 */
public final class PalettedContainerInjector {
    private static final int SECTION_BLOCK_COUNT = 4096;
    private static final int SECTION_BIOME_COUNT = 64;

    private PalettedContainerInjector() {
    }

    /**
     * Injects all sections and heightmaps from {@code payload} into {@code chunk}.
     *
     * @param chunk   target ProtoChunk / ChunkAccess
     * @param payload received Rust backend ChunkPayload
     * @param palette synchronized global BlockState/Biome palette for this dimension
     */
    public static void inject(ChunkAccess chunk, ChunkPayload payload, WorldGenContextExporter.SyncedPalette palette) {
        LevelChunkSection[] sections = chunk.getSections();
        int minSectionY = chunk.getMinSection();

        for (SectionPayload sp : payload.sections()) {
            int sectionIndex = sp.sectionY() - minSectionY;
            if (sectionIndex < 0 || sectionIndex >= sections.length) {
                continue;
            }
            LevelChunkSection section = sections[sectionIndex];
            if (section == null) {
                continue;
            }

            if (sp.empty()) {
                injectEmptyBlockSection(section);
            } else {
                injectBlockSection(section, sp, palette);
            }

            if (payload.biomeIncluded() && sp.biomePalette().length > 0) {
                injectBiomeSection(section, sp, palette);
            }
        }

        // Inject precomputed Worldgen heightmaps directly via Heightmap.setRawData when bit-widths match,
        // or cleanly prime them without warning spam when dimension height != noise height (e.g. Nether/End 256 vs 128).
        Set<Heightmap.Types> toPrime = EnumSet.noneOf(Heightmap.Types.class);
        applyOrMarkHeightmap(chunk, Heightmap.Types.WORLD_SURFACE_WG, payload.heightmapWorldSurfaceWg(), toPrime);
        applyOrMarkHeightmap(chunk, Heightmap.Types.OCEAN_FLOOR_WG, payload.heightmapOceanFloorWg(), toPrime);
        if (!toPrime.isEmpty()) {
            Heightmap.primeHeightmaps(chunk, toPrime);
        }
    }

    private static void applyOrMarkHeightmap(
            ChunkAccess chunk,
            Heightmap.Types type,
            long[] rawData,
            Set<Heightmap.Types> toPrime
    ) {
        if (rawData == null || rawData.length == 0) {
            return;
        }
        Heightmap hm = chunk.getOrCreateHeightmapUnprimed(type);
        if (hm.getRawData().length == rawData.length) {
            hm.setRawData(chunk, type, rawData);
        } else {
            toPrime.add(type);
        }
    }

    private static void injectEmptyBlockSection(LevelChunkSection section) {
        PalettedContainer<BlockState> container = section.states;
        PalettedContainer.Strategy strategy = container.strategy;
        PalettedContainer.Configuration<BlockState> config = strategy.getConfiguration(Block.BLOCK_STATE_REGISTRY, 0);
        Palette<BlockState> palette = config.factory().create(0, Block.BLOCK_STATE_REGISTRY, container, List.of(Blocks.AIR.defaultBlockState()));
        BitStorage storage = new ZeroBitStorage(SECTION_BLOCK_COUNT);
        container.data = new PalettedContainer.Data<>(config, storage, palette);

        section.nonEmptyBlockCount = 0;
        section.tickingBlockCount = 0;
        section.tickingFluidCount = 0;
    }

    private static void injectBlockSection(
            LevelChunkSection section,
            SectionPayload sp,
            WorldGenContextExporter.SyncedPalette syncedPalette
    ) {
        PalettedContainer<BlockState> container = section.states;
        PalettedContainer.Strategy strategy = container.strategy;
        int bits = sp.bitsPerEntry();

        List<BlockState> localStates = new ArrayList<>(sp.blockPalette().length);
        boolean hasTickingBlock = false;
        boolean hasTickingFluid = false;
        for (int globalId : sp.blockPalette()) {
            BlockState state = syncedPalette.getBlockState(globalId);
            localStates.add(state);
            if (state.isRandomlyTicking()) {
                hasTickingBlock = true;
            }
            if (!state.getFluidState().isEmpty() && state.getFluidState().isRandomlyTicking()) {
                hasTickingFluid = true;
            }
        }

        PalettedContainer.Configuration<BlockState> config = strategy.getConfiguration(Block.BLOCK_STATE_REGISTRY, bits);
        BitStorage storage = createBitStorage(config.bits(), SECTION_BLOCK_COUNT, sp.blockStorage());
        Palette<BlockState> palette = config.factory().create(
                config.bits(),
                Block.BLOCK_STATE_REGISTRY,
                container,
                bits == 0 && localStates.isEmpty() ? List.of(Blocks.AIR.defaultBlockState()) : localStates
        );

        container.data = new PalettedContainer.Data<>(config, storage, palette);
        section.nonEmptyBlockCount = (short) Math.min(SECTION_BLOCK_COUNT, sp.nonEmptyBlockCount());

        // Only recount ticking blocks/fluids if the section's local palette actually contains any
        if (hasTickingBlock || hasTickingFluid) {
            short[] ticks = new short[2]; // [0] = tickingBlock, [1] = tickingFluid
            container.count((state, count) -> {
                if (state.isRandomlyTicking()) {
                    ticks[0] += (short) count;
                }
                if (!state.getFluidState().isEmpty() && state.getFluidState().isRandomlyTicking()) {
                    ticks[1] += (short) count;
                }
            });
            section.tickingBlockCount = ticks[0];
            section.tickingFluidCount = ticks[1];
        } else {
            section.tickingBlockCount = 0;
            section.tickingFluidCount = 0;
        }
    }

    private static void injectBiomeSection(
            LevelChunkSection section,
            SectionPayload sp,
            WorldGenContextExporter.SyncedPalette syncedPalette
    ) {
        PalettedContainerRO<Holder<Biome>> existingRo = section.biomes;
        PalettedContainer<Holder<Biome>> biomeContainer = existingRo.recreate();
        PalettedContainer.Strategy strategy = biomeContainer.strategy;
        IdMap<Holder<Biome>> biomeIdMap = syncedPalette.biomeIdMap();

        int bits = sp.biomeBitsPerEntry();
        List<Holder<Biome>> localBiomes = new ArrayList<>(sp.biomePalette().length);
        for (int globalBiomeId : sp.biomePalette()) {
            localBiomes.add(syncedPalette.getBiome(globalBiomeId));
        }

        PalettedContainer.Configuration<Holder<Biome>> config = strategy.getConfiguration(biomeIdMap, bits);
        BitStorage storage = createBitStorage(config.bits(), SECTION_BIOME_COUNT, sp.biomeStorage());
        Palette<Holder<Biome>> palette = config.factory().create(config.bits(), biomeIdMap, biomeContainer, localBiomes);

        biomeContainer.data = new PalettedContainer.Data<>(config, storage, palette);
        section.biomes = biomeContainer;
    }

    private static BitStorage createBitStorage(int bits, int size, long[] rawWords) {
        if (bits == 0) {
            return new ZeroBitStorage(size);
        }
        try {
            return new SimpleBitStorage(bits, size, rawWords);
        } catch (SimpleBitStorage.InitializationException e) {
            FarlightMod.LOGGER.warn("BitStorage size mismatch (bits={}, size={}, words={}); resizing buffer",
                    bits, size, rawWords.length);
            SimpleBitStorage fallback = new SimpleBitStorage(bits, size);
            long[] dest = fallback.getRaw();
            System.arraycopy(rawWords, 0, dest, 0, Math.min(rawWords.length, dest.length));
            return fallback;
        }
    }
}
