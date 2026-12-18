package dev._54k.farlight.server;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.mojang.serialization.JsonOps;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.proto.FrameCodec;
import dev._54k.farlight.proto.WorldContextPayload;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import it.unimi.dsi.fastutil.doubles.DoubleList;
import it.unimi.dsi.fastutil.objects.Object2IntOpenHashMap;
import it.unimi.dsi.fastutil.objects.Reference2IntOpenHashMap;
import net.minecraft.commands.arguments.blocks.BlockStateParser;
import net.minecraft.core.Holder;
import net.minecraft.core.IdMap;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.RegistryOps;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.CubicSpline;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.FixedBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * Exports a {@link ServerLevel}'s {@link NoiseBasedChunkGenerator} configuration into a
 * {@link WorldContextPayload.RegisterRequest} containing:
 * <ul>
 *     <li>Compiled {@link NoiseRouter} {@link DensityFunction} DAG binary IR</li>
 *     <li>{@link BiomeSource} binary IR (MultiNoise / End / Fixed / Checkerboard / Custom)</li>
 *     <li>{@link SurfaceRules.RuleSource} IR</li>
 *     <li>Synchronized global {@link BlockState} and {@link Biome} palettes</li>
 * </ul>
 */
public final class WorldGenContextExporter {
    // Density IR opcodes matching Rust mc-worldgen-ir/src/density.rs (TAG_CONSTANT..TAG_BLEND_DENSITY)
    private static final byte TAG_CONSTANT = 0x01;
    private static final byte TAG_NOISE = 0x02;
    private static final byte TAG_SHIFTED_NOISE = 0x03;
    private static final byte TAG_SHIFT_A = 0x04;
    private static final byte TAG_SHIFT_B = 0x05;
    private static final byte TAG_SHIFT = 0x06;
    private static final byte TAG_ADD = 0x07;
    private static final byte TAG_MUL = 0x08;
    private static final byte TAG_MIN = 0x09;
    private static final byte TAG_MAX = 0x0A;
    private static final byte TAG_CLAMP = 0x0B;
    private static final byte TAG_ABS = 0x0C;
    private static final byte TAG_SQUARE = 0x0D;
    private static final byte TAG_CUBE = 0x0E;
    private static final byte TAG_HALF_NEGATIVE = 0x0F;
    private static final byte TAG_QUARTER_NEGATIVE = 0x10;
    private static final byte TAG_SQUEEZE = 0x11;
    private static final byte TAG_INTERPOLATED = 0x12;
    private static final byte TAG_FLAT_CACHE = 0x13;
    private static final byte TAG_CACHE_2D = 0x14;
    private static final byte TAG_CACHE_ONCE = 0x15;
    private static final byte TAG_CACHE_ALL_IN_CELL = 0x16;
    private static final byte TAG_Y_CLAMPED_GRADIENT = 0x17;
    private static final byte TAG_WEIRD_SCALED_SAMPLER = 0x18;
    private static final byte TAG_RANGE_CHOICE = 0x19;
    private static final byte TAG_SPLINE = 0x1A;
    private static final byte TAG_BLENDED_NOISE = 0x1B;
    private static final byte TAG_END_ISLANDS = 0x1C;
    private static final byte TAG_BLEND_ALPHA = 0x1D;
    private static final byte TAG_BLEND_OFFSET = 0x1E;
    private static final byte TAG_BLEND_DENSITY = 0x1F;

    // BiomeSource IR tags matching Rust mc-biome::BiomeSource::decode
    private static final byte BIOME_SRC_FIXED = 0x01;
    private static final byte BIOME_SRC_MULTI_NOISE = 0x02;
    private static final byte BIOME_SRC_TERRA_BLENDER = 0x03;

    private WorldGenContextExporter() {
    }

    /**
     * Bidirectional BlockState and Biome palette synchronized between JVM and Rust backend.
     */
    public static final class SyncedPalette {
        private final BlockState[] blockStates;
        private final Reference2IntOpenHashMap<BlockState> blockStateToId;
        private final List<WorldContextPayload.BlockPaletteEntry> blockPaletteEntries;

        private final Holder<Biome>[] biomes;
        private final Object2IntOpenHashMap<ResourceLocation> biomeKeyToId;
        private final List<WorldContextPayload.BiomePaletteEntry> biomePaletteEntries;
        private final IdMap<Holder<Biome>> biomeIdMap;

        @SuppressWarnings("unchecked")
        private SyncedPalette(
                List<BlockState> blockStateList,
                List<WorldContextPayload.BlockPaletteEntry> blockPaletteEntries,
                List<Holder<Biome>> biomeList,
                List<WorldContextPayload.BiomePaletteEntry> biomePaletteEntries,
                IdMap<Holder<Biome>> biomeIdMap
        ) {
            this.blockStates = blockStateList.toArray(new BlockState[0]);
            this.blockPaletteEntries = List.copyOf(blockPaletteEntries);
            this.blockStateToId = new Reference2IntOpenHashMap<>(this.blockStates.length);
            this.blockStateToId.defaultReturnValue(-1);
            for (int i = 0; i < this.blockStates.length; i++) {
                this.blockStateToId.put(this.blockStates[i], i);
            }

            this.biomes = biomeList.toArray(new Holder[0]);
            this.biomePaletteEntries = List.copyOf(biomePaletteEntries);
            this.biomeKeyToId = new Object2IntOpenHashMap<>(this.biomes.length);
            this.biomeKeyToId.defaultReturnValue(-1);
            for (int i = 0; i < this.biomes.length; i++) {
                int idx = i;
                this.biomes[i].unwrapKey().ifPresent(k -> this.biomeKeyToId.put(k.location(), idx));
            }
            this.biomeIdMap = biomeIdMap;
        }

        public BlockState getBlockState(int globalId) {
            if (globalId < 0 || globalId >= blockStates.length) {
                return Blocks.AIR.defaultBlockState();
            }
            return blockStates[globalId];
        }

        public int getBlockStateId(BlockState state) {
            return blockStateToId.getInt(state);
        }

        public Holder<Biome> getBiome(int globalId) {
            if (globalId < 0 || globalId >= biomes.length) {
                return biomes[0];
            }
            return biomes[globalId];
        }

        public int getBiomeId(Holder<Biome> biome) {
            return biome.unwrapKey()
                    .map(k -> biomeKeyToId.getInt(k.location()))
                    .orElse(0);
        }

        public IdMap<Holder<Biome>> biomeIdMap() {
            return biomeIdMap;
        }

        public List<WorldContextPayload.BlockPaletteEntry> blockPaletteEntries() {
            return blockPaletteEntries;
        }

        public List<WorldContextPayload.BiomePaletteEntry> biomePaletteEntries() {
            return biomePaletteEntries;
        }
    }

    public record ExportResult(
            WorldContextPayload.RegisterRequest request,
            SyncedPalette palette,
            boolean hasUnsupportedDensityNodes,
            boolean customBiomeSource,
            List<String> unsupportedReasons
    ) {
    }

    public static ExportResult export(ServerLevel level, NoiseBasedChunkGenerator generator) {
        SyncedPalette palette = buildSyncedPalette(level);
        NoiseGeneratorSettings settings = generator.settings.value();
        NoiseSettings noiseSettings = settings.noiseSettings();
        RegistryOps<JsonElement> registryOps = level.registryAccess().createSerializationContext(JsonOps.INSTANCE);

        List<String> unsupportedReasons = new ArrayList<>();

        // 1. Export DensityFunction DAG IR
        DensityDagEncoder densityEncoder = new DensityDagEncoder(registryOps, unsupportedReasons);
        byte[] densityIr = densityEncoder.encode(settings, palette);

        // 2. Export BiomeSource IR
        BiomeSource biomeSource = generator.getBiomeSource();
        BiomeSourceEncoding biomeEncoding = encodeBiomeSource(biomeSource, palette);
        if (biomeEncoding.custom()) {
            unsupportedReasons.add("Custom BiomeSource: " + biomeSource.getClass().getName());
        }

        // 3. SurfaceRules: keep empty so JVM applies exact vanilla & TerraBlender per-region surface rules
        // while Rust SIMD offloads all heavy 3D fillFromNoise density & aquifer work (NoiseOnly mode).
        byte[] surfaceRulesIr = new byte[0];

        WorldContextPayload.RegisterRequest req = new WorldContextPayload.RegisterRequest(
                level.dimension().location().toString(),
                level.getSeed(),
                noiseSettings.minY(),
                noiseSettings.height(),
                noiseSettings.getCellWidth(),
                noiseSettings.getCellHeight(),
                Math.max(0, palette.getBlockStateId(settings.defaultBlock())),
                Math.max(0, palette.getBlockStateId(settings.defaultFluid())),
                settings.seaLevel(),
                settings.aquifersEnabled(),
                settings.useLegacyRandomSource(),
                densityIr,
                biomeEncoding.bytes(),
                surfaceRulesIr,
                palette.blockPaletteEntries(),
                palette.biomePaletteEntries()
        );

        return new ExportResult(
                req,
                palette,
                densityEncoder.hasUnsupportedNodes(),
                biomeEncoding.custom(),
                List.copyOf(unsupportedReasons)
        );
    }

    private static SyncedPalette buildSyncedPalette(ServerLevel level) {
        List<BlockState> blockStates = new ArrayList<>();
        List<WorldContextPayload.BlockPaletteEntry> blockEntries = new ArrayList<>();
        int stateIdx = 0;
        for (BlockState state : Block.BLOCK_STATE_REGISTRY) {
            blockStates.add(state);
            byte flags = 0;
            if (state.isAir()) {
                flags |= WorldContextPayload.BLOCK_FLAG_AIR;
            }
            if (!state.getFluidState().isEmpty()) {
                flags |= WorldContextPayload.BLOCK_FLAG_FLUID;
            }
            if (!state.canOcclude()) {
                flags |= WorldContextPayload.BLOCK_FLAG_TRANSPARENT;
            }
            blockEntries.add(new WorldContextPayload.BlockPaletteEntry(
                    stateIdx++,
                    BlockStateParser.serialize(state),
                    flags
            ));
        }

        Registry<Biome> biomeRegistry = level.registryAccess().registryOrThrow(Registries.BIOME);
        List<Holder<Biome>> biomeHolders = new ArrayList<>();
        List<WorldContextPayload.BiomePaletteEntry> biomeEntries = new ArrayList<>();
        biomeRegistry.holders().forEach(holder -> {
            int biomeId = biomeHolders.size();
            biomeHolders.add(holder);
            biomeEntries.add(new WorldContextPayload.BiomePaletteEntry(
                    biomeId,
                    holder.key().location().toString()
            ));
        });

        return new SyncedPalette(
                blockStates,
                blockEntries,
                biomeHolders,
                biomeEntries,
                biomeRegistry.asHolderIdMap()
        );
    }

    private record BiomeSourceEncoding(byte[] bytes, boolean custom) {
    }

    private static BiomeSourceEncoding encodeBiomeSource(BiomeSource source, SyncedPalette palette) {
        ByteBuf buf = Unpooled.buffer(1024);
        try {
            if (source instanceof MultiNoiseBiomeSource multiNoise) {
                Climate.ParameterList<Holder<Biome>> params = multiNoise.parameters();
                // Detect TerraBlender patched MultiNoiseBiomeSource via safe reflection (no hard dependency).
                if (isTerraBlenderExtendedParameterList(params)) {
                    FarlightMod.LOGGER.info(
                            "Detected TerraBlender IExtendedParameterList on {}; delegating biome selection to JVM (NoiseOnly offload) to preserve modded regions",
                            source.getClass().getSimpleName()
                    );
                    // Empty biomeSourceIr instructs Rust worker to negotiate NoiseOnly mode:
                    // Java evaluates exact TerraBlender biomes, Rust offloads heavy noise/aquifer/density work.
                    return new BiomeSourceEncoding(new byte[0], true);
                }

                buf.writeByte(BIOME_SRC_MULTI_NOISE);
                writeClimateParameterList(buf, params, palette);
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else if (source instanceof FixedBiomeSource fixed) {
                buf.writeByte(BIOME_SRC_FIXED);
                Holder<Biome> biome = fixed.possibleBiomes().iterator().next();
                buf.writeIntLE(palette.getBiomeId(biome));
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else {
                // Custom BiomeSource (e.g. TheEnd, Checkerboard, Twilight Forest TFBiomeProvider):
                // send empty biome_source_ir so Rust safely uses NoiseOnly or Unsupported.
                return new BiomeSourceEncoding(new byte[0], true);
            }
        } finally {
            buf.release();
        }
    }

    /**
     * Checks via reflection whether {@code params} is a TerraBlender {@code IExtendedParameterList}
     * with active multi-region routing.
     */
    private static boolean isTerraBlenderExtendedParameterList(Climate.ParameterList<Holder<Biome>> params) {
        if (params == null) {
            return false;
        }
        try {
            Class<?> tbInterface = Class.forName("terrablender.worldgen.IExtendedParameterList");
            if (!tbInterface.isInstance(params)) {
                return false;
            }
            var isInitMethod = tbInterface.getMethod("isInitialized");
            Object initialized = isInitMethod.invoke(params);
            return Boolean.TRUE.equals(initialized);
        } catch (ClassNotFoundException ignored) {
            return false;
        } catch (ReflectiveOperationException e) {
            FarlightMod.LOGGER.debug("TerraBlender reflection probe failed (treating as TerraBlender active for safety): {}", e.getMessage());
            return true;
        }
    }

    private static void writeClimateParameterList(
            ByteBuf buf,
            Climate.ParameterList<Holder<Biome>> params,
            SyncedPalette palette
    ) {
        List<com.mojang.datafixers.util.Pair<Climate.ParameterPoint, Holder<Biome>>> values = params.values();
        buf.writeIntLE(values.size());
        for (var entry : values) {
            Climate.ParameterPoint pt = entry.getFirst();
            writeClimateParam(buf, pt.temperature());
            writeClimateParam(buf, pt.humidity());
            writeClimateParam(buf, pt.continentalness());
            writeClimateParam(buf, pt.erosion());
            writeClimateParam(buf, pt.depth());
            writeClimateParam(buf, pt.weirdness());
            // Rust ClimateRTree stores 7 dimensions where dim 6 is offset as (offset, offset).
            buf.writeLongLE(pt.offset());
            buf.writeLongLE(pt.offset());
            buf.writeIntLE(palette.getBiomeId(entry.getSecond()));
        }
    }

    private static void writeClimateParam(ByteBuf buf, Climate.Parameter param) {
        buf.writeLongLE(param.min());
        buf.writeLongLE(param.max());
    }

    private static byte[] toBytes(ByteBuf buf) {
        byte[] out = new byte[buf.readableBytes()];
        buf.readBytes(out);
        return out;
    }

    /**
     * Walks a {@link NoiseRouter}'s 15 {@link DensityFunction} roots into a deduplicated
     * topological node table + noise parameter table matching Rust {@code mc-worldgen-ir::NoiseRouterIr::decode}.
     */
    private static final class DensityDagEncoder {
        private record NoiseEntry(String name, int firstOctave, double[] amplitudes) {
        }

        private final RegistryOps<JsonElement> registryOps;
        private final List<String> unsupportedReasons;
        private final Map<DensityFunction, Integer> nodeIds = new IdentityHashMap<>();
        private final List<byte[]> encodedNodes = new ArrayList<>();
        private final Map<String, Integer> noiseIndices = new HashMap<>();
        private final List<NoiseEntry> noises = new ArrayList<>();
        private boolean unsupportedFound = false;

        DensityDagEncoder(RegistryOps<JsonElement> registryOps, List<String> unsupportedReasons) {
            this.registryOps = registryOps;
            this.unsupportedReasons = unsupportedReasons;
        }

        boolean hasUnsupportedNodes() {
            return unsupportedFound;
        }

        byte[] encode(NoiseGeneratorSettings settings, SyncedPalette palette) {
            NoiseRouter router = settings.noiseRouter();

            int[] roots = new int[15];
            roots[0] = visit(router.barrierNoise());
            roots[1] = visit(router.fluidLevelFloodednessNoise());
            roots[2] = visit(router.fluidLevelSpreadNoise());
            roots[3] = visit(router.lavaNoise());
            roots[4] = visit(router.temperature());
            roots[5] = visit(router.vegetation());
            roots[6] = visit(router.continents());
            roots[7] = visit(router.erosion());
            roots[8] = visit(router.depth());
            roots[9] = visit(router.ridges());
            roots[10] = visit(router.initialDensityWithoutJaggedness());
            roots[11] = visit(router.finalDensity());
            roots[12] = visit(router.veinToggle());
            roots[13] = visit(router.veinRidged());
            roots[14] = visit(router.veinGap());

            ByteBuf out = Unpooled.buffer(8192);
            try {
                // 1. Noise parameter table: u32 count, (u16 str name, i32 first_octave, u32 amp_len, f64[] amps)
                out.writeIntLE(noises.size());
                for (NoiseEntry n : noises) {
                    FrameCodec.writeString(out, n.name());
                    out.writeIntLE(n.firstOctave());
                    out.writeIntLE(n.amplitudes().length);
                    for (double amp : n.amplitudes()) {
                        out.writeDoubleLE(amp);
                    }
                }

                // 2. Node table: u32 count, DensityNode[]
                out.writeIntLE(encodedNodes.size());
                for (byte[] nodeBytes : encodedNodes) {
                    out.writeBytes(nodeBytes);
                }

                // 3. 15 NoiseRouter root indices (u32 each)
                for (int rootId : roots) {
                    out.writeIntLE(rootId);
                }
                return toBytes(out);
            } finally {
                out.release();
            }
        }

        private int registerNoise(DensityFunction.NoiseHolder holder) {
            String key = holder.noiseData()
                    .unwrapKey()
                    .map(k -> k.location().toString())
                    .orElse("minecraft:unknown");
            Integer existing = noiseIndices.get(key);
            if (existing != null) {
                return existing;
            }
            NormalNoise.NoiseParameters params = holder.noiseData().value();
            DoubleList ampList = params.amplitudes();
            double[] amps = new double[ampList.size()];
            for (int i = 0; i < amps.length; i++) {
                amps[i] = ampList.getDouble(i);
            }
            int idx = noises.size();
            noises.add(new NoiseEntry(key, params.firstOctave(), amps));
            noiseIndices.put(key, idx);
            return idx;
        }

        private int visit(DensityFunction fn) {
            while (fn instanceof DensityFunctions.HolderHolder holderHolder) {
                fn = holderHolder.function().value();
            }

            Integer existing = nodeIds.get(fn);
            if (existing != null) {
                return existing;
            }

            ByteBuf node = Unpooled.buffer(64);
            try {
                encodeNode(fn, node);
                int id = encodedNodes.size();
                encodedNodes.add(toBytes(node));
                nodeIds.put(fn, id);
                return id;
            } finally {
                node.release();
            }
        }

        private void encodeNode(DensityFunction fn, ByteBuf out) {
            if (fn instanceof DensityFunctions.Constant c) {
                out.writeByte(TAG_CONSTANT);
                out.writeDoubleLE(c.value());
            } else if (fn instanceof DensityFunctions.Noise n) {
                int noiseIdx = registerNoise(n.noise());
                out.writeByte(TAG_NOISE);
                out.writeIntLE(noiseIdx);
                out.writeDoubleLE(n.xzScale());
                out.writeDoubleLE(n.yScale());
            } else if (fn instanceof DensityFunctions.ShiftedNoise sn) {
                int sx = visit(sn.shiftX());
                int sy = visit(sn.shiftY());
                int sz = visit(sn.shiftZ());
                int noiseIdx = registerNoise(sn.noise());
                out.writeByte(TAG_SHIFTED_NOISE);
                out.writeIntLE(sx);
                out.writeIntLE(sy);
                out.writeIntLE(sz);
                out.writeDoubleLE(sn.xzScale());
                out.writeDoubleLE(sn.yScale());
                out.writeIntLE(noiseIdx);
            } else if (fn instanceof DensityFunctions.ShiftA sa) {
                int noiseIdx = registerNoise(sa.offsetNoise());
                out.writeByte(TAG_SHIFT_A);
                out.writeIntLE(noiseIdx);
            } else if (fn instanceof DensityFunctions.ShiftB sb) {
                int noiseIdx = registerNoise(sb.offsetNoise());
                out.writeByte(TAG_SHIFT_B);
                out.writeIntLE(noiseIdx);
            } else if (fn instanceof DensityFunctions.Shift s) {
                int noiseIdx = registerNoise(s.offsetNoise());
                out.writeByte(TAG_SHIFT);
                out.writeIntLE(noiseIdx);
            } else if (fn == DensityFunctions.BlendAlpha.INSTANCE) {
                out.writeByte(TAG_BLEND_ALPHA);
            } else if (fn == DensityFunctions.BlendOffset.INSTANCE) {
                out.writeByte(TAG_BLEND_OFFSET);
            } else if (fn instanceof DensityFunctions.BlendDensity bd) {
                int input = visit(bd.input());
                out.writeByte(TAG_BLEND_DENSITY);
                out.writeIntLE(input);
            } else if (fn instanceof DensityFunctions.BeardifierOrMarker) {
                // Beardifier is zero during initial Noise stage before structures
                out.writeByte(TAG_CONSTANT);
                out.writeDoubleLE(0.0);
            } else if (fn instanceof DensityFunctions.MarkerOrMarked marker) {
                int wrapped = visit(marker.wrapped());
                byte tag = switch (marker.type()) {
                    case Interpolated -> TAG_INTERPOLATED;
                    case FlatCache -> TAG_FLAT_CACHE;
                    case Cache2D -> TAG_CACHE_2D;
                    case CacheOnce -> TAG_CACHE_ONCE;
                    case CacheAllInCell -> TAG_CACHE_ALL_IN_CELL;
                };
                out.writeByte(tag);
                out.writeIntLE(wrapped);
            } else if (fn instanceof DensityFunctions.Clamp clamp) {
                int input = visit(clamp.input());
                out.writeByte(TAG_CLAMP);
                out.writeIntLE(input);
                out.writeDoubleLE(clamp.minValue());
                out.writeDoubleLE(clamp.maxValue());
            } else if (fn instanceof DensityFunctions.Mapped mapped) {
                int input = visit(mapped.input());
                String typeName = ((Enum<?>) mapped.type()).name();
                byte tag = switch (typeName) {
                    case "ABS" -> TAG_ABS;
                    case "SQUARE" -> TAG_SQUARE;
                    case "CUBE" -> TAG_CUBE;
                    case "HALF_NEGATIVE" -> TAG_HALF_NEGATIVE;
                    case "QUARTER_NEGATIVE" -> TAG_QUARTER_NEGATIVE;
                    case "SQUEEZE" -> TAG_SQUEEZE;
                    default -> {
                        unsupportedFound = true;
                        unsupportedReasons.add("Unsupported Mapped type: " + typeName);
                        yield TAG_ABS;
                    }
                };
                out.writeByte(tag);
                out.writeIntLE(input);
            } else if (fn instanceof DensityFunctions.TwoArgumentSimpleFunction bin) {
                int a = visit(bin.argument1());
                int b = visit(bin.argument2());
                byte tag = switch (bin.type()) {
                    case ADD -> TAG_ADD;
                    case MUL -> TAG_MUL;
                    case MIN -> TAG_MIN;
                    case MAX -> TAG_MAX;
                };
                out.writeByte(tag);
                out.writeIntLE(a);
                out.writeIntLE(b);
            } else if (fn instanceof DensityFunctions.RangeChoice rc) {
                int input = visit(rc.input());
                int inRange = visit(rc.whenInRange());
                int outRange = visit(rc.whenOutOfRange());
                out.writeByte(TAG_RANGE_CHOICE);
                out.writeIntLE(input);
                out.writeDoubleLE(rc.minInclusive());
                out.writeDoubleLE(rc.maxExclusive());
                out.writeIntLE(inRange);
                out.writeIntLE(outRange);
            } else if (fn instanceof DensityFunctions.YClampedGradient yg) {
                out.writeByte(TAG_Y_CLAMPED_GRADIENT);
                out.writeIntLE(yg.fromY());
                out.writeIntLE(yg.toY());
                out.writeDoubleLE(yg.fromValue());
                out.writeDoubleLE(yg.toValue());
            } else if (fn instanceof DensityFunctions.WeirdScaledSampler ws) {
                int input = visit(ws.input());
                int noiseIdx = registerNoise(ws.noise());
                out.writeByte(TAG_WEIRD_SCALED_SAMPLER);
                out.writeIntLE(input);
                out.writeIntLE(noiseIdx);
                out.writeByte(ws.rarityValueMapper().ordinal());
            } else if (fn instanceof DensityFunctions.EndIslandDensityFunction) {
                out.writeByte(TAG_END_ISLANDS);
            } else if (fn instanceof DensityFunctions.Spline splineFn) {
                out.writeByte(TAG_SPLINE);
                encodeSpline(splineFn.spline(), out);
            } else if (fn instanceof BlendedNoise bn) {
                var encoded = BlendedNoise.CODEC.codec().codec().encodeStart(registryOps, bn).result();
                if (encoded.isPresent() && encoded.get().isJsonObject()) {
                    JsonObject obj = encoded.get().getAsJsonObject();
                    out.writeByte(TAG_BLENDED_NOISE);
                    out.writeDoubleLE(obj.get("xz_scale").getAsDouble());
                    out.writeDoubleLE(obj.get("y_scale").getAsDouble());
                    out.writeDoubleLE(obj.get("xz_factor").getAsDouble());
                    out.writeDoubleLE(obj.get("y_factor").getAsDouble());
                    out.writeDoubleLE(obj.get("smear_scale_multiplier").getAsDouble());
                } else {
                    unsupportedFound = true;
                    unsupportedReasons.add("Failed to serialize BlendedNoise");
                    out.writeByte(TAG_CONSTANT);
                    out.writeDoubleLE(0.0);
                }
            } else {
                unsupportedFound = true;
                unsupportedReasons.add("Unsupported DensityFunction node: " + fn.getClass().getName());
                out.writeByte(TAG_CONSTANT);
                out.writeDoubleLE(0.0);
            }
        }

        private void encodeSpline(
                CubicSpline<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> spline,
                ByteBuf out
        ) {
            if (spline instanceof CubicSpline.Constant<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> c) {
                out.writeByte(0);
                out.writeFloatLE(c.value());
            } else if (spline instanceof CubicSpline.Multipoint<DensityFunctions.Spline.Point, DensityFunctions.Spline.Coordinate> mp) {
                int coordNodeId = visit(mp.coordinate().function().value());
                float[] locations = mp.locations();
                float[] derivatives = mp.derivatives();
                var values = mp.values();
                out.writeByte(1);
                out.writeIntLE(coordNodeId);
                out.writeShortLE(locations.length);
                for (int i = 0; i < locations.length; i++) {
                    out.writeFloatLE(locations[i]);
                    out.writeFloatLE(derivatives[i]);
                    encodeSpline(values.get(i), out);
                }
            } else {
                unsupportedFound = true;
                unsupportedReasons.add("Unsupported CubicSpline node: " + spline.getClass().getName());
                out.writeByte(0);
                out.writeFloatLE(0.0f);
            }
        }
    }
}
