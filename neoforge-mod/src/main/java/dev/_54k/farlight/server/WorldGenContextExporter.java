package dev._54k.farlight.server;

import com.google.gson.JsonElement;
import com.mojang.serialization.JsonOps;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.proto.FrameCodec;
import dev._54k.farlight.proto.WorldContextPayload;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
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
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.CheckerboardColumnBiomeSource;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.FixedBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.DensityFunction;
import net.minecraft.world.level.levelgen.DensityFunctions;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.SurfaceRules;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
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
    // Density IR opcodes
    private static final byte OP_CONSTANT = 0x01;
    private static final byte OP_NOISE = 0x02;
    private static final byte OP_SHIFTED_NOISE = 0x03;
    private static final byte OP_SHIFT_A = 0x04;
    private static final byte OP_SHIFT_B = 0x05;
    private static final byte OP_SHIFT = 0x06;
    private static final byte OP_BLEND_ALPHA = 0x07;
    private static final byte OP_BLEND_OFFSET = 0x08;
    private static final byte OP_BLEND_DENSITY = 0x09;
    private static final byte OP_BEARDIFIER = 0x0A;
    private static final byte OP_MARKER = 0x0B;
    private static final byte OP_CLAMP = 0x0C;
    private static final byte OP_MAPPED = 0x0D;
    private static final byte OP_BINARY_OP = 0x0E;
    private static final byte OP_RANGE_CHOICE = 0x0F;
    private static final byte OP_Y_CLAMPED_GRADIENT = 0x10;
    private static final byte OP_WEIRD_SCALED = 0x11;
    private static final byte OP_END_ISLANDS = 0x12;
    private static final byte OP_SPLINE = 0x13;
    private static final byte OP_CODEC_JSON = 0x14;
    private static final byte OP_UNSUPPORTED = (byte) 0xFF;

    // BiomeSource IR tags
    private static final byte BIOME_SRC_MULTI_NOISE = 0x01;
    private static final byte BIOME_SRC_THE_END = 0x02;
    private static final byte BIOME_SRC_FIXED = 0x03;
    private static final byte BIOME_SRC_CHECKERBOARD = 0x04;
    private static final byte BIOME_SRC_CUSTOM = (byte) 0xFF;

    private WorldGenContextExporter() {
    }

    /**
     * Bidirectional BlockState and Biome palette synchronized between JVM and Rust backend.
     */
    public static final class SyncedPalette {
        private final BlockState[] blockStates;
        private final Reference2IntOpenHashMap<BlockState> blockStateToId;
        private final List<String> blockPaletteNames;

        private final Holder<Biome>[] biomes;
        private final Object2IntOpenHashMap<ResourceLocation> biomeKeyToId;
        private final List<String> biomePaletteNames;
        private final IdMap<Holder<Biome>> biomeIdMap;

        @SuppressWarnings("unchecked")
        private SyncedPalette(
                List<BlockState> blockStateList,
                List<String> blockPaletteNames,
                List<Holder<Biome>> biomeList,
                List<String> biomePaletteNames,
                IdMap<Holder<Biome>> biomeIdMap
        ) {
            this.blockStates = blockStateList.toArray(new BlockState[0]);
            this.blockPaletteNames = List.copyOf(blockPaletteNames);
            this.blockStateToId = new Reference2IntOpenHashMap<>(this.blockStates.length);
            this.blockStateToId.defaultReturnValue(-1);
            for (int i = 0; i < this.blockStates.length; i++) {
                this.blockStateToId.put(this.blockStates[i], i);
            }

            this.biomes = biomeList.toArray(new Holder[0]);
            this.biomePaletteNames = List.copyOf(biomePaletteNames);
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

        public List<String> blockPaletteNames() {
            return blockPaletteNames;
        }

        public List<String> biomePaletteNames() {
            return biomePaletteNames;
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

        // 3. Export SurfaceRules IR
        byte[] surfaceRulesIr = encodeSurfaceRules(settings.surfaceRule(), registryOps);

        WorldContextPayload.RegisterRequest req = new WorldContextPayload.RegisterRequest(
                level.dimension().location().toString(),
                level.getSeed(),
                noiseSettings.minY(),
                noiseSettings.height(),
                densityIr,
                biomeEncoding.bytes(),
                surfaceRulesIr,
                palette.blockPaletteNames(),
                palette.biomePaletteNames()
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
        List<String> blockNames = new ArrayList<>();
        for (BlockState state : Block.BLOCK_STATE_REGISTRY) {
            blockStates.add(state);
            blockNames.add(BlockStateParser.serialize(state));
        }

        Registry<Biome> biomeRegistry = level.registryAccess().registryOrThrow(Registries.BIOME);
        List<Holder<Biome>> biomeHolders = new ArrayList<>();
        List<String> biomeNames = new ArrayList<>();
        biomeRegistry.holders().forEach(holder -> {
            biomeHolders.add(holder);
            biomeNames.add(holder.key().location().toString());
        });

        return new SyncedPalette(
                blockStates,
                blockNames,
                biomeHolders,
                biomeNames,
                biomeRegistry.asHolderIdMap()
        );
    }

    private record BiomeSourceEncoding(byte[] bytes, boolean custom) {
    }

    private static BiomeSourceEncoding encodeBiomeSource(BiomeSource source, SyncedPalette palette) {
        ByteBuf buf = Unpooled.buffer(1024);
        try {
            if (source instanceof MultiNoiseBiomeSource multiNoise) {
                buf.writeByte(BIOME_SRC_MULTI_NOISE);
                Climate.ParameterList<Holder<Biome>> params = multiNoise.parameters();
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
                    buf.writeLongLE(pt.offset());
                    buf.writeIntLE(palette.getBiomeId(entry.getSecond()));
                }
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else if (source instanceof TheEndBiomeSource) {
                buf.writeByte(BIOME_SRC_THE_END);
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else if (source instanceof FixedBiomeSource fixed) {
                buf.writeByte(BIOME_SRC_FIXED);
                Holder<Biome> biome = fixed.possibleBiomes().iterator().next();
                buf.writeIntLE(palette.getBiomeId(biome));
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else if (source instanceof CheckerboardColumnBiomeSource) {
                buf.writeByte(BIOME_SRC_CHECKERBOARD);
                List<Holder<Biome>> possible = new ArrayList<>(source.possibleBiomes());
                buf.writeIntLE(possible.size());
                for (Holder<Biome> b : possible) {
                    buf.writeIntLE(palette.getBiomeId(b));
                }
                return new BiomeSourceEncoding(toBytes(buf), false);
            } else {
                buf.writeByte(BIOME_SRC_CUSTOM);
                FrameCodec.writeString(buf, source.getClass().getName());
                return new BiomeSourceEncoding(toBytes(buf), true);
            }
        } finally {
            buf.release();
        }
    }

    private static void writeClimateParam(ByteBuf buf, Climate.Parameter param) {
        buf.writeLongLE(param.min());
        buf.writeLongLE(param.max());
    }

    private static byte[] encodeSurfaceRules(SurfaceRules.RuleSource ruleSource, RegistryOps<JsonElement> registryOps) {
        return SurfaceRules.RuleSource.CODEC.encodeStart(registryOps, ruleSource)
                .resultOrPartial(err -> FarlightMod.LOGGER.warn("SurfaceRules codec partial error: {}", err))
                .map(json -> json.toString().getBytes(StandardCharsets.UTF_8))
                .orElseGet(() -> new byte[0]);
    }

    private static byte[] toBytes(ByteBuf buf) {
        byte[] out = new byte[buf.readableBytes()];
        buf.readBytes(out);
        return out;
    }

    /**
     * Walks a {@link NoiseRouter}'s 15 {@link DensityFunction} roots into a deduplicated
     * topological node table in little-endian binary IR.
     */
    private static final class DensityDagEncoder {
        private final RegistryOps<JsonElement> registryOps;
        private final List<String> unsupportedReasons;
        private final Map<DensityFunction, Integer> nodeIds = new IdentityHashMap<>();
        private final List<byte[]> encodedNodes = new ArrayList<>();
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
            NoiseSettings ns = settings.noiseSettings();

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
                // Header: IR version + NoiseGeneratorSettings metadata
                out.writeShortLE(1); // IR version
                out.writeIntLE(settings.seaLevel());
                out.writeByte(settings.aquifersEnabled() ? 1 : 0);
                out.writeByte(settings.oreVeinsEnabled() ? 1 : 0);
                out.writeByte(settings.useLegacyRandomSource() ? 1 : 0);
                out.writeIntLE(ns.getCellWidth());
                out.writeIntLE(ns.getCellHeight());
                out.writeIntLE(palette.getBlockStateId(settings.defaultBlock()));
                out.writeIntLE(palette.getBlockStateId(settings.defaultFluid()));
                out.writeByte(unsupportedFound ? 1 : 0);

                // 15 NoiseRouter root indices
                for (int rootId : roots) {
                    out.writeIntLE(rootId);
                }

                // Node table
                out.writeIntLE(encodedNodes.size());
                for (byte[] nodeBytes : encodedNodes) {
                    out.writeBytes(nodeBytes);
                }
                return toBytes(out);
            } finally {
                out.release();
            }
        }

        private int visit(DensityFunction fn) {
            // Unwrap HolderHolder references transparently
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
                out.writeByte(OP_CONSTANT);
                out.writeDoubleLE(c.value());
            } else if (fn instanceof DensityFunctions.Noise n) {
                out.writeByte(OP_NOISE);
                FrameCodec.writeString(out, noiseKey(n.noise()));
                out.writeDoubleLE(n.xzScale());
                out.writeDoubleLE(n.yScale());
            } else if (fn instanceof DensityFunctions.ShiftedNoise sn) {
                int sx = visit(sn.shiftX());
                int sy = visit(sn.shiftY());
                int sz = visit(sn.shiftZ());
                out.writeByte(OP_SHIFTED_NOISE);
                FrameCodec.writeString(out, noiseKey(sn.noise()));
                out.writeDoubleLE(sn.xzScale());
                out.writeDoubleLE(sn.yScale());
                out.writeIntLE(sx);
                out.writeIntLE(sy);
                out.writeIntLE(sz);
            } else if (fn instanceof DensityFunctions.ShiftA sa) {
                out.writeByte(OP_SHIFT_A);
                FrameCodec.writeString(out, noiseKey(sa.offsetNoise()));
            } else if (fn instanceof DensityFunctions.ShiftB sb) {
                out.writeByte(OP_SHIFT_B);
                FrameCodec.writeString(out, noiseKey(sb.offsetNoise()));
            } else if (fn instanceof DensityFunctions.Shift s) {
                out.writeByte(OP_SHIFT);
                FrameCodec.writeString(out, noiseKey(s.offsetNoise()));
            } else if (fn == DensityFunctions.BlendAlpha.INSTANCE) {
                out.writeByte(OP_BLEND_ALPHA);
            } else if (fn == DensityFunctions.BlendOffset.INSTANCE) {
                out.writeByte(OP_BLEND_OFFSET);
            } else if (fn instanceof DensityFunctions.BlendDensity bd) {
                int input = visit(bd.input());
                out.writeByte(OP_BLEND_DENSITY);
                out.writeIntLE(input);
            } else if (fn instanceof DensityFunctions.BeardifierOrMarker) {
                out.writeByte(OP_BEARDIFIER);
            } else if (fn instanceof DensityFunctions.MarkerOrMarked marker) {
                int wrapped = visit(marker.wrapped());
                out.writeByte(OP_MARKER);
                out.writeByte(marker.type().ordinal());
                out.writeIntLE(wrapped);
            } else if (fn instanceof DensityFunctions.Clamp clamp) {
                int input = visit(clamp.input());
                out.writeByte(OP_CLAMP);
                out.writeIntLE(input);
                out.writeDoubleLE(clamp.minValue());
                out.writeDoubleLE(clamp.maxValue());
            } else if (fn instanceof DensityFunctions.Mapped mapped) {
                int input = visit(mapped.input());
                out.writeByte(OP_MAPPED);
                out.writeByte(((Enum<?>) mapped.type()).ordinal());
                out.writeIntLE(input);
            } else if (fn instanceof DensityFunctions.TwoArgumentSimpleFunction bin) {
                int a = visit(bin.argument1());
                int b = visit(bin.argument2());
                out.writeByte(OP_BINARY_OP);
                out.writeByte(bin.type().ordinal());
                out.writeIntLE(a);
                out.writeIntLE(b);
            } else if (fn instanceof DensityFunctions.RangeChoice rc) {
                int input = visit(rc.input());
                int inRange = visit(rc.whenInRange());
                int outRange = visit(rc.whenOutOfRange());
                out.writeByte(OP_RANGE_CHOICE);
                out.writeIntLE(input);
                out.writeDoubleLE(rc.minInclusive());
                out.writeDoubleLE(rc.maxExclusive());
                out.writeIntLE(inRange);
                out.writeIntLE(outRange);
            } else if (fn instanceof DensityFunctions.YClampedGradient yg) {
                out.writeByte(OP_Y_CLAMPED_GRADIENT);
                out.writeIntLE(yg.fromY());
                out.writeIntLE(yg.toY());
                out.writeDoubleLE(yg.fromValue());
                out.writeDoubleLE(yg.toValue());
            } else if (fn instanceof DensityFunctions.WeirdScaledSampler ws) {
                int input = visit(ws.input());
                out.writeByte(OP_WEIRD_SCALED);
                FrameCodec.writeString(out, noiseKey(ws.noise()));
                out.writeByte(ws.rarityValueMapper().ordinal());
                out.writeIntLE(input);
            } else if (fn instanceof DensityFunctions.EndIslandDensityFunction) {
                out.writeByte(OP_END_ISLANDS);
            } else if (fn instanceof DensityFunctions.Spline) {
                encodeViaCodec(OP_SPLINE, fn, out);
            } else {
                // Attempt standard DensityFunction codec serialization for any other vanilla-registered type;
                // mark as unsupported if serialization fails or class is outside net.minecraft.world.level.levelgen
                String className = fn.getClass().getName();
                if (className.startsWith("net.minecraft.world.level.levelgen.")
                        && tryEncodeViaCodec(OP_CODEC_JSON, fn, out)) {
                    return;
                }
                unsupportedFound = true;
                unsupportedReasons.add("Unsupported DensityFunction node: " + className);
                out.writeByte(OP_UNSUPPORTED);
                FrameCodec.writeString(out, className);
            }
        }

        private void encodeViaCodec(byte opcode, DensityFunction fn, ByteBuf out) {
            if (!tryEncodeViaCodec(opcode, fn, out)) {
                unsupportedFound = true;
                unsupportedReasons.add("Failed to serialize DensityFunction: " + fn.getClass().getName());
                out.writeByte(OP_UNSUPPORTED);
                FrameCodec.writeString(out, fn.getClass().getName());
            }
        }

        private boolean tryEncodeViaCodec(byte opcode, DensityFunction fn, ByteBuf out) {
            var encoded = DensityFunction.DIRECT_CODEC.encodeStart(registryOps, fn).result();
            if (encoded.isEmpty()) {
                return false;
            }
            byte[] jsonBytes = encoded.get().toString().getBytes(StandardCharsets.UTF_8);
            out.writeByte(opcode);
            FrameCodec.writeBytes(out, jsonBytes);
            return true;
        }

        private static String noiseKey(DensityFunction.NoiseHolder holder) {
            return holder.noiseData()
                    .unwrapKey()
                    .map(k -> k.location().toString())
                    .orElse("minecraft:unknown");
        }
    }
}
