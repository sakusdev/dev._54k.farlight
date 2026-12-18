package dev._54k.farlight.proto;

import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Plane A payloads for RegisterWorldContext (0x02) and WorldContextAck (0x03).
 */
public final class WorldContextPayload {

    private WorldContextPayload() {
    }

    public static final byte BLOCK_FLAG_AIR = 0x01;
    public static final byte BLOCK_FLAG_FLUID = 0x02;
    public static final byte BLOCK_FLAG_TRANSPARENT = 0x04;

    public record BlockPaletteEntry(int stateId, String name, byte flags) {
        public void write(ByteBuf buf) {
            buf.writeIntLE(stateId);
            FrameCodec.writeString(buf, name);
            buf.writeByte(flags);
        }

        public static BlockPaletteEntry read(ByteBuf buf) {
            int stateId = buf.readIntLE();
            String name = FrameCodec.readString(buf);
            byte flags = buf.readByte();
            return new BlockPaletteEntry(stateId, name, flags);
        }
    }

    public record BiomePaletteEntry(int biomeId, String name) {
        public void write(ByteBuf buf) {
            buf.writeIntLE(biomeId);
            FrameCodec.writeString(buf, name);
        }

        public static BiomePaletteEntry read(ByteBuf buf) {
            int biomeId = buf.readIntLE();
            String name = FrameCodec.readString(buf);
            return new BiomePaletteEntry(biomeId, name);
        }
    }

    /**
     * Outbound RegisterWorldContext (msg_id 0x02), wire-compatible with Rust {@code mc-proto}.
     */
    public record RegisterRequest(
            String dimensionId,
            long seed,
            int minY,
            int height,
            int cellWidth,
            int cellHeight,
            int defaultBlockState,
            int defaultFluidState,
            int seaLevel,
            boolean aquifersEnabled,
            boolean useLegacyRandom,
            byte[] densityIr,
            byte[] biomeSourceIr,
            byte[] surfaceRulesIr,
            List<BlockPaletteEntry> blockPalette,
            List<BiomePaletteEntry> biomePalette
    ) {
        public byte[] toBytes() {
            ByteBuf buf = Unpooled.buffer(4096);
            try {
                write(buf);
                byte[] out = new byte[buf.readableBytes()];
                buf.readBytes(out);
                return out;
            } finally {
                buf.release();
            }
        }

        public void write(ByteBuf buf) {
            FrameCodec.writeString(buf, dimensionId);
            buf.writeLongLE(seed);
            buf.writeIntLE(minY);
            buf.writeIntLE(height);
            buf.writeIntLE(cellWidth);
            buf.writeIntLE(cellHeight);
            buf.writeIntLE(defaultBlockState);
            buf.writeIntLE(defaultFluidState);
            buf.writeIntLE(seaLevel);
            buf.writeByte(aquifersEnabled ? 1 : 0);
            buf.writeByte(useLegacyRandom ? 1 : 0);
            FrameCodec.writeBytes(buf, densityIr);
            FrameCodec.writeBytes(buf, biomeSourceIr);
            FrameCodec.writeBytes(buf, surfaceRulesIr);

            buf.writeIntLE(blockPalette.size());
            for (BlockPaletteEntry entry : blockPalette) {
                entry.write(buf);
            }

            buf.writeIntLE(biomePalette.size());
            for (BiomePaletteEntry entry : biomePalette) {
                entry.write(buf);
            }
        }

        public static RegisterRequest read(ByteBuf buf) {
            String dimensionId = FrameCodec.readString(buf);
            long seed = buf.readLongLE();
            int minY = buf.readIntLE();
            int height = buf.readIntLE();
            int cellWidth = buf.readIntLE();
            int cellHeight = buf.readIntLE();
            int defaultBlockState = buf.readIntLE();
            int defaultFluidState = buf.readIntLE();
            int seaLevel = buf.readIntLE();
            boolean aquifersEnabled = buf.readUnsignedByte() != 0;
            boolean useLegacyRandom = buf.readUnsignedByte() != 0;
            byte[] densityIr = FrameCodec.readBytes(buf);
            byte[] biomeSourceIr = FrameCodec.readBytes(buf);
            byte[] surfaceRulesIr = FrameCodec.readBytes(buf);

            int blockCount = buf.readIntLE();
            List<BlockPaletteEntry> blockPalette = new ArrayList<>(blockCount);
            for (int i = 0; i < blockCount; i++) {
                blockPalette.add(BlockPaletteEntry.read(buf));
            }

            int biomeCount = buf.readIntLE();
            List<BiomePaletteEntry> biomePalette = new ArrayList<>(biomeCount);
            for (int i = 0; i < biomeCount; i++) {
                biomePalette.add(BiomePaletteEntry.read(buf));
            }

            return new RegisterRequest(
                    dimensionId,
                    seed,
                    minY,
                    height,
                    cellWidth,
                    cellHeight,
                    defaultBlockState,
                    defaultFluidState,
                    seaLevel,
                    aquifersEnabled,
                    useLegacyRandom,
                    densityIr,
                    biomeSourceIr,
                    surfaceRulesIr,
                    blockPalette,
                    biomePalette
            );
        }
    }

    /**
     * Inbound WorldContextAck (msg_id 0x03).
     */
    public record AckResponse(
            int worldCtxId,
            WorldOffloadMode mode,
            byte[] paletteHash,
            String message
    ) {
        public AckResponse {
            if (paletteHash == null || paletteHash.length != 32) {
                throw new IllegalArgumentException("paletteHash must be exactly 32 bytes");
            }
            paletteHash = Arrays.copyOf(paletteHash, 32);
            message = message == null ? "" : message;
        }

        @Override
        public byte[] paletteHash() {
            return Arrays.copyOf(paletteHash, paletteHash.length);
        }

        public static AckResponse fromBytes(byte[] bytes) {
            ByteBuf buf = Unpooled.wrappedBuffer(bytes);
            try {
                return read(buf);
            } finally {
                buf.release();
            }
        }

        public static AckResponse read(ByteBuf buf) {
            int worldCtxId = buf.readIntLE();
            byte modeByte = buf.readByte();
            byte[] paletteHash = new byte[32];
            buf.readBytes(paletteHash);
            String message = buf.readableBytes() >= 2 ? FrameCodec.readString(buf) : "";
            return new AckResponse(worldCtxId, WorldOffloadMode.fromCode(modeByte), paletteHash, message);
        }

        public void write(ByteBuf buf) {
            buf.writeIntLE(worldCtxId);
            buf.writeByte(mode.code());
            buf.writeBytes(paletteHash, 0, 32);
            FrameCodec.writeString(buf, message);
        }
    }
}
