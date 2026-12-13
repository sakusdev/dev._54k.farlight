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

    /**
     * Outbound RegisterWorldContext (msg_id 0x02).
     */
    public record RegisterRequest(
            String dimensionId,
            long seed,
            int minY,
            int height,
            byte[] densityIr,
            byte[] biomeSourceIr,
            byte[] surfaceRulesIr,
            List<String> blockPalette,
            List<String> biomePalette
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
            FrameCodec.writeBytes(buf, densityIr);
            FrameCodec.writeBytes(buf, biomeSourceIr);
            FrameCodec.writeBytes(buf, surfaceRulesIr);

            buf.writeIntLE(blockPalette.size());
            for (String entry : blockPalette) {
                FrameCodec.writeString(buf, entry);
            }

            buf.writeIntLE(biomePalette.size());
            for (String entry : biomePalette) {
                FrameCodec.writeString(buf, entry);
            }
        }

        public static RegisterRequest read(ByteBuf buf) {
            String dimensionId = FrameCodec.readString(buf);
            long seed = buf.readLongLE();
            int minY = buf.readIntLE();
            int height = buf.readIntLE();
            byte[] densityIr = FrameCodec.readBytes(buf);
            byte[] biomeSourceIr = FrameCodec.readBytes(buf);
            byte[] surfaceRulesIr = FrameCodec.readBytes(buf);

            int blockCount = buf.readIntLE();
            List<String> blockPalette = new ArrayList<>(blockCount);
            for (int i = 0; i < blockCount; i++) {
                blockPalette.add(FrameCodec.readString(buf));
            }

            int biomeCount = buf.readIntLE();
            List<String> biomePalette = new ArrayList<>(biomeCount);
            for (int i = 0; i < biomeCount; i++) {
                biomePalette.add(FrameCodec.readString(buf));
            }

            return new RegisterRequest(
                    dimensionId,
                    seed,
                    minY,
                    height,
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
            byte[] paletteHash
    ) {
        public AckResponse {
            if (paletteHash == null || paletteHash.length != 32) {
                throw new IllegalArgumentException("paletteHash must be exactly 32 bytes");
            }
            paletteHash = Arrays.copyOf(paletteHash, 32);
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
            return new AckResponse(worldCtxId, WorldOffloadMode.fromCode(modeByte), paletteHash);
        }

        public void write(ByteBuf buf) {
            buf.writeIntLE(worldCtxId);
            buf.writeByte(mode.code());
            buf.writeBytes(paletteHash, 0, 32);
        }
    }
}
