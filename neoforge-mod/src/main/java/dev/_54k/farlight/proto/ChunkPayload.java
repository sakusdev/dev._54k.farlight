package dev._54k.farlight.proto;

import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;

import java.util.ArrayList;
import java.util.List;

/**
 * Binary representation of Plane A ChunkPayload (msg_id 0x11) matching PROTOCOL.md.
 */
public record ChunkPayload(
        int worldCtxId,
        int chunkX,
        int chunkZ,
        boolean biomeIncluded,
        List<SectionPayload> sections,
        long[] heightmapWorldSurfaceWg,
        long[] heightmapOceanFloorWg
) {
    public static ChunkPayload fromBytes(byte[] bytes) {
        ByteBuf buf = Unpooled.wrappedBuffer(bytes);
        try {
            return read(buf);
        } finally {
            buf.release();
        }
    }

    public static ChunkPayload read(ByteBuf buf) {
        int worldCtxId = buf.readIntLE();
        int chunkX = buf.readIntLE();
        int chunkZ = buf.readIntLE();
        boolean biomeIncluded = buf.readUnsignedByte() != 0;
        int sectionCount = buf.readUnsignedShortLE();
        List<SectionPayload> sections = new ArrayList<>(sectionCount);
        for (int i = 0; i < sectionCount; i++) {
            sections.add(SectionPayload.read(buf, biomeIncluded));
        }

        int hmSurfaceLen = buf.readUnsignedShortLE();
        long[] hmSurface = new long[hmSurfaceLen];
        for (int i = 0; i < hmSurfaceLen; i++) {
            hmSurface[i] = buf.readLongLE();
        }

        int hmOceanLen = buf.readUnsignedShortLE();
        long[] hmOcean = new long[hmOceanLen];
        for (int i = 0; i < hmOceanLen; i++) {
            hmOcean[i] = buf.readLongLE();
        }

        return new ChunkPayload(worldCtxId, chunkX, chunkZ, biomeIncluded, sections, hmSurface, hmOcean);
    }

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
        buf.writeIntLE(worldCtxId);
        buf.writeIntLE(chunkX);
        buf.writeIntLE(chunkZ);
        buf.writeByte(biomeIncluded ? 1 : 0);
        buf.writeShortLE(sections.size());
        for (SectionPayload section : sections) {
            section.write(buf, biomeIncluded);
        }

        buf.writeShortLE(heightmapWorldSurfaceWg.length);
        for (long word : heightmapWorldSurfaceWg) {
            buf.writeLongLE(word);
        }

        buf.writeShortLE(heightmapOceanFloorWg.length);
        for (long word : heightmapOceanFloorWg) {
            buf.writeLongLE(word);
        }
    }
}
