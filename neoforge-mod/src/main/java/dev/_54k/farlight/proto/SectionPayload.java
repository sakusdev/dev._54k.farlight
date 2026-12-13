package dev._54k.farlight.proto;

import io.netty.buffer.ByteBuf;

/**
 * Binary representation of a 16x16x16 chunk section matching PROTOCOL.md.
 */
public record SectionPayload(
        short sectionY,
        boolean empty,
        int nonEmptyBlockCount,
        int[] blockPalette,
        int bitsPerEntry,
        long[] blockStorage,
        int[] biomePalette,
        int biomeBitsPerEntry,
        long[] biomeStorage
) {
    private static final int[] EMPTY_INTS = new int[0];
    private static final long[] EMPTY_LONGS = new long[0];

    public static SectionPayload emptySection(short sectionY) {
        return new SectionPayload(sectionY, true, 0, EMPTY_INTS, 0, EMPTY_LONGS, EMPTY_INTS, 0, EMPTY_LONGS);
    }

    public static SectionPayload read(ByteBuf buf, boolean biomeIncluded) {
        short sectionY = buf.readShortLE();
        boolean isEmpty = buf.readUnsignedByte() != 0;
        if (isEmpty) {
            return emptySection(sectionY);
        }

        int nonEmptyBlockCount = buf.readUnsignedShortLE();
        int blockPaletteLen = buf.readUnsignedShortLE();
        int[] blockPalette = new int[blockPaletteLen];
        for (int i = 0; i < blockPaletteLen; i++) {
            blockPalette[i] = buf.readIntLE();
        }

        int bitsPerEntry = buf.readUnsignedByte();
        int blockStorageLen = buf.readUnsignedShortLE();
        long[] blockStorage = new long[blockStorageLen];
        for (int i = 0; i < blockStorageLen; i++) {
            blockStorage[i] = buf.readLongLE();
        }

        int[] biomePalette = EMPTY_INTS;
        int biomeBitsPerEntry = 0;
        long[] biomeStorage = EMPTY_LONGS;
        if (biomeIncluded) {
            int biomePaletteLen = buf.readUnsignedShortLE();
            biomePalette = new int[biomePaletteLen];
            for (int i = 0; i < biomePaletteLen; i++) {
                biomePalette[i] = buf.readIntLE();
            }
            biomeBitsPerEntry = buf.readUnsignedByte();
            int biomeStorageLen = buf.readUnsignedShortLE();
            biomeStorage = new long[biomeStorageLen];
            for (int i = 0; i < biomeStorageLen; i++) {
                biomeStorage[i] = buf.readLongLE();
            }
        }

        return new SectionPayload(
                sectionY,
                false,
                nonEmptyBlockCount,
                blockPalette,
                bitsPerEntry,
                blockStorage,
                biomePalette,
                biomeBitsPerEntry,
                biomeStorage
        );
    }

    public void write(ByteBuf buf, boolean biomeIncluded) {
        buf.writeShortLE(sectionY);
        buf.writeByte(empty ? 1 : 0);
        if (empty) {
            return;
        }

        buf.writeShortLE(nonEmptyBlockCount);
        buf.writeShortLE(blockPalette.length);
        for (int id : blockPalette) {
            buf.writeIntLE(id);
        }
        buf.writeByte(bitsPerEntry);
        buf.writeShortLE(blockStorage.length);
        for (long word : blockStorage) {
            buf.writeLongLE(word);
        }

        if (biomeIncluded) {
            buf.writeShortLE(biomePalette.length);
            for (int id : biomePalette) {
                buf.writeIntLE(id);
            }
            buf.writeByte(biomeBitsPerEntry);
            buf.writeShortLE(biomeStorage.length);
            for (long word : biomeStorage) {
                buf.writeLongLE(word);
            }
        }
    }
}
