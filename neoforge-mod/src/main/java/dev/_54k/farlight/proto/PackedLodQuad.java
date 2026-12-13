package dev._54k.farlight.proto;

/**
 * 64-bit bitfield helper for UV-independent quantized LOD quads matching PROTOCOL.md.
 *
 * <pre>
 * Bit layout (64-bit little-endian u64):
 *   [ 0.. 5] x      (5 bit: 0..31 tile-relative X)
 *   [ 5..10] z      (5 bit: 0..31 tile-relative Z)
 *   [10..19] y      (9 bit: 0..511 quantized height)
 *   [19..24] width  (5 bit: 0..31 representing greedy mesh width 1..32)
 *   [24..29] height (5 bit: 0..31 representing greedy mesh height 1..32)
 *   [29..32] face   (3 bit: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z)
 *   [32..48] state  (16 bit: synced BlockState/Material ID)
 *   [48..52] sky_l  (4 bit: 0..15 sky light)
 *   [52..56] blk_l  (4 bit: 0..15 block light)
 *   [56..64] flags  (8 bit: bits 0..2 AO, bit 2 water, bit 3 biome_tint, bit 4 translucent)
 * </pre>
 */
public final class PackedLodQuad {
    public static final int FACE_POS_X = 0;
    public static final int FACE_NEG_X = 1;
    public static final int FACE_POS_Y = 2;
    public static final int FACE_NEG_Y = 3;
    public static final int FACE_POS_Z = 4;
    public static final int FACE_NEG_Z = 5;

    public static final int FLAG_AO_MASK = 0x03;
    public static final int FLAG_WATER = 1 << 2;
    public static final int FLAG_BIOME_TINT = 1 << 3;
    public static final int FLAG_TRANSLUCENT = 1 << 4;

    private PackedLodQuad() {
    }

    public static long pack(
            int x,
            int z,
            int y,
            int width,
            int height,
            int face,
            int stateId,
            int skyLight,
            int blockLight,
            int flags
    ) {
        long wEnc = Math.max(0, Math.min(31, width - 1));
        long hEnc = Math.max(0, Math.min(31, height - 1));
        return ((long) (x & 0x1F))
                | (((long) (z & 0x1F)) << 5)
                | (((long) (y & 0x1FF)) << 10)
                | (wEnc << 19)
                | (hEnc << 24)
                | (((long) (face & 0x07)) << 29)
                | (((long) (stateId & 0xFFFF)) << 32)
                | (((long) (skyLight & 0x0F)) << 48)
                | (((long) (blockLight & 0x0F)) << 52)
                | (((long) (flags & 0xFF)) << 56);
    }

    public static int getX(long packed) {
        return (int) (packed & 0x1FL);
    }

    public static int getZ(long packed) {
        return (int) ((packed >>> 5) & 0x1FL);
    }

    public static int getY(long packed) {
        return (int) ((packed >>> 10) & 0x1FFL);
    }

    /** Returns greedy-meshed width in [1..32]. */
    public static int getWidth(long packed) {
        return (int) (((packed >>> 19) & 0x1FL) + 1L);
    }

    /** Returns greedy-meshed height in [1..32]. */
    public static int getHeight(long packed) {
        return (int) (((packed >>> 24) & 0x1FL) + 1L);
    }

    public static int getFace(long packed) {
        return (int) ((packed >>> 29) & 0x07L);
    }

    public static int getStateId(long packed) {
        return (int) ((packed >>> 32) & 0xFFFFL);
    }

    public static int getSkyLight(long packed) {
        return (int) ((packed >>> 48) & 0x0FL);
    }

    public static int getBlockLight(long packed) {
        return (int) ((packed >>> 52) & 0x0FL);
    }

    public static int getFlags(long packed) {
        return (int) ((packed >>> 56) & 0xFFL);
    }

    public static int getAo(long packed) {
        return getFlags(packed) & FLAG_AO_MASK;
    }

    public static boolean isWater(long packed) {
        return (getFlags(packed) & FLAG_WATER) != 0;
    }

    public static boolean hasBiomeTint(long packed) {
        return (getFlags(packed) & FLAG_BIOME_TINT) != 0;
    }

    public static boolean isTranslucent(long packed) {
        return (getFlags(packed) & FLAG_TRANSLUCENT) != 0;
    }
}
