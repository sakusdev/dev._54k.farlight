package dev._54k.farlight.proto;

/**
 * Dimension offload mode negotiated via WorldContextAck (msg_id 0x03).
 */
public enum WorldOffloadMode {
    UNSUPPORTED((byte) 0),
    NOISE_ONLY((byte) 1),
    FULL_OFFLOAD((byte) 2);

    private final byte code;

    WorldOffloadMode(byte code) {
        this.code = code;
    }

    public byte code() {
        return code;
    }

    public boolean isOffloadable() {
        return this != UNSUPPORTED;
    }

    public static WorldOffloadMode fromCode(byte code) {
        return switch (code) {
            case 1 -> NOISE_ONLY;
            case 2 -> FULL_OFFLOAD;
            default -> UNSUPPORTED;
        };
    }
}
