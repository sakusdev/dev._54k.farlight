package dev._54k.farlight.proto;

import com.github.luben.zstd.Zstd;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import io.netty.channel.ChannelHandlerContext;
import io.netty.handler.codec.ByteToMessageDecoder;
import io.netty.handler.codec.CorruptedFrameException;
import io.netty.handler.codec.MessageToByteEncoder;
import net.jpountz.lz4.LZ4Compressor;
import net.jpountz.lz4.LZ4Factory;
import net.jpountz.lz4.LZ4FastDecompressor;

import java.nio.charset.StandardCharsets;
import java.util.List;

/**
 * Netty framing codec for Plane A and Plane B binary messages matching PROTOCOL.md:
 *
 * <pre>
 * [payload_len: u32 LE][msg_id: u8][flags: u8][req_id: u32 LE][payload: u8[payload_len]]
 * </pre>
 *
 * Supports transparent LZ4 block (flag 0x01, prefixed with u32 LE uncompressed length)
 * and Zstd frame (flag 0x02) compression/decompression.
 */
public final class FrameCodec {
    private static final LZ4Factory LZ4_FACTORY = LZ4Factory.fastestInstance();
    private static final LZ4Compressor LZ4_COMPRESSOR = LZ4_FACTORY.fastCompressor();
    private static final LZ4FastDecompressor LZ4_DECOMPRESSOR = LZ4_FACTORY.fastDecompressor();

    private FrameCodec() {
    }

    /**
     * Decoded or outbound binary frame with uncompressed payload bytes.
     */
    public record Frame(byte msgId, byte flags, int reqId, byte[] payload) {
        public boolean isError() {
            return (flags & ProtocolConstants.FLAG_ERROR) != 0;
        }

        public String readErrorMessage() {
            if (payload.length < 2) {
                return "Unknown backend error";
            }
            ByteBuf buf = Unpooled.wrappedBuffer(payload);
            try {
                return readString(buf);
            } finally {
                buf.release();
            }
        }
    }

    /**
     * Netty inbound decoder converting little-endian framed streams into {@link Frame} instances.
     */
    public static final class Decoder extends ByteToMessageDecoder {
        @Override
        protected void decode(ChannelHandlerContext ctx, ByteBuf in, List<Object> out) {
            if (in.readableBytes() < ProtocolConstants.FRAME_HEADER_BYTES) {
                return;
            }
            in.markReaderIndex();
            int payloadLen = in.readIntLE();
            if (payloadLen < 0 || payloadLen > ProtocolConstants.MAX_FRAME_PAYLOAD_BYTES) {
                throw new CorruptedFrameException("Invalid Farlight frame payload_len: " + payloadLen);
            }
            byte msgId = in.readByte();
            byte flags = in.readByte();
            int reqId = in.readIntLE();

            if (in.readableBytes() < payloadLen) {
                in.resetReaderIndex();
                return;
            }

            byte[] wirePayload = new byte[payloadLen];
            in.readBytes(wirePayload);
            byte[] decodedPayload = decompressPayload(wirePayload, flags);
            byte cleanFlags = (byte) (flags & ~(ProtocolConstants.FLAG_LZ4 | ProtocolConstants.FLAG_ZSTD));
            out.add(new Frame(msgId, cleanFlags, reqId, decodedPayload));
        }
    }

    /**
     * Netty outbound encoder serializing {@link Frame} instances with optional LZ4 or Zstd compression.
     */
    public static final class Encoder extends MessageToByteEncoder<Frame> {
        @Override
        protected void encode(ChannelHandlerContext ctx, Frame msg, ByteBuf out) {
            byte flags = msg.flags();
            byte[] wirePayload = msg.payload();

            if ((flags & ProtocolConstants.FLAG_LZ4) != 0) {
                wirePayload = compressLz4(wirePayload);
            } else if ((flags & ProtocolConstants.FLAG_ZSTD) != 0) {
                wirePayload = compressZstd(wirePayload);
            }

            out.writeIntLE(wirePayload.length);
            out.writeByte(msg.msgId());
            out.writeByte(flags);
            out.writeIntLE(msg.reqId());
            out.writeBytes(wirePayload);
        }
    }

    public static byte[] compressLz4(byte[] uncompressed) {
        int maxCompressedLen = LZ4_COMPRESSOR.maxCompressedLength(uncompressed.length);
        byte[] temp = new byte[4 + maxCompressedLen];
        // Write u32 LE uncompressed length prefix per PROTOCOL.md
        int len = uncompressed.length;
        temp[0] = (byte) (len & 0xFF);
        temp[1] = (byte) ((len >>> 8) & 0xFF);
        temp[2] = (byte) ((len >>> 16) & 0xFF);
        temp[3] = (byte) ((len >>> 24) & 0xFF);
        int compressedLen = LZ4_COMPRESSOR.compress(uncompressed, 0, uncompressed.length, temp, 4, maxCompressedLen);
        byte[] result = new byte[4 + compressedLen];
        System.arraycopy(temp, 0, result, 0, result.length);
        return result;
    }

    public static byte[] decompressLz4(byte[] compressed) {
        if (compressed.length < 4) {
            throw new CorruptedFrameException("LZ4 payload shorter than 4-byte uncompressed length prefix");
        }
        int uncompressedLen = (compressed[0] & 0xFF)
                | ((compressed[1] & 0xFF) << 8)
                | ((compressed[2] & 0xFF) << 16)
                | ((compressed[3] & 0xFF) << 24);
        if (uncompressedLen < 0 || uncompressedLen > ProtocolConstants.MAX_FRAME_PAYLOAD_BYTES) {
            throw new CorruptedFrameException("Invalid LZ4 uncompressed length: " + uncompressedLen);
        }
        byte[] out = new byte[uncompressedLen];
        LZ4_DECOMPRESSOR.decompress(compressed, 4, out, 0, uncompressedLen);
        return out;
    }

    public static byte[] compressZstd(byte[] uncompressed) {
        return Zstd.compress(uncompressed, 3);
    }

    public static byte[] decompressZstd(byte[] compressed) {
        long decompressedSize = Zstd.getFrameContentSize(compressed);
        if (decompressedSize < 0 || decompressedSize > ProtocolConstants.MAX_FRAME_PAYLOAD_BYTES) {
            throw new CorruptedFrameException("Invalid Zstd frame content size: " + decompressedSize);
        }
        byte[] out = new byte[(int) decompressedSize];
        long actual = Zstd.decompress(out, compressed);
        if (Zstd.isError(actual)) {
            throw new CorruptedFrameException("Zstd decompression failed: " + Zstd.getErrorName(actual));
        }
        return out;
    }

    public static byte[] decompressPayload(byte[] wirePayload, byte flags) {
        boolean isLz4 = (flags & ProtocolConstants.FLAG_LZ4) != 0;
        boolean isZstd = (flags & ProtocolConstants.FLAG_ZSTD) != 0;
        if (isLz4 && isZstd) {
            throw new CorruptedFrameException("Frame cannot set both LZ4 and Zstd flags");
        }
        if (isLz4) {
            return decompressLz4(wirePayload);
        }
        if (isZstd) {
            return decompressZstd(wirePayload);
        }
        return wirePayload;
    }

    // --- Wire primitive helpers (little-endian, UTF-8 u16-prefixed strings, u32-prefixed byte arrays) ---

    public static void writeString(ByteBuf buf, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        if (bytes.length > 0xFFFF) {
            throw new IllegalArgumentException("Protocol string exceeds u16 length: " + bytes.length);
        }
        buf.writeShortLE(bytes.length);
        buf.writeBytes(bytes);
    }

    public static String readString(ByteBuf buf) {
        int len = buf.readUnsignedShortLE();
        byte[] bytes = new byte[len];
        buf.readBytes(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    public static void writeBytes(ByteBuf buf, byte[] bytes) {
        buf.writeIntLE(bytes.length);
        buf.writeBytes(bytes);
    }

    public static byte[] readBytes(ByteBuf buf) {
        int len = buf.readIntLE();
        if (len < 0 || len > ProtocolConstants.MAX_FRAME_PAYLOAD_BYTES) {
            throw new CorruptedFrameException("Invalid byte array length: " + len);
        }
        byte[] bytes = new byte[len];
        buf.readBytes(bytes);
        return bytes;
    }
}
