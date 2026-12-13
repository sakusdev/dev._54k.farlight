package dev._54k.farlight.client.lod;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.block.BlockRenderDispatcher;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.resources.model.BakedModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.server.packs.resources.ResourceManagerReloadListener;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.MapColor;
import net.neoforged.neoforge.client.model.data.ModelData;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Resource-pack-aware Material Dictionary builder for GPU-side UV and color lookup.
 *
 * <p>Iterates {@link Block#BLOCK_STATE_REGISTRY} (up to {@value #MAX_STATES} states) on resource
 * pack reload and packs 6-face RGBA, atlas UV rects, and translucency/biome-tint/water flags into
 * a direct little-endian {@link ByteBuffer} matching {@code MaterialEntry} in {@code lod_terrain.vsh}.</p>
 *
 * <pre>
 * struct MaterialEntry (208 bytes, std430 16-byte aligned):
 *   vec4  faceRgba[6];    // 96 bytes  (0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z)
 *   vec4  faceUvRect[6];  // 96 bytes  (u0, v0, u1, v1)
 *   uvec4 flagsAndTint;   // 16 bytes  (x=flags, y=defaultTintRgb, z=0, w=0)
 * </pre>
 */
public final class MaterialDictionaryBuilder implements ResourceManagerReloadListener {
    private static final Logger LOGGER = LoggerFactory.getLogger(MaterialDictionaryBuilder.class);

    public static final int MAX_STATES = 65_536;
    public static final int ENTRY_STRIDE_BYTES = 208;

    public static final int FLAG_TRANSLUCENT = 0x01;
    public static final int FLAG_BIOME_TINT = 0x02;
    public static final int FLAG_WATER = 0x04;

    // Face order matching PROTOCOL.md: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    private static final Direction[] FACE_ORDER = new Direction[]{
            Direction.EAST,
            Direction.WEST,
            Direction.UP,
            Direction.DOWN,
            Direction.SOUTH,
            Direction.NORTH
    };

    private static final Field ORIGINAL_IMAGE_FIELD = resolveOriginalImageField();

    private final AtomicBoolean dirty = new AtomicBoolean(false);
    private volatile ByteBuffer packedBuffer;
    private volatile int packedStateCount = 0;

    private static Field resolveOriginalImageField() {
        for (Field f : SpriteContents.class.getDeclaredFields()) {
            if (f.getType() == NativeImage.class) {
                f.setAccessible(true);
                return f;
            }
        }
        return null;
    }

    @Override
    public void onResourceManagerReload(ResourceManager resourceManager) {
        rebuild();
    }

    /**
     * Rebuilds the direct {@link ByteBuffer} from the active {@link BlockRenderDispatcher} models.
     */
    public synchronized void rebuild() {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.getBlockRenderer() == null) {
            return;
        }
        BlockRenderDispatcher dispatcher = mc.getBlockRenderer();
        int totalStates = Math.min(Block.BLOCK_STATE_REGISTRY.size(), MAX_STATES);
        if (totalStates <= 0) {
            return;
        }

        ByteBuffer newBuf = MemoryUtil.memAlloc(totalStates * ENTRY_STRIDE_BYTES);
        newBuf.order(ByteOrder.LITTLE_ENDIAN);
        RandomSource random = RandomSource.create(42L);

        int count = 0;
        for (int stateId = 0; stateId < totalStates; stateId++) {
            BlockState state = Block.BLOCK_STATE_REGISTRY.byId(stateId);
            if (state == null) {
                state = Blocks.AIR.defaultBlockState();
            }
            packState(dispatcher, state, random, newBuf);
            count++;
        }
        newBuf.flip();

        ByteBuffer old = this.packedBuffer;
        this.packedBuffer = newBuf;
        this.packedStateCount = count;
        this.dirty.set(true);

        if (old != null) {
            MemoryUtil.memFree(old);
        }
        LOGGER.info("Built Farlight GPU Material Dictionary for {} block states ({} KB)",
                count, (count * ENTRY_STRIDE_BYTES) / 1024);
    }

    private static void packState(BlockRenderDispatcher dispatcher, BlockState state, RandomSource random, ByteBuffer out) {
        BakedModel model = dispatcher.getBlockModel(state);
        TextureAtlasSprite particleSprite = model != null ? model.getParticleIcon(ModelData.EMPTY) : null;

        boolean isWater = state.getFluidState().is(FluidTags.WATER);
        @SuppressWarnings("deprecation")
        boolean isTranslucent = isWater || ItemBlockRenderTypes.getChunkRenderType(state) == RenderType.translucent();
        boolean isBiomeTint = isWater;

        MapColor mapColor = state.getMapColor(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
        int fallbackRgb = mapColor != null ? mapColor.col : 0x808080;
        if (isWater && fallbackRgb == 0) {
            fallbackRgb = 0x3F76E4;
        }

        float[] faceRgba = new float[6 * 4];
        float[] faceUv = new float[6 * 4];

        for (int f = 0; f < 6; f++) {
            Direction dir = FACE_ORDER[f];
            TextureAtlasSprite sprite = null;

            if (model != null) {
                random.setSeed(42L);
                List<BakedQuad> quads = model.getQuads(state, dir, random, ModelData.EMPTY, null);
                if (quads.isEmpty()) {
                    random.setSeed(42L);
                    quads = model.getQuads(state, null, random, ModelData.EMPTY, null);
                }
                if (!quads.isEmpty()) {
                    BakedQuad quad = quads.get(0);
                    sprite = quad.getSprite();
                    if (quad.isTinted()) {
                        isBiomeTint = true;
                    }
                }
            }
            if (sprite == null) {
                sprite = particleSprite;
            }

            float r, g, b, a;
            float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;

            if (sprite != null) {
                u0 = sprite.getU0();
                v0 = sprite.getV0();
                u1 = sprite.getU1();
                v1 = sprite.getV1();
                float[] avg = sampleAverageRgba(sprite, fallbackRgb, isWater);
                r = avg[0];
                g = avg[1];
                b = avg[2];
                a = avg[3];
            } else {
                r = ((fallbackRgb >> 16) & 0xFF) / 255.0f;
                g = ((fallbackRgb >> 8) & 0xFF) / 255.0f;
                b = (fallbackRgb & 0xFF) / 255.0f;
                a = isWater ? 0.78f : (state.isAir() ? 0.0f : 1.0f);
            }

            int base = f * 4;
            faceRgba[base] = r;
            faceRgba[base + 1] = g;
            faceRgba[base + 2] = b;
            faceRgba[base + 3] = a;

            faceUv[base] = u0;
            faceUv[base + 1] = v0;
            faceUv[base + 2] = u1;
            faceUv[base + 3] = v1;
        }

        // Write faceRgba[6] (96 bytes)
        for (float v : faceRgba) {
            out.putFloat(v);
        }
        // Write faceUvRect[6] (96 bytes)
        for (float v : faceUv) {
            out.putFloat(v);
        }
        // Write flagsAndTint uvec4 (16 bytes)
        int flags = (isTranslucent ? FLAG_TRANSLUCENT : 0)
                | (isBiomeTint ? FLAG_BIOME_TINT : 0)
                | (isWater ? FLAG_WATER : 0);
        int defaultTint = isWater ? 0x3F76E4 : (isBiomeTint ? 0x79C05A : 0xFFFFFF);

        out.putInt(flags);
        out.putInt(defaultTint);
        out.putInt(0);
        out.putInt(0);
    }

    private static float[] sampleAverageRgba(TextureAtlasSprite sprite, int fallbackRgb, boolean isWater) {
        if (ORIGINAL_IMAGE_FIELD != null) {
            try {
                SpriteContents contents = sprite.contents();
                NativeImage img = (NativeImage) ORIGINAL_IMAGE_FIELD.get(contents);
                if (img != null && img.getWidth() > 0 && img.getHeight() > 0) {
                    int w = Math.min(contents.width(), img.getWidth());
                    int h = Math.min(contents.height(), img.getHeight());
                    double sumR = 0, sumG = 0, sumB = 0, sumA = 0;
                    int opaqueCount = 0;
                    int total = 0;

                    for (int y = 0; y < h; y++) {
                        for (int x = 0; x < w; x++) {
                            // NativeImage stores pixels in ABGR order
                            int abgr = img.getPixelRGBA(x, y);
                            int a = (abgr >>> 24) & 0xFF;
                            int b = (abgr >>> 16) & 0xFF;
                            int g = (abgr >>> 8) & 0xFF;
                            int r = abgr & 0xFF;
                            total++;
                            if (a > 16) {
                                sumR += r;
                                sumG += g;
                                sumB += b;
                                sumA += a;
                                opaqueCount++;
                            }
                        }
                    }
                    if (opaqueCount > 0) {
                        float r = (float) (sumR / (opaqueCount * 255.0));
                        float g = (float) (sumG / (opaqueCount * 255.0));
                        float b = (float) (sumB / (opaqueCount * 255.0));
                        float a = isWater ? 0.78f : (float) (sumA / (total * 255.0));
                        return new float[]{r, g, b, Math.max(0.05f, a)};
                    }
                }
            } catch (Throwable ignored) {
                // Fall back to MapColor below
            }
        }
        return new float[]{
                ((fallbackRgb >> 16) & 0xFF) / 255.0f,
                ((fallbackRgb >> 8) & 0xFF) / 255.0f,
                (fallbackRgb & 0xFF) / 255.0f,
                isWater ? 0.78f : 1.0f
        };
    }

    public boolean isDirty() {
        return dirty.get();
    }

    public int getPackedStateCount() {
        return packedStateCount;
    }

    /**
     * Returns a read-only slice of the packed buffer if dirty and clears the dirty flag.
     * Caller must invoke on the render thread while holding no long-term reference across reloads.
     */
    public synchronized ByteBuffer consumeIfDirty() {
        if (!dirty.compareAndSet(true, false) || packedBuffer == null) {
            return null;
        }
        return packedBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    }

    public synchronized void dispose() {
        if (packedBuffer != null) {
            MemoryUtil.memFree(packedBuffer);
            packedBuffer = null;
        }
        packedStateCount = 0;
        dirty.set(false);
    }
}
