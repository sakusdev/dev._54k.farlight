package dev._54k.farlight.client.render;

import com.mojang.blaze3d.systems.RenderSystem;
import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.client.compat.SodiumCompat;
import dev._54k.farlight.client.lod.MaterialDictionaryBuilder;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL20;
import org.lwjgl.opengl.GL30;
import org.lwjgl.opengl.GL31;
import org.lwjgl.opengl.GL43;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * OpenGL 4.5 / LWJGL GPU SSBO + MultiDrawArraysIndirect renderer for Farlight distant LOD tiles.
 *
 * <p>Manages a slab-allocated quad SSBO (binding 0, starting at {@code ssboInitialMb} MB with
 * dynamic 2x reallocation), a Material Dictionary SSBO (binding 1), a 32x32 loaded-chunk
 * bitmask SSBO (binding 2), a per-tile metadata SSBO (binding 3), and an indirect command buffer.</p>
 */
public final class LodSsboRenderer {
    private static final Logger LOGGER = LoggerFactory.getLogger(LodSsboRenderer.class);

    public static final int QUAD_BYTES = 8;
    public static final int SLAB_QUADS = 2048; // 16 KB per slab
    public static final int SLAB_BYTES = SLAB_QUADS * QUAD_BYTES;
    public static final float EXTENDED_FAR_CLIP = 16384.0f;
    private static final long UPLOAD_BUDGET_NS = 1_500_000L; // 1.5ms per frame cap

    private static final ResourceLocation VERT_SHADER_LOC =
            ResourceLocation.fromNamespaceAndPath(FarlightMod.MOD_ID, "shaders/lod_terrain.vsh");
    private static final ResourceLocation FRAG_SHADER_LOC =
            ResourceLocation.fromNamespaceAndPath(FarlightMod.MOD_ID, "shaders/lod_terrain.fsh");

    /**
     * Renderable tile handle stored in the GPU slab SSBO.
     */
    public record GpuTileRecord(
            int lodLevel,
            int tileX,
            int tileZ,
            int minY,
            int quadOffset,
            int quadCount,
            int firstSlab,
            int slabCount
    ) {
        public AABB worldBounds() {
            int tileBlocks = 32 << lodLevel;
            double x0 = (double) tileX * tileBlocks;
            double z0 = (double) tileZ * tileBlocks;
            return new AABB(x0, minY, z0, x0 + tileBlocks, minY + 512.0, z0 + tileBlocks);
        }
    }

    private record PendingUpload(
            long tileKeyPacked,
            int lodLevel,
            int tileX,
            int tileZ,
            int minY,
            long[] quads
    ) {}

    private final ConcurrentLinkedQueue<PendingUpload> uploadQueue = new ConcurrentLinkedQueue<>();
    private final Map<Long, GpuTileRecord> gpuTiles = new ConcurrentHashMap<>();
    private final Deque<Integer> freeSlabs = new ArrayDeque<>();

    private boolean glInitialized = false;
    private int shaderProgram = 0;
    private int emptyVao = 0;

    // SSBO / Indirect buffer handles
    private int quadSsbo = 0;        // binding 0
    private int materialSsbo = 0;    // binding 1
    private int chunkMaskSsbo = 0;   // binding 2
    private int tileMetaSsbo = 0;    // binding 3
    private int indirectCmdBo = 0;   // GL_DRAW_INDIRECT_BUFFER

    private int totalSlabs = 0;
    private int allocatedSlabs = 0;
    private int totalQuadsResident = 0;
    private int lastVisibleTileCount = 0;

    private int indirectCapacityTiles = 1024;

    // Uniform locations
    private int uModelViewProj = -1;
    private int uCameraPos = -1;
    private int uRenderPass = -1;
    private int uMaskOriginChunk = -1;
    private int uVanillaRenderDistBlocks = -1;
    private int uFogStart = -1;
    private int uFogEnd = -1;
    private int uFogColor = -1;
    private int uBiomeTint = -1;
    private int uSkyBrightness = -1;

    private final FloatBuffer matrixBuf = MemoryUtil.memAllocFloat(16);
    private final IntBuffer chunkMaskBuf = MemoryUtil.memAllocInt(32);

    public int getTotalQuadsResident() {
        return totalQuadsResident;
    }

    public int getLastVisibleTileCount() {
        return lastVisibleTileCount;
    }

    public int getAllocatedSsboMb() {
        return (int) (((long) allocatedSlabs * SLAB_BYTES) / (1024L * 1024L));
    }

    public int getCapacitySsboMb() {
        return (int) (((long) totalSlabs * SLAB_BYTES) / (1024L * 1024L));
    }

    /**
     * Thread-safe enqueue of decoded {@code PackedLodQuad} data for upload on the render thread.
     */
    public void enqueueTileUpload(long tileKeyPacked, int lodLevel, int tileX, int tileZ, int minY, long[] quads) {
        uploadQueue.add(new PendingUpload(tileKeyPacked, lodLevel, tileX, tileZ, minY, quads));
    }

    /**
     * Evicts a tile from the GPU slab allocator. Must be called on the render thread or queued.
     */
    public void evictTile(long tileKeyPacked) {
        GpuTileRecord rec = gpuTiles.remove(tileKeyPacked);
        if (rec != null) {
            freeSlabRange(rec.firstSlab(), rec.slabCount());
            totalQuadsResident = Math.max(0, totalQuadsResident - rec.quadCount());
        }
    }

    /**
     * Clears all resident tiles and resets slab allocator state (e.g. on world disconnect).
     */
    public void clearAllTiles() {
        uploadQueue.clear();
        gpuTiles.clear();
        freeSlabs.clear();
        for (int i = 0; i < totalSlabs; i++) {
            freeSlabs.addLast(i);
        }
        allocatedSlabs = 0;
        totalQuadsResident = 0;
        lastVisibleTileCount = 0;
    }

    private boolean ensureInitialized() {
        if (glInitialized) {
            return shaderProgram != 0;
        }
        glInitialized = true;
        try {
            shaderProgram = compileAndLinkProgram();
            if (shaderProgram == 0) {
                return false;
            }
            cacheUniformLocations();

            emptyVao = GL30.glGenVertexArrays();

            int initialMb = Math.max(16, FarlightConfig.CLIENT.ssboInitialMb.get());
            long initialBytes = (long) initialMb * 1024L * 1024L;
            totalSlabs = (int) Math.max(64L, initialBytes / SLAB_BYTES);
            long actualBytes = (long) totalSlabs * SLAB_BYTES;

            quadSsbo = GL15.glGenBuffers();
            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, quadSsbo);
            GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, actualBytes, GL15.GL_DYNAMIC_DRAW);

            freeSlabs.clear();
            for (int i = 0; i < totalSlabs; i++) {
                freeSlabs.addLast(i);
            }

            materialSsbo = GL15.glGenBuffers();
            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, materialSsbo);
            GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, 64L * MaterialDictionaryBuilder.ENTRY_STRIDE_BYTES, GL15.GL_STATIC_DRAW);

            chunkMaskSsbo = GL15.glGenBuffers();
            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, chunkMaskSsbo);
            GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, 32L * 4L, GL15.GL_DYNAMIC_DRAW);

            tileMetaSsbo = GL15.glGenBuffers();
            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, tileMetaSsbo);
            GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, (long) indirectCapacityTiles * 16L, GL15.GL_DYNAMIC_DRAW);

            indirectCmdBo = GL15.glGenBuffers();
            GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, indirectCmdBo);
            GL15.glBufferData(GL43.GL_DRAW_INDIRECT_BUFFER, (long) indirectCapacityTiles * 16L, GL15.GL_DYNAMIC_DRAW);

            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, 0);
            GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, 0);

            LOGGER.info("Initialized Farlight LodSsboRenderer (initial SSBO: {} MB, {} slabs)", initialMb, totalSlabs);
            return true;
        } catch (Exception e) {
            LOGGER.error("Failed to initialize Farlight LodSsboRenderer", e);
            return false;
        }
    }

    private void cacheUniformLocations() {
        uModelViewProj = GL20.glGetUniformLocation(shaderProgram, "uModelViewProj");
        uCameraPos = GL20.glGetUniformLocation(shaderProgram, "uCameraPos");
        uRenderPass = GL20.glGetUniformLocation(shaderProgram, "uRenderPass");
        uMaskOriginChunk = GL20.glGetUniformLocation(shaderProgram, "uMaskOriginChunk");
        uVanillaRenderDistBlocks = GL20.glGetUniformLocation(shaderProgram, "uVanillaRenderDistBlocks");
        uFogStart = GL20.glGetUniformLocation(shaderProgram, "uFogStart");
        uFogEnd = GL20.glGetUniformLocation(shaderProgram, "uFogEnd");
        uFogColor = GL20.glGetUniformLocation(shaderProgram, "uFogColor");
        uBiomeTint = GL20.glGetUniformLocation(shaderProgram, "uBiomeTint");
        uSkyBrightness = GL20.glGetUniformLocation(shaderProgram, "uSkyBrightness");
    }

    private int compileAndLinkProgram() throws IOException {
        String vertSrc = loadShaderSource(VERT_SHADER_LOC);
        String fragSrc = loadShaderSource(FRAG_SHADER_LOC);

        int vert = compileShader(GL20.GL_VERTEX_SHADER, vertSrc, "lod_terrain.vsh");
        int frag = compileShader(GL20.GL_FRAGMENT_SHADER, fragSrc, "lod_terrain.fsh");
        if (vert == 0 || frag == 0) {
            if (vert != 0) GL20.glDeleteShader(vert);
            if (frag != 0) GL20.glDeleteShader(frag);
            return 0;
        }

        int program = GL20.glCreateProgram();
        GL20.glAttachShader(program, vert);
        GL20.glAttachShader(program, frag);
        GL20.glLinkProgram(program);

        GL20.glDeleteShader(vert);
        GL20.glDeleteShader(frag);

        if (GL20.glGetProgrami(program, GL20.GL_LINK_STATUS) == GL11.GL_FALSE) {
            String log = GL20.glGetProgramInfoLog(program);
            LOGGER.error("Failed to link Farlight LOD shader program:\n{}", log);
            GL20.glDeleteProgram(program);
            return 0;
        }
        return program;
    }

    private static int compileShader(int type, String src, String name) {
        int shader = GL20.glCreateShader(type);
        GL20.glShaderSource(shader, src);
        GL20.glCompileShader(shader);
        if (GL20.glGetShaderi(shader, GL20.GL_COMPILE_STATUS) == GL11.GL_FALSE) {
            String log = GL20.glGetShaderInfoLog(shader);
            LOGGER.error("Failed to compile shader {}:\n{}", name, log);
            GL20.glDeleteShader(shader);
            return 0;
        }
        return shader;
    }

    private static String loadShaderSource(ResourceLocation loc) throws IOException {
        Optional<Resource> res = Minecraft.getInstance().getResourceManager().getResource(loc);
        if (res.isEmpty()) {
            throw new IOException("Shader resource not found: " + loc);
        }
        try (InputStream in = res.get().open()) {
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    /**
     * Uploads pending Material Dictionary updates and rate-limited tile geometry to GPU SSBOs,
     * then draws all frustum-culled tiles for the specified render pass ({@code 0}=solid, {@code 1}=translucent).
     */
    public void renderPass(
            ClientLevel level,
            Camera camera,
            Matrix4f modelViewMatrix,
            Matrix4f vanillaProjectionMatrix,
            Frustum frustum,
            MaterialDictionaryBuilder materialBuilder,
            int pass
    ) {
        if (!FarlightConfig.CLIENT.lodEnabled.get() || level == null || camera == null) {
            return;
        }
        if (!ensureInitialized()) {
            return;
        }

        if (pass == 0) {
            syncMaterialDictionary(materialBuilder);
            drainTileUploadQueue();
        }

        if (gpuTiles.isEmpty()) {
            lastVisibleTileCount = 0;
            return;
        }

        // Frustum-cull resident GPU tiles
        List<GpuTileRecord> visible = new ArrayList<>(gpuTiles.size());
        for (GpuTileRecord rec : gpuTiles.values()) {
            if (rec.quadCount() <= 0) {
                continue;
            }
            if (frustum == null || frustum.isVisible(rec.worldBounds())) {
                visible.add(rec);
            }
        }
        lastVisibleTileCount = visible.size();
        if (visible.isEmpty()) {
            return;
        }

        // Update 32x32 loaded-chunk bitmask centered on camera chunk
        Vec3 camPos = camera.getPosition();
        int camChunkX = (int) Math.floor(camPos.x / 16.0);
        int camChunkZ = (int) Math.floor(camPos.z / 16.0);
        int maskOriginX = camChunkX - 16;
        int maskOriginZ = camChunkZ - 16;

        if (pass == 0) {
            updateLoadedChunkMask(level, maskOriginX, maskOriginZ);
            uploadIndirectAndTileMeta(visible);
        }

        // Construct extended far-clip projection matrix: Near = vanillaRenderDist * 0.85, Far = 16384.0f
        Minecraft mc = Minecraft.getInstance();
        int vanillaRenderDistChunks = mc.options.getEffectiveRenderDistance();
        float vanillaRenderDistBlocks = vanillaRenderDistChunks * 16.0f;
        float extNear = Math.max(16.0f, vanillaRenderDistBlocks * 0.85f);
        Matrix4f extProj = buildExtendedProjection(vanillaProjectionMatrix, extNear, EXTENDED_FAR_CLIP);

        // Camera-relative view-projection matrix (strip translation from modelViewMatrix if present)
        Matrix4f mvRot = new Matrix4f(modelViewMatrix);
        mvRot.m30(0.0f).m31(0.0f).m32(0.0f);
        Matrix4f viewProj = new Matrix4f(extProj).mul(mvRot);

        SodiumCompat.beforeLodRenderPass();

        // Save GL state
        int prevProgram = GL11.glGetInteger(GL20.GL_CURRENT_PROGRAM);
        int prevVao = GL11.glGetInteger(GL30.GL_VERTEX_ARRAY_BINDING);
        boolean prevDepthTest = GL11.glIsEnabled(GL11.GL_DEPTH_TEST);
        boolean prevCull = GL11.glIsEnabled(GL11.GL_CULL_FACE);
        boolean prevBlend = GL11.glIsEnabled(GL11.GL_BLEND);

        try {
            GL20.glUseProgram(shaderProgram);
            GL30.glBindVertexArray(emptyVao);

            // Bind SSBOs (bindings 0, 1, 2, 3) and indirect draw buffer
            GL30.glBindBufferBase(GL43.GL_SHADER_STORAGE_BUFFER, 0, quadSsbo);
            GL30.glBindBufferBase(GL43.GL_SHADER_STORAGE_BUFFER, 1, materialSsbo);
            GL30.glBindBufferBase(GL43.GL_SHADER_STORAGE_BUFFER, 2, chunkMaskSsbo);
            GL30.glBindBufferBase(GL43.GL_SHADER_STORAGE_BUFFER, 3, tileMetaSsbo);
            GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, indirectCmdBo);

            // Set uniforms
            matrixBuf.clear();
            viewProj.get(matrixBuf);
            GL20.glUniformMatrix4fv(uModelViewProj, false, matrixBuf);
            GL20.glUniform3f(uCameraPos, (float) camPos.x, (float) camPos.y, (float) camPos.z);
            GL20.glUniform1i(uRenderPass, pass);
            GL20.glUniform2i(uMaskOriginChunk, maskOriginX, maskOriginZ);
            GL20.glUniform1f(uVanillaRenderDistBlocks, vanillaRenderDistBlocks);

            float maxLodBlocks = FarlightConfig.CLIENT.lodMaxDistanceChunks.get() * 16.0f;
            GL20.glUniform1f(uFogStart, Math.max(vanillaRenderDistBlocks, maxLodBlocks * 0.55f));
            GL20.glUniform1f(uFogEnd, Math.min(EXTENDED_FAR_CLIP, maxLodBlocks));

            float[] fogCol = RenderSystem.getShaderFogColor();
            GL20.glUniform3f(uFogColor, fogCol[0], fogCol[1], fogCol[2]);
            GL20.glUniform3f(uBiomeTint, 0.48f, 0.76f, 0.36f);
            float skyBrightness = Math.max(0.15f, 1.0f - level.getSkyDarken() / 11.0f);
            GL20.glUniform1f(uSkyBrightness, skyBrightness);

            GL11.glEnable(GL11.GL_DEPTH_TEST);
            GL11.glDepthFunc(GL11.GL_LEQUAL);
            GL11.glEnable(GL11.GL_CULL_FACE);

            if (pass == 0) {
                GL11.glDisable(GL11.GL_BLEND);
                GL11.glDepthMask(true);
            } else {
                GL11.glEnable(GL11.GL_BLEND);
                GL11.glBlendFunc(GL11.GL_SRC_ALPHA, GL11.GL_ONE_MINUS_SRC_ALPHA);
                GL11.glDepthMask(false);
            }

            // Issue batched GPU multi-draw
            GL43.glMultiDrawArraysIndirect(GL11.GL_TRIANGLES, 0L, visible.size(), 0);
        } finally {
            GL11.glDepthMask(true);
            if (!prevBlend) GL11.glDisable(GL11.GL_BLEND); else GL11.glEnable(GL11.GL_BLEND);
            if (!prevCull) GL11.glDisable(GL11.GL_CULL_FACE); else GL11.glEnable(GL11.GL_CULL_FACE);
            if (!prevDepthTest) GL11.glDisable(GL11.GL_DEPTH_TEST); else GL11.glEnable(GL11.GL_DEPTH_TEST);
            GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, 0);
            GL30.glBindVertexArray(prevVao);
            GL20.glUseProgram(prevProgram);
            SodiumCompat.afterLodRenderPass();
        }
    }

    private void syncMaterialDictionary(MaterialDictionaryBuilder materialBuilder) {
        if (materialBuilder == null || !materialBuilder.isDirty()) {
            return;
        }
        ByteBuffer buf = materialBuilder.consumeIfDirty();
        if (buf == null) {
            return;
        }
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, materialSsbo);
        GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, buf, GL15.GL_STATIC_DRAW);
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, 0);
    }

    private void drainTileUploadQueue() {
        long startNs = System.nanoTime();
        PendingUpload upload;
        while ((upload = uploadQueue.poll()) != null) {
            uploadTileToSlab(upload);
            if (System.nanoTime() - startNs > UPLOAD_BUDGET_NS) {
                break;
            }
        }
    }

    private void uploadTileToSlab(PendingUpload upload) {
        GpuTileRecord prev = gpuTiles.remove(upload.tileKeyPacked());
        if (prev != null) {
            freeSlabRange(prev.firstSlab(), prev.slabCount());
            totalQuadsResident = Math.max(0, totalQuadsResident - prev.quadCount());
        }

        long[] quads = upload.quads();
        if (quads == null || quads.length == 0) {
            return;
        }

        int slabsNeeded = (quads.length + SLAB_QUADS - 1) / SLAB_QUADS;
        int firstSlab = allocateContiguousSlabs(slabsNeeded);
        if (firstSlab < 0) {
            growQuadSsbo();
            firstSlab = allocateContiguousSlabs(slabsNeeded);
            if (firstSlab < 0) {
                LOGGER.warn("Unable to allocate {} slabs for LOD tile ({}, {}, {})",
                        slabsNeeded, upload.lodLevel(), upload.tileX(), upload.tileZ());
                return;
            }
        }

        int byteCount = quads.length * QUAD_BYTES;
        ByteBuffer staging = MemoryUtil.memAlloc(byteCount);
        staging.order(ByteOrder.LITTLE_ENDIAN);
        for (long q : quads) {
            staging.putLong(q);
        }
        staging.flip();

        long byteOffset = (long) firstSlab * SLAB_BYTES;
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, quadSsbo);
        GL15.glBufferSubData(GL43.GL_SHADER_STORAGE_BUFFER, byteOffset, staging);
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, 0);
        MemoryUtil.memFree(staging);

        int quadOffset = firstSlab * SLAB_QUADS;
        gpuTiles.put(upload.tileKeyPacked(), new GpuTileRecord(
                upload.lodLevel(),
                upload.tileX(),
                upload.tileZ(),
                upload.minY(),
                quadOffset,
                quads.length,
                firstSlab,
                slabsNeeded
        ));
        totalQuadsResident += quads.length;
    }

    private int allocateContiguousSlabs(int count) {
        if (freeSlabs.size() < count) {
            return -1;
        }
        if (count == 1) {
            allocatedSlabs++;
            return freeSlabs.removeFirst();
        }
        // Scan sorted free list for a contiguous run of `count` slabs
        int[] sorted = freeSlabs.stream().mapToInt(Integer::intValue).sorted().toArray();
        int runStart = 0;
        for (int i = 1; i <= sorted.length; i++) {
            boolean contiguous = i < sorted.length && sorted[i] == sorted[i - 1] + 1;
            if (!contiguous) {
                int runLen = i - runStart;
                if (runLen >= count) {
                    int first = sorted[runStart];
                    for (int k = 0; k < count; k++) {
                        freeSlabs.remove(first + k);
                    }
                    allocatedSlabs += count;
                    return first;
                }
                runStart = i;
            }
        }
        return -1;
    }

    private void freeSlabRange(int firstSlab, int count) {
        for (int i = 0; i < count; i++) {
            freeSlabs.addLast(firstSlab + i);
        }
        allocatedSlabs = Math.max(0, allocatedSlabs - count);
    }

    private void growQuadSsbo() {
        int oldTotalSlabs = totalSlabs;
        int newTotalSlabs = oldTotalSlabs * 2;
        long oldBytes = (long) oldTotalSlabs * SLAB_BYTES;
        long newBytes = (long) newTotalSlabs * SLAB_BYTES;

        int newSsbo = GL15.glGenBuffers();
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, newSsbo);
        GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, newBytes, GL15.GL_DYNAMIC_DRAW);

        GL15.glBindBuffer(GL31.GL_COPY_READ_BUFFER, quadSsbo);
        GL15.glBindBuffer(GL31.GL_COPY_WRITE_BUFFER, newSsbo);
        GL31.glCopyBufferSubData(GL31.GL_COPY_READ_BUFFER, GL31.GL_COPY_WRITE_BUFFER, 0L, 0L, oldBytes);
        GL15.glBindBuffer(GL31.GL_COPY_READ_BUFFER, 0);
        GL15.glBindBuffer(GL31.GL_COPY_WRITE_BUFFER, 0);

        GL15.glDeleteBuffers(quadSsbo);
        quadSsbo = newSsbo;

        for (int i = oldTotalSlabs; i < newTotalSlabs; i++) {
            freeSlabs.addLast(i);
        }
        totalSlabs = newTotalSlabs;
        LOGGER.info("Expanded Farlight LOD quad SSBO to {} MB ({} slabs)",
                newBytes / (1024L * 1024L), newTotalSlabs);
    }

    private void updateLoadedChunkMask(ClientLevel level, int originChunkX, int originChunkZ) {
        chunkMaskBuf.clear();
        var chunkSource = level.getChunkSource();
        for (int dz = 0; dz < 32; dz++) {
            int rowBits = 0;
            int cz = originChunkZ + dz;
            for (int dx = 0; dx < 32; dx++) {
                if (chunkSource.hasChunk(originChunkX + dx, cz)) {
                    rowBits |= (1 << dx);
                }
            }
            chunkMaskBuf.put(rowBits);
        }
        chunkMaskBuf.flip();

        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, chunkMaskSsbo);
        GL15.glBufferSubData(GL43.GL_SHADER_STORAGE_BUFFER, 0L, chunkMaskBuf);
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, 0);
    }

    private void uploadIndirectAndTileMeta(List<GpuTileRecord> visible) {
        int count = visible.size();
        if (count > indirectCapacityTiles) {
            indirectCapacityTiles = Math.max(count, indirectCapacityTiles * 2);
            GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, tileMetaSsbo);
            GL15.glBufferData(GL43.GL_SHADER_STORAGE_BUFFER, (long) indirectCapacityTiles * 16L, GL15.GL_DYNAMIC_DRAW);
            GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, indirectCmdBo);
            GL15.glBufferData(GL43.GL_DRAW_INDIRECT_BUFFER, (long) indirectCapacityTiles * 16L, GL15.GL_DYNAMIC_DRAW);
        }

        IntBuffer metaBuf = MemoryUtil.memAllocInt(count * 4);
        IntBuffer cmdBuf = MemoryUtil.memAllocInt(count * 4);

        for (int i = 0; i < count; i++) {
            GpuTileRecord rec = visible.get(i);
            int tileOriginBlockX = rec.tileX() * (32 << rec.lodLevel());
            int tileOriginBlockZ = rec.tileZ() * (32 << rec.lodLevel());

            metaBuf.put(tileOriginBlockX);
            metaBuf.put(rec.minY());
            metaBuf.put(tileOriginBlockZ);
            metaBuf.put(rec.lodLevel());

            // DrawArraysIndirectCommand: count, instanceCount, first, baseInstance
            cmdBuf.put(rec.quadCount() * 6);
            cmdBuf.put(1);
            cmdBuf.put(rec.quadOffset() * 6);
            cmdBuf.put(i);
        }
        metaBuf.flip();
        cmdBuf.flip();

        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, tileMetaSsbo);
        GL15.glBufferSubData(GL43.GL_SHADER_STORAGE_BUFFER, 0L, metaBuf);
        GL15.glBindBuffer(GL43.GL_SHADER_STORAGE_BUFFER, 0);

        GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, indirectCmdBo);
        GL15.glBufferSubData(GL43.GL_DRAW_INDIRECT_BUFFER, 0L, cmdBuf);
        GL15.glBindBuffer(GL43.GL_DRAW_INDIRECT_BUFFER, 0);

        MemoryUtil.memFree(metaBuf);
        MemoryUtil.memFree(cmdBuf);
    }

    private static Matrix4f buildExtendedProjection(Matrix4f vanillaProj, float near, float far) {
        float m11 = Math.abs(vanillaProj.m11());
        float m00 = Math.abs(vanillaProj.m00());
        float fovRad = m11 > 1e-4f ? (float) (2.0 * Math.atan(1.0 / m11)) : (float) Math.toRadians(70.0);
        float aspect = (m00 > 1e-4f && m11 > 1e-4f) ? (m11 / m00) : (16.0f / 9.0f);
        return new Matrix4f().perspective(fovRad, aspect, near, far);
    }

    /**
     * Releases all OpenGL buffers, shader program, and off-heap staging memory.
     */
    public void close() {
        clearAllTiles();
        if (quadSsbo != 0) GL15.glDeleteBuffers(quadSsbo);
        if (materialSsbo != 0) GL15.glDeleteBuffers(materialSsbo);
        if (chunkMaskSsbo != 0) GL15.glDeleteBuffers(chunkMaskSsbo);
        if (tileMetaSsbo != 0) GL15.glDeleteBuffers(tileMetaSsbo);
        if (indirectCmdBo != 0) GL15.glDeleteBuffers(indirectCmdBo);
        if (emptyVao != 0) GL30.glDeleteVertexArrays(emptyVao);
        if (shaderProgram != 0) GL20.glDeleteProgram(shaderProgram);

        quadSsbo = materialSsbo = chunkMaskSsbo = tileMetaSsbo = indirectCmdBo = emptyVao = shaderProgram = 0;
        glInitialized = false;

        MemoryUtil.memFree(matrixBuf);
        MemoryUtil.memFree(chunkMaskBuf);
    }
}
