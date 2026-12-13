#version 450 core

// Binding 0: Slab-allocated array of 64-bit PackedLodQuad entries (stored as uvec2: x = low 32 bits, y = high 32 bits)
layout(std430, binding = 0) readonly buffer LodQuadBuffer {
    uvec2 quads[];
};

// Binding 1: Resource-pack-synced Material Dictionary (up to 65,536 BlockState entries)
struct MaterialEntry {
    vec4 faceRgba[6];    // Representative RGBA color per face: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    vec4 faceUvRect[6];  // Atlas UV rect (u0, v0, u1, v1) per face
    uvec4 flagsAndTint;  // x = flags (bit0=translucent, bit1=biome_tint, bit2=water), y = defaultTintRgb, z/w = reserved
};

layout(std430, binding = 1) readonly buffer MaterialBuffer {
    MaterialEntry materials[];
};

// Binding 3: Per-draw tile metadata indexed by gl_BaseInstance
// ivec4(tileOriginBlockX, minY, tileOriginBlockZ, lodLevel)
layout(std430, binding = 3) readonly buffer TileMetaBuffer {
    ivec4 tileMeta[];
};

uniform mat4 uModelViewProj;
uniform vec3 uCameraPos;
uniform int uRenderPass; // 0 = opaque/solid, 1 = translucent/water

out vec3 vWorldPos;
out vec4 vBaseColor;
out vec2 vAtlasUv;
out float vSkyLight;
out float vBlockLight;
out float vFaceShade;
out float vAoFactor;
flat out uint vFlags; // bit 0 = translucent, bit 1 = biome_tint, bit 2 = water
flat out uint vDefaultTintRgb;

// Two triangles per quad: (0, 1, 2) and (0, 2, 3)
const vec2 QUAD_CORNERS[6] = vec2[6](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 1.0)
);

// Vanilla-like directional face shading
const float FACE_SHADE[6] = float[6](
    0.60, // 0: +X (East)
    0.60, // 1: -X (West)
    1.00, // 2: +Y (Up)
    0.50, // 3: -Y (Down)
    0.80, // 4: +Z (South)
    0.80  // 5: -Z (North)
);

void main() {
    uint quadIdx = uint(gl_VertexID) / 6u;
    uint cornerIdx = uint(gl_VertexID) % 6u;

    uvec2 packed = quads[quadIdx];
    uint lo = packed.x;
    uint hi = packed.y;

    // Unpack 64-bit PackedLodQuad (PROTOCOL.md)
    uint qx     = lo & 0x1Fu;                // [ 0.. 5] 0..31
    uint qz     = (lo >> 5u) & 0x1Fu;        // [ 5..10] 0..31
    uint qy     = (lo >> 10u) & 0x1FFu;      // [10..19] 0..511
    uint qW     = ((lo >> 19u) & 0x1Fu) + 1u;// [19..24] 1..32
    uint qH     = ((lo >> 24u) & 0x1Fu) + 1u;// [24..29] 1..32
    uint face   = (lo >> 29u) & 0x7u;        // [29..32] 0..5

    uint stateId = hi & 0xFFFFu;             // [32..48] 0..65535
    uint skyL    = (hi >> 16u) & 0xFu;       // [48..52] 0..15
    uint blkL    = (hi >> 20u) & 0xFu;       // [52..56] 0..15
    uint qFlags  = (hi >> 24u) & 0xFFu;      // [56..64] bits0..2=AO, bit2=water, bit3=biome_tint, bit4=translucent

    face = min(face, 5u);

    MaterialEntry mat = materials[stateId];
    uint matFlags = mat.flagsAndTint.x;

    bool isWater       = ((qFlags & 0x04u) != 0u) || ((matFlags & 0x04u) != 0u);
    bool isBiomeTint   = ((qFlags & 0x08u) != 0u) || ((matFlags & 0x02u) != 0u);
    bool isTranslucent = ((qFlags & 0x10u) != 0u) || ((matFlags & 0x01u) != 0u) || isWater;

    // Cull mismatched pass quads by pushing outside clip space
    if ((uRenderPass == 0 && isTranslucent) || (uRenderPass == 1 && !isTranslucent)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vWorldPos = vec3(0.0);
        vBaseColor = vec4(0.0);
        vAtlasUv = vec2(0.0);
        vSkyLight = 0.0;
        vBlockLight = 0.0;
        vFaceShade = 1.0;
        vAoFactor = 1.0;
        vFlags = 0u;
        vDefaultTintRgb = 0xFFFFFFu;
        return;
    }

    ivec4 meta = tileMeta[uint(gl_BaseInstance)];
    float voxelScale = float(1u << uint(clamp(meta.w, 0, 4)));
    float baseX = float(meta.x) + float(qx) * voxelScale;
    float baseY = float(meta.y) + float(qy);
    float baseZ = float(meta.z) + float(qz) * voxelScale;

    vec2 c = QUAD_CORNERS[cornerIdx];
    float spanU = float(qW) * voxelScale;
    float spanVHoriz = float(qH) * voxelScale;
    float spanVVert = float(qH);

    vec3 localPos;
    if (face == 0u) {
        // +X (East): spans Z (width) and Y (height)
        localPos = vec3(voxelScale, c.y * spanVVert, c.x * spanU);
    } else if (face == 1u) {
        // -X (West): spans Z (width) and Y (height), flipped winding
        localPos = vec3(0.0, c.y * spanVVert, (1.0 - c.x) * spanU);
    } else if (face == 2u) {
        // +Y (Up): spans X (width) and Z (height)
        localPos = vec3(c.x * spanU, 1.0, (1.0 - c.y) * spanVHoriz);
    } else if (face == 3u) {
        // -Y (Down): spans X (width) and Z (height)
        localPos = vec3(c.x * spanU, 0.0, c.y * spanVHoriz);
    } else if (face == 4u) {
        // +Z (South): spans X (width) and Y (height)
        localPos = vec3((1.0 - c.x) * spanU, c.y * spanVVert, voxelScale);
    } else {
        // -Z (North): spans X (width) and Y (height)
        localPos = vec3(c.x * spanU, c.y * spanVVert, 0.0);
    }

    vec3 worldPos = vec3(baseX, baseY, baseZ) + localPos;
    vec3 relPos = worldPos - uCameraPos;

    gl_Position = uModelViewProj * vec4(relPos, 1.0);

    vec4 uvRect = mat.faceUvRect[face];
    vWorldPos = worldPos;
    vBaseColor = mat.faceRgba[face];
    vAtlasUv = mix(uvRect.xy, uvRect.zw, c);
    vSkyLight = float(skyL) / 15.0;
    vBlockLight = float(blkL) / 15.0;
    vFaceShade = FACE_SHADE[face];

    uint aoLevel = qFlags & 0x03u; // 0..3 (3 = unoccluded, 0 = darkest)
    vAoFactor = mix(0.65, 1.0, float(aoLevel) / 3.0);

    vFlags = (isTranslucent ? 1u : 0u) | (isBiomeTint ? 2u : 0u) | (isWater ? 4u : 0u);
    vDefaultTintRgb = mat.flagsAndTint.y;
}
