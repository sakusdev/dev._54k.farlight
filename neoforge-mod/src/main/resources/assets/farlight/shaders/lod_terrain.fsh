#version 450 core

// Binding 2: 32x32 loaded-chunk bitmask centered around uMaskOriginChunk
// Each uint represents one Z row (dz in 0..31); bit dx (0..31) == 1 means vanilla chunk is rendered.
layout(std430, binding = 2) readonly buffer LoadedChunkMaskBuffer {
    uint loadedChunkRows[32];
};

uniform vec3 uCameraPos;
uniform ivec2 uMaskOriginChunk;
uniform float uVanillaRenderDistBlocks;
uniform float uFogStart;
uniform float uFogEnd;
uniform vec3 uFogColor;
uniform vec3 uBiomeTint;
uniform float uSkyBrightness;

in vec3 vWorldPos;
in vec4 vBaseColor;
in vec2 vAtlasUv;
in float vSkyLight;
in float vBlockLight;
in float vFaceShade;
in float vAoFactor;
flat in uint vFlags; // bit 0 = translucent, bit 1 = biome_tint, bit 2 = water
flat in uint vDefaultTintRgb;

out vec4 fragColor;

vec3 unpackRgb24(uint rgb) {
    return vec3(
        float((rgb >> 16u) & 0xFFu) / 255.0,
        float((rgb >> 8u) & 0xFFu) / 255.0,
        float(rgb & 0xFFu) / 255.0
    );
}

void main() {
    // 1. Discard LOD fragments inside vanilla-rendered chunks using 32x32 bitmask
    ivec2 fragChunk = ivec2(floor(vWorldPos.xz / 16.0));
    ivec2 relChunk = fragChunk - uMaskOriginChunk;
    if (relChunk.x >= 0 && relChunk.x < 32 && relChunk.y >= 0 && relChunk.y < 32) {
        uint rowBits = loadedChunkRows[relChunk.y];
        if (((rowBits >> uint(relChunk.x)) & 1u) != 0u) {
            discard;
        }
    }

    // 2. Boundary fade blend near vanilla render distance edge to avoid hard seams / Z-fighting
    float horizDist = length(vWorldPos.xz - uCameraPos.xz);
    float fadeStart = max(0.0, uVanillaRenderDistBlocks - 24.0);
    float fadeEnd = max(fadeStart + 1.0, uVanillaRenderDistBlocks - 4.0);
    float boundaryFade = smoothstep(fadeStart, fadeEnd, horizDist);
    if (boundaryFade <= 0.01) {
        discard;
    }

    // 3. Base color + biome tint
    vec3 color = vBaseColor.rgb;
    float alpha = vBaseColor.a;

    bool isTranslucent = (vFlags & 1u) != 0u;
    bool isBiomeTint   = (vFlags & 2u) != 0u;
    bool isWater       = (vFlags & 4u) != 0u;

    if (isBiomeTint) {
        vec3 fallbackTint = unpackRgb24(vDefaultTintRgb);
        vec3 tint = mix(fallbackTint, uBiomeTint, 0.5);
        color *= tint;
    }

    // 4. Sky & block lightmap tint + directional shading + AO
    vec3 skyLightColor = vec3(0.95, 0.97, 1.0) * max(0.08, vSkyLight * uSkyBrightness);
    vec3 blockLightColor = vec3(1.0, 0.82, 0.55) * (vBlockLight * vBlockLight);
    vec3 combinedLight = clamp(max(skyLightColor, blockLightColor) + vec3(0.04), 0.04, 1.0);

    color *= combinedLight * vFaceShade * vAoFactor;

    // 5. Water alpha & subtle fresnel tint
    if (isWater) {
        vec3 viewDir = normalize(uCameraPos - vWorldPos);
        float fresnel = pow(1.0 - max(dot(viewDir, vec3(0.0, 1.0, 0.0)), 0.0), 3.0);
        color = mix(color, uFogColor * 0.95, fresnel * 0.35);
        alpha = clamp(max(alpha, 0.72), 0.55, 0.90);
    } else if (!isTranslucent) {
        alpha = 1.0;
    }

    // 6. Atmospheric distance fog
    float dist3d = length(vWorldPos - uCameraPos);
    float fogFactor = clamp((dist3d - uFogStart) / max(1.0, uFogEnd - uFogStart), 0.0, 1.0);
    fogFactor = fogFactor * fogFactor;
    color = mix(color, uFogColor, fogFactor);

    fragColor = vec4(color, alpha * boundaryFade);
}
