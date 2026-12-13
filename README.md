# Farlight (`farlight` / `dev._54k.farlight`)

Minecraft 1.21.1 (NeoForge) 向け 外部Rustバックエンド連携Mod（Phase 1 実装）。
重い地形生成（`BIOMES` / `NOISE` / `SURFACE`）と遠景LODメッシュ構築・配信を外部Rustワーカーへオフロードし、JVM側のGC圧・チャンク生成スパイク・描画距離の制約を解消します。

> **パッケージ名について**: Java言語仕様（JLS §6.1）ではパッケージ識別子の先頭に数字（`54k`）を置けないため、Javaパッケージは `dev._54k.farlight` としています。

## ディレクトリ構成

```text
farlight/
├── README.md
├── PROTOCOL.md                     # Plane A / Plane B バイナリプロトコル仕様
├── rust-backend/                   # Rust 2021 Cargo Workspace
│   ├── Cargo.toml
│   ├── .cargo/config.toml          # IEEE 754 再現性のため FMA 無効化設定
│   ├── farlight-worker.toml        # ワーカーサーバー設定サンプル
│   └── crates/
│       ├── mc-proto/               # Plane A / B フレーミング・IR・PackedLodQuad・HMACトークン
│       ├── mc-rng/                 # Xoroshiro128++ / LegacyRandomSource / MD5シード導出
│       ├── mc-worldgen-ir/         # DensityFunction / SurfaceRules IR & 最適化コンパイラ
│       ├── mc-worldgen-simd/       # SoA + SIMD ノイズ・補間・Aquifer評価エンジン
│       ├── mc-biome/               # 6D RTree / TerraBlender 2D Zoom バイオーム探索
│       ├── mc-chunk/               # SimpleBitStorage互換ビットパッカー & Heightmap計算
│       ├── mc-lod/                 # LOD 0..4 ダウンサンプリング & 貪欲メッシング
│       ├── mc-storage/             # redb 永続LODタイル & ブロック差分キャッシュ
│       └── mc-worker-server/       # Tokio I/O + Quinn QUIC + Rayon 計算プール + Prometheus
└── neoforge-mod/                   # NeoForge 1.21.1 (Java 21 / ModDevGradle)
    ├── build.gradle                # Netty QUIC (BoringSSL natives), LZ4, Zstd, Caffeine
    ├── gradle.properties
    └── src/main/
        ├── resources/
        │   ├── META-INF/neoforge.mods.toml
        │   ├── META-INF/accesstransformer.cfg
        │   ├── farlight.mixins.json
        │   └── assets/farlight/shaders/  # lod_terrain.vsh / lod_terrain.fsh
        └── java/dev/_54k/farlight/
            ├── proto/              # Plane A/B フレーム・ペイロード・LodAuthSyncPayload
            ├── net/                # PlaneAClient (TCP / UDS)
            ├── server/             # WorldGenContextExporter, PalettedContainerInjector, Prefetch, BlockDelta, AuthToken
            ├── mixin/              # NoiseBasedChunkGeneratorMixin, ServerLevelMixin
            └── client/             # PlaneBQuicClient (Netty QUIC), LodQuadTree, MaterialDictionaryBuilder, LodSsboRenderer, SodiumCompat
```

## ビルドと起動

### 1. Rust バックエンド
```bash
cd rust-backend
cargo build --release
./target/release/mc-worker-server --config farlight-worker.toml
```

### 2. NeoForge 1.21.1 Mod
```bash
cd neoforge-mod
./gradlew build
# 開発クライアント起動
./gradlew runClient
# 開発サーバー起動
./gradlew runServer
```

> **Netty QUIC ネイティブについて**: `build.gradle` に `io.netty.incubator:netty-incubator-codec-quic` と主要プラットフォーム向け BoringSSL ネイティブ（Linux x86_64/aarch64, Windows x86_64, macOS x86_64/aarch64）を設定済みです。

## 動作モードと安全フォールバック
- **FullOffload**: バニラおよび TerraBlender 構成のディメンションで `BIOMES`・`NOISE`・`SURFACE` をRust側で一括生成し、`PalettedContainer` へ直接注入。
- **NoiseOnly**: 独自 `BiomeSource` や特殊Mixinを検出した場合、Java側でバイオームのみ確定させてRustへ送信。
- **自動フォールバック**: `immediateTimeoutMs`（既定 1,500ms）超過やソケット切断時は、例外を投げずにバニラの `fillFromNoise` へ即時フォールバックし、裏側で指数バックオフ再接続します。
