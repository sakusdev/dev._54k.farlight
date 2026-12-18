# Farlight (`farlight` / `dev._54k.farlight`)

Minecraft 1.21.1 (NeoForge) 向け **サーバー専用** パフォーマンス最適化 & 外部 Rust 地形生成オフロード Mod。
クライアント側への導入は不要で、TerraBlender・Twilight Forest 共存環境における **描画・演算距離 32 チャンク / 20 TPS 安定稼働** をターゲットに最適化しています。

## 主な機能

1. **Plane A 外部 Rust 地形生成オフロード (`NoiseOnly` / `FullOffload`)**
   - `NoiseBasedChunkGenerator#fillFromNoise` の重い 3D ノイズ・Aquifer 計算を外部 Rust ワーカー（AVX2 SIMD + Rayon 並列計算）へ Unix Domain Socket / TCP（LZ4 圧縮）でオフロード。
   - **TerraBlender 対応**: `IExtendedParameterList` を自動検出し、バイオーム判定とリージョン別 SurfaceRules を JVM 側に保ったまま 3D ノイズ計算のみを Rust へ委譲。
   - **Twilight Forest 対応**: `ChunkGeneratorTwilight` などのカスタムジェネレータは自動的にオフロード対象から除外し、独自構造物・中空の丘・バイオームを完全維持。
   - **自動フォールバック**: タイムアウト（既定 1,200ms）や切断時は例外を投げずにバニラ生成へ即時フォールバックし、裏側で再接続。
2. **32 チャンク 20 TPS 向け 距離段階式サーバー Tick 最適化 (`ServerTickOptimizer`)**
   - プレイヤーから **10 チャンク以内**: チャンク・エンティティともに 100% バニラ動作。
   - **10〜20 チャンク**: チャンクランダム Tick は 3 Tick に 1 回、遠方 Mob は 4 Tick に 1 回へ全 Tick 均等分散。
   - **20〜32 チャンク**: チャンクランダム Tick は 8 Tick に 1 回、遠方 Mob は 8 Tick に 1 回へ均等分散。
   - **ボス・重要エンティティ保護**: プレイヤー、バニラボス、**Twilight Forest ボス**（ナーガ・リッチ・ヒドラ・ウルガスト・雪の女王・ミノシュルーム・ファントムナイト・アルファイエティ）、最大 HP 100 以上、投射物、乗り物、名前付き Mob は距離に関係なく常に 100% 実行。
   - **適応型 MSPT ガード**: MSPT が `targetMspt`（既定 36 ms）を超過すると遠方間引き倍率を自動で引き上げて 20.0 TPS を維持。
   - **`/farlight status` コマンド**: リアルタイム TPS / MSPT・間引き率・Plane A 接続状態を確認可能。

## ビルドと起動

### 1. Rust ワーカー（Plane A 専任）
```bash
cd rust-backend
cargo build --release --bin farlight-worker
./target/release/farlight-worker --config farlight-worker.toml
```
4 コア環境では自動スレッド配分（`io_worker_threads = 0`, `compute_threads = 0`）により Tokio I/O 1 スレッド + Rayon 2 スレッドで動作し、Minecraft サーバーのメインスレッド用コアを確保します。

### 2. NeoForge 1.21.1 サーバー Mod
```bash
cd neoforge-mod
./gradlew build --no-daemon
# 生成物: neoforge-mod/build/libs/farlight-0.1.0-alpha.1.jar (約 1.4 MB)
```
サーバーの `mods/` フォルダへ配置するだけで動作します（クライアント導入不要）。

## 32 チャンク / 20 TPS 推奨サーバー設定（4 コア / 8 GB RAM 環境）

### `server.properties`
```properties
view-distance=32
simulation-distance=32
sync-chunk-writes=false
```

### JVM 起動引数（Java 21 世代別 ZGC 推奨）
```bash
java -Xms4G -Xmx5G -XX:+UseZGC -XX:+ZGenerational -XX:+AlwaysPreTouch -jar neoforge-server.jar --nogui
```
> **メモリ配分の目安**: 物理 8 GB 環境では JVM に最大 5 GB を割り当て、残り約 2.5〜3 GB を OS ページキャッシュと `farlight-worker`（数十 MB 程度）に確保することでスワップを防ぎます。
