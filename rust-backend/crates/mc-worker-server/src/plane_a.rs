use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use bytes::BytesMut;
use mc_lod::{LodLevel, LodTileKey};
use mc_proto::{
    encode_frame, try_decode_frame, ChunkPriority, Compression, ErrorPayload, Frame,
    PlaneAMessage, FLAG_LZ4, FLAG_ZSTD, MSG_CHUNK_PAYLOAD, MSG_HELLO, MSG_WORLD_CONTEXT_ACK,
    PROTOCOL_VERSION,
};
use mc_storage::StoredBlockDelta;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tracing::{debug, info, warn};

use crate::scheduler::JobPriority;
use crate::WorkerState;

/// Starts the Plane A TCP listener (for remote or Windows MC servers).
pub async fn serve_plane_a_tcp(
    bind: SocketAddr,
    state: Arc<WorkerState>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let listener = TcpListener::bind(bind).await?;
    info!(%bind, "Plane A TCP listener ready");

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
            res = listener.accept() => {
                let (stream, peer) = match res {
                    Ok(pair) => pair,
                    Err(e) => {
                        warn!(error = %e, "Plane A TCP accept failed");
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                info!(%peer, "Plane A TCP connection accepted");
                state.metrics.set_last_peer(peer.to_string());
                state.metrics.push_log(format!("[Farlight] Plane A TCP connected: {peer}"));
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    if let Err(e) = handle_plane_a_stream(stream, state).await {
                        debug!(%peer, error = %e, "Plane A TCP connection closed");
                    }
                });
            }
        }
    }
    Ok(())
}

/// Starts the Plane A Unix Domain Socket listener (for low-latency same-host MC servers).
#[cfg(unix)]
pub async fn serve_plane_a_unix(
    socket_path: PathBuf,
    state: Arc<WorkerState>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let listener = tokio::net::UnixListener::bind(&socket_path)?;
    info!(path = %socket_path.display(), "Plane A Unix socket listener ready");

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
            res = listener.accept() => {
                let (stream, _) = match res {
                    Ok(pair) => pair,
                    Err(e) => {
                        warn!(error = %e, "Plane A Unix accept failed");
                        continue;
                    }
                };
                info!("Plane A Unix connection accepted");
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    if let Err(e) = handle_plane_a_stream(stream, state).await {
                        debug!(error = %e, "Plane A Unix connection closed");
                    }
                });
            }
        }
    }

    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

/// Handles a single multiplexed Plane A connection over either UDS or TCP.
pub async fn handle_plane_a_stream<S>(stream: S, state: Arc<WorkerState>) -> anyhow::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    state
        .metrics
        .active_plane_a_connections
        .fetch_add(1, Ordering::Relaxed);

    let result = run_plane_a_loop(stream, Arc::clone(&state)).await;

    state
        .metrics
        .active_plane_a_connections
        .fetch_sub(1, Ordering::Relaxed);
    result
}

async fn run_plane_a_loop<S>(stream: S, state: Arc<WorkerState>) -> anyhow::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut reader, mut writer) = tokio::io::split(stream);
    let (tx, mut rx) = mpsc::channel::<(Frame, Compression)>(256);

    // Dedicated writer task so streaming `ChunkPayload` frames never block incoming reads.
    let writer_handle = tokio::spawn(async move {
        let mut out_buf = BytesMut::with_capacity(64 * 1024);
        while let Some((frame, compression)) = rx.recv().await {
            out_buf.clear();
            if let Err(e) = encode_frame(&frame, compression, &mut out_buf) {
                warn!(error = %e, "failed to encode Plane A frame");
                continue;
            }
            if writer.write_all(&out_buf).await.is_err() {
                break;
            }
        }
        let _ = writer.shutdown().await;
    });

    let mut read_buf = BytesMut::with_capacity(64 * 1024);
    let mut negotiated_compression = Compression::None;

    loop {
        while let Some(frame) = try_decode_frame(&mut read_buf)? {
            let req_id = frame.req_id;
            let mut slice: &[u8] = &frame.payload;
            let msg = match PlaneAMessage::decode(frame.msg_id, &mut slice) {
                Ok(m) => m,
                Err(e) => {
                    let err_frame = Frame::error(
                        frame.msg_id,
                        req_id,
                        &ErrorPayload {
                            code: 400,
                            message: e.to_string(),
                        },
                    );
                    let _ = tx.send((err_frame, Compression::None)).await;
                    continue;
                }
            };

            match msg {
                PlaneAMessage::Hello(hello) => {
                    if hello.protocol_version != PROTOCOL_VERSION {
                        let err_frame = Frame::error(
                            MSG_HELLO,
                            req_id,
                            &ErrorPayload {
                                code: 400,
                                message: format!(
                                    "unsupported protocol_version {} (expected {})",
                                    hello.protocol_version, PROTOCOL_VERSION
                                ),
                            },
                        );
                        let _ = tx.send((err_frame, Compression::None)).await;
                        continue;
                    }
                    // Prefer LZ4 on Plane A for lowest latency, falling back to Zstd or None.
                    negotiated_compression = if (hello.supported_compression & FLAG_LZ4) != 0 {
                        Compression::Lz4
                    } else if (hello.supported_compression & FLAG_ZSTD) != 0 {
                        Compression::Zstd
                    } else {
                        Compression::None
                    };
                    info!(
                        mc_version = %hello.mc_version,
                        ?negotiated_compression,
                        "Plane A handshake completed"
                    );
                    let mut payload = BytesMut::new();
                    hello.encode(&mut payload);
                    let _ = tx
                        .send((Frame::new(MSG_HELLO, req_id, payload.freeze()), Compression::None))
                        .await;
                }

                PlaneAMessage::RegisterWorldContext(reg) => {
                    let dim = reg.dimension_id.clone();
                    let ack = state.register_world_context(reg);
                    info!(
                        world_ctx_id = ack.world_ctx_id,
                        mode = ?ack.mode,
                        "registered world context"
                    );
                    state.metrics.push_log(format!(
                        "[Farlight] Compiled SIMD worldgen pipeline: {} (ctx={}, mode={:?})",
                        dim, ack.world_ctx_id, ack.mode
                    ));
                    let mut payload = BytesMut::new();
                    ack.encode(&mut payload);
                    let _ = tx
                        .send((
                            Frame::new(MSG_WORLD_CONTEXT_ACK, req_id, payload.freeze()),
                            negotiated_compression,
                        ))
                        .await;
                }

                PlaneAMessage::GenerateChunkBatch(batch) => {
                    let Some(world) = state
                        .worlds
                        .get(&batch.world_ctx_id)
                        .map(|r| Arc::clone(r.value()))
                    else {
                        let err_frame = Frame::error(
                            MSG_CHUNK_PAYLOAD,
                            req_id,
                            &ErrorPayload {
                                code: 404,
                                message: format!("unknown world_ctx_id {}", batch.world_ctx_id),
                            },
                        );
                        let _ = tx.send((err_frame, Compression::None)).await;
                        continue;
                    };

                    let priority = match batch.priority {
                        ChunkPriority::Immediate => JobPriority::Immediate,
                        ChunkPriority::Prefetch => JobPriority::Prefetch,
                    };

                    // Dispatch each chunk onto the 4-tier Rayon compute pool and stream 0x11 ChunkPayload as each finishes.
                    for item in batch.chunks {
                        let world = Arc::clone(&world);
                        let metrics = Arc::clone(&state.metrics);
                        let tx_chunk = tx.clone();
                        let comp = negotiated_compression;
                        let rx_result = state.scheduler.submit(priority, move || {
                            let start = Instant::now();
                            let payload = world.generate_and_pack_chunk(
                                item.chunk_x,
                                item.chunk_z,
                                item.precomputed_biomes.as_deref(),
                            );
                            metrics.record_chunk_generated(
                                world.world_ctx_id,
                                item.chunk_x,
                                item.chunk_z,
                                start.elapsed(),
                            );
                            payload
                        });

                        tokio::spawn(async move {
                            match rx_result.await {
                                Ok(chunk_payload) => {
                                    let mut buf = BytesMut::with_capacity(8192);
                                    chunk_payload.encode(&mut buf);
                                    let frame =
                                        Frame::new(MSG_CHUNK_PAYLOAD, req_id, buf.freeze());
                                    let _ = tx_chunk.send((frame, comp)).await;
                                }
                                Err(_) => {
                                    let err_frame = Frame::error(
                                        MSG_CHUNK_PAYLOAD,
                                        req_id,
                                        &ErrorPayload {
                                            code: 500,
                                            message: "chunk compute worker cancelled".to_string(),
                                        },
                                    );
                                    let _ = tx_chunk.send((err_frame, Compression::None)).await;
                                }
                            }
                        });
                    }
                }

                PlaneAMessage::BlockDeltaBatch(batch) => {
                    let delta_count = batch.deltas.len() as u64;
                    state
                        .metrics
                        .block_deltas_applied_total
                        .fetch_add(delta_count, Ordering::Relaxed);

                    // Group deltas by chunk for persistent BLOCK_DELTAS storage and collect dirty LOD tiles.
                    let mut by_chunk: HashMap<(i32, i32), Vec<StoredBlockDelta>> = HashMap::new();
                    let mut dirty_tiles: HashSet<(u8, i32, i32)> = HashSet::new();

                    for d in batch.deltas {
                        let cx = d.x.div_euclid(16);
                        let cz = d.z.div_euclid(16);
                        by_chunk
                            .entry((cx, cz))
                            .or_default()
                            .push(StoredBlockDelta {
                                x: d.x,
                                y: d.y,
                                z: d.z,
                                block_state_id: d.block_state_id,
                            });

                        for level in 0..=LodLevel::MAX {
                            if let Some(lod) = LodLevel::new(level) {
                                let (tx_i, tz_i) =
                                    LodTileKey::tile_coords_for_block(d.x, d.z, lod);
                                dirty_tiles.insert((level, tx_i, tz_i));
                            }
                        }
                    }

                    let world_ctx_id = batch.world_ctx_id;
                    for ((cx, cz), deltas) in by_chunk {
                        if let Err(e) = state
                            .storage
                            .append_deltas(world_ctx_id, cx, cz, deltas)
                            .await
                        {
                            warn!(error = %e, cx, cz, "failed to persist block deltas");
                        }
                    }

                    // Schedule background DeltaRebuild jobs for cached tiles that were dirtied.
                    for (lod_level, tile_x, tile_z) in dirty_tiles {
                        let is_cached = state
                            .storage
                            .get_tile_revision(world_ctx_id, lod_level, tile_x, tile_z)
                            .await
                            .ok()
                            .flatten()
                            .is_some();
                        if !is_cached {
                            continue;
                        }
                        let state_clone = Arc::clone(&state);
                        state
                            .scheduler
                            .submit_detached(JobPriority::DeltaRebuild, move || {
                                if let Err(e) = state_clone.build_and_store_lod_tile_sync(
                                    world_ctx_id,
                                    lod_level,
                                    tile_x,
                                    tile_z,
                                ) {
                                    warn!(
                                        error = %e,
                                        world_ctx_id, lod_level, tile_x, tile_z,
                                        "DeltaRebuild failed"
                                    );
                                }
                            });
                    }
                }

                PlaneAMessage::RotateAuthKey(rot) => {
                    info!(
                        key_id = rot.key_id,
                        valid_until = rot.valid_until_unix_sec,
                        "rotated Plane B auth key"
                    );
                    state.rotate_auth_key(rot);
                }

                PlaneAMessage::WorldContextAck(_) | PlaneAMessage::ChunkPayload(_) => {
                    warn!(msg_id = frame.msg_id, "unexpected server-bound Plane A message");
                }
            }
        }

        let n = reader.read_buf(&mut read_buf).await?;
        if n == 0 {
            break;
        }
    }

    drop(tx);
    let _ = writer_handle.await;
    Ok(())
}
