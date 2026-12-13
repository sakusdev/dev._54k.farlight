use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::Context;
use bytes::BytesMut;
use mc_proto::{
    encode_frame, try_decode_frame, ClientAuth, ClientAuthAck, ClientAuthStatus, Compression,
    ErrorPayload, Frame, LodTileRequest, LodTileResponse, LodTileStatus, PackedLodQuad,
    MSG_CLIENT_AUTH, MSG_CLIENT_AUTH_ACK, MSG_LOD_TILE_REQUEST, MSG_LOD_TILE_RESPONSE,
};
use mc_storage::decompress_quads_u64;
use quinn::{Endpoint, RecvStream, SendStream, ServerConfig, TransportConfig, VarInt};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::sync::watch;
use tracing::{debug, info, warn};

use crate::config::PlaneBConfig;
use crate::scheduler::JobPriority;
use crate::WorkerState;

/// Starts the Plane B QUIC server (`quinn` + `rcgen` dev cert fallback or PEM cert/key).
pub async fn serve_plane_b_quic(
    state: Arc<WorkerState>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let server_config = build_quic_server_config(&state.config.plane_b)?;
    let bind = state.config.plane_b.quic_bind;
    let endpoint = Endpoint::server(server_config, bind)?;
    info!(%bind, "Plane B QUIC server listening");

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    endpoint.close(VarInt::from_u32(0), b"worker shutting down");
                    break;
                }
            }
            incoming = endpoint.accept() => {
                let Some(incoming) = incoming else {
                    break;
                };
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    match incoming.await {
                        Ok(conn) => {
                            let remote = conn.remote_address();
                            info!(%remote, "Plane B QUIC client connected");
                            state
                                .metrics
                                .active_plane_b_connections
                                .fetch_add(1, Ordering::Relaxed);
                            if let Err(e) = handle_quic_connection(conn, Arc::clone(&state)).await {
                                debug!(%remote, error = %e, "Plane B QUIC connection ended");
                            }
                            state
                                .metrics
                                .active_plane_b_connections
                                .fetch_sub(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            warn!(error = %e, "Plane B QUIC handshake failed");
                        }
                    }
                });
            }
        }
    }

    Ok(())
}

async fn handle_quic_connection(
    conn: quinn::Connection,
    state: Arc<WorkerState>,
) -> anyhow::Result<()> {
    // 1. Control stream: first bidirectional stream must complete 0x40 ClientAuth -> 0x41 ClientAuthAck.
    let (mut ctrl_send, mut ctrl_recv) = conn.accept_bi().await?;
    let auth_frame = read_single_frame(&mut ctrl_recv).await?;
    if auth_frame.msg_id != MSG_CLIENT_AUTH {
        let err = Frame::error(
            auth_frame.msg_id,
            auth_frame.req_id,
            &ErrorPayload {
                code: 400,
                message: "first control stream message must be 0x40 ClientAuth".to_string(),
            },
        );
        write_single_frame(&mut ctrl_send, &err, Compression::None).await?;
        let _ = ctrl_send.finish();
        conn.close(VarInt::from_u32(1), b"expected ClientAuth");
        return Ok(());
    }

    let mut slice: &[u8] = &auth_frame.payload;
    let client_auth = ClientAuth::decode(&mut slice)?;

    let authed_world_ctx_id =
        match state.verify_client_auth(&client_auth.token, &client_auth.palette_hash) {
            Ok((claims, server_palette_hash)) => {
                let ack = ClientAuthAck {
                    status: ClientAuthStatus::Ok,
                    world_ctx_id: claims.world_ctx_id,
                    server_palette_hash,
                    message: "authenticated".to_string(),
                };
                let mut buf = BytesMut::new();
                ack.encode(&mut buf);
                let resp = Frame::new(MSG_CLIENT_AUTH_ACK, auth_frame.req_id, buf.freeze());
                write_single_frame(&mut ctrl_send, &resp, Compression::None).await?;
                let _ = ctrl_send.finish();
                claims.world_ctx_id
            }
            Err((status, server_palette_hash, reason)) => {
                let ack = ClientAuthAck {
                    status,
                    world_ctx_id: 0,
                    server_palette_hash,
                    message: reason.clone(),
                };
                let mut buf = BytesMut::new();
                ack.encode(&mut buf);
                let resp = Frame::new(MSG_CLIENT_AUTH_ACK, auth_frame.req_id, buf.freeze());
                write_single_frame(&mut ctrl_send, &resp, Compression::None).await?;
                let _ = ctrl_send.finish();
                conn.close(VarInt::from_u32(2), reason.as_bytes());
                return Ok(());
            }
        };

    // 2. Concurrent bidirectional tile streams: 0x50 LodTileRequest -> 0x51 LodTileResponse (Zstd).
    loop {
        let (send, recv) = match conn.accept_bi().await {
            Ok(pair) => pair,
            Err(quinn::ConnectionError::ApplicationClosed(_))
            | Err(quinn::ConnectionError::LocallyClosed) => break,
            Err(e) => return Err(e.into()),
        };

        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(e) = handle_tile_stream(send, recv, authed_world_ctx_id, state).await {
                debug!(error = %e, "Plane B tile stream error");
            }
        });
    }

    Ok(())
}

async fn handle_tile_stream(
    mut send: SendStream,
    mut recv: RecvStream,
    authed_world_ctx_id: u32,
    state: Arc<WorkerState>,
) -> anyhow::Result<()> {
    let req_frame = read_single_frame(&mut recv).await?;
    if req_frame.msg_id != MSG_LOD_TILE_REQUEST {
        let err = Frame::error(
            req_frame.msg_id,
            req_frame.req_id,
            &ErrorPayload {
                code: 400,
                message: "expected 0x50 LodTileRequest on tile stream".to_string(),
            },
        );
        write_single_frame(&mut send, &err, Compression::None).await?;
        let _ = send.finish();
        return Ok(());
    }

    let mut slice: &[u8] = &req_frame.payload;
    let req = LodTileRequest::decode(&mut slice)?;

    if req.world_ctx_id != authed_world_ctx_id || req.lod_level > 4 {
        let resp = LodTileResponse {
            world_ctx_id: req.world_ctx_id,
            lod_level: req.lod_level,
            tile_x: req.tile_x,
            tile_z: req.tile_z,
            status: LodTileStatus::NotFound,
            revision: 0,
            quads: Vec::new(),
        };
        send_tile_response(&mut send, req_frame.req_id, &resp, Compression::None).await?;
        return Ok(());
    }

    // Fast path: check embedded redb cache first on I/O runtime (via spawn_blocking).
    if let Some(stored) = state
        .storage
        .get_tile(req.world_ctx_id, req.lod_level, req.tile_x, req.tile_z)
        .await?
    {
        if req.known_revision != 0 && req.known_revision == stored.revision {
            state
                .metrics
                .lod_not_modified_total
                .fetch_add(1, Ordering::Relaxed);
            let resp = LodTileResponse {
                world_ctx_id: req.world_ctx_id,
                lod_level: req.lod_level,
                tile_x: req.tile_x,
                tile_z: req.tile_z,
                status: LodTileStatus::NotModified,
                revision: stored.revision,
                quads: Vec::new(),
            };
            send_tile_response(&mut send, req_frame.req_id, &resp, Compression::None).await?;
            return Ok(());
        }

        state
            .metrics
            .lod_cache_hits_total
            .fetch_add(1, Ordering::Relaxed);
        let raw_quads = decompress_quads_u64(&stored.compressed_quads)?;
        let quads: Vec<PackedLodQuad> = raw_quads.into_iter().map(PackedLodQuad).collect();
        let resp = LodTileResponse {
            world_ctx_id: req.world_ctx_id,
            lod_level: req.lod_level,
            tile_x: req.tile_x,
            tile_z: req.tile_z,
            status: LodTileStatus::Ok,
            revision: stored.revision,
            quads,
        };
        send_tile_response(&mut send, req_frame.req_id, &resp, Compression::Zstd).await?;
        return Ok(());
    }

    // Cache miss: schedule on-demand LodBuild on the 4-tier Rayon compute pool.
    state
        .metrics
        .lod_cache_misses_total
        .fetch_add(1, Ordering::Relaxed);

    let state_compute = Arc::clone(&state);
    let rx = state.scheduler.submit(JobPriority::LodBuild, move || {
        state_compute.build_and_store_lod_tile_sync(
            req.world_ctx_id,
            req.lod_level,
            req.tile_x,
            req.tile_z,
        )
    });

    match rx.await {
        Ok(Ok((revision, quads))) => {
            let resp = LodTileResponse {
                world_ctx_id: req.world_ctx_id,
                lod_level: req.lod_level,
                tile_x: req.tile_x,
                tile_z: req.tile_z,
                status: LodTileStatus::Ok,
                revision,
                quads,
            };
            send_tile_response(&mut send, req_frame.req_id, &resp, Compression::Zstd).await?;
        }
        Ok(Err(_)) | Err(_) => {
            let resp = LodTileResponse {
                world_ctx_id: req.world_ctx_id,
                lod_level: req.lod_level,
                tile_x: req.tile_x,
                tile_z: req.tile_z,
                status: LodTileStatus::NotFound,
                revision: 0,
                quads: Vec::new(),
            };
            send_tile_response(&mut send, req_frame.req_id, &resp, Compression::None).await?;
        }
    }

    Ok(())
}

async fn send_tile_response(
    send: &mut SendStream,
    req_id: u32,
    resp: &LodTileResponse,
    compression: Compression,
) -> anyhow::Result<()> {
    let mut payload = BytesMut::with_capacity(64 + resp.quads.len() * 8);
    resp.encode(&mut payload);
    let frame = Frame::new(MSG_LOD_TILE_RESPONSE, req_id, payload.freeze());
    write_single_frame(send, &frame, compression).await?;
    let _ = send.finish();
    Ok(())
}

async fn read_single_frame(recv: &mut RecvStream) -> anyhow::Result<Frame> {
    let data = recv.read_to_end(16 * 1024 * 1024).await?;
    let mut buf = BytesMut::from(data.as_slice());
    try_decode_frame(&mut buf)?
        .ok_or_else(|| anyhow::anyhow!("incomplete frame on QUIC stream"))
}

async fn write_single_frame(
    send: &mut SendStream,
    frame: &Frame,
    compression: Compression,
) -> anyhow::Result<()> {
    let mut wire = BytesMut::with_capacity(mc_proto::HEADER_LEN + frame.payload.len());
    encode_frame(frame, compression, &mut wire)?;
    send.write_all(&wire).await?;
    Ok(())
}

/// Builds a `quinn::ServerConfig` from PEM files if configured, or a self-signed dev certificate via `rcgen`.
fn build_quic_server_config(cfg: &PlaneBConfig) -> anyhow::Result<ServerConfig> {
    let (cert_chain, key_der) = match (&cfg.cert_pem_path, &cfg.key_pem_path) {
        (Some(cert_path), Some(key_path)) => {
            info!(
                cert = %cert_path.display(),
                key = %key_path.display(),
                "loading Plane B TLS certificate from PEM"
            );
            load_pem_cert_and_key(cert_path, key_path)?
        }
        _ => {
            info!(
                san = ?cfg.self_signed_san,
                "generating self-signed development TLS certificate via rcgen"
            );
            let certified = rcgen::generate_simple_self_signed(cfg.self_signed_san.clone())?;
            let cert_der = CertificateDer::from(certified.cert.der().to_vec());
            let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
                certified.key_pair.serialize_der(),
            ));
            (vec![cert_der], key_der)
        }
    };

    let mut tls_config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_no_client_auth()
    .with_single_cert(cert_chain, key_der)?;
    tls_config.alpn_protocols = vec![b"farlight-lod/1".to_vec()];

    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_config)?;
    let mut server_config = ServerConfig::with_crypto(Arc::new(quic_crypto));

    let mut transport = TransportConfig::default();
    transport.max_concurrent_bidi_streams(VarInt::from_u32(cfg.max_concurrent_bidi_streams));
    server_config.transport_config(Arc::new(transport));

    Ok(server_config)
}

/// Minimal PEM loader supporting `CERTIFICATE` chains and `PRIVATE KEY` (PKCS#8) without extra crates.
fn load_pem_cert_and_key(
    cert_path: &Path,
    key_path: &Path,
) -> anyhow::Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)> {
    let cert_pem = std::fs::read_to_string(cert_path)
        .with_context(|| format!("failed to read cert PEM {}", cert_path.display()))?;
    let key_pem = std::fs::read_to_string(key_path)
        .with_context(|| format!("failed to read key PEM {}", key_path.display()))?;

    let certs: Vec<CertificateDer<'static>> = extract_pem_blocks(&cert_pem, "CERTIFICATE")?
        .into_iter()
        .map(CertificateDer::from)
        .collect();
    if certs.is_empty() {
        anyhow::bail!("no CERTIFICATE block found in {}", cert_path.display());
    }

    let key_blocks = extract_pem_blocks(&key_pem, "PRIVATE KEY")?;
    let key_bytes = key_blocks
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("no PRIVATE KEY (PKCS#8) block found in {}", key_path.display()))?;
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_bytes));

    Ok((certs, key))
}

fn extract_pem_blocks(pem: &str, label: &str) -> anyhow::Result<Vec<Vec<u8>>> {
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut b64 = String::new();

    for line in pem.lines() {
        let trimmed = line.trim();
        if trimmed == begin {
            in_block = true;
            b64.clear();
        } else if trimmed == end && in_block {
            in_block = false;
            blocks.push(decode_base64(&b64)?);
        } else if in_block {
            b64.push_str(trimmed);
        }
    }
    Ok(blocks)
}

fn decode_base64(input: &str) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;

    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => anyhow::bail!("invalid base64 byte in PEM: {b}"),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}
