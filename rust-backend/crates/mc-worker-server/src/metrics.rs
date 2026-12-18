use std::collections::VecDeque;
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::WorkerState;

const DASHBOARD_HTML: &str = include_str!("../web/dashboard.html");

/// Histogram upper bounds in milliseconds for chunk generation latency.
const LATENCY_BUCKETS_MS: [f64; 10] = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0];

const MAX_RECENT_CHUNKS: usize = 256;
const MAX_RECENT_LOGS: usize = 100;
const MAX_LATENCY_HISTORY: usize = 60;

#[derive(Debug, Clone)]
pub struct RecentChunkEvent {
    pub world_ctx_id: u32,
    pub cx: i32,
    pub cz: i32,
    pub latency_ms: f64,
    pub ts_ms: u64,
}

/// Lock-free Prometheus metrics registry + lightweight live telemetry for the Admin Dashboard.
pub struct WorkerMetrics {
    pub chunks_generated_total: AtomicU64,
    pub chunks_failed_total: AtomicU64,
    chunk_latency_buckets: [AtomicU64; 11], // 10 finite buckets + +Inf
    chunk_latency_sum_us: AtomicU64,
    chunk_latency_count: AtomicU64,

    pub queue_depth_immediate: AtomicI64,
    pub queue_depth_prefetch: AtomicI64,
    pub queue_depth_lod_build: AtomicI64,
    pub queue_depth_delta_rebuild: AtomicI64,

    pub lod_cache_hits_total: AtomicU64,
    pub lod_cache_misses_total: AtomicU64,
    pub lod_not_modified_total: AtomicU64,
    pub lod_tiles_built_total: AtomicU64,
    pub block_deltas_applied_total: AtomicU64,

    pub active_plane_a_connections: AtomicI64,
    pub active_plane_b_connections: AtomicI64,

    started_at: Instant,
    recent_chunks: Mutex<VecDeque<RecentChunkEvent>>,
    recent_logs: Mutex<VecDeque<String>>,
    latency_history_ms: Mutex<VecDeque<f64>>,
    last_peer: Mutex<Option<String>>,
}

impl Default for WorkerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerMetrics {
    pub fn new() -> Self {
        let mut logs = VecDeque::with_capacity(MAX_RECENT_LOGS);
        logs.push_back("[Farlight] Rust worker initialized (Plane A AVX2 SIMD ready)".to_string());
        Self {
            chunks_generated_total: AtomicU64::new(0),
            chunks_failed_total: AtomicU64::new(0),
            chunk_latency_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            chunk_latency_sum_us: AtomicU64::new(0),
            chunk_latency_count: AtomicU64::new(0),
            queue_depth_immediate: AtomicI64::new(0),
            queue_depth_prefetch: AtomicI64::new(0),
            queue_depth_lod_build: AtomicI64::new(0),
            queue_depth_delta_rebuild: AtomicI64::new(0),
            lod_cache_hits_total: AtomicU64::new(0),
            lod_cache_misses_total: AtomicU64::new(0),
            lod_not_modified_total: AtomicU64::new(0),
            lod_tiles_built_total: AtomicU64::new(0),
            block_deltas_applied_total: AtomicU64::new(0),
            active_plane_a_connections: AtomicI64::new(0),
            active_plane_b_connections: AtomicI64::new(0),
            started_at: Instant::now(),
            recent_chunks: Mutex::new(VecDeque::with_capacity(MAX_RECENT_CHUNKS)),
            recent_logs: Mutex::new(logs),
            latency_history_ms: Mutex::new(VecDeque::with_capacity(MAX_LATENCY_HISTORY)),
            last_peer: Mutex::new(None),
        }
    }

    pub fn set_last_peer(&self, peer: String) {
        *self.last_peer.lock() = Some(peer);
    }

    pub fn push_log(&self, line: impl Into<String>) {
        let mut logs = self.recent_logs.lock();
        if logs.len() >= MAX_RECENT_LOGS {
            logs.pop_front();
        }
        logs.push_back(line.into());
    }

    /// Records a single chunk generation duration into the Prometheus latency histogram.
    pub fn observe_chunk_gen_latency(&self, duration: Duration) {
        let ms = duration.as_secs_f64() * 1000.0;
        let us = duration.as_micros().min(u64::MAX as u128) as u64;
        self.chunk_latency_sum_us.fetch_add(us, Ordering::Relaxed);
        self.chunk_latency_count.fetch_add(1, Ordering::Relaxed);

        for (idx, &bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            if ms <= bound {
                self.chunk_latency_buckets[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
        // +Inf bucket
        self.chunk_latency_buckets[LATENCY_BUCKETS_MS.len()].fetch_add(1, Ordering::Relaxed);

        let mut hist = self.latency_history_ms.lock();
        if hist.len() >= MAX_LATENCY_HISTORY {
            hist.pop_front();
        }
        hist.push_back(ms);
    }

    /// Records a generated chunk coordinate and latency for the live chunk map UI.
    pub fn record_chunk_generated(&self, world_ctx_id: u32, cx: i32, cz: i32, duration: Duration) {
        self.observe_chunk_gen_latency(duration);
        self.chunks_generated_total.fetch_add(1, Ordering::Relaxed);

        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut recent = self.recent_chunks.lock();
        if recent.len() >= MAX_RECENT_CHUNKS {
            recent.pop_front();
        }
        recent.push_back(RecentChunkEvent {
            world_ctx_id,
            cx,
            cz,
            latency_ms: duration.as_secs_f64() * 1000.0,
            ts_ms,
        });
    }

    /// Renders a live JSON snapshot for the Farlight Admin Dashboard (`/api/status`).
    pub fn render_status_json(&self, state: &WorkerState) -> String {
        let generated = self.chunks_generated_total.load(Ordering::Relaxed);
        let failed = self.chunks_failed_total.load(Ordering::Relaxed);
        let latency_count = self.chunk_latency_count.load(Ordering::Relaxed);
        let sum_ms = (self.chunk_latency_sum_us.load(Ordering::Relaxed) as f64) / 1000.0;
        let avg_latency_ms = if latency_count > 0 {
            sum_ms / (latency_count as f64)
        } else {
            0.0
        };
        let uptime_secs = self.started_at.elapsed().as_secs();
        let active_a = self.active_plane_a_connections.load(Ordering::Relaxed);
        let q_imm = self.queue_depth_immediate.load(Ordering::Relaxed);
        let q_pre = self.queue_depth_prefetch.load(Ordering::Relaxed);
        let io_threads = state.config.resolved_io_threads();
        let compute_threads = state.config.resolved_compute_threads();
        let tcp_bind = state
            .config
            .plane_a
            .tcp_bind
            .map(|a| a.to_string())
            .unwrap_or_default();
        let unix_socket = state
            .config
            .plane_a
            .unix_socket
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let peer = self.last_peer.lock().clone().unwrap_or_default();

        let (worker_rss_mb, host_used_mb, host_total_mb) = read_linux_mem_mb();

        let mut out = String::with_capacity(8192);
        let _ = write!(
            out,
            "{{\"uptime_secs\":{},\"active_plane_a\":{},\"peer\":{},\"tcp_bind\":{},\"unix_socket\":{},\"io_threads\":{},\"compute_threads\":{},\"chunks_generated_total\":{},\"chunks_failed_total\":{},\"avg_latency_ms\":{:.2},\"queue_immediate\":{},\"queue_prefetch\":{},\"worker_rss_mb\":{:.1},\"host_mem_used_mb\":{:.0},\"host_mem_total_mb\":{:.0},",
            uptime_secs,
            active_a,
            json_str(&peer),
            json_str(&tcp_bind),
            json_str(&unix_socket),
            io_threads,
            compute_threads,
            generated,
            failed,
            avg_latency_ms,
            q_imm,
            q_pre,
            worker_rss_mb,
            host_used_mb,
            host_total_mb
        );

        // Worlds
        out.push_str("\"worlds\":[");
        let mut worlds: Vec<_> = state
            .worlds
            .iter()
            .map(|e| {
                let w = e.value();
                (
                    w.world_ctx_id,
                    w.dimension_id.clone(),
                    format!("{:?}", w.mode),
                    w.seed,
                    w.min_y,
                    w.height,
                )
            })
            .collect();
        worlds.sort_by_key(|w| w.0);
        for (i, (id, dim, mode, seed, min_y, height)) in worlds.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"dimension\":{},\"mode\":{},\"seed\":{},\"min_y\":{},\"height\":{}}}",
                id,
                json_str(dim),
                json_str(mode),
                seed,
                min_y,
                height
            );
        }
        out.push_str("],");

        // Latency histogram buckets
        out.push_str("\"latency_buckets\":[");
        for (idx, &bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let c = self.chunk_latency_buckets[idx].load(Ordering::Relaxed);
            let _ = write!(out, "{{\"le\":{bound},\"count\":{c}}}");
        }
        out.push_str("],");

        // Latency history
        out.push_str("\"latency_history_ms\":[");
        {
            let hist = self.latency_history_ms.lock();
            for (i, v) in hist.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v:.2}");
            }
        }
        out.push_str("],");

        // Recent chunks
        out.push_str("\"recent_chunks\":[");
        {
            let recent = self.recent_chunks.lock();
            for (i, c) in recent.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"world\":{},\"cx\":{},\"cz\":{},\"ms\":{:.2},\"ts\":{}}}",
                    c.world_ctx_id, c.cx, c.cz, c.latency_ms, c.ts_ms
                );
            }
        }
        out.push_str("],");

        // Recent logs
        out.push_str("\"logs\":[");
        {
            let logs = self.recent_logs.lock();
            for (i, line) in logs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_str(line));
            }
        }
        out.push_str("]}");

        out
    }

    /// Renders all metrics in Prometheus text exposition format (`0.0.4`).
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(out, "# HELP farlight_chunks_generated_total Total chunks generated by worker");
        let _ = writeln!(out, "# TYPE farlight_chunks_generated_total counter");
        let _ = writeln!(
            out,
            "farlight_chunks_generated_total {}",
            self.chunks_generated_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_chunks_failed_total Total chunk generation failures");
        let _ = writeln!(out, "# TYPE farlight_chunks_failed_total counter");
        let _ = writeln!(
            out,
            "farlight_chunks_failed_total {}",
            self.chunks_failed_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP farlight_chunk_gen_latency_ms Chunk generation compute latency in milliseconds"
        );
        let _ = writeln!(out, "# TYPE farlight_chunk_gen_latency_ms histogram");
        for (idx, &bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            let count = self.chunk_latency_buckets[idx].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "farlight_chunk_gen_latency_ms_bucket{{le=\"{bound}\"}} {count}"
            );
        }
        let inf = self.chunk_latency_buckets[LATENCY_BUCKETS_MS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "farlight_chunk_gen_latency_ms_bucket{{le=\"+Inf\"}} {inf}");
        let sum_ms = (self.chunk_latency_sum_us.load(Ordering::Relaxed) as f64) / 1000.0;
        let _ = writeln!(out, "farlight_chunk_gen_latency_ms_sum {sum_ms:.3}");
        let _ = writeln!(
            out,
            "farlight_chunk_gen_latency_ms_count {}",
            self.chunk_latency_count.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_queue_depth Pending compute jobs by priority tier");
        let _ = writeln!(out, "# TYPE farlight_queue_depth gauge");
        let _ = writeln!(
            out,
            "farlight_queue_depth{{tier=\"immediate\"}} {}",
            self.queue_depth_immediate.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "farlight_queue_depth{{tier=\"prefetch\"}} {}",
            self.queue_depth_prefetch.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "farlight_queue_depth{{tier=\"lod_build\"}} {}",
            self.queue_depth_lod_build.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "farlight_queue_depth{{tier=\"delta_rebuild\"}} {}",
            self.queue_depth_delta_rebuild.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_lod_cache_hits_total Plane B LOD tile cache hits");
        let _ = writeln!(out, "# TYPE farlight_lod_cache_hits_total counter");
        let _ = writeln!(
            out,
            "farlight_lod_cache_hits_total {}",
            self.lod_cache_hits_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_lod_cache_misses_total Plane B LOD tile cache misses");
        let _ = writeln!(out, "# TYPE farlight_lod_cache_misses_total counter");
        let _ = writeln!(
            out,
            "farlight_lod_cache_misses_total {}",
            self.lod_cache_misses_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP farlight_lod_not_modified_total Plane B LOD requests satisfied with NotModified"
        );
        let _ = writeln!(out, "# TYPE farlight_lod_not_modified_total counter");
        let _ = writeln!(
            out,
            "farlight_lod_not_modified_total {}",
            self.lod_not_modified_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_lod_tiles_built_total Total LOD tiles meshed and persisted");
        let _ = writeln!(out, "# TYPE farlight_lod_tiles_built_total counter");
        let _ = writeln!(
            out,
            "farlight_lod_tiles_built_total {}",
            self.lod_tiles_built_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP farlight_block_deltas_applied_total Total block delta overrides ingested"
        );
        let _ = writeln!(out, "# TYPE farlight_block_deltas_applied_total counter");
        let _ = writeln!(
            out,
            "farlight_block_deltas_applied_total {}",
            self.block_deltas_applied_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(out, "# HELP farlight_active_connections Active connections by plane");
        let _ = writeln!(out, "# TYPE farlight_active_connections gauge");
        let _ = writeln!(
            out,
            "farlight_active_connections{{plane=\"a\"}} {}",
            self.active_plane_a_connections.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "farlight_active_connections{{plane=\"b\"}} {}",
            self.active_plane_b_connections.load(Ordering::Relaxed)
        );

        out
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_linux_mem_mb() -> (f64, f64, f64) {
    let mut rss_kb = 0u64;
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                rss_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                break;
            }
        }
    }

    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
            }
        }
    }
    let used_kb = total_kb.saturating_sub(avail_kb);
    (
        rss_kb as f64 / 1024.0,
        used_kb as f64 / 1024.0,
        total_kb as f64 / 1024.0,
    )
}

/// Runs a lightweight HTTP/1.1 server exposing the Admin Dashboard (`/`), JSON status (`/api/status`),
/// Prometheus metrics (`/metrics`), and `/healthz`.
pub async fn serve_metrics(
    bind: SocketAddr,
    state: Arc<WorkerState>,
    mut shutdown: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let listener = TcpListener::bind(bind).await?;
    info!(%bind, "Farlight Admin Dashboard & Prometheus HTTP server listening");

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (mut socket, _) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        warn!(error = %err, "metrics accept error");
                        continue;
                    }
                };
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = match socket.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req_line = std::str::from_utf8(&buf[..n])
                        .unwrap_or("")
                        .lines()
                        .next()
                        .unwrap_or("");
                    let path = req_line.split_whitespace().nth(1).unwrap_or("/");
                    let path = path.split('?').next().unwrap_or("/");

                    let response = match path {
                        "/" | "/dashboard" | "/admin/dashboard" => {
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                DASHBOARD_HTML.len(),
                                DASHBOARD_HTML
                            )
                        }
                        "/api/status" => {
                            let body = state.metrics.render_status_json(&state);
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            )
                        }
                        "/metrics" => {
                            let body = state.metrics.render_prometheus();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            )
                        }
                        "/healthz" => {
                            let body = "ok\n";
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            )
                        }
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                    };
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        }
    }
    Ok(())
}
