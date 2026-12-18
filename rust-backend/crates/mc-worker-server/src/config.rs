use std::path::{Path, PathBuf};
use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

/// Top-level configuration loaded from `farlight-worker.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerConfig {
    pub runtime: RuntimeConfig,
    pub plane_a: PlaneAConfig,
    pub plane_b: PlaneBConfig,
    pub storage: StorageConfig,
    pub metrics: MetricsConfig,
    pub auth: AuthConfig,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeConfig::default(),
            plane_a: PlaneAConfig::default(),
            plane_b: PlaneBConfig::default(),
            storage: StorageConfig::default(),
            metrics: MetricsConfig::default(),
            auth: AuthConfig::default(),
        }
    }
}

impl WorkerConfig {
    /// Loads TOML configuration from `path`, or falls back to defaults if `path` is `None`.
    pub fn load_or_default(path: Option<&Path>) -> anyhow::Result<Self> {
        match path {
            Some(p) => {
                let raw = std::fs::read_to_string(p)?;
                let cfg: Self = toml::from_str(&raw)?;
                Ok(cfg)
            }
            None => Ok(Self::default()),
        }
    }

    /// Resolves Tokio I/O worker count.
    /// When set to `0` (auto), uses `1` on <= 4-core hosts (leaving headroom for Minecraft)
    /// and `2` on larger hosts.
    pub fn resolved_io_threads(&self) -> usize {
        if self.runtime.io_worker_threads > 0 {
            return self.runtime.io_worker_threads.clamp(1, 16);
        }
        let total = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        if total <= 4 {
            1
        } else {
            2
        }
    }

    /// Resolves Rayon compute thread count (`0` = auto).
    /// On <= 4-core hosts, reserves at least 1 core for Minecraft client/server threads
    /// alongside Tokio I/O so 64-128 chunk LOD streaming stays smooth without tick spikes.
    pub fn resolved_compute_threads(&self) -> usize {
        if self.runtime.compute_threads > 0 {
            return self.runtime.compute_threads;
        }
        let total = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let io = self.resolved_io_threads();
        if total <= 4 {
            total.saturating_sub(io + 1).max(1)
        } else {
            total.saturating_sub(io).max(1)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    /// Dedicated Tokio async I/O worker threads (recommended: 2–4).
    pub io_worker_threads: usize,
    /// Dedicated Rayon compute pool threads (`0` = remaining logical CPU cores).
    pub compute_threads: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            io_worker_threads: 0,
            compute_threads: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PlaneAConfig {
    /// Optional Unix Domain Socket path (same-host low-latency transport on Unix).
    pub unix_socket: Option<PathBuf>,
    /// Optional TCP bind address (cross-host or Windows transport).
    pub tcp_bind: Option<SocketAddr>,
    /// Maximum allowed wire frame payload size in bytes.
    pub max_frame_bytes: usize,
}

impl Default for PlaneAConfig {
    fn default() -> Self {
        Self {
            unix_socket: Some(PathBuf::from("/tmp/farlight-worker.sock")),
            tcp_bind: Some("127.0.0.1:25580".parse().unwrap()),
            max_frame_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PlaneBConfig {
    /// Enable Plane B QUIC LOD streaming server (disabled by default for server-only mode).
    pub enabled: bool,
    /// UDP bind address for QUIC LOD streaming server.
    pub quic_bind: SocketAddr,
    /// Optional PEM certificate chain path (falls back to self-signed dev cert via `rcgen`).
    pub cert_pem_path: Option<PathBuf>,
    /// Optional PEM private key path paired with `cert_pem_path`.
    pub key_pem_path: Option<PathBuf>,
    /// Subject Alternative Names used when generating a self-signed development certificate.
    pub self_signed_san: Vec<String>,
    /// Maximum concurrent bidirectional streams per QUIC client connection.
    pub max_concurrent_bidi_streams: u32,
}

impl Default for PlaneBConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            quic_bind: "0.0.0.0:25581".parse().unwrap(),
            cert_pem_path: None,
            key_pem_path: None,
            self_signed_san: vec!["localhost".to_string(), "127.0.0.1".to_string()],
            max_concurrent_bidi_streams: 256,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    /// Path to the embedded `redb` database file storing LOD tiles and block deltas.
    pub db_path: PathBuf,
    /// Zstd compression level (`1..=19`, recommended `3`) for persisted LOD quads.
    pub zstd_level: i32,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            db_path: PathBuf::from("./data/farlight-lod.redb"),
            zstd_level: 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricsConfig {
    pub enabled: bool,
    pub http_bind: SocketAddr,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            http_bind: "127.0.0.1:9100".parse().unwrap(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AuthConfig {
    /// Allowed clock skew in seconds when validating Plane B token expiration.
    pub clock_skew_secs: u64,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self { clock_skew_secs: 30 }
    }
}
