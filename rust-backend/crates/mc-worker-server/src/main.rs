use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use mc_storage::LodStorage;
use mc_worker_server::config::WorkerConfig;
use mc_worker_server::metrics::{serve_metrics, WorkerMetrics};
use mc_worker_server::plane_a::serve_plane_a_tcp;
#[cfg(unix)]
use mc_worker_server::plane_a::serve_plane_a_unix;
use mc_worker_server::plane_b::serve_plane_b_quic;
use mc_worker_server::scheduler::ComputeScheduler;
use mc_worker_server::WorkerState;
use tokio::sync::watch;
use tracing::{error, info};

#[derive(Debug, Parser)]
#[command(name = "farlight-worker", about = "Farlight Phase 1 Rust terrain & LOD worker server")]
struct Cli {
    /// Path to farlight-worker.toml configuration file.
    #[arg(short, long)]
    config: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let config_path = cli.config.or_else(|| {
        let default_path = PathBuf::from("farlight-worker.toml");
        default_path.exists().then_some(default_path)
    });
    let config = WorkerConfig::load_or_default(config_path.as_deref())?;

    let io_threads = config.resolved_io_threads();
    let compute_threads = config.resolved_compute_threads();
    info!(
        io_threads,
        compute_threads,
        db_path = %config.storage.db_path.display(),
        "starting Farlight worker server"
    );

    // Explicitly separate Tokio I/O runtime (2-4 threads) from Rayon compute pool (remaining cores).
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(io_threads)
        .thread_name("farlight-io")
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let storage = LodStorage::open(&config.storage.db_path)?;
        let metrics = Arc::new(WorkerMetrics::new());
        let scheduler = Arc::new(ComputeScheduler::new(compute_threads, Arc::clone(&metrics))?);
        let state = Arc::new(WorkerState::new(config.clone(), storage, scheduler, metrics));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut tasks = Vec::new();

        // Plane A: Unix Domain Socket (Unix only)
        #[cfg(unix)]
        if let Some(uds_path) = config.plane_a.unix_socket.clone() {
            let st = Arc::clone(&state);
            let rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                if let Err(e) = serve_plane_a_unix(uds_path, st, rx).await {
                    error!(error = %e, "Plane A Unix server exited with error");
                }
            }));
        }

        // Plane A: TCP
        if let Some(tcp_bind) = config.plane_a.tcp_bind {
            let st = Arc::clone(&state);
            let rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                if let Err(e) = serve_plane_a_tcp(tcp_bind, st, rx).await {
                    error!(error = %e, "Plane A TCP server exited with error");
                }
            }));
        }

        // Plane B: QUIC (optional; disabled by default in server-only mode)
        if config.plane_b.enabled {
            let st = Arc::clone(&state);
            let rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                if let Err(e) = serve_plane_b_quic(st, rx).await {
                    error!(error = %e, "Plane B QUIC server exited with error");
                }
            }));
        } else {
            info!("Plane B QUIC LOD server disabled (server-only Plane A mode)");
        }

        // Admin Dashboard & Prometheus metrics HTTP server
        if config.metrics.enabled {
            let bind = config.metrics.http_bind;
            let st = Arc::clone(&state);
            let rx = shutdown_rx.clone();
            tasks.push(tokio::spawn(async move {
                if let Err(e) = serve_metrics(bind, st, rx).await {
                    error!(error = %e, "Admin Dashboard / Prometheus HTTP server exited with error");
                }
            }));
        }

        // Wait for Ctrl-C
        tokio::signal::ctrl_c().await?;
        info!("shutdown signal received, draining worker servers");
        let _ = shutdown_tx.send(true);

        for t in tasks {
            let _ = t.await;
        }
        Ok(())
    })
}
