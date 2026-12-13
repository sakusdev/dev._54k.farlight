use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use parking_lot::Mutex;
use tokio::sync::oneshot;

use crate::metrics::WorkerMetrics;

/// 4-tier compute priority: `Immediate` > `Prefetch` > `LodBuild` > `DeltaRebuild`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(usize)]
pub enum JobPriority {
    Immediate = 0,
    Prefetch = 1,
    LodBuild = 2,
    DeltaRebuild = 3,
}

type BoxedJob = Box<dyn FnOnce() + Send + 'static>;

struct PriorityQueues {
    tiers: [VecDeque<BoxedJob>; 4],
}

impl PriorityQueues {
    fn new() -> Self {
        Self {
            tiers: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
        }
    }

    fn push(&mut self, priority: JobPriority, job: BoxedJob) {
        self.tiers[priority as usize].push_back(job);
    }

    /// Pops from the highest-priority non-empty tier.
    fn pop_highest(&mut self) -> Option<(JobPriority, BoxedJob)> {
        for (idx, q) in self.tiers.iter_mut().enumerate() {
            if let Some(job) = q.pop_front() {
                let prio = match idx {
                    0 => JobPriority::Immediate,
                    1 => JobPriority::Prefetch,
                    2 => JobPriority::LodBuild,
                    _ => JobPriority::DeltaRebuild,
                };
                return Some((prio, job));
            }
        }
        None
    }
}

/// Dedicated Rayon compute pool driven by a strict 4-tier priority queue.
///
/// Each submitted job triggers a lightweight Rayon pump task that always dequeues
/// from the highest-priority non-empty tier (`Immediate` > `Prefetch` > `LodBuild` > `DeltaRebuild`),
/// preventing background LOD builds or delta rebuilds from starving player chunk generation.
pub struct ComputeScheduler {
    pool: rayon::ThreadPool,
    queues: Arc<Mutex<PriorityQueues>>,
    metrics: Arc<WorkerMetrics>,
    num_threads: usize,
}

impl ComputeScheduler {
    pub fn new(num_threads: usize, metrics: Arc<WorkerMetrics>) -> anyhow::Result<Self> {
        let threads = num_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("farlight-compute-{i}"))
            .build()?;

        Ok(Self {
            pool,
            queues: Arc::new(Mutex::new(PriorityQueues::new())),
            metrics,
            num_threads: threads,
        })
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Submits a compute closure at `priority` and returns a Tokio `oneshot::Receiver` for its result.
    pub fn submit<F, R>(&self, priority: JobPriority, task: F) -> oneshot::Receiver<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (tx, rx) = oneshot::channel();
        let boxed: BoxedJob = Box::new(move || {
            let result = task();
            let _ = tx.send(result);
        });
        self.enqueue(priority, boxed);
        rx
    }

    /// Submits a fire-and-forget compute closure at `priority`.
    pub fn submit_detached<F>(&self, priority: JobPriority, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.enqueue(priority, Box::new(task));
    }

    fn enqueue(&self, priority: JobPriority, job: BoxedJob) {
        self.inc_queue_metric(priority, 1);
        {
            let mut q = self.queues.lock();
            q.push(priority, job);
        }

        let queues = Arc::clone(&self.queues);
        let metrics = Arc::clone(&self.metrics);
        self.pool.spawn(move || {
            let popped = {
                let mut q = queues.lock();
                q.pop_highest()
            };
            if let Some((prio, work)) = popped {
                Self::inc_metric_on(&metrics, prio, -1);
                work();
            }
        });
    }

    fn inc_queue_metric(&self, priority: JobPriority, delta: i64) {
        Self::inc_metric_on(&self.metrics, priority, delta);
    }

    fn inc_metric_on(metrics: &WorkerMetrics, priority: JobPriority, delta: i64) {
        match priority {
            JobPriority::Immediate => {
                metrics.queue_depth_immediate.fetch_add(delta, Ordering::Relaxed);
            }
            JobPriority::Prefetch => {
                metrics.queue_depth_prefetch.fetch_add(delta, Ordering::Relaxed);
            }
            JobPriority::LodBuild => {
                metrics.queue_depth_lod_build.fetch_add(delta, Ordering::Relaxed);
            }
            JobPriority::DeltaRebuild => {
                metrics
                    .queue_depth_delta_rebuild
                    .fetch_add(delta, Ordering::Relaxed);
            }
        }
    }
}
