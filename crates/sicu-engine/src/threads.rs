//! Upper limit for CPU threads.

use anyhow::{Context, Result};

/// Cap the CPU threads of the scan and of candle's matrix kernels.
///
/// Both size their pools once, so this has to run at the start of the process, before a model is
/// loaded and before other threads exist.
pub fn set_thread_cap(threads: usize) -> Result<()> {
    anyhow::ensure!(threads >= 1, "the thread cap must be at least 1");
    // candle sizes its own pools from this variable.
    std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .context("the thread pool is already running; set the cap before loading a model")
}

/// Threads the scan runs on.
pub fn current() -> usize {
    rayon::current_num_threads()
}
