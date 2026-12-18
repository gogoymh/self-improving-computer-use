use std::sync::atomic::{AtomicU64, Ordering};

/// Highest footprint this process has already reported. On Linux, `ru_maxrss`
/// and `VmHWM` trail `VmRSS` by the per-CPU resident-set batch (hundreds of
/// kilobytes in CI), so a later peak read would otherwise sit under a
/// footprint just measured.
static OBSERVED_FOOTPRINT: AtomicU64 = AtomicU64::new(0);

fn observe_footprint(bytes: u64) -> u64 {
    let prev = OBSERVED_FOOTPRINT.fetch_max(bytes, Ordering::Relaxed);
    prev.max(bytes)
}

/// Return peak resident set size (RSS) in bytes for the current process.
pub fn peak_rss_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
                // On macOS, ru_maxrss is in bytes.
                return usage.ru_maxrss as u64;
            }
        }
        0
    }

    #[cfg(target_os = "linux")]
    {
        let (current, hwm) = linux_status_rss();
        // `VmHWM` is the kernel high-water mark of the same snapshot as `VmRSS`.
        // `ru_maxrss` is in kilobytes and can lag that snapshot.
        hwm.max(current).max(linux_ru_maxrss())
    }

    #[cfg(target_os = "windows")]
    {
        windows_rss_bytes().1
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        0
    }
}

/// Peak memory of this process including GPU buffers. On macOS this is the larger of the peak RSS
/// and the lifetime peak of the physical footprint, which also counts Metal buffers in unified
/// memory; elsewhere it is the peak RSS.
pub fn peak_footprint_bytes() -> u64 {
    let os_peak = peak_rss_bytes().max(macos_footprint().map_or(0, |f| f.1));
    observe_footprint(os_peak.max(os_current_footprint()))
}

/// Current physical footprint on macOS (Metal buffers included); current RSS elsewhere.
pub fn current_footprint_bytes() -> u64 {
    let current = os_current_footprint();
    observe_footprint(current);
    current
}

fn os_current_footprint() -> u64 {
    macos_footprint().map_or_else(current_rss_bytes, |f| f.0)
}

/// `(current, lifetime peak)` physical footprint from `proc_pid_rusage(RUSAGE_INFO_V4)`.
fn macos_footprint() -> Option<(u64, u64)> {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        }
        // `rusage_info_v4`: a 16-byte UUID, then u64 fields; `ri_phys_footprint` is field 9 and
        // `ri_lifetime_max_phys_footprint` field 30 counting the UUID as two. The buffer is larger
        // than the struct.
        let mut buf = [0u64; 64];
        // SAFETY: the buffer outlives the call and is larger than `rusage_info_v4`.
        let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 4, buf.as_mut_ptr()) };
        (rc == 0).then(|| (buf[9], buf[30]))
    }
    #[cfg(not(target_os = "macos"))]
    None
}

/// Return current resident set size (RSS) in bytes for the current process.
pub fn current_rss_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        // Use mach_task_basic_info via rusage fallback if unavailable.
        if let Some(rss) = macos_current_rss_bytes() {
            return rss;
        }
        peak_rss_bytes()
    }

    #[cfg(target_os = "linux")]
    {
        let (current, _) = linux_status_rss();
        if current > 0 {
            return current;
        }
        linux_ru_maxrss()
    }

    #[cfg(target_os = "windows")]
    {
        windows_rss_bytes().0
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        0
    }
}

#[cfg(target_os = "linux")]
fn linux_ru_maxrss() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            // On Linux, ru_maxrss is in kilobytes.
            return (usage.ru_maxrss as u64) * 1024;
        }
    }
    0
}

/// `(VmRSS, VmHWM)` in bytes from one `/proc/self/status` read. The kernel fills
/// `VmHWM` with max(stored high-water, current RSS) for that snapshot.
#[cfg(target_os = "linux")]
fn linux_status_rss() -> (u64, u64) {
    let mut current = 0u64;
    let mut peak = 0u64;
    if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                current = linux_kb_field(rest);
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                peak = linux_kb_field(rest);
            }
        }
    }
    (current, peak)
}

#[cfg(target_os = "linux")]
fn linux_kb_field(rest: &str) -> u64 {
    rest.split_whitespace()
        .next()
        .and_then(|text| text.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn macos_current_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [u32; 2],
        system_time: [u32; 2],
        policy: i32,
        suspend_count: i32,
    }
    const MACH_TASK_BASIC_INFO: u32 = 20;
    const MACH_TASK_BASIC_INFO_COUNT: u32 =
        (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;

    extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    unsafe {
        let mut info: MachTaskBasicInfo = std::mem::zeroed();
        let mut count = MACH_TASK_BASIC_INFO_COUNT;
        let kr = task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            &mut info,
            &mut count,
        );
        if kr == 0 {
            Some(info.resident_size)
        } else {
            None
        }
    }
}

#[cfg(target_os = "windows")]
fn windows_rss_bytes() -> (u64, u64) {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    unsafe {
        let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            (
                pmc.working_set_size as u64,
                pmc.peak_working_set_size as u64,
            )
        } else {
            (0, 0)
        }
    }
}

/// Memory of the machine, as the operating system reports it now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SystemMemory {
    /// Physical memory of the machine (or the cgroup limit, when lower).
    pub total_bytes: u64,
    /// What a new allocation can get without swapping: free plus reclaimable cache.
    pub available_bytes: u64,
    /// CPU and GPU share this memory (Apple Silicon), so GPU buffers count against it.
    pub unified: bool,
    /// Free memory of a discrete GPU, when it could be read cheaply (`nvidia-smi`).
    pub gpu_available_bytes: Option<u64>,
    pub gpu_total_bytes: Option<u64>,
}

/// Read total and available system memory through OS APIs. Fields that cannot be read are 0.
pub fn system_memory() -> SystemMemory {
    let (total_bytes, available_bytes) = os_memory();
    SystemMemory {
        total_bytes,
        available_bytes: if total_bytes > 0 {
            available_bytes.min(total_bytes)
        } else {
            available_bytes
        },
        unified: cfg!(all(target_os = "macos", target_arch = "aarch64")),
        gpu_available_bytes: None,
        gpu_total_bytes: None,
    }
}

/// [`system_memory`] plus the memory of the first NVIDIA GPU. Runs `nvidia-smi` once, so call it
/// only when a CUDA device is in use.
pub fn system_memory_with_gpu() -> SystemMemory {
    let mut mem = system_memory();
    if !mem.unified {
        if let Some((total, free)) = nvidia_smi_memory() {
            mem.gpu_total_bytes = Some(total);
            mem.gpu_available_bytes = Some(free);
        }
    }
    mem
}

fn nvidia_smi_memory() -> Option<(u64, u64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut parts = text
        .lines()
        .next()?
        .split(',')
        .map(|p| p.trim().parse::<u64>());
    let (total, free) = (parts.next()?.ok()?, parts.next()?.ok()?);
    Some((total * 1024 * 1024, free * 1024 * 1024))
}

#[cfg(target_os = "macos")]
fn os_memory() -> (u64, u64) {
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }
    const HOST_VM_INFO64: i32 = 4;
    extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(
            host: u32,
            flavor: i32,
            info: *mut VmStatistics64,
            count: *mut u32,
        ) -> i32;
    }

    let mut total: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a u64 and `len` says so.
    let ok = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut total as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    if !ok {
        total = 0;
    }
    let mut stats = VmStatistics64::default();
    let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `stats` has the layout of `vm_statistics64` and `count` is its size in integers.
    let kr = unsafe { host_statistics64(mach_host_self(), HOST_VM_INFO64, &mut stats, &mut count) };
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    let available = if kr == 0 {
        // Free pages (speculative ones included) and inactive pages, which are reclaimed first.
        (stats.free_count as u64 + stats.inactive_count as u64) * page
    } else {
        0
    };
    (total, available)
}

#[cfg(target_os = "linux")]
fn os_memory() -> (u64, u64) {
    let read_kb = |text: &str, key: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(key))?;
        line[key.len()..]
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
            .map(|kb| kb * 1024)
    };
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mut total = read_kb(&text, "MemTotal:").unwrap_or(0);
    let mut available = read_kb(&text, "MemAvailable:")
        .or_else(|| read_kb(&text, "MemFree:"))
        .unwrap_or(0);
    // A container sees the host's memory in /proc/meminfo; its own limit is in the cgroup.
    let read_u64 = |path: &str| -> Option<u64> {
        std::fs::read_to_string(path)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    };
    if let Some(limit) = read_u64("/sys/fs/cgroup/memory.max") {
        let used = read_u64("/sys/fs/cgroup/memory.current").unwrap_or(0);
        total = total.min(limit);
        available = available.min(limit.saturating_sub(used));
    }
    (total, available)
}

#[cfg(target_os = "windows")]
fn os_memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    // SAFETY: the struct has the layout of MEMORYSTATUSEX and `length` is set as required.
    unsafe {
        let mut status: MemoryStatusEx = std::mem::zeroed();
        status.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut status) != 0 {
            (status.total_phys, status.avail_phys)
        } else {
            (0, 0)
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn os_memory() -> (u64, u64) {
    (0, 0)
}

/// Tracks peak RSS observed across an evaluation or tuning session.
#[derive(Debug, Default)]
pub struct MemoryTracker {
    peak_bytes: AtomicU64,
}

impl MemoryTracker {
    pub fn new() -> Self {
        let t = Self {
            peak_bytes: AtomicU64::new(0),
        };
        t.sample();
        t
    }

    pub fn sample(&self) -> u64 {
        let cur = current_rss_bytes().max(peak_rss_bytes());
        self.peak_bytes.fetch_max(cur, Ordering::Relaxed);
        cur
    }

    pub fn peak_bytes(&self) -> u64 {
        self.sample();
        self.peak_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_mb(&self) -> f64 {
        self.peak_bytes() as f64 / (1024.0 * 1024.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_memory_is_read_and_consistent() {
        let mem = system_memory();
        assert!(mem.total_bytes > 256 * 1024 * 1024, "{mem:?}");
        assert!(mem.available_bytes > 0, "{mem:?}");
        assert!(mem.available_bytes <= mem.total_bytes, "{mem:?}");
    }

    #[test]
    fn test_memory_tracking_nonzero() {
        let tracker = MemoryTracker::new();
        assert!(tracker.peak_bytes() > 0);
        assert!(tracker.peak_mb() > 0.1);
    }
}

#[cfg(test)]
mod footprint_tests {
    #[test]
    fn peak_footprint_covers_a_large_allocation() {
        let before = super::peak_footprint_bytes();
        let v = vec![1u8; 64 << 20];
        std::hint::black_box(&v);
        let now = super::current_footprint_bytes();
        let peak = super::peak_footprint_bytes();
        assert!(now >= 64 << 20, "current footprint {now}");
        assert!(
            peak >= now && peak >= before,
            "peak {peak}, now {now}, before {before}"
        );
    }
}
