use std::sync::atomic::{AtomicU64, Ordering};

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
        unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
                // On Linux, ru_maxrss is in kilobytes.
                return (usage.ru_maxrss as u64) * 1024;
            }
        }
        0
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
        if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
        peak_rss_bytes()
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

/// Tracks peak RSS observed across an evaluation or WSP session.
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
    fn test_memory_tracking_nonzero() {
        let tracker = MemoryTracker::new();
        assert!(tracker.peak_bytes() > 0);
        assert!(tracker.peak_mb() > 0.1);
    }
}
