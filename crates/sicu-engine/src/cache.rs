//! Small bounded caches that make repeated questions about one screen cheap.

use crate::model::PrefixState;
use candle_core::Tensor;
use image::DynamicImage;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

pub type Key = [u8; 32];

const VISION_ENTRIES: usize = 16;
const PREFIX_ENTRIES: usize = 8;

/// Least-recently-used map for a handful of entries.
struct Lru<V> {
    capacity: usize,
    entries: VecDeque<(Key, V)>,
}

impl<V: Clone> Lru<V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity + 1),
        }
    }

    fn get(&mut self, key: &Key) -> Option<V> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(i)?;
        let value = entry.1.clone();
        self.entries.push_front(entry);
        Some(value)
    }

    fn put(&mut self, key: Key, value: V) {
        self.entries.retain(|(k, _)| k != &key);
        self.entries.push_front((key, value));
        self.entries.truncate(self.capacity);
    }
}

/// Features of one image, `[tokens, hidden]`, with the merged patch grid.
#[derive(Debug, Clone)]
pub struct VisionFeatures {
    pub key: Key,
    pub features: Tensor,
    pub merged_grid: (usize, usize),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct CacheStats {
    pub vision_hits: u64,
    pub vision_misses: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
}

struct Inner {
    vision: Lru<VisionFeatures>,
    prefix: Lru<Arc<PrefixState>>,
    stats: CacheStats,
}

/// Caches of one engine. Entries never outlive the engine, so they cannot mix checkpoints.
pub struct ScreenCache(Mutex<Inner>);

impl Default for ScreenCache {
    fn default() -> Self {
        Self(Mutex::new(Inner {
            vision: Lru::new(VISION_ENTRIES),
            prefix: Lru::new(PREFIX_ENTRIES),
            stats: CacheStats::default(),
        }))
    }
}

impl ScreenCache {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn vision(&self, key: &Key) -> Option<VisionFeatures> {
        let mut inner = self.lock();
        let hit = inner.vision.get(key);
        match hit {
            Some(_) => inner.stats.vision_hits += 1,
            None => inner.stats.vision_misses += 1,
        }
        hit
    }

    pub fn put_vision(&self, value: VisionFeatures) {
        self.lock().vision.put(value.key, value);
    }

    pub fn prefix(&self, key: &Key) -> Option<Arc<PrefixState>> {
        let mut inner = self.lock();
        let hit = inner.prefix.get(key);
        match hit {
            Some(_) => inner.stats.prefix_hits += 1,
            None => inner.stats.prefix_misses += 1,
        }
        hit
    }

    pub fn put_prefix(&self, key: Key, value: Arc<PrefixState>) {
        self.lock().prefix.put(key, value);
    }

    pub fn stats(&self) -> CacheStats {
        self.lock().stats
    }

    /// Drop all entries; the counters keep running.
    pub fn clear(&self) {
        let mut inner = self.lock();
        inner.vision.entries.clear();
        inner.prefix.entries.clear();
    }
}

/// Key of an image under a resolution limit: its exact pixels, layout and size.
pub fn image_key(image: &DynamicImage, max_pixels: usize) -> Key {
    let mut h = Sha256::new();
    h.update(format!(
        "{}x{} {:?} max={max_pixels}\n",
        image.width(),
        image.height(),
        image.color()
    ));
    h.update(image.as_bytes());
    h.finalize().into()
}

/// Key of a prompt prefix: its image, if any, and its tokens after image expansion.
pub fn prefix_key(image: Option<&Key>, ids: &[u32]) -> Key {
    let mut h = Sha256::new();
    h.update([image.is_some() as u8]);
    if let Some(key) = image {
        h.update(key);
    }
    for id in ids {
        h.update(id.to_le_bytes());
    }
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_is_bounded_and_evicts_the_least_recently_used() {
        let mut lru = Lru::new(2);
        lru.put([1; 32], 1);
        lru.put([2; 32], 2);
        assert_eq!(lru.get(&[1; 32]), Some(1));
        lru.put([3; 32], 3);
        assert_eq!(lru.get(&[2; 32]), None);
        assert_eq!(lru.get(&[1; 32]), Some(1));
        assert_eq!(lru.entries.len(), 2);
    }

    #[test]
    fn image_key_depends_on_pixels_size_and_limit() {
        let a = DynamicImage::new_rgb8(4, 2);
        let b = DynamicImage::new_rgb8(2, 4);
        let mut c = image::RgbImage::new(4, 2);
        c.put_pixel(3, 1, image::Rgb([0, 0, 1]));
        assert_eq!(image_key(&a, 10), image_key(&a.clone(), 10));
        assert_ne!(image_key(&a, 10), image_key(&a, 11));
        assert_ne!(image_key(&a, 10), image_key(&b, 10));
        assert_ne!(image_key(&a, 10), image_key(&c.into(), 10));
    }

    #[test]
    fn full_screen_survives_eight_shortlist_crops() {
        let cache = ScreenCache::default();
        let feat = |id: u8| VisionFeatures {
            key: [id; 32],
            features: Tensor::zeros((1, 4), candle_core::DType::F32, &candle_core::Device::Cpu)
                .unwrap(),
            merged_grid: (1, 1),
        };
        // Stage 1 encodes the full screen once, then Shortlist zoom-verifies up to 8 crops.
        cache.put_vision(feat(0));
        for crop in 1..=8 {
            cache.put_vision(feat(crop));
        }
        // Immediately afterwards, visual risk checking reuses the original full screen.
        assert!(cache.vision(&[0; 32]).is_some());
        assert_eq!(cache.stats().vision_hits, 1);
        assert_eq!(cache.stats().vision_misses, 0);
        for extra in 9..=24 {
            cache.put_vision(feat(extra));
        }
        assert!(cache.vision(&[1; 32]).is_none());
    }
}
