use serde::{Deserialize, Serialize};

/// Normalized 2D point in `[0.0, 1.0]` screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

impl Point2D {
    pub fn new(x: f32, y: f32) -> Self {
        Self {
            x: x.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
        }
    }

    pub fn from_pixels(px: f32, py: f32, width: u32, height: u32) -> Self {
        let w = (width.max(1)) as f32;
        let h = (height.max(1)) as f32;
        Self::new(px / w, py / h)
    }

    pub fn to_pixels(self, width: u32, height: u32) -> (f32, f32) {
        (self.x * width as f32, self.y * height as f32)
    }
}

/// Normalized bounding box `[x1, y1, x2, y2]` in `[0.0, 1.0]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedBBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl NormalizedBBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        let (lx, rx) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
        let (ty, by) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        Self {
            x1: lx.clamp(0.0, 1.0),
            y1: ty.clamp(0.0, 1.0),
            x2: rx.clamp(0.0, 1.0),
            y2: by.clamp(0.0, 1.0),
        }
    }

    pub fn from_pixels(x1: f32, y1: f32, x2: f32, y2: f32, width: u32, height: u32) -> Self {
        let w = (width.max(1)) as f32;
        let h = (height.max(1)) as f32;
        Self::new(x1 / w, y1 / h, x2 / w, y2 / h)
    }

    pub fn to_pixels(self, width: u32, height: u32) -> PixelBBox {
        let w = width as f32;
        let h = height as f32;
        PixelBBox {
            x1: (self.x1 * w).round().clamp(0.0, w) as u32,
            y1: (self.y1 * h).round().clamp(0.0, h) as u32,
            x2: (self.x2 * w).round().clamp(0.0, w) as u32,
            y2: (self.y2 * h).round().clamp(0.0, h) as u32,
        }
    }

    pub fn width(self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn center(self) -> Point2D {
        Point2D::new((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    pub fn contains_point(self, p: Point2D) -> bool {
        p.x >= self.x1 && p.x <= self.x2 && p.y >= self.y1 && p.y <= self.y2
    }

    pub fn area(self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }

    pub fn iou(self, other: Self) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 1e-9 {
            0.0
        } else {
            inter / union
        }
    }

    /// Serialize normalized bbox as `[x1, y1, x2, y2]` in 0..1000 integer grid for compact prompts.
    pub fn to_1000_str(self) -> String {
        format!(
            "[{}, {}, {}, {}]",
            (self.x1 * 1000.0).round() as i32,
            (self.y1 * 1000.0).round() as i32,
            (self.x2 * 1000.0).round() as i32,
            (self.y2 * 1000.0).round() as i32
        )
    }

    /// Serialize normalized bbox as `[x1, y1, x2, y2]` with 3 decimal places.
    pub fn to_float_str(self) -> String {
        format!(
            "[{:.3}, {:.3}, {:.3}, {:.3}]",
            self.x1, self.y1, self.x2, self.y2
        )
    }
}

/// Pixel-space bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelBBox {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
}

/// Cross-platform HiDPI / DPI scaling profile (macOS Retina 2x, Windows 125%–200%).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DpiScale {
    /// Physical pixels per logical point (e.g. 2.0 on macOS Retina, 1.25 / 1.5 / 2.0 on Windows).
    pub scale_factor: f32,
    /// Logical display width in OS points.
    pub logical_width: u32,
    /// Logical display height in OS points.
    pub logical_height: u32,
}

impl DpiScale {
    pub fn new(logical_width: u32, logical_height: u32, scale_factor: f32) -> Self {
        Self {
            scale_factor: scale_factor.max(0.25),
            logical_width: logical_width.max(1),
            logical_height: logical_height.max(1),
        }
    }

    pub fn macos_retina(logical_width: u32, logical_height: u32) -> Self {
        Self::new(logical_width, logical_height, 2.0)
    }

    pub fn windows_dpi(logical_width: u32, logical_height: u32, percent: u32) -> Self {
        Self::new(logical_width, logical_height, percent as f32 / 100.0)
    }

    pub fn physical_width(self) -> u32 {
        (self.logical_width as f32 * self.scale_factor).round() as u32
    }

    pub fn physical_height(self) -> u32 {
        (self.logical_height as f32 * self.scale_factor).round() as u32
    }

    /// Convert a physical screenshot pixel coordinate to normalized `[0, 1]` coordinates.
    pub fn physical_to_normalized(self, px: f32, py: f32) -> Point2D {
        Point2D::from_pixels(px, py, self.physical_width(), self.physical_height())
    }

    /// Convert a normalized `[0, 1]` coordinate to OS logical click coordinates (for macOS CGEvent / Windows SendInput).
    pub fn normalized_to_logical(self, p: Point2D) -> (f32, f32) {
        (
            p.x * self.logical_width as f32,
            p.y * self.logical_height as f32,
        )
    }

    /// Convert OS logical coordinates directly to physical screenshot pixels.
    pub fn logical_to_physical(self, lx: f32, ly: f32) -> (f32, f32) {
        (lx * self.scale_factor, ly * self.scale_factor)
    }

    /// Convert a physical screenshot bbox to normalized `[0, 1]` coordinates.
    pub fn physical_bbox_to_normalized(self, x1: f32, y1: f32, x2: f32, y2: f32) -> NormalizedBBox {
        NormalizedBBox::from_pixels(
            x1,
            y1,
            x2,
            y2,
            self.physical_width(),
            self.physical_height(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_macos_retina_2x_roundtrip() {
        let dpi = DpiScale::macos_retina(1512, 982);
        assert_eq!(dpi.physical_width(), 3024);
        assert_eq!(dpi.physical_height(), 1964);
        let norm = dpi.physical_to_normalized(1512.0, 982.0);
        assert!((norm.x - 0.5).abs() < 1e-6);
        assert!((norm.y - 0.5).abs() < 1e-6);
        let (lx, ly) = dpi.normalized_to_logical(norm);
        assert!((lx - 756.0).abs() < 1e-4);
        assert!((ly - 491.0).abs() < 1e-4);
    }

    #[test]
    fn test_windows_dpi_scales_exact() {
        for pct in [100u32, 125, 150, 175, 200] {
            let dpi = DpiScale::windows_dpi(1920, 1080, pct);
            let (px, py) = dpi.logical_to_physical(480.0, 270.0);
            let norm = dpi.physical_to_normalized(px, py);
            let (lx, ly) = dpi.normalized_to_logical(norm);
            assert!((norm.x - 0.25).abs() < 1e-4, "pct={pct} norm.x={}", norm.x);
            assert!((norm.y - 0.25).abs() < 1e-4, "pct={pct} norm.y={}", norm.y);
            assert!((lx - 480.0).abs() < 1e-3, "pct={pct} lx={lx}");
            assert!((ly - 270.0).abs() < 1e-3, "pct={pct} ly={ly}");
        }
    }

    #[test]
    fn test_bbox_serialization_and_iou() {
        let b = NormalizedBBox::new(0.1, 0.2, 0.5, 0.6);
        assert_eq!(b.to_1000_str(), "[100, 200, 500, 600]");
        assert!(b.contains_point(b.center()));
        assert!((b.iou(b) - 1.0).abs() < 1e-6);
    }
}
