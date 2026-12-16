#!/usr/bin/env python3
"""Render the original 8-bit README banner (assets/banner.gif) for wsp-cu-dm.

Visual story (120 frames, 50 ms/frame, 6.0 s seamless loop):
  Precision Cyber-Lab / Retro Hardware Console showcasing Weight-Space
  Programming for Computer-Use Decision Models:
  - Top header: crisp beveled 8-bit "WSP-CU-DM" title in a metallic cyan-to-gold
    gradient with a diagonal specular light-sweep and flanking console LEDs.
  - Left panel: 8-bit Desktop OS window with 4 clickable UI widgets.
    * Phase 1 (f=0..35): Electric cyan Set-of-Marks scanline sweeps down the
      window, illuminating candidate bounding boxes while a failure-probe trace
      pulses amber/crimson on an ambiguous distractor card.
    * Phase 2 (f=30..75): Glowing probe packets stream across the center PCB
      data bus into the right-hand 2B weight matrix.
    * Phase 3 (f=72..108): Upgraded emerald-gold 1-pass decision pulses return
      to the desktop window; a 2-stage ZoomVerify sniper reticle snaps and
      contracts tightly onto the target CTA button, an 8-bit pixel cursor glides
      in and clicks it, triggering an emerald-gold ripple and pixel sparks.
    * Phase 4 (f=108..120): Clean scan-reset back into the next cycle.
  - Center bridge: bi-directional PCB trace lanes + live mini oscilloscope and
    confidence meter bar.
  - Right panel: beveled 8-bit 10x5 safetensors weight-matrix slab with memory
    pins. A magenta-white-gold WSP laser scalpel sweeps across the slab, zapping
    only the sparse top-k failing crimson channels with pixel welding sparks and
    transforming them into emerald/cyan/gold, followed by a verification wave.
  - Bottom HUD strip: centered pixel telemetry ("2B WSP SCALPEL | 1-PASS UI")
    flanked symmetrically by retro hardware LED equalizer bars and corner
    brackets.

Deterministic: the same Pillow version always writes the exact same bytes.

Usage: python3 scripts/generate_banner.py [--out assets/banner.gif]
"""
import argparse
import math
import os
import sys

from PIL import Image

W, H, SCALE = 240, 80, 4
FRAMES, FRAME_MS = 120, 50
TAU = 2.0 * math.pi

# ---------- 46-color precision cyber-lab palette (+ 72% CRT scanline twins) ----------

PALETTE = [
    # Obsidian-navy lab backdrop & grid (7)
    (7, 10, 18),      # BG0
    (9, 13, 23),      # BG1
    (11, 16, 28),     # BG2
    (12, 18, 32),     # BG3
    (17, 25, 43),     # GRID0
    (25, 38, 66),     # GRID1
    (16, 46, 62),     # OSC_DIM
    # Titanium / steel / white chrome ramp (8)
    (3, 5, 10),       # BLACK
    (28, 35, 50),     # STEEL0
    (48, 58, 78),     # STEEL1
    (74, 88, 114),    # STEEL2
    (112, 128, 156),  # STEEL3
    (158, 174, 198),  # TITAN0
    (204, 218, 236),  # TITAN1
    (246, 250, 255),  # WHITE
    # Electric cyan / ice blue ramp (8)
    (10, 48, 68),     # CYAN0
    (16, 86, 116),    # CYAN1
    (22, 132, 168),   # CYAN2
    (34, 182, 218),   # CYAN3
    (68, 226, 246),   # CYAN4
    (152, 246, 255),  # CYAN5
    (42, 104, 184),   # ICE0
    (96, 168, 248),   # ICE1
    # Surgical amber / gold ramp (8)
    (66, 38, 10),     # GOLD0
    (118, 68, 14),    # GOLD1
    (176, 106, 20),   # GOLD2
    (226, 152, 28),   # GOLD3
    (250, 198, 52),   # GOLD4
    (255, 236, 138),  # GOLD5
    (244, 118, 34),   # AMBER_HOT
    (94, 58, 24),     # BRONZE
    # Neon emerald / mint ramp (7)
    (10, 52, 38),     # EMER0
    (16, 94, 66),     # EMER1
    (24, 148, 98),    # EMER2
    (40, 202, 134),   # EMER3
    (86, 238, 172),   # EMER4
    (176, 255, 218),  # MINT
    (32, 178, 152),   # TEAL_GLOW
    # Crimson / coral-magenta ramp (8)
    (62, 14, 28),     # CRIM0
    (116, 22, 46),    # CRIM1
    (176, 34, 64),    # CRIM2
    (228, 56, 86),    # CRIM3
    (252, 106, 126),  # CORAL
    (146, 32, 108),   # MAG0
    (224, 58, 166),   # MAG1
    (255, 148, 224),  # MAG2
]

(
    BG0, BG1, BG2, BG3, GRID0, GRID1, OSC_DIM,
    BLACK, STEEL0, STEEL1, STEEL2, STEEL3, TITAN0, TITAN1, WHITE,
    CYAN0, CYAN1, CYAN2, CYAN3, CYAN4, CYAN5, ICE0, ICE1,
    GOLD0, GOLD1, GOLD2, GOLD3, GOLD4, GOLD5, AMBER_HOT, BRONZE,
    EMER0, EMER1, EMER2, EMER3, EMER4, MINT, TEAL_GLOW,
    CRIM0, CRIM1, CRIM2, CRIM3, CORAL, MAG0, MAG1, MAG2,
) = range(len(PALETTE))

N_COLORS = len(PALETTE)
FULL_PALETTE = PALETTE + [tuple(int(c * 0.72) for c in rgb) for rgb in PALETTE]
SCANLINE = bytes(i + N_COLORS if i < N_COLORS else i for i in range(256))

# ---------- 5x7 crisp bitmap font ----------

FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
    " ": ["00000"] * 7,
}


class Canvas:
    def __init__(self):
        self.px = bytearray([BG0]) * (W * H)

    def set(self, x, y, c):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < W and 0 <= y < H:
            self.px[y * W + x] = c

    def get(self, x, y):
        x, y = int(round(x)), int(round(y))
        return self.px[y * W + x] if 0 <= x < W and 0 <= y < H else BG0

    def rect(self, x, y, w, h, c):
        x, y = int(round(x)), int(round(y))
        for j in range(h):
            yy = y + j
            if 0 <= yy < H:
                for i in range(w):
                    xx = x + i
                    if 0 <= xx < W:
                        self.px[yy * W + xx] = c

    def hline(self, x0, x1, y, c):
        if x0 > x1:
            x0, x1 = x1, x0
        for x in range(int(round(x0)), int(round(x1)) + 1):
            self.set(x, y, c)

    def vline(self, x, y0, y1, c):
        if y0 > y1:
            y0, y1 = y1, y0
        for y in range(int(round(y0)), int(round(y1)) + 1):
            self.set(x, y, c)

    def frame(self, x, y, w, h, c):
        self.hline(x, x + w - 1, y, c)
        self.hline(x, x + w - 1, y + h - 1, c)
        self.vline(x, y, y + h - 1, c)
        self.vline(x + w - 1, y, y + h - 1, c)

    def bevel_frame(self, x, y, w, h, hi, mid, lo):
        self.frame(x, y, w, h, mid)
        self.hline(x, x + w - 2, y, hi)
        self.vline(x, y, y + h - 2, hi)
        self.hline(x + 1, x + w - 1, y + h - 1, lo)
        self.vline(x + w - 1, y + 1, y + h - 1, lo)

    def corners(self, x, y, w, h, arm, c):
        """Draw corner reticle brackets around a box."""
        x1, y1 = x + w - 1, y + h - 1
        for k in range(arm):
            self.set(x + k, y, c)
            self.set(x, y + k, c)
            self.set(x1 - k, y, c)
            self.set(x1, y + k, c)
            self.set(x + k, y1, c)
            self.set(x, y1 - k, c)
            self.set(x1 - k, y1, c)
            self.set(x1, y1 - k, c)

    def ring(self, cx, cy, r, c, step=12):
        for a in range(0, 360, step):
            self.set(cx + math.cos(math.radians(a)) * r,
                     cy + math.sin(math.radians(a)) * r, c)

    def glyph(self, ch, x, y, c, scale=1):
        for gy, row in enumerate(FONT[ch]):
            for gx, bit in enumerate(row):
                if bit == "1":
                    col = c(gx, gy) if callable(c) else c
                    self.rect(x + gx * scale, y + gy * scale, scale, scale, col)

    def spark(self, x, y, size, core, outer):
        self.set(x, y, core)
        for d in range(1, size + 1):
            col = outer if d == size else core
            for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                self.set(x + dx, y + dy, col)

    def image(self):
        rows = []
        for y in range(H):
            row = bytes(b for b in self.px[y * W:(y + 1) * W] for _ in range(SCALE))
            rows.extend([row] * (SCALE - 1))
            rows.append(row.translate(SCANLINE))
        img = Image.frombytes("P", (W * SCALE, H * SCALE), b"".join(rows))
        img.putpalette([v for rgb in FULL_PALETTE for v in rgb])
        return img


def hash01(*vals):
    h = 2166136261
    for v in vals:
        h = ((h ^ (int(v) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h / 0xFFFFFFFF


def wave(f, cycles=1, phase=0.0):
    """Exact periodic sine over FRAMES."""
    return math.sin(TAU * (cycles * f / FRAMES + phase))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


# ---------- Scene geometry constants ----------

# Left panel: Retro 8-bit Desktop OS monitor/window
WIN_X, WIN_Y, WIN_W, WIN_H = 8, 20, 96, 48
# 4 distinct miniature clickable UI widgets inside main canvas (x=30..101, y=28..65)
WIDGET_SEARCH = (33, 30, 65, 6)    # search input bar
WIDGET_CARD_A = (33, 39, 30, 13)   # left analytics card
WIDGET_CARD_B = (66, 39, 32, 13)   # ambiguous distractor card (failure probe!)
WIDGET_CANCEL = (33, 55, 20, 8)    # secondary button
WIDGET_TARGET = (56, 55, 42, 8)    # primary target CTA button (ZoomVerify lock!)

# Right panel: 2B Weight-Space Tensor Matrix Slab
MAT_X, MAT_Y, MAT_W, MAT_H = 136, 20, 96, 48
GRID_COLS, GRID_ROWS = 10, 5
CELL_W, CELL_H, CELL_GAP = 7, 5, 1
CELL_X0 = MAT_X + 8   # 144 .. 144 + 10*8 - 1 = 223
CELL_Y0 = MAT_Y + 9   # 29 .. 29 + 5*6 - 1 = 58

# Sparse top-k failing weight channels (col, row) targeted by WSP scalpel
SPARSE_TARGETS = [
    (1, 0), (1, 3),
    (2, 2),
    (3, 1), (3, 4),
    (4, 2),
    (5, 0), (5, 3),
    (6, 1),
    (7, 2), (7, 4),
    (8, 1),
]
SPARSE_SET = set(SPARSE_TARGETS)

# Phase timeline (periodic across 120 frames)
SCAN_START, SCAN_END = 0, 34
SCALPEL_START, SCALPEL_END = 32, 74
VERIFY_START, VERIFY_END = 72, 108
RESET_START = 108

TITLE = "WSP-CU-DM"


# ---------- 1. Precision Cyber-Lab Background ----------

def draw_lab_backdrop(cv, f):
    # Subtle vertical obsidian-navy depth bands with gentle lab power hum
    for y in range(H):
        if y < 18:
            c = BG0
        elif y < 38:
            c = BG1
        elif y < 58:
            c = BG2
        else:
            c = BG3
        cv.rect(0, y, W, 1, c)

    # Scrolling technical circuit grid across the lab (period 10 px, 1 px/frame)
    ox = f % 10
    oy = (f // 2) % 6
    for y in range(18, 70, 6):
        yy = y + oy
        if 18 <= yy < 70:
            for x in range(0, W, 2):
                if (x + ox) % 10 == 0:
                    cv.set(x, yy, GRID1)
                else:
                    cv.set(x, yy, GRID0)
    # Subtle vertical bus trace ticks drifting smoothly
    for x in range((10 - ox) % 10, W, 10):
        for y in range(19, 70, 4):
            cv.set(x, y, GRID0)

    # Scrolling perspective floor grid along lower console deck (y=46..70)
    for k in range(6):
        phase = ((k / 6.0) + (f / 30.0)) % 1.0
        yy = int(46 + (phase * phase) * 24)
        if 46 <= yy < 70:
            col = GRID1 if phase > 0.5 else GRID0
            for x in range(0, W):
                if (x + f) % 3 != 0:
                    cv.set(x, yy, col)

    # Live dual oscilloscope waveform traces across the lab background (2px glow)
    for x in range(W):
        y_a = 33 + round(7.5 * math.sin(TAU * (x / 48.0 + f / 24.0))
                         + 3.0 * math.sin(TAU * (x / 20.0 - f / 15.0)))
        y_b = 53 + round(5.5 * math.sin(TAU * (x / 40.0 - f / 30.0))
                         + 2.5 * math.cos(TAU * (x / 16.0 + f / 20.0)))
        cv.set(x, y_a, OSC_DIM)
        cv.set(x, y_a + 1, GRID1)
        cv.set(x, y_b, CYAN0)
        cv.set(x, y_b - 1, GRID0)

    # Header & footer separator instrument rails with traveling telemetry pulses
    cv.hline(4, W - 5, 17, GRID1)
    cv.hline(4, W - 5, 70, GRID1)
    for k in range(3):
        px_l = 4 + (f * 3 + k * 40) % 116
        px_r = W - 5 - (f * 3 + k * 40) % 116
        cv.hline(px_l, min(px_l + 4, 119), 17, CYAN2 if k == 0 else CYAN1)
        cv.hline(max(px_r - 4, 120), px_r, 17, GOLD2 if k == 0 else GOLD1)
        cv.hline(px_l, min(px_l + 3, 119), 70, CYAN1)
        cv.hline(max(px_r - 3, 120), px_r, 70, EMER1)


# ---------- 2. Clean, Authoritative 8-Bit Title (rows 2..16) ----------

def draw_title(cv, f):
    scale = 2
    title_w = (len(TITLE) * 6 - 1) * scale  # 106 px
    x0 = (W - title_w) // 2                 # 67
    y0 = 2

    # Diagonal specular light-sweep passes cleanly 3x per 120-frame loop
    sweep = ((f * 5) % 200) - 35  # spans smoothly across the title

    # Row gradient: metallic ice-cyan top -> titanium center -> surgical gold bottom
    row_ramp = (CYAN5, CYAN4, TITAN1, TITAN0, GOLD4, GOLD3, GOLD2)

    for i, ch in enumerate(TITLE):
        cx = x0 + i * 6 * scale
        # Crisp 2px dark recess shadow + 1px steel bevel
        cv.glyph(ch, cx + 2, y0 + 2, BLACK, scale)
        cv.glyph(ch, cx + 1, y0 + 1, STEEL0, scale)

        def color_fn(gx, gy, cx=cx):
            px_x = cx + gx * scale
            diag = (px_x - x0) + gy * 4 - sweep
            if -5 <= diag <= 3:
                return WHITE
            if -10 <= diag < -5 or 3 < diag <= 8:
                return GOLD5 if gy >= 4 else CYAN5
            if ch == "-":
                return GOLD4 if (f // 6) % 2 == 0 else CYAN4
            return row_ramp[gy]

        cv.glyph(ch, cx, y0, color_fn, scale)

    # Flanking symmetric hardware console accent rails & blinking micro-LEDs
    # Left side: x=8..58, Right side: x=181..231
    for side in (-1, 1):
        if side == -1:
            ax0, ax1 = 8, 56
            led_base = 10
        else:
            ax0, ax1 = 183, 231
            led_base = 205
        # Crisp steel double hairline
        cv.hline(ax0, ax1, 8, STEEL1)
        cv.hline(ax0 + (6 if side == -1 else 0), ax1 - (0 if side == -1 else 6), 11, GRID1)
        # End-tick bracket toward title
        tx = ax1 + 2 if side == -1 else ax0 - 2
        cv.vline(tx, 6, 12, STEEL3)
        cv.set(tx, 8, CYAN4 if side == -1 else GOLD4)
        # 5 animated hardware status LEDs
        active = (f // 4) % 5
        for k in range(5):
            lx = led_base + k * 5
            idx = k if side == -1 else (4 - k)
            if idx == active:
                c = CYAN5 if side == -1 else GOLD5
            elif idx == (active - 1) % 5:
                c = CYAN3 if side == -1 else GOLD3
            else:
                c = STEEL1
            cv.rect(lx, 5, 3, 2, c)
            # Lower secondary telemetry pip
            c2 = EMER3 if (k + f // 8) % 4 == 0 else STEEL0
            cv.rect(lx, 12, 2, 1, c2)


# ---------- 3. Left Panel: 8-Bit Desktop OS + Set-of-Marks + ZoomVerify ----------

def draw_pixel_cursor(cv, x, y, clicking=False):
    """Crisp classic 8-bit arrow cursor with dark outline."""
    shape = [
        "100000",
        "110000",
        "121000",
        "122100",
        "122210",
        "122221",
        "122111",
        "121210",
        "110010",
    ]
    fill = GOLD5 if clicking else WHITE
    for dy, row in enumerate(shape):
        for dx, ch in enumerate(row):
            if ch == "1":
                cv.set(x + dx, y + dy, BLACK)
            elif ch == "2":
                cv.set(x + dx, y + dy, fill)


def draw_desktop_panel(cv, f):
    x, y, w, h = WIN_X, WIN_Y, WIN_W, WIN_H

    # Outer drop shadow & beveled monitor/window frame
    cv.rect(x + 2, y + 2, w, h, BLACK)
    cv.rect(x, y, w, h, BG0)
    cv.bevel_frame(x, y, w, h, TITAN0, STEEL2, STEEL0)

    # Window titlebar (y+1 .. y+6)
    cv.rect(x + 1, y + 1, w - 2, 6, STEEL1)
    cv.hline(x + 1, x + w - 2, y + 7, STEEL0)
    # 3 traffic-light window controls (2x2 crisp dots)
    cv.rect(x + 4, y + 3, 2, 2, CRIM3)
    cv.rect(x + 8, y + 3, 2, 2, GOLD4)
    cv.rect(x + 12, y + 3, 2, 2, EMER3)
    # Miniature titlebar header pill
    cv.rect(x + 22, y + 3, 34, 2, STEEL2)
    cv.rect(x + 23, y + 3, 14, 1, TITAN0)
    # Live status LED at top-right of window chrome
    if f < SCAN_END:
        led_col = CYAN4 if (f // 3) % 2 == 0 else CYAN2
    elif f < VERIFY_START:
        led_col = AMBER_HOT if (f // 3) % 2 == 0 else CRIM3
    elif f < RESET_START:
        led_col = EMER4 if (f // 3) % 2 == 0 else GOLD4
    else:
        led_col = STEEL3
    cv.rect(x + w - 8, y + 3, 4, 2, led_col)

    # Left sidebar panel (x+2 .. x+20, y+8 .. y+h-2)
    cv.rect(x + 2, y + 8, 19, h - 10, BG2)
    cv.vline(x + 21, y + 8, y + h - 2, STEEL0)
    for idx in range(5):
        sy = y + 11 + idx * 7
        is_active = (idx == 2) or (idx == (f // 15) % 5 and f < SCAN_END)
        cv.rect(x + 4, sy, 2, 3, CYAN4 if is_active else STEEL2)
        cv.rect(x + 8, sy + 1, 10, 1, TITAN0 if is_active else STEEL1)
        if idx < 4:
            cv.rect(x + 8, sy + 3, 7, 1, STEEL0)

    # Main app canvas interior with subtle live telemetry scan texture
    cv.rect(x + 22, y + 8, w - 24, h - 10, BG1)
    # Subtle drifting horizontal scan-row shimmer inside desktop viewport
    shimmer_y = y + 8 + ((f * 2) % (h - 10))
    cv.hline(x + 22, x + w - 3, shimmer_y, BG2)
    if shimmer_y + 1 < y + h - 2:
        cv.hline(x + 22, x + w - 3, shimmer_y + 1, GRID0)

    # --- Widget 1: Search bar ---
    sx, sy, sw, sh = WIDGET_SEARCH
    cv.rect(sx, sy, sw, sh, BG0)
    cv.frame(sx, sy, sw, sh, STEEL2)
    # Tiny magnifying glass icon
    cv.frame(sx + 2, sy + 1, 3, 3, CYAN3)
    cv.set(sx + 5, sy + 4, CYAN3)
    # Placeholder text & blinking input caret
    cv.rect(sx + 8, sy + 2, 22, 1, STEEL3)
    if (f // 4) % 2 == 0:
        cv.vline(sx + 32, sy + 1, sy + 4, CYAN4)

    # --- Widget 2: Card A (live mini telemetry bar chart card) ---
    ax, ay, aw, ah = WIDGET_CARD_A
    cv.rect(ax, ay, aw, ah, STEEL0)
    cv.bevel_frame(ax, ay, aw, ah, STEEL2, STEEL1, BLACK)
    for b in range(5):
        bh = 2 + int(round(5.5 * (0.5 + 0.5 * wave(f, 3, b * 0.2))))
        cv.rect(ax + 3 + b * 4, ay + ah - 2 - bh, 2, bh, CYAN3 if b % 2 == 0 else ICE1)
    cv.rect(ax + 3, ay + 2, 14, 1, TITAN0)

    # --- Widget 3: Card B (ambiguous distractor card -> failure probe pulses here) ---
    bx, by, bw, bh = WIDGET_CARD_B
    probe_pulse = (16 <= f < 56) and ((f // 3) % 2 == 0)
    cv.rect(bx, by, bw, bh, CRIM0 if probe_pulse else STEEL0)
    cv.bevel_frame(bx, by, bw, bh, CORAL if probe_pulse else STEEL2,
                   CRIM3 if probe_pulse else STEEL1, BLACK)
    cv.rect(bx + 3, by + 3, 6, 6, AMBER_HOT if probe_pulse else BRONZE)
    cv.rect(bx + 4, by + 4, 4, 4, GOLD4 if probe_pulse else GOLD2)
    cv.rect(bx + 12, by + 3, 15, 1, TITAN0)
    cv.rect(bx + 12, by + 6, 11, 1, STEEL3)
    cv.rect(bx + 12, by + 9, 14, 1, STEEL2)

    # --- Widget 4a: Secondary Cancel Pill ---
    cx, cy, cw, ch = WIDGET_CANCEL
    cv.rect(cx, cy, cw, ch, STEEL0)
    cv.frame(cx, cy, cw, ch, STEEL2)
    cv.rect(cx + 4, cy + 3, 12, 2, STEEL3)

    # --- Widget 4b: Prominent Target CTA Button ---
    tx, ty, tw, th = WIDGET_TARGET
    clicked = 91 <= f <= 96
    locked = 91 <= f < RESET_START
    btn_dy = 1 if clicked else 0
    if clicked:
        btn_fill, btn_hi, btn_lo = WHITE, MINT, EMER2
    elif locked:
        btn_fill = EMER3 if (f // 3) % 2 == 0 else EMER2
        btn_hi, btn_lo = MINT, EMER0
    else:
        btn_fill, btn_hi, btn_lo = ICE0, ICE1, CYAN0
    cv.rect(tx + 1, ty + 1, tw, th, BLACK)
    cv.rect(tx, ty + btn_dy, tw, th, btn_fill)
    cv.bevel_frame(tx, ty + btn_dy, tw, th, btn_hi, btn_fill, btn_lo)
    # Crisp button inner glyph stripes ("RUN / CLICK")
    lbl_col = BLACK if clicked else WHITE if locked else TITAN1
    cv.rect(tx + 6, ty + 3 + btn_dy, 6, 2, lbl_col)
    cv.rect(tx + 14, ty + 3 + btn_dy, 12, 2, lbl_col)
    cv.rect(tx + 28, ty + 3 + btn_dy, 8, 2, GOLD5 if locked else CYAN5)

    # --- Phase 1: Set-of-Marks Cyan Scanline & Candidate Bounding Boxes (f=0..72) ---
    scan_y = None
    if SCAN_START <= f < SCAN_END:
        t_scan = f / float(SCAN_END - SCAN_START)
        scan_y = int(round(lerp(y + 8, y + h - 3, t_scan)))
        # Glow trail above scanline
        for dy, col in ((-3, CYAN0), (-2, CYAN1), (-1, CYAN3), (0, CYAN5)):
            yy = scan_y + dy
            if y + 8 <= yy <= y + h - 2:
                cv.hline(x + 22, x + w - 3, yy, col)

    # Candidate Set-of-Marks boxes illuminate once scanline passes them
    widgets = [
        (WIDGET_SEARCH, CYAN3, 1),
        (WIDGET_CARD_A, CYAN4, 2),
        (WIDGET_CARD_B, AMBER_HOT if f >= 18 else CYAN4, 3),
        (WIDGET_TARGET, GOLD4 if f >= 24 else CYAN4, 4),
    ]
    if f < RESET_START:
        for (wx, wy, ww, wh), col, tag_id in widgets:
            revealed = (f >= SCAN_END) or (scan_y is not None and scan_y >= wy + 2)
            if not revealed:
                continue
            # Dim non-target boxes once ZoomVerify locks on in Phase 3
            if f >= 82 and tag_id != 4:
                box_col = CYAN1
                badge_col = STEEL2
            elif tag_id == 3 and 18 <= f < 66:
                box_col = CRIM3 if (f // 2) % 2 == 0 else AMBER_HOT
                badge_col = CRIM3
            else:
                box_col = col
                badge_col = GOLD4 if tag_id == 4 else CYAN4
            cv.corners(wx - 1, wy - 1, ww + 2, wh + 2, 3, box_col)
            # Tiny Set-of-Marks numeric tag badge in top-left corner
            cv.rect(wx - 1, wy - 3, 4, 3, badge_col)
            cv.set(wx, wy - 2, BLACK)

    # --- Phase 3: 2-Stage ZoomVerify Sniper Reticle + Cursor Click + Ripple (f=72..108) ---
    if VERIFY_START <= f < RESET_START:
        if f < 82:
            # Stage 1: Wide loupe box snaps around lower-right region
            t1 = smoothstep((f - VERIFY_START) / 10.0)
            rx = int(round(lerp(32, 46, t1)))
            ry = int(round(lerp(34, 47, t1)))
            rw = int(round(lerp(68, 54, t1)))
            rh = int(round(lerp(32, 20, t1)))
            rcol = GOLD4 if (f // 2) % 2 == 0 else GOLD3
            cv.corners(rx, ry, rw, rh, 5, rcol)
            # Subtle dashed loupe crosshairs
            mx, my = rx + rw // 2, ry + rh // 2
            for dx in (-6, -4, 4, 6):
                cv.set(mx + dx, my, GOLD3)
            for dy in (-4, 4):
                cv.set(mx, my + dy, GOLD3)
        else:
            # Stage 2: Reticle contracts tightly onto Target CTA Button
            t2 = smoothstep((f - 82) / 8.0)
            rx = int(round(lerp(46, tx - 2, t2)))
            ry = int(round(lerp(47, ty - 2, t2)))
            rw = int(round(lerp(54, tw + 4, t2)))
            rh = int(round(lerp(20, th + 4, t2)))
            locked_flash = (f >= 91) and ((f // 2) % 2 == 0)
            rcol = WHITE if locked_flash else GOLD5 if f >= 90 else GOLD4
            cv.corners(rx, ry, rw, rh, 4, rcol)
            # Precision sniper ticks on the 4 midpoints
            mx, my = rx + rw // 2, ry + rh // 2
            tick_c = EMER4 if f >= 91 else GOLD5
            cv.hline(rx - 3, rx - 1, my, tick_c)
            cv.hline(rx + rw, rx + rw + 2, my, tick_c)
            cv.vline(mx, ry - 3, ry - 1, tick_c)
            cv.vline(mx, ry + rh, ry + rh + 2, tick_c)

        # Click ripple & celebratory pixel sparks at f=91..107
        if f >= 91:
            age = f - 91
            cx_btn, cy_btn = tx + tw // 2, ty + th // 2
            # Expanding emerald-gold click ripple rings
            if age < 14:
                r1 = 4 + age * 1.8
                cv.ring(cx_btn, cy_btn, r1, EMER4 if age < 6 else EMER2, step=15)
            if 2 <= age < 15:
                r2 = 2 + (age - 2) * 1.4
                cv.ring(cx_btn, cy_btn, r2, GOLD5 if age < 8 else GOLD3, step=20)
            # Crisp celebratory sparks
            if age < 15:
                for k in range(10):
                    ang = TAU * k / 10.0 + 0.25
                    dist = (1.1 + 0.5 * hash01(k, 91)) * age
                    spx = cx_btn + math.cos(ang) * dist
                    spy = cy_btn + math.sin(ang) * dist + 0.03 * age * age
                    if x + 2 <= spx <= x + w - 2 and y + 8 <= spy <= y + h - 2:
                        sc = WHITE if age < 3 else GOLD5 if k % 2 == 0 else EMER4 if age < 10 else TEAL_GLOW
                        cv.set(spx, spy, sc)

        # 8-bit pixel mouse cursor glides in and clicks target CTA button
        if f >= 75:
            t_cur = smoothstep((f - 75) / 15.0)
            cur_x = int(round(lerp(40, tx + tw // 2 - 1, t_cur)))
            cur_y = int(round(lerp(42, ty + th // 2 - 1, t_cur)))
            draw_pixel_cursor(cv, cur_x, cur_y, clicking=(91 <= f <= 95))

    # --- Phase 4: Clean Reset Wipe (f=108..120) ---
    if f >= RESET_START:
        t_res = (f - RESET_START) / float(FRAMES - RESET_START)
        ry = int(round(lerp(y + h - 3, y + 8, t_res)))
        cv.hline(x + 22, x + w - 3, ry, CYAN3)
        if ry + 1 <= y + h - 2:
            cv.hline(x + 22, x + w - 3, ry + 1, CYAN1)


# ---------- 4. Center Bridge: Bi-Directional PCB Bus & Live Instrument ----------

def draw_center_bridge(cv, f):
    x0, x1 = WIN_X + WIN_W, MAT_X - 1  # 104 .. 135

    # --- Top PCB Bus: 2 parallel trace lanes (left -> right: Activation / Failure Probe) ---
    for lane_idx, ly in enumerate((28, 33)):
        # Copper/steel PCB trace line
        cv.hline(x0, x1, ly, GRID1)
        # Solder pads at both ends
        cv.rect(x0, ly - 1, 2, 3, GOLD3 if 24 <= f < 74 else STEEL3)
        cv.rect(x1 - 1, ly - 1, 2, 3, GOLD3 if 24 <= f < 74 else STEEL3)
        # Animated signal pulses flowing LEFT -> RIGHT
        active_probe = 22 <= f < 74
        for p in range(2):
            pos = (f * 2 + p * 16 + lane_idx * 7) % 32
            px = x0 + pos
            if active_probe:
                head_c = WHITE if lane_idx == 0 else GOLD5
                mid_c = CRIM3 if lane_idx == 0 else AMBER_HOT
                tail_c = MAG0 if lane_idx == 0 else GOLD1
            else:
                head_c = CYAN3
                mid_c = CYAN1
                tail_c = CYAN0
            if x0 + 1 <= px <= x1 - 1:
                cv.rect(px, ly, 2, 1, head_c)
            if x0 + 1 <= px - 2 <= x1 - 1:
                cv.rect(px - 2, ly, 2, 1, mid_c)
            if x0 + 1 <= px - 4 <= x1 - 1:
                cv.set(px - 4, ly, tail_c)

    # --- Bottom PCB Bus: 2 parallel trace lanes (right -> left: 1-Pass Decision Logit) ---
    for lane_idx, ly in enumerate((55, 60)):
        cv.hline(x0, x1, ly, GRID1)
        cv.rect(x0, ly - 1, 2, 3, EMER3 if 70 <= f < RESET_START else STEEL3)
        cv.rect(x1 - 1, ly - 1, 2, 3, EMER3 if 70 <= f < RESET_START else STEEL3)
        # Animated signal pulses flowing RIGHT -> LEFT
        active_dec = 70 <= f < RESET_START
        for p in range(2):
            pos = (f * 2 + p * 16 + lane_idx * 8) % 32
            px = x1 - pos
            if active_dec:
                head_c = WHITE if lane_idx == 0 else GOLD5
                mid_c = EMER4 if lane_idx == 0 else GOLD4
                tail_c = EMER1 if lane_idx == 0 else GOLD1
            else:
                head_c = CYAN2
                mid_c = CYAN0
                tail_c = GRID1
            if x0 + 1 <= px - 1 <= x1 - 1:
                cv.rect(px - 1, ly, 2, 1, head_c)
            if x0 + 1 <= px + 1 <= x1 - 1:
                cv.rect(px + 1, ly, 2, 1, mid_c)
            if x0 + 1 <= px + 3 <= x1 - 1:
                cv.set(px + 3, ly, tail_c)

    # --- Center Mini Oscilloscope & Confidence Meter Instrument (x=108..131, y=38..50) ---
    ix, iy, iw, ih = 108, 37, 24, 14
    cv.rect(ix + 1, iy + 1, iw, ih, BLACK)
    cv.rect(ix, iy, iw, ih, BLACK)
    cv.bevel_frame(ix, iy, iw, ih, TITAN0, STEEL2, STEEL0)

    # Mini live oscilloscope trace (y=39..45)
    for dx in range(2, iw - 2):
        if f < SCAN_END:
            amp, col = 2.0, CYAN4
        elif f < VERIFY_START:
            amp = 2.5 if (dx + f) % 5 == 0 else 1.5
            col = CRIM3 if (dx + f) % 4 == 0 else AMBER_HOT
        elif f < RESET_START:
            amp, col = 2.2, EMER4
        else:
            amp, col = 1.2, CYAN2
        wy = iy + 4 + round(amp * math.sin(TAU * (dx / 8.0 + f / 15.0)))
        cv.set(ix + dx, wy, col)

    # Mini confidence meter bar (y=47..48)
    cv.hline(ix + 2, ix + iw - 3, iy + 9, STEEL0)
    if f < SCAN_END:
        conf = 0.35 + 0.1 * wave(f, 4)
        bar_c = CYAN3
    elif f < VERIFY_START:
        t_edit = (f - SCALPEL_START) / float(SCALPEL_END - SCALPEL_START)
        conf = lerp(0.32, 0.88, smoothstep(t_edit))
        bar_c = GOLD4 if conf > 0.6 else AMBER_HOT
    elif f < RESET_START:
        conf = 0.96
        bar_c = EMER4 if (f // 3) % 2 == 0 else MINT
    else:
        t_res = (f - RESET_START) / float(FRAMES - RESET_START)
        conf = lerp(0.96, 0.35, t_res)
        bar_c = CYAN3
    fill_w = max(1, int(round((iw - 4) * conf)))
    cv.rect(ix + 2, iy + 10, iw - 4, 2, BG2)
    cv.rect(ix + 2, iy + 10, fill_w, 2, bar_c)
    if fill_w > 2:
        cv.set(ix + 1 + fill_w, iy + 10, WHITE)


# ---------- 5. Right Panel: 2B Weight-Space Tensor Matrix & WSP Laser Scalpel ----------

def draw_welding_sparks(cv, cx, cy, age, seed):
    """Crisp pixel welding sparks ejected from a laser-edited weight cell."""
    if not 0 <= age < 14:
        return
    for k in range(9):
        ang = -math.pi * (0.12 + 0.76 * hash01(seed, k, 1))
        if k % 2 == 0:
            ang = -ang
        spd = 1.0 + 1.2 * hash01(seed, k, 2)
        px = cx + math.cos(ang) * spd * age
        py = cy + math.sin(ang) * spd * age + 0.08 * age * age
        if age < 3:
            cv.rect(px, py, 2, 2, WHITE if k % 2 == 0 else GOLD5)
        elif age < 7:
            c = GOLD5 if k % 2 == 0 else MAG2
            cv.set(px, py, c)
            cv.set(px - math.cos(ang), py - math.sin(ang), CORAL)
        elif age < 10:
            cv.set(px, py, AMBER_HOT if k % 2 == 0 else CORAL)
        else:
            cv.set(px, py, GOLD1)


def draw_weight_matrix_panel(cv, f):
    x, y, w, h = MAT_X, MAT_Y, MAT_W, MAT_H

    # 3D beveled/layered safetensors hardware slab shadow & extruded depth
    cv.rect(x + 3, y + 3, w, h, BLACK)
    cv.rect(x + 2, y + 2, w, h, STEEL0)
    cv.rect(x, y, w, h, BG0)
    cv.bevel_frame(x, y, w, h, TITAN1, STEEL2, STEEL0)
    cv.frame(x + 2, y + 2, w - 4, h - 4, STEEL1)

    # Tiny gold memory-bank contact pins along top & bottom edges of slab
    for p in range(12):
        px = x + 10 + p * 7
        pin_active = (VERIFY_START <= f < RESET_START) and ((p + f // 2) % 4 == 0)
        pin_c = EMER4 if pin_active else GOLD4 if (p + f // 6) % 5 == 0 else GOLD2
        cv.rect(px, y - 1, 3, 2, pin_c)
        cv.rect(px, y + h - 1, 3, 2, pin_c)

    # Metallic corner bolts
    for bx, by in ((x + 3, y + 3), (x + w - 5, y + 3), (x + 3, y + h - 5), (x + w - 5, y + h - 5)):
        cv.rect(bx, by, 2, 2, TITAN0)
        cv.set(bx, by, WHITE)

    # Top emitter track rail (y+5 .. y+6)
    cv.hline(CELL_X0 - 1, CELL_X0 + GRID_COLS * (CELL_W + CELL_GAP), y + 5, STEEL0)
    cv.hline(CELL_X0 - 1, CELL_X0 + GRID_COLS * (CELL_W + CELL_GAP), y + 6, BLACK)

    # Recessed tensor bay
    bay_w = GRID_COLS * (CELL_W + CELL_GAP) + 3
    bay_h = GRID_ROWS * (CELL_H + CELL_GAP) + 3
    cv.rect(CELL_X0 - 2, CELL_Y0 - 2, bay_w, bay_h, BLACK)
    cv.frame(CELL_X0 - 2, CELL_Y0 - 2, bay_w, bay_h, STEEL1)

    # Compute laser scalpel sweep column position (f = SCALPEL_START .. SCALPEL_END)
    scalpel_active = SCALPEL_START <= f < SCALPEL_END
    scalpel_col_f = -1.0
    if scalpel_active:
        t_sc = (f - SCALPEL_START) / float(SCALPEL_END - SCALPEL_START)
        scalpel_col_f = lerp(-0.3, GRID_COLS - 0.5, t_sc)

    # Compute verification shimmer wave (f = VERIFY_START .. VERIFY_END)
    verify_wave_col = -10.0
    if VERIFY_START <= f < VERIFY_END:
        t_vw = ((f - VERIFY_START) % 18) / 18.0
        verify_wave_col = lerp(-1.0, GRID_COLS + 1.0, t_vw)

    # Reset sweep column (f = RESET_START .. FRAMES)
    reset_col = -1.0
    if f >= RESET_START:
        t_rs = (f - RESET_START) / float(FRAMES - RESET_START)
        reset_col = lerp(0.0, GRID_COLS + 0.5, t_rs)

    # Draw 10x5 weight cells
    spark_events = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cx = CELL_X0 + c * (CELL_W + CELL_GAP)
            cy = CELL_Y0 + r * (CELL_H + CELL_GAP)
            is_target = (c, r) in SPARSE_SET

            # Frame when scalpel hits this column
            hit_f = SCALPEL_START + int(round(((c + 0.3) / (GRID_COLS - 0.2)) * (SCALPEL_END - SCALPEL_START)))
            if is_target:
                if f < hit_f or (f >= RESET_START and c < reset_col):
                    # Failing crimson/dim channel before WSP edit
                    flick = (f // 3 + c * 3 + r * 5) % 4
                    fill = CRIM2 if flick == 0 else CRIM1 if flick < 3 else CRIM0
                    hi = CORAL if flick == 0 else CRIM3
                    lo = BLACK
                elif f < hit_f + 3:
                    # Just zapped! White-gold flash
                    fill, hi, lo = WHITE, WHITE, GOLD5
                elif f < hit_f + 7:
                    # Cooling into surgical gold -> emerald
                    fill, hi, lo = GOLD4, WHITE, GOLD2
                else:
                    # Healed sparse channel: blazing emerald / mint / gold!
                    shimmer = abs(c - verify_wave_col) < 1.2
                    if shimmer:
                        fill, hi, lo = MINT, WHITE, EMER3
                    elif (c + r) % 2 == 0:
                        fill, hi, lo = EMER3, EMER4, EMER1
                    else:
                        fill, hi, lo = GOLD3, GOLD5, GOLD1
                if 0 <= f - hit_f < 12:
                    spark_events.append((cx + CELL_W // 2, cy + CELL_H // 2, f - hit_f, c * 11 + r * 7))
            else:
                # Healthy background weight cells: live diagonal forward-pass shimmer wave
                shimmer = abs(c - verify_wave_col) < 1.1
                wave_v = wave(f, 5, (c * 0.08 + r * 0.14))
                if shimmer:
                    fill, hi, lo = CYAN4, CYAN5, CYAN2
                elif wave_v > 0.55:
                    fill, hi, lo = CYAN3, CYAN4, CYAN1
                elif wave_v > 0.0:
                    fill, hi, lo = CYAN2, CYAN3, CYAN0
                elif wave_v > -0.55:
                    fill, hi, lo = CYAN1, CYAN2, CYAN0
                else:
                    fill, hi, lo = CYAN0, CYAN1, BLACK

            # Draw beveled 7x5 pixel cell
            cv.rect(cx, cy, CELL_W, CELL_H, fill)
            cv.hline(cx, cx + CELL_W - 2, cy, hi)
            cv.set(cx, cy + 1, hi)
            cv.hline(cx + 1, cx + CELL_W - 1, cy + CELL_H - 1, lo)
            cv.vline(cx + CELL_W - 1, cy + 1, cy + CELL_H - 1, lo)
            # Subtle sliding activation glint pixel inside cell
            gx = (f + c * 2 + r * 3) % (CELL_W - 2)
            cv.set(cx + 1 + gx, cy + 2, hi)

    # Draw WSP Laser Scalpel emitter head & surgical beam during Phase 2
    if scalpel_active:
        ex = int(round(CELL_X0 + scalpel_col_f * (CELL_W + CELL_GAP) + CELL_W // 2))
        ex = max(CELL_X0, min(CELL_X0 + GRID_COLS * (CELL_W + CELL_GAP) - 2, ex))
        # Emitter head sliding along top rail
        cv.rect(ex - 3, y + 3, 7, 4, TITAN1)
        cv.rect(ex - 2, y + 4, 5, 2, MAG1)
        cv.rect(ex - 1, y + 5, 3, 2, WHITE)

        # Check if emitter is currently aligned with any sparse target channel in this column
        col_idx = int(round(scalpel_col_f))
        col_targets = [r for (tc, r) in SPARSE_TARGETS if tc == col_idx]
        if col_targets:
            # Full-power surgical magenta-white-gold beam down to deepest target row
            max_r = max(col_targets)
            beam_y1 = CELL_Y0 + max_r * (CELL_H + CELL_GAP) + CELL_H // 2
            cv.vline(ex - 1, y + 7, beam_y1, MAG1)
            cv.vline(ex + 1, y + 7, beam_y1, MAG1)
            cv.vline(ex, y + 7, beam_y1, WHITE if f % 2 == 0 else GOLD5)
            # Hot focal flare on each target cell in this column
            for tr in col_targets:
                fy = CELL_Y0 + tr * (CELL_H + CELL_GAP) + CELL_H // 2
                cv.spark(ex, fy, 2, WHITE, MAG2)
        else:
            # Low-power thin magenta targeting guide beam between sparse columns
            cv.vline(ex, y + 7, CELL_Y0 + GRID_ROWS * (CELL_H + CELL_GAP) - 2, MAG0)
            if f % 2 == 0:
                cv.set(ex, y + 8, MAG2)

    # Draw welding sparks over cells
    for sx, sy, age, seed in spark_events:
        draw_welding_sparks(cv, sx, sy, age, seed)

    # Bottom status LED bar inside right panel (y + h - 5)
    for k in range(10):
        lx = CELL_X0 + k * 8 + 1
        ly = y + h - 5
        if VERIFY_START <= f < RESET_START:
            c = EMER4 if (k + f // 2) % 3 == 0 else EMER2
        elif scalpel_active and k <= scalpel_col_f:
            c = GOLD4 if k == int(scalpel_col_f) else CYAN3
        else:
            c = CYAN2 if (k + f // 6) % 5 == 0 else STEEL1
        cv.rect(lx, ly, 5, 2, c)


# ---------- 6. Original Bottom Hardware HUD Strip (rows 71..79) ----------

HUD_SEGMENTS = [
    ("WSP SCALPEL", CYAN4),
    (" | ", STEEL3),
    ("2B ", GOLD4),
    ("1-PASS UI", EMER4),
]
HUD_TEXT = "".join(t for t, _ in HUD_SEGMENTS)
HUD_W = len(HUD_TEXT) * 6 - 1   # 26 * 6 - 1 = 155 px
HUD_X = (W - HUD_W) // 2        # 42 .. 196 (centered at 119.5)
HUD_Y = 72


def draw_hud_equalizer(cv, f, side):
    """Symmetric retro hardware corner brackets + 6-bar animated LED equalizer.
    side = -1 for left (x=6..36), side = 1 for right (x=203..233)."""
    # Steady high-luma corner bracket at x=6..9 (left) and x=230..233 (right)
    if side == -1:
        bx = 6
        cv.vline(bx, 72, 78, TITAN1)
        cv.hline(bx, bx + 3, 72, TITAN1)
        cv.hline(bx, bx + 3, 78, TITAN1)
        cv.set(bx + 1, 75, CYAN4)
        bar_start = 12
    else:
        bx = W - 7  # 233
        cv.vline(bx, 72, 78, TITAN1)
        cv.hline(bx - 3, bx, 72, TITAN1)
        cv.hline(bx - 3, bx, 78, TITAN1)
        cv.set(bx - 1, 75, GOLD4)
        bar_start = W - 12 - 22  # 206

    # 6 symmetric 2px-wide vertical LED equalizer bars (4px pitch -> 22px wide)
    for k in range(6):
        idx = k if side == -1 else (5 - k)
        bx_k = bar_start + k * 4
        # Smooth periodic height 2..7 px
        lvl = 2 + int(round(4.8 * (0.5 + 0.5 * wave(f, 3, idx / 6.0 + (0.0 if side == -1 else 0.5)))))
        for row in range(lvl):
            yy = 78 - row
            if row >= 5:
                col = GOLD5 if side == 1 else CYAN5
            elif row >= 3:
                col = GOLD4 if side == 1 else CYAN4
            elif row >= 1:
                col = EMER3
            else:
                col = CYAN3 if side == -1 else GOLD3  # steady base pixel (luma > 70)
            cv.rect(bx_k, yy, 2, 1, col)


def draw_bottom_hud(cv, f):
    # Centered crisp pixel telemetry text (no rainbow bouncing, no chevron rails)
    x = HUD_X
    for text, base_col in HUD_SEGMENTS:
        for i, ch in enumerate(text):
            if ch != " ":
                col = base_col
                if text == "WSP SCALPEL" and SCALPEL_START <= f < SCALPEL_END:
                    # Crisp highlight sweep across "WSP SCALPEL" during scalpel phase
                    active_i = int((f - SCALPEL_START) * len(text) / (SCALPEL_END - SCALPEL_START))
                    if abs(i - active_i) <= 1:
                        col = WHITE if i == active_i else GOLD5
                elif text == "1-PASS UI" and 90 <= f < RESET_START:
                    col = MINT if (f // 3) % 2 == 0 else EMER4
                cv.glyph(ch, x + 1, HUD_Y + 1, BLACK)
                cv.glyph(ch, x, HUD_Y, col)
            x += 6

    # Flanking symmetric hardware corner brackets & LED equalizers
    draw_hud_equalizer(cv, f, -1)
    draw_hud_equalizer(cv, f, 1)


def render(f):
    cv = Canvas()
    draw_lab_backdrop(cv, f)
    draw_title(cv, f)
    draw_desktop_panel(cv, f)
    draw_center_bridge(cv, f)
    draw_weight_matrix_panel(cv, f)
    draw_bottom_hud(cv, f)
    return cv.image()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "assets", "banner.gif"))
    args = ap.parse_args()
    frames = [render(f) for f in range(FRAMES)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(
        args.out, save_all=True, append_images=frames[1:], duration=FRAME_MS,
        loop=0, optimize=True, disposal=1,
    )
    print(f"[generate_banner] wrote {args.out}: {W * SCALE}x{H * SCALE}, {FRAMES} frames, "
          f"{N_COLORS} colors (+scanline twins), {os.path.getsize(args.out)} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
