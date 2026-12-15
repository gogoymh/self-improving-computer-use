#!/usr/bin/env python3
"""Generate the 8-bit pixel-art animated banner GIF for wsp-cu-dm.

Renders a crisp 300x90 pixel-art canvas across 32 frames (120 ms/frame = 3.84 s
seamless loop) and upscales 4x via nearest-neighbor to 1200x360 so every pixel
is razor-sharp with zero antialiasing blur.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Canvas & Animation Constants
# ---------------------------------------------------------------------------
BASE_W = 300
BASE_H = 90
SCALE = 4
OUT_W = BASE_W * SCALE  # 1200
OUT_H = BASE_H * SCALE  # 360
NUM_FRAMES = 32
FRAME_MS = 120  # 32 * 120ms = 3.84s seamless loop

# ---------------------------------------------------------------------------
# Goyo Drive 8-bit Palette
# ---------------------------------------------------------------------------
BG = (5, 6, 8)            # #050608 Goyo Drive dark background
GRID = (15, 23, 42)       # #0F172A subtle dark grid
PANEL_BG = (9, 13, 24)    # #090D18 slightly lifted panel interior
BORDER = (30, 41, 59)     # #1E293B crisp 8-bit window border
BLUE = (37, 99, 235)      # #2563EB electric blue
BLUE_DIM = (20, 42, 96)   # #142A60 dim weight cell
BLUE_MID = (29, 78, 216)  # #1D4ED8 mid weight cell
CYAN = (56, 189, 248)     # #38BDF8 bright cyan
CYAN_DIM = (14, 78, 114)  # #0E4E72 muted cyan
EMERALD = (16, 185, 129)  # #10B981 emerald
EMERALD_DIM = (6, 78, 59) # #064E3B dark emerald fill
GOLD = (245, 158, 11)     # #F59E0B gold
GOLD_DIM = (120, 74, 8)   # #784A08 dim gold
WHITE = (248, 250, 252)   # #F8FAFC crisp off-white
SLATE = (100, 116, 139)   # #64748B muted slate

# ---------------------------------------------------------------------------
# Custom 5x7 Pixel Bitmap Font (Title Line 1)
# ---------------------------------------------------------------------------
FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["0000", "0000", "0000", "0000", "0000", "0000", "0000"],
}

# ---------------------------------------------------------------------------
# Custom 4x5 / 5x5 Compact Pixel Bitmap Font (Subtitle, Panel Labels, Strip)
# ---------------------------------------------------------------------------
FONT_5: Dict[str, List[str]] = {
    "A": ["0110", "1001", "1111", "1001", "1001"],
    "B": ["1110", "1001", "1110", "1001", "1110"],
    "C": ["0111", "1000", "1000", "1000", "0111"],
    "D": ["1110", "1001", "1001", "1001", "1110"],
    "E": ["1111", "1000", "1110", "1000", "1111"],
    "F": ["1111", "1000", "1110", "1000", "1000"],
    "G": ["0111", "1000", "1011", "1001", "0111"],
    "H": ["1001", "1001", "1111", "1001", "1001"],
    "I": ["111", "010", "010", "010", "111"],
    "J": ["0011", "0001", "0001", "1001", "0110"],
    "K": ["1001", "1010", "1100", "1010", "1001"],
    "L": ["1000", "1000", "1000", "1000", "1111"],
    "M": ["10001", "11011", "10101", "10001", "10001"],
    "N": ["1001", "1101", "1011", "1001", "1001"],
    "O": ["0110", "1001", "1001", "1001", "0110"],
    "P": ["1110", "1001", "1110", "1000", "1000"],
    "Q": ["0110", "1001", "1001", "1011", "0111"],
    "R": ["1110", "1001", "1110", "1010", "1001"],
    "S": ["0111", "1000", "0110", "0001", "1110"],
    "T": ["11111", "00100", "00100", "00100", "00100"],
    "U": ["1001", "1001", "1001", "1001", "0110"],
    "V": ["10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10101", "11011", "10001"],
    "X": ["1001", "1001", "0110", "1001", "1001"],
    "Y": ["10001", "01010", "00100", "00100", "00100"],
    "Z": ["1111", "0001", "0110", "1000", "1111"],
    "0": ["0110", "1001", "1001", "1001", "0110"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["1110", "0001", "0110", "1000", "1111"],
    "3": ["1110", "0001", "0110", "0001", "1110"],
    "4": ["1001", "1001", "1111", "0001", "0001"],
    "5": ["1111", "1000", "1110", "0001", "1110"],
    "6": ["0111", "1000", "1110", "1001", "0110"],
    "7": ["1111", "0001", "0010", "0100", "0100"],
    "8": ["0110", "1001", "0110", "1001", "0110"],
    "9": ["0110", "1001", "0111", "0001", "1110"],
    "-": ["000", "000", "111", "000", "000"],
    "+": ["000", "010", "111", "010", "000"],
    ".": ["0", "0", "0", "0", "1"],
    "|": ["1", "1", "1", "1", "1"],
    "[": ["11", "10", "10", "10", "11"],
    "]": ["11", "01", "01", "01", "11"],
    "!": ["1", "1", "1", "0", "1"],
    "Δ": ["00100", "01010", "01010", "10001", "11111"],
    " ": ["00", "00", "00", "00", "00"],
}


def measure_text(text: str, font: Dict[str, List[str]], spacing: int = 1) -> int:
    if not text:
        return 0
    total = 0
    for idx, ch in enumerate(text):
        glyph = font[ch]
        total += len(glyph[0])
        if idx < len(text) - 1:
            total += spacing
    return total


def draw_text(
    px,
    x: int,
    y: int,
    text: str,
    color: Tuple[int, int, int],
    font: Dict[str, List[str]],
    spacing: int = 1,
) -> int:
    cx = x
    for idx, ch in enumerate(text):
        glyph = font[ch]
        w = len(glyph[0])
        for row_i, row in enumerate(glyph):
            for col_i, bit in enumerate(row):
                if bit == "1":
                    gx = cx + col_i
                    gy = y + row_i
                    if 0 <= gx < BASE_W and 0 <= gy < BASE_H:
                        px[gx, gy] = color
        cx += w
        if idx < len(text) - 1:
            cx += spacing
    return cx


def draw_rect(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fill: Tuple[int, int, int] | None = None,
    outline: Tuple[int, int, int] | None = None,
) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline)


def draw_butterfly(px, cx: int, cy: int, flap: int) -> None:
    """Draw a crisp 8-bit blue/cyan butterfly with dark outline for contrast."""
    if flap == 0:
        sprite = [
            ".KK...KK.",
            "KBBK.KBBK",
            "KBCKGKCBK",
            "KCCKWKCCK",
            ".KBKGKBK.",
            ".KCK.KCK.",
            "..K...K..",
        ]
    else:
        sprite = [
            "..KK.KK..",
            ".KBBKBBK.",
            "KBCKGKCBK",
            ".KCKWKCK.",
            "KBCKGKCBK",
            ".KK...KK.",
            ".........",
        ]
    cmap = {"K": BG, "B": BLUE, "C": CYAN, "W": WHITE, "G": GOLD}
    h = len(sprite)
    w = len(sprite[0])
    ox = cx - w // 2
    oy = cy - h // 2
    for r, row in enumerate(sprite):
        for c, ch in enumerate(row):
            if ch != ".":
                gx, gy = ox + c, oy + r
                if 0 <= gx < BASE_W and 0 <= gy < BASE_H:
                    px[gx, gy] = cmap[ch]


def draw_cursor(px, x: int, y: int) -> None:
    """Draw a crisp 8-bit pixel mouse pointer with dark outline."""
    sprite = [
        "K.....",
        "KW....",
        "KWW...",
        "KWWW..",
        "KWWWW.",
        "KWWKKK",
        "K.KW..",
        "..KK..",
    ]
    cmap = {"K": BG, "W": WHITE}
    for r, row in enumerate(sprite):
        for c, ch in enumerate(row):
            if ch != ".":
                gx, gy = x + c, y + r
                if 0 <= gx < BASE_W and 0 <= gy < BASE_H:
                    px[gx, gy] = cmap[ch]


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def render_frame(frame: int) -> Image.Image:
    img = Image.new("RGB", (BASE_W, BASE_H), BG)
    draw = ImageDraw.Draw(img)
    px = img.load()

    # 1. Subtle 8-bit background grid (#0F172A)
    for gx in range(0, BASE_W, 10):
        draw.line([(gx, 0), (gx, BASE_H - 1)], fill=GRID)
    for gy in range(0, BASE_H, 10):
        draw.line([(0, gy), (BASE_W - 1, gy)], fill=GRID)

    # Outer crisp frame accents (corner ticks)
    draw.rectangle([0, 0, BASE_W - 1, BASE_H - 1], outline=GRID)
    for cx, cy, dx, dy in [
        (1, 1, 1, 1),
        (BASE_W - 2, 1, -1, 1),
        (1, BASE_H - 2, 1, -1),
        (BASE_W - 2, BASE_H - 2, -1, -1),
    ]:
        for k in range(5):
            px[cx + dx * k, cy] = BLUE
            px[cx, cy + dy * k] = BLUE

    # 2. Top Pixel Typography (5x7 Line 1 + 4x5 Line 2)
    # Line 1: WEIGHT-SPACE PROGRAMMING (bright off-white + cyan accent)
    l1_a = "WEIGHT-SPACE"
    l1_b = " PROGRAMMING"
    l1_w = measure_text(l1_a + l1_b, FONT_5X7, spacing=2)
    l1_x = (BASE_W - l1_w) // 2
    l1_y = 3
    # Subtle 1px drop shadow in dark blue for razor-sharp contrast
    draw_text(px, l1_x + 1, l1_y + 1, l1_a + l1_b, BLUE_DIM, FONT_5X7, spacing=2)
    next_x = draw_text(px, l1_x, l1_y, l1_a, WHITE, FONT_5X7, spacing=2)
    draw_text(px, next_x + 2, l1_y, l1_b, CYAN, FONT_5X7, spacing=2)

    # Line 2: FOR COMPUTER-USE DECISION MODELS (electric blue / cyan)
    l2_parts: Sequence[Tuple[str, Tuple[int, int, int]]] = [
        ("FOR ", BLUE),
        ("COMPUTER-USE", CYAN),
        (" DECISION MODELS", BLUE),
    ]
    l2_full = "".join(t for t, _ in l2_parts)
    l2_w = measure_text(l2_full, FONT_5, spacing=1)
    l2_x = (BASE_W - l2_w) // 2
    l2_y = 12
    cur_x = l2_x
    for part_text, part_col in l2_parts:
        cur_x = draw_text(px, cur_x, l2_y, part_text, part_col, FONT_5, spacing=1) + 1

    # -----------------------------------------------------------------------
    # Animation Timeline (32 frames = 3.84s seamless loop)
    #   Frames  0..11: WSP butterfly glides over Weight Matrix, lighting ΔW cells
    #   Frames 12..19: Single-forward-pass bright pulse sweeps L -> C -> R
    #   Frames 16..22: Right panel probability bars animate up ([2] 0.91 emerald)
    #   Frames 18..21: Pixel cursor snaps onto [2] in Left Panel
    #   Frames 22..27: CLICK spark bursts on [2], [2] glows emerald
    #   Frames 28..31: Smooth reset to idle for seamless loop
    # -----------------------------------------------------------------------

    # Panel geometry (y = 20..75, height = 56)
    py0, py1 = 20, 75
    lp_x0, lp_x1 = 8, 92     # Left panel: 85px wide
    cp_x0, cp_x1 = 106, 193  # Center panel: 88px wide
    rp_x0, rp_x1 = 207, 291  # Right panel: 85px wide

    # Compute forward-pass wave x-position (frames 12..20)
    wave_active = 12 <= frame <= 20
    wave_x = int(lerp(lp_x1, rp_x0 + 10, (frame - 12) / 8.0)) if wave_active else -100

    # Compute bar animation factor [0..1]
    if 16 <= frame <= 20:
        bar_t = smoothstep((frame - 16) / 4.0)
    elif 21 <= frame <= 27:
        bar_t = 1.0
    elif 28 <= frame <= 31:
        bar_t = 1.0 - smoothstep((frame - 27) / 4.0)
    else:
        bar_t = 0.0

    # Compute click state
    click_active = 22 <= frame <= 27
    click_frame = frame - 22  # 0..5

    # -----------------------------------------------------------------------
    # 3. Connecting Conduits (Left -> Center -> Right)
    # -----------------------------------------------------------------------
    mid_y = 49
    for cx0, cx1 in [(lp_x1 + 1, cp_x0 - 1), (cp_x1 + 1, rp_x0 - 1)]:
        # Base rail
        draw.line([(cx0, mid_y), (cx1, mid_y)], fill=BORDER)
        draw.line([(cx0, mid_y - 1), (cx1, mid_y - 1)], fill=GRID)
        draw.line([(cx0, mid_y + 1), (cx1, mid_y + 1)], fill=GRID)
        # Arrowhead
        ax = cx1 - 2
        px[ax, mid_y - 2] = SLATE
        px[ax + 1, mid_y - 1] = SLATE
        px[ax + 2, mid_y] = SLATE
        px[ax + 1, mid_y + 1] = SLATE
        px[ax, mid_y + 2] = SLATE

        # Subtle ambient data pixel during non-wave frames
        dot_x = cx0 + ((frame * 2) % max(1, (cx1 - cx0 - 2)))
        px[dot_x, mid_y] = BLUE

        # Bright single-forward-pass pulse wave traveling across conduit
        if wave_active:
            for wx in range(cx0, cx1 + 1):
                dist = abs(wx - wave_x)
                if dist <= 3:
                    col = WHITE if dist == 0 else (CYAN if dist <= 2 else BLUE)
                    px[wx, mid_y] = col
                    if dist <= 1:
                        px[wx, mid_y - 1] = CYAN
                        px[wx, mid_y + 1] = CYAN
            if abs(cx1 - wave_x) <= 4:
                px[ax, mid_y - 2] = CYAN
                px[ax + 1, mid_y - 1] = WHITE
                px[ax + 2, mid_y] = WHITE
                px[ax + 1, mid_y + 1] = WHITE
                px[ax, mid_y + 2] = CYAN

    # -----------------------------------------------------------------------
    # 4. LEFT PANEL: Desktop GUI & Set-of-Marks Candidates
    # -----------------------------------------------------------------------
    lp_border = EMERALD if click_active else (CYAN if 12 <= frame <= 14 else BORDER)
    draw_rect(draw, lp_x0, py0, lp_x1, py1, fill=PANEL_BG, outline=lp_border)
    # Retro window title bar
    draw_rect(draw, lp_x0 + 1, py0 + 1, lp_x1 - 1, py0 + 7, fill=GRID)
    draw.line([(lp_x0 + 1, py0 + 8), (lp_x1 - 1, py0 + 8)], fill=BORDER)
    # Window control dots
    draw_rect(draw, lp_x0 + 3, py0 + 3, lp_x0 + 4, py0 + 4, fill=GOLD)
    draw_rect(draw, lp_x0 + 7, py0 + 3, lp_x0 + 8, py0 + 4, fill=SLATE)
    draw_rect(draw, lp_x0 + 11, py0 + 3, lp_x0 + 12, py0 + 4, fill=EMERALD)
    draw_text(px, lp_x0 + 21, py0 + 2, "DESKTOP GUI", SLATE, FONT_5, spacing=1)

    # 3 Candidate UI Buttons in Set-of-Marks boxes
    btn_specs = [
        (1, "CANCEL", py0 + 12, False),
        (2, "SUBMIT", py0 + 26, True),
        (3, "RESET", py0 + 40, False),
    ]
    for num, label, by0, is_target in btn_specs:
        bx0, bx1 = lp_x0 + 6, lp_x1 - 6
        by1 = by0 + 10
        if is_target and click_active:
            box_fill = EMERALD_DIM
            box_outline = EMERALD if (click_frame % 2 == 0) else CYAN
            tag_bg = EMERALD
            tag_fg = BG
            lbl_col = WHITE
        elif is_target and bar_t > 0.5:
            box_fill = (10, 26, 44)
            box_outline = CYAN
            tag_bg = CYAN
            tag_fg = BG
            lbl_col = WHITE
        else:
            box_fill = (12, 18, 32)
            box_outline = BLUE if (wave_active and frame <= 14) else BORDER
            tag_bg = BLUE_DIM
            tag_fg = CYAN
            lbl_col = SLATE

        # SoM dashed/cornered highlight frame
        draw_rect(draw, bx0, by0, bx1, by1, fill=box_fill, outline=box_outline)
        # Set-of-Marks corner pixels
        for cx, cy in [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]:
            px[cx, cy] = CYAN if (is_target and bar_t > 0.3) else BLUE

        # Tag badge [1], [2], [3]
        draw_rect(draw, bx0 + 2, by0 + 2, bx0 + 15, by1 - 2, fill=tag_bg)
        draw_text(px, bx0 + 3, by0 + 3, f"[{num}]", tag_fg, FONT_5, spacing=1)
        # Button label text
        draw_text(px, bx0 + 19, by0 + 3, label, lbl_col, FONT_5, spacing=1)

    # 8-bit Pixel Mouse Cursor snapping to [2]
    idle_x, idle_y = lp_x1 - 18, py1 - 11
    target_x, target_y = lp_x0 + 55, py0 + 31  # right on [2] SUBMIT
    if 18 <= frame <= 21:
        ct = smoothstep((frame - 18) / 3.0)
        cur_cx = int(round(lerp(idle_x, target_x, ct)))
        cur_cy = int(round(lerp(idle_y, target_y, ct)))
    elif 22 <= frame <= 27:
        cur_cx, cur_cy = target_x, target_y
    elif 28 <= frame <= 31:
        ct = smoothstep((frame - 28) / 3.0)
        cur_cx = int(round(lerp(target_x, idle_x, ct)))
        cur_cy = int(round(lerp(target_y, idle_y, ct)))
    else:
        # Subtle 1px breathing hover while waiting
        cur_cx = idle_x + int(round(math.sin(frame * math.pi / 9.0)))
        cur_cy = idle_y

    # CLICK spark rays & badge on [2]
    if click_active:
        # Expanding 8-bit pixel spark around cursor tip
        r_spark = 2 + (click_frame % 3) * 2
        spark_col = GOLD if click_frame % 2 == 0 else CYAN
        for sx, sy in [
            (-r_spark, -r_spark),
            (r_spark, -r_spark),
            (-r_spark, r_spark),
            (r_spark, r_spark),
            (0, -r_spark - 1),
            (r_spark + 1, 0),
        ]:
            gx, gy = cur_cx + sx, cur_cy + sy
            if lp_x0 < gx < lp_x1 and py0 + 8 < gy < py1:
                px[gx, gy] = spark_col
        # Crisp CLICK! pixel popup pill positioned cleanly in open right space
        pill_x, pill_y = lp_x1 - 31, py0 + 15
        draw_rect(draw, pill_x - 2, pill_y - 2, pill_x + 28, pill_y + 6, fill=BG, outline=EMERALD)
        draw_text(px, pill_x, pill_y, "CLICK!", GOLD if click_frame % 2 == 0 else WHITE, FONT_5, spacing=1)

    draw_cursor(px, cur_cx, cur_cy)

    # -----------------------------------------------------------------------
    # 5. CENTER PANEL: 2B Weight Matrix (W) + WSP Edit (ΔW) + Butterfly
    # -----------------------------------------------------------------------
    cp_border = CYAN if (13 <= frame <= 18) else BORDER
    draw_rect(draw, cp_x0, py0, cp_x1, py1, fill=PANEL_BG, outline=cp_border)
    draw_rect(draw, cp_x0 + 1, py0 + 1, cp_x1 - 1, py0 + 7, fill=GRID)
    draw.line([(cp_x0 + 1, py0 + 8), (cp_x1 - 1, py0 + 8)], fill=BORDER)
    draw_text(px, cp_x0 + 4, py0 + 2, "2B WEIGHTS", SLATE, FONT_5, spacing=1)
    dw_col = GOLD if (frame % 4 < 2 and frame < 18) else CYAN
    draw_text(px, cp_x1 - 19, py0 + 2, "ΔW", dw_col, FONT_5, spacing=1)

    # 10x5 grid of 6x6 weight cells (W)
    cols, rows = 10, 5
    cell_w, cell_h = 6, 6
    gap_x, gap_y = 2, 2
    grid_x0 = cp_x0 + 5
    grid_y0 = py0 + 13

    # Butterfly closed smooth Lissajous loop over the weight matrix (seamless 32 frames)
    theta = (2.0 * math.pi * frame) / NUM_FRAMES
    bf_fx = grid_x0 + (cols * (cell_w + gap_x) - gap_x) * (0.5 + 0.38 * math.sin(theta))
    bf_fy = grid_y0 + (rows * (cell_h + gap_y) - gap_y) * (0.5 + 0.36 * math.sin(2.0 * theta))
    bf_x, bf_y = int(round(bf_fx)), int(round(bf_fy))

    # Sparse WSP target cells edited by the butterfly (deterministic pattern)
    wsp_targets = {
        (1, 1), (2, 2), (3, 1), (4, 3), (5, 2),
        (6, 1), (7, 3), (8, 2), (4, 1), (6, 3),
    }

    for r in range(rows):
        for c in range(cols):
            cx0 = grid_x0 + c * (cell_w + gap_x)
            cy0 = grid_y0 + r * (cell_h + gap_y)
            cx1 = cx0 + cell_w - 1
            cy1 = cy0 + cell_h - 1
            cell_mx = cx0 + cell_w // 2
            cell_my = cy0 + cell_h // 2

            dist_bf = math.hypot(cell_mx - bf_x, cell_my - bf_y)
            # Base deterministic weight shade
            h_val = (c * 7 + r * 13) % 5
            base_col = BLUE_DIM if h_val < 3 else (15, 31, 68)

            # Check if lit by WSP edit (butterfly proximity or sparse edited cell)
            if dist_bf < 9.5:
                fill_col = GOLD if ((c + r) % 2 == 0) else CYAN
                out_col = WHITE
            elif (c, r) in wsp_targets and (frame >= 4):
                # Persistent ΔW highlight pulsing subtly in cyan/gold
                pulse_on = ((frame + c + r) % 8) < 3
                fill_col = CYAN if pulse_on else BLUE
                out_col = GOLD if ((frame + c) % 10 == 0) else CYAN_DIM
            else:
                fill_col = base_col
                out_col = GRID

            # Forward-pass wave sweeping left-to-right across the weight matrix
            if wave_active:
                wdist = abs(cell_mx - wave_x)
                if wdist <= 6:
                    fill_col = WHITE if wdist <= 2 else CYAN
                    out_col = WHITE if wdist <= 3 else CYAN

            draw_rect(draw, cx0, cy0, cx1, cy1, fill=fill_col, outline=out_col)

    # Draw 8-bit blue butterfly gliding over the weight cells
    draw_butterfly(px, bf_x, bf_y, flap=(frame // 2) % 2)

    # -----------------------------------------------------------------------
    # 6. RIGHT PANEL: Single-Forward-Pass Decision + Probability Bars
    # -----------------------------------------------------------------------
    rp_border = EMERALD if click_active else (CYAN if (17 <= frame <= 21) else BORDER)
    draw_rect(draw, rp_x0, py0, rp_x1, py1, fill=PANEL_BG, outline=rp_border)
    draw_rect(draw, rp_x0 + 1, py0 + 1, rp_x1 - 1, py0 + 7, fill=GRID)
    draw.line([(rp_x0 + 1, py0 + 8), (rp_x1 - 1, py0 + 8)], fill=BORDER)
    draw_text(px, rp_x0 + 5, py0 + 2, "1-PASS DECIDE", CYAN if bar_t > 0.5 else SLATE, FONT_5, spacing=1)

    bar_specs = [
        (1, 0.04, py0 + 13, False),
        (2, 0.91, py0 + 27, True),
        (3, 0.05, py0 + 41, False),
    ]
    bar_x0 = rp_x0 + 20
    bar_max_w = 40
    for num, prob, by0, is_winner in bar_specs:
        # Row label [1], [2], [3]
        tag_col = EMERALD if (is_winner and bar_t > 0.4) else SLATE
        draw_text(px, rp_x0 + 4, by0 + 2, f"[{num}]", tag_col, FONT_5, spacing=1)

        # Bar track
        track_outline = EMERALD if (is_winner and click_active) else BORDER
        draw_rect(draw, bar_x0, by0 + 1, bar_x0 + bar_max_w, by0 + 8, fill=BG, outline=track_outline)

        # Animated filled bar width (chunky 2px pixel segments for 8-bit feel)
        cur_prob = prob * bar_t
        raw_w = int(round((bar_max_w - 2) * cur_prob))
        if bar_t > 0.15 and raw_w < 2:
            raw_w = 2
        if raw_w > 0:
            for seg_x in range(bar_x0 + 1, bar_x0 + 1 + raw_w):
                if is_winner:
                    # Emerald bar with bright cyan highlight tip
                    is_tip = seg_x >= bar_x0 + raw_w - 3
                    seg_col = CYAN if is_tip else EMERALD
                else:
                    seg_col = BLUE if bar_t > 0.5 else SLATE
                draw.line([(seg_x, by0 + 2), (seg_x, by0 + 7)], fill=seg_col)
                # Crisp 1px top highlight pixel on winner bar
                if is_winner and seg_x % 3 != 0:
                    px[seg_x, by0 + 2] = WHITE if seg_x >= bar_x0 + raw_w - 2 else CYAN

        # Numeric probability readout
        disp_val = cur_prob if bar_t > 0.05 else 0.0
        val_str = f"{disp_val:.2f}"
        val_col = WHITE if (is_winner and bar_t > 0.6) else (EMERALD if is_winner and bar_t > 0.2 else SLATE)
        draw_text(px, bar_x0 + bar_max_w + 3, by0 + 2, val_str, val_col, FONT_5, spacing=1)

    # -----------------------------------------------------------------------
    # 7. Bottom Pixel Strip
    # -----------------------------------------------------------------------
    draw.line([(8, 78), (BASE_W - 9, 78)], fill=GRID)
    # Subtle animated scanner pixel along bottom divider
    scan_x = 8 + int(((BASE_W - 18) * frame) / NUM_FRAMES)
    for dx in range(-2, 3):
        if 8 <= scan_x + dx <= BASE_W - 9:
            px[scan_x + dx, 78] = CYAN if dx == 0 else BLUE

    strip_segments: Sequence[Tuple[str, Tuple[int, int, int]]] = [
        ("WSP-CU-DM", WHITE),
        (" | ", BLUE),
        ("RUST + CANDLE", CYAN),
        (" | ", BLUE),
        ("LOCAL 2B", EMERALD),
        (" | ", BLUE),
        ("APACHE 2.0", GOLD),
        (" | ", BLUE),
        ("PRECONQUER", WHITE),
    ]
    strip_full = "".join(t for t, _ in strip_segments)
    strip_w = measure_text(strip_full, FONT_5, spacing=1)
    sx = (BASE_W - strip_w) // 2
    sy = 81
    for seg_text, seg_col in strip_segments:
        sx = draw_text(px, sx, sy, seg_text, seg_col, FONT_5, spacing=1) + 1

    # 4x nearest-neighbor upscale -> 1200x360 razor-sharp 8-bit pixels
    return img.resize((OUT_W, OUT_H), resample=Image.Resampling.NEAREST)


def build_banner(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_rgb = [render_frame(i) for i in range(NUM_FRAMES)]

    # Build a single shared exact 8-bit palette from all frames to keep GIF crisp & tiny
    palette_colors = [
        BG, GRID, PANEL_BG, BORDER, BLUE, BLUE_DIM, BLUE_MID,
        CYAN, CYAN_DIM, EMERALD, EMERALD_DIM, GOLD, GOLD_DIM,
        WHITE, SLATE, (10, 26, 44), (12, 18, 32), (15, 31, 68),
    ]
    pal_img = Image.new("P", (1, 1))
    flat_pal: List[int] = []
    for r, g, b in palette_colors:
        flat_pal.extend([r, g, b])
    flat_pal.extend([0, 0, 0] * (256 - len(palette_colors)))
    pal_img.putpalette(flat_pal)

    frames_p = [
        f.quantize(palette=pal_img, dither=Image.Dither.NONE)
        for f in frames_rgb
    ]

    frames_p[0].save(
        out_path,
        save_all=True,
        append_images=frames_p[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "assets" / "banner.gif"
    build_banner(out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Generated {out_path} ({OUT_W}x{OUT_H}, {NUM_FRAMES} frames @ {FRAME_MS}ms, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
