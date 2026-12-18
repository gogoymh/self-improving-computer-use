## Held-out WebClick grounding

WebClick contributes 96 screened, distinct screenshots (32 per bucket). These scores use screenshot-derived proposals and independent labels. The annotation covers the requested target. The native detector and OCR paths are diagnostic under the current MCP policy. The permission column measures that policy. OS execution was untested.

Training moved IoU ≥0.50 recall from 18/96 to 25/96 at 48 proposals. Center recall was 56/96 for both native checkpoints.
With identical ordered proposals, public v1 chose a correct point on 28/56 reachable items and d3.1-nano on 35/56. On all screens, the trained pair hit 28/96. Tile with public v1 hit 48/96 and its gate allowed 2 predictions, including 2 incorrect points.

### WebClick / all

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 33/96 (34.38%) [25.00%, 43.75%] | 33/56 (58.93%) | 0/96 (0.00%) | 0 | 96 | 0 | 1019.0 / 1475.1 |
| Tile + public 2B | 48/96 (50.00%) [39.58%, 60.42%] | 48/69 (69.57%) | 2/96 (2.08%) | 2 | 94 | 0 | 990.0 / 1579.5 |
| Tesseract + edges + public 2B | 32/96 (33.33%) [23.96%, 43.75%] | 32/79 (40.51%) | 0/96 (0.00%) | 0 | 96 | 0 | 1282.2 / 1857.6 |
| screen-bbox-v1 + d3.1-nano | 35/96 (36.46%) [27.08%, 45.83%] | 35/56 (62.50%) | 0/96 (0.00%) | 0 | 96 | 0 | 1151.3 / 1554.3 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 28/96 (29.17%) [19.79%, 38.54%] | 28/56 (50.00%) | 0/96 (0.00%) | 0 | 96 | 0 | 1043.2 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 17 / 28 / 44 / 56 of 96 [47.92%, 68.75%] at 48 | 6 / 8 / 15 / 18 of 96 [11.46%, 27.08%] at 48 | 0.229 |
| Tile | 21 / 37 / 53 / 69 of 96 [62.50%, 81.25%] at 48 | 4 / 10 / 21 / 27 of 96 [18.75%, 37.50%] at 48 | 0.326 |
| Tesseract | 53 / 64 / 73 / 79 of 96 [73.96%, 89.58%] at 48 | 10 / 15 / 17 / 20 of 96 [12.50%, 29.17%] at 48 | 0.296 |
| screen-bbox-v1 | 17 / 32 / 50 / 56 of 96 [47.92%, 67.71%] at 48 | 8 / 17 / 23 / 25 of 96 [17.71%, 35.42%] at 48 | 0.276 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -5.21 [-15.62, +4.17] | +0.00 [-8.33, +8.33] | +7.29 [+0.00, +15.62] |
| Tile + public 2B | -20.83 [-32.29, -8.33] | -13.54 [-26.04, -2.08] | -2.08 [-11.46, +7.29] |
| Tesseract + edges + public 2B | -4.17 [-15.62, +7.29] | -23.96 [-36.46, -12.50] | +5.21 [-4.17, +14.58] |
| screen-bbox-v1 + d3.1-nano | -7.29 [-14.58, +0.00] | Identical proposals | Identical proposals |

### WebClick / agentbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 7/32 (21.88%) [9.38%, 37.50%] | 7/13 (53.85%) | 0/32 (0.00%) | 0 | 32 | 0 | 1090.9 / 1520.0 |
| Tile + public 2B | 18/32 (56.25%) [37.50%, 71.88%] | 18/25 (72.00%) | 1/32 (3.12%) | 1 | 31 | 0 | 943.9 / 1601.2 |
| Tesseract + edges + public 2B | 9/32 (28.12%) [12.50%, 43.75%] | 9/30 (30.00%) | 0/32 (0.00%) | 0 | 32 | 0 | 1335.8 / 1889.9 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/13 (76.92%) | 0/32 (0.00%) | 0 | 32 | 0 | 1165.3 / 1588.1 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 9/32 (28.12%) [12.50%, 43.75%] | 9/13 (69.23%) | 0/32 (0.00%) | 0 | 32 | 0 | 1084.4 / 1614.7 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 3 / 4 / 10 / 13 of 32 [25.00%, 59.38%] at 48 | 2 / 3 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.213 |
| Tile | 6 / 11 / 19 / 25 of 32 [62.50%, 90.62%] at 48 | 1 / 3 / 8 / 10 of 32 [15.62%, 46.88%] at 48 | 0.368 |
| Tesseract | 24 / 27 / 30 / 30 of 32 [84.38%, 100.00%] at 48 | 6 / 8 / 9 / 9 of 32 [12.50%, 43.75%] at 48 | 0.366 |
| screen-bbox-v1 | 4 / 10 / 10 / 13 of 32 [25.00%, 56.25%] at 48 | 3 / 5 / 6 / 7 of 32 [9.38%, 37.50%] at 48 | 0.212 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | +6.25 [+0.00, +15.62] | +0.00 [-15.62, +15.62] | +0.00 [-12.50, +12.50] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -37.50 [-56.25, -21.88] | -9.38 [-25.00, +3.12] |
| Tesseract + edges + public 2B | +0.00 [-18.75, +18.75] | -53.12 [-71.88, -34.38] | -6.25 [-18.75, +6.25] |
| screen-bbox-v1 + d3.1-nano | -3.12 [-12.50, +6.25] | Identical proposals | Identical proposals |

### WebClick / calendars

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 12/32 (37.50%) [21.88%, 53.12%] | 12/22 (54.55%) | 0/32 (0.00%) | 0 | 32 | 0 | 944.0 / 1470.4 |
| Tile + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 1/32 (3.12%) | 1 | 31 | 0 | 1093.1 / 1579.5 |
| Tesseract + edges + public 2B | 10/32 (31.25%) [15.62%, 46.88%] | 10/21 (47.62%) | 0/32 (0.00%) | 0 | 32 | 0 | 1209.1 / 1761.6 |
| screen-bbox-v1 + d3.1-nano | 10/32 (31.25%) [15.62%, 46.88%] | 10/22 (45.45%) | 0/32 (0.00%) | 0 | 32 | 0 | 1190.8 / 1556.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 8/32 (25.00%) [12.50%, 40.62%] | 8/22 (36.36%) | 0/32 (0.00%) | 0 | 32 | 0 | 987.8 / 1565.2 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 8 / 13 / 18 / 22 of 32 [53.12%, 84.38%] at 48 | 4 / 4 / 5 / 5 of 32 [3.12%, 28.12%] at 48 | 0.225 |
| Tile | 5 / 10 / 14 / 21 of 32 [46.88%, 81.25%] at 48 | 1 / 3 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.217 |
| Tesseract | 11 / 15 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 2 / 3 / 4 of 32 [3.12%, 25.00%] at 48 | 0.216 |
| screen-bbox-v1 | 6 / 11 / 19 / 22 of 32 [53.12%, 84.38%] at 48 | 3 / 6 / 7 / 8 of 32 [9.38%, 40.62%] at 48 | 0.292 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -12.50 [-31.25, +6.25] | +0.00 [-9.38, +9.38] | +9.38 [+0.00, +18.75] |
| Tile + public 2B | -6.25 [-28.12, +15.62] | +3.12 [-15.62, +21.88] | +6.25 [-12.50, +21.88] |
| Tesseract + edges + public 2B | -6.25 [-28.12, +18.75] | +3.12 [-15.62, +21.88] | +12.50 [+3.12, +25.00] |
| screen-bbox-v1 + d3.1-nano | -6.25 [-21.88, +9.38] | Identical proposals | Identical proposals |

### WebClick / humanbrowse

| Method | Point-in-box (95% screen CI) | Correct among reachable targets | Allowed | Wrong allowed | Held | Failed | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial bbox + public 2B | 14/32 (43.75%) [28.12%, 59.38%] | 14/21 (66.67%) | 0/32 (0.00%) | 0 | 32 | 0 | 1022.2 / 1472.8 |
| Tile + public 2B | 20/32 (62.50%) [46.88%, 78.12%] | 20/23 (86.96%) | 0/32 (0.00%) | 0 | 32 | 0 | 933.1 / 1431.6 |
| Tesseract + edges + public 2B | 13/32 (40.62%) [25.00%, 56.25%] | 13/28 (46.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1301.8 / 1905.7 |
| screen-bbox-v1 + d3.1-nano | 15/32 (46.88%) [28.12%, 62.50%] | 15/21 (71.43%) | 0/32 (0.00%) | 0 | 32 | 0 | 1097.7 / 1518.4 |
| **screen-bbox-v1 + computer-use-2b-v1 (ours)** | 11/32 (34.38%) [18.75%, 50.00%] | 11/21 (52.38%) | 0/32 (0.00%) | 0 | 32 | 0 | 1057.5 / 1622.6 |

| Proposals | Center recall at 8 / 16 / 32 / 48 | IoU ≥0.50 recall at 8 / 16 / 32 / 48 | Mean best IoU at 48 |
|---|---:|---:|---:|
| Initial bbox | 6 / 11 / 16 / 21 of 32 [50.00%, 81.25%] at 48 | 0 / 1 / 4 / 6 of 32 [6.25%, 34.38%] at 48 | 0.250 |
| Tile | 10 / 16 / 20 / 23 of 32 [56.25%, 87.50%] at 48 | 2 / 4 / 9 / 11 of 32 [18.75%, 50.00%] at 48 | 0.393 |
| Tesseract | 18 / 22 / 27 / 28 of 32 [75.00%, 96.88%] at 48 | 4 / 5 / 5 / 7 of 32 [9.38%, 37.50%] at 48 | 0.305 |
| screen-bbox-v1 | 7 / 11 / 21 / 21 of 32 [50.00%, 81.25%] at 48 | 2 / 6 / 10 / 10 of 32 [15.62%, 46.88%] at 48 | 0.325 |

| Paired reference | Hit difference (pp, screen 95% CI) | Center@48 difference | IoU≥0.50@48 difference |
|---|---:|---:|---:|
| Initial bbox + public 2B | -9.38 [-28.12, +9.38] | +0.00 [-15.62, +15.62] | +12.50 [-3.12, +28.12] |
| Tile + public 2B | -28.12 [-46.88, -9.38] | -6.25 [-28.12, +15.62] | -3.12 [-21.88, +15.62] |
| Tesseract + edges + public 2B | -6.25 [-21.88, +9.38] | -21.88 [-40.62, -3.12] | +9.38 [-9.38, +28.12] |
| screen-bbox-v1 + d3.1-nano | -12.50 [-25.00, -3.12] | Identical proposals | Identical proposals |

Intervals including zero leave the paired result inconclusive. The detector and selector answer different questions. The conditional selector column uses the same eligible candidates for the d3.1-nano and trained 2B comparison.

[Protocol, checkpoint hashes, predictions and reproduction commands](https://github.com/gogoymh/self-improving-computer-use/blob/preconquer-gogoymh/reports/wcd87/README.md).
