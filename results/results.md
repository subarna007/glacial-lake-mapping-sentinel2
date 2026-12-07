| Method | IoU (95% CI) | F1 | Precision | Recall | Lakes found | False lakes per 100 km2 |
|---|---|---|---|---|---|---|
| NDWI threshold | 0.490 (0.414-0.570) | 0.658 | 0.818 | 0.550 | 46.7% of 167 | 0.3 |
| MNDWI threshold | 0.040 (0.015-0.076) | 0.076 | 0.045 | 0.244 | 8.4% of 167 | 38.6 |
| U-Net (ResNet-34) | 0.666 (0.587-0.730) | 0.799 | 0.871 | 0.739 | 69.5% of 167 | 0.4 |

Test set: 160 tiles of 2.56 km x 2.56 km in two held-out longitude strips. Pixel scores are summed over all test pixels; intervals come from 1,000 bootstrap resamples of tiles. A lake counts as found when at least half of it is predicted as water; lakes smaller than 81 pixels (0.0081 km2) are not counted.

| Lake size (km2) | NDWI threshold | MNDWI threshold | U-Net (ResNet-34) |
|---|---|---|---|
| 0.0081-0.02 (63 lakes) | 39.7% | 3.2% | 49.2% |
| 0.02-0.1 (75 lakes) | 52.0% | 6.7% | 81.3% |
| >= 0.1 (29 lakes) | 48.3% | 24.1% | 82.8% |
