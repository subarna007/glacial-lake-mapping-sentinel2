"""Figure for the Lende case study (paper Fig. 4), drawn from the monitoring outputs.

    python -m src.fig_lende            # reads results/monitor/, writes results/monitor/fig_lende.png

Needs results/monitor/{rgb_2017.png, lakes_by_year.csv, totals_by_year.csv, event_scenes.csv},
all written by src.monitor. Plain numpy/matplotlib (no GDAL), so it also runs off Kaggle.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from . import config

OUT = Path("results/monitor")
LAKES = {"A": (28.483, 85.735), "B": (28.641, 85.489), "C": (28.561, 85.600)}
COLORS = {"A": "#1f6f8b", "B": "#e07b24", "C": "#8a8a8a"}
RASUWAGADHI = (28.276, 85.380)
YEARS = list(range(2017, 2025))


def utm(lat, lon, zone=45):
    """WGS84 lat/lon (degrees) to UTM easting/northing (m), northern hemisphere (Kruger series)."""
    a, f = 6378137.0, 1 / 298.257223563
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    al = [n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240]
    e = np.sqrt(f * (2 - f))
    lat, lon = np.radians(lat), np.radians(lon)
    lon0 = np.radians(zone * 6 - 183)
    t = np.sinh(np.arctanh(np.sin(lat)) - e * np.arctanh(e * np.sin(lat)))
    xi = np.arctan(t / np.cos(lon - lon0))
    eta = np.arctanh(np.sin(lon - lon0) / np.sqrt(1 + t**2))
    x = eta + sum(al[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3))
    y = xi + sum(al[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3))
    return 500000 + 0.9996 * A * x, 0.9996 * A * y


def grid_bounds():
    """UTM bounds of the monitoring box, as in imagery.utm_bounds (edges densified)."""
    lon0, lat0, lon1, lat1 = config.MONITOR_BBOX
    s = np.linspace(0, 1, 101)
    lons = np.concatenate([lon0 + (lon1 - lon0) * s, np.full(101, lon1), lon1 - (lon1 - lon0) * s, np.full(101, lon0)])
    lats = np.concatenate([np.full(101, lat0), lat0 + (lat1 - lat0) * s, np.full(101, lat1), lat1 - (lat1 - lat0) * s])
    x, y = utm(lats, lons)
    r = config.RES
    return np.floor(x.min() / r) * r, np.floor(y.min() / r) * r, np.ceil(x.max() / r) * r, np.ceil(y.max() / r) * r


def main():
    rgb = plt.imread(OUT / "rgb_2017.png")
    lakes = pd.read_csv(OUT / "lakes_by_year.csv")
    totals = pd.read_csv(OUT / "totals_by_year.csv")
    events = pd.read_csv(OUT / "event_scenes.csv")
    x0, y0, x1, y1 = grid_bounds()
    h, w = rgb.shape[:2]

    def pix(lat, lon):
        x, y = utm(lat, lon)
        return (x - x0) / (x1 - x0) * w, (y1 - y) / (y1 - y0) * h

    fig = plt.figure(figsize=(11, 5.2))
    ax = fig.add_axes([0.02, 0.06, 0.44, 0.84])
    ax.imshow(rgb)
    for k, (la, lo) in LAKES.items():
        px, py = pix(la, lo)
        ax.add_patch(Circle((px, py), 28, fill=False, lw=2, ec="#f5c518"))
        ax.text(px - 36, py + 8, k, color="#f5c518", fontsize=13, fontweight="bold", ha="right")
    px, py = pix(*RASUWAGADHI)
    ax.plot(px, py, "^", color="#ff6b6b", ms=11)
    ax.text(px + 22, py + 6, "Rasuwagadhi", color="white", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) Study box, Sentinel-2 composite, autumn 2017", loc="left", fontsize=11)

    t = totals[totals.year.isin(YEARS)]
    bx = fig.add_axes([0.53, 0.58, 0.45, 0.33])
    bx.axhspan(t.area_km2.min(), t.area_km2.max(), color="#1f6f8b", alpha=0.08, lw=0)
    bx.plot(t.year, t.area_km2, "o-", color="#1f6f8b", label="autumn composites")
    oct26 = events[(events.date.str.startswith("2026-10")) & (events.clear_share >= 0.95)]
    bx.plot([2026] * len(oct26), oct26.lake_area_km2, "s", color="#b2182b", label="clear scenes, Oct 2026")
    bx.set_xticks([2017, 2019, 2021, 2023, 2026])
    bx.set_ylim(np.floor(min(t.area_km2.min(), oct26.lake_area_km2.min()) - 1),
                np.ceil(max(t.area_km2.max(), oct26.lake_area_km2.max()) + 0.5))
    bx.set_ylabel("All lakes (km²)")
    bx.set_title("(b) Total lake area", loc="left", fontsize=11)
    bx.legend(frameon=False, fontsize=9, loc="lower left")

    cx = fig.add_axes([0.53, 0.08, 0.45, 0.36])
    cols = [str(y) for y in YEARS]
    for k, (la, lo) in LAKES.items():
        row = lakes.loc[((lakes.lat - la) ** 2 + (lakes.lon - lo) ** 2).idxmin()]
        cx.plot(YEARS, row[cols].astype(float).values, "o-", color=COLORS[k], label=k)
    cx.set_ylabel("Lake area (km²)")
    cx.set_title("(c) Lakes A, B and C", loc="left", fontsize=11)
    cx.legend(frameon=False, ncol=3, fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    cx.set_ylim(0, 1.6)
    for a in (bx, cx):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_lende.png", dpi=200)
    print("wrote", OUT / "fig_lende.png")


if __name__ == "__main__":
    main()
