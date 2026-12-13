"""OpenStreetMap basemap helpers for the map figures of the ORSP manuscript (imported by make_orsp_maps.py).

LaDe coordinates are GCJ-02 (China's offset datum, not WGS-84): at the densest pickup clusters of Yantai and Shanghai the raw
points sit on roads, rail and parks of the OSM basemap and about 470 m (Yantai) east / 100 m north of where the points fall once the
standard GCJ-02 -> WGS-84 inverse is applied, after which they fall inside residential blocks.  All map coordinates are therefore
converted with gcj02_to_wgs84 and then projected to Web Mercator (EPSG:3857).  Costs and distances of the model are untouched: only
the drawing is converted.

Tiles: OpenStreetMap standard style (tile.openstreetmap.org), faded towards white so that data marks stay readable.  (The CARTO
Positron tiles now return an "API key required" watermark, so they are not used.)  Tiles are cached outside the repository
(env ORSP_TILE_CACHE, default <scratch>/tiles) and not committed; one run fetches a few dozen tiles.
"""
import math
import os

import numpy as np

_A = 6378245.0
_EE = 0.00669342162296594323
_R = 6378137.0
CACHE = os.environ.get("ORSP_TILE_CACHE", "/tmp/claude-0/-home-user-stochastic-vrp/62ca2154-2fa7-56db-bbd2-e6245b74dd55/scratchpad/tiles")
ATTRIBUTION = "© OpenStreetMap contributors"


def _tlat(x, y):
    r = -100 + 2 * x + 3 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
    r = r + (20 * np.sin(6 * x * np.pi) + 20 * np.sin(2 * x * np.pi)) * 2 / 3
    r = r + (20 * np.sin(y * np.pi) + 40 * np.sin(y / 3 * np.pi)) * 2 / 3
    return r + (160 * np.sin(y / 12 * np.pi) + 320 * np.sin(y * np.pi / 30)) * 2 / 3


def _tlng(x, y):
    r = 300 + x + 2 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
    r = r + (20 * np.sin(6 * x * np.pi) + 20 * np.sin(2 * x * np.pi)) * 2 / 3
    r = r + (20 * np.sin(x * np.pi) + 40 * np.sin(x / 3 * np.pi)) * 2 / 3
    return r + (150 * np.sin(x / 12 * np.pi) + 300 * np.sin(x / 30 * np.pi)) * 2 / 3


def wgs84_to_gcj02(lng, lat):
    """The published (approximate) WGS-84 -> GCJ-02 offset formula."""
    lng, lat = np.asarray(lng, float), np.asarray(lat, float)
    dlat, dlng = _tlat(lng - 105.0, lat - 35.0), _tlng(lng - 105.0, lat - 35.0)
    rad = lat / 180.0 * np.pi
    m = 1 - _EE * np.sin(rad) ** 2
    s = np.sqrt(m)
    dlat = dlat * 180.0 / ((_A * (1 - _EE)) / (m * s) * np.pi)
    dlng = dlng * 180.0 / (_A / s * np.cos(rad) * np.pi)
    return lng + dlng, lat + dlat


def gcj02_to_wgs84(lng, lat, iters=6):
    """Inverse of wgs84_to_gcj02 by fixed-point iteration (error well below a metre)."""
    lng, lat = np.asarray(lng, float), np.asarray(lat, float)
    x, y = lng.copy(), lat.copy()
    for _ in range(iters):
        gx, gy = wgs84_to_gcj02(x, y)
        x, y = x + (lng - gx), y + (lat - gy)
    return x, y


def mercator(lng, lat):
    lng, lat = np.asarray(lng, float), np.asarray(lat, float)
    return _R * np.deg2rad(lng), _R * np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))


def lnglat_to_merc(points):
    """(N, 2) array of GCJ-02 (lng, lat) -> (N, 2) Web Mercator metres of the WGS-84 position."""
    p = np.atleast_2d(np.asarray(points, float))
    x, y = gcj02_to_wgs84(p[:, 0], p[:, 1])
    X, Y = mercator(x, y)
    return np.column_stack([X, Y])


def merc_lat(Y):
    return float(np.rad2deg(2 * np.arctan(np.exp(Y / _R)) - np.pi / 2))


def square_limits(P, pad_frac, min_span):
    """Square window (Web Mercator metres) around the points P with a relative padding and a minimum width."""
    cx, cy = (P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2
    half = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), min_span) * (0.5 + pad_frac)
    return cx - half, cx + half, cy - half, cy + half


def draw_basemap(ax, xlim, ylim, ground_px=900, zoom_max=17, fade=0.38, desat=0.55):
    """Tile image under the data, extent = (xlim, ylim) in Web Mercator metres; the axes must already have a square box.
    Zoom is chosen so that the tile pixel size is about the print resolution (ground_px pixels across the panel)."""
    import contextily as cx
    import contextily.tile as ct
    ct.USER_AGENT = "ResearchFigureScript/1.0 (academic figure, one run, low volume)"
    cx.set_cache_dir(CACHE)
    lat = merc_lat(0.5 * (ylim[0] + ylim[1]))
    ground = (xlim[1] - xlim[0]) * math.cos(math.radians(lat))          # metres across the panel
    z = int(min(zoom_max, max(3, math.ceil(math.log2(156543.03 * math.cos(math.radians(lat)) * ground_px / ground)))))
    img, ext = cx.bounds2img(xlim[0], ylim[0], xlim[1], ylim[1], zoom=z, source=cx.providers.OpenStreetMap.Mapnik, ll=False)
    a = img[..., :3].astype(float) / 255.0
    g = a.mean(axis=2, keepdims=True)
    a = desat * g + (1 - desat) * a                    # keep a little colour (water, parks)
    a = (1 - fade) * a + fade                           # fade towards white
    ax.imshow(a, extent=ext, origin="upper", interpolation="bilinear", zorder=0, aspect="equal")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return z


def finish_axes(ax, bar_km, loc="lower right", fontsize=6):
    """No ticks, thin frame, scale bar of bar_km ground kilometres (Mercator metres are stretched by 1/cos(lat)), attribution."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_color("#666666")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lat = merc_lat(0.5 * (y0 + y1))
    L = bar_km * 1000.0 / math.cos(math.radians(lat))
    fx, fy = 0.04 * (x1 - x0), 0.05 * (y1 - y0)
    bx, by = x1 - fx - L, y0 + fy
    box = dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.8)
    ax.plot([bx, bx + L], [by, by], color="#191919", lw=1.6, solid_capstyle="butt", zorder=9)
    ax.text(bx + L / 2, by + 0.015 * (y1 - y0), f"{bar_km:g} km", ha="center", va="bottom", fontsize=fontsize, zorder=9, bbox=box)
    ax.text(x0 + 0.02 * (x1 - x0), y0 + 0.012 * (y1 - y0), ATTRIBUTION, ha="left", va="bottom", fontsize=4.6, color="#444444",
            zorder=9, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.75))


def nice_bar(span_ground_km):
    return min((v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if v >= span_ground_km / 5.5), default=50)
