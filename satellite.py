"""Free Sentinel-2 imagery for the Projects tab.

Scenes come from the public Sentinel-2 L2A archive on AWS (Element 84 Earth Search STAC,
no key needed). Each scene is read only around the project site (cloud-optimised GeoTIFF
windows), so one image is a few hundred KB of download.

    scenes(lat, lon)          -> recent scenes that are clear over the site, newest first
    image(href, lat, lon)     -> RGB numpy array of the site from one scene
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

STAC = "https://earth-search.aws.element84.com/v1/search"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="30")
# Scene classification classes that hide the ground: cloud shadow, medium/high cloud, cirrus.
CLOUDY = (3, 8, 9, 10)


def _bbox(lat: float, lon: float, half_km: float) -> tuple[float, float, float, float]:
    dlat = half_km / 111.0
    dlon = half_km / (111.0 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _window(src, bbox):
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    b = transform_bounds("EPSG:4326", src.crs, *bbox)
    return from_bounds(*b, src.transform).round_offsets().round_lengths()


def search(lat: float, lon: float, days: int = 400, max_cloud: float = 60, limit: int = 60,
           until_days: int = 0) -> list[dict]:
    now = datetime.now(timezone.utc)
    since = (now - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
    until = (now - timedelta(days=until_days)).strftime("%Y-%m-%dT23:59:59Z") if until_days else ".."
    body = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{since}/{until}", "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "sortby": [{"field": "properties.datetime", "direction": "desc"}], "limit": limit,
            "fields": {"include": ["properties.datetime", "properties.eo:cloud_cover", "assets.visual", "assets.scl"]}}
    r = requests.post(STAC, json=body, timeout=40)
    r.raise_for_status()
    out = []
    for it in r.json().get("features", []):
        a = it.get("assets", {})
        if "visual" in a and "scl" in a:
            out.append({"date": it["properties"]["datetime"][:10], "tile_cloud": it["properties"].get("eo:cloud_cover"),
                        "visual": a["visual"]["href"], "scl": a["scl"]["href"]})
    return out


def _site_cloud(item: dict, bbox) -> tuple[float, float]:
    """(cloud share, no-data share) over the site, from the 20 m scene classification layer."""
    import rasterio
    try:
        with rasterio.Env(**GDAL_ENV), rasterio.open(item["scl"]) as src:
            scl = src.read(1, window=_window(src, bbox), boundless=True, fill_value=0)
    except Exception:
        return 1.0, 1.0
    if scl.size == 0:
        return 1.0, 1.0
    return float(np.isin(scl, CLOUDY).mean()), float((scl == 0).mean())


def scenes(lat: float, lon: float, half_km: float = 3.0, days: int = 400,
           max_site_cloud: float = 0.15, workers: int = 12) -> list[dict]:
    """Clear scenes over the site, newest first, one per date: the last ~4 months plus a window
    around one year earlier (for the before / after comparison). Checking every pass of a full
    year takes too long for a page view."""
    bbox = _bbox(lat, lon, half_km)
    items = search(lat, lon, 120, limit=24)
    if days > 300:
        items += search(lat, lon, days, limit=16, until_days=max(days - 90, 300))
    with ThreadPoolExecutor(workers) as ex:
        checks = list(ex.map(lambda it: _site_cloud(it, bbox), items))
    best: dict[str, dict] = {}
    for it, (cloud, nodata) in zip(items, checks):
        if cloud <= max_site_cloud and nodata <= 0.05:
            it = {**it, "site_cloud": round(cloud, 3)}
            if it["date"] not in best or cloud < best[it["date"]]["site_cloud"]:
                best[it["date"]] = it
    return sorted(best.values(), key=lambda s: s["date"], reverse=True)


def image(href: str, lat: float, lon: float, half_km: float = 3.0, max_px: int = 700) -> np.ndarray:
    """RGB uint8 array (rows, cols, 3) of the site, contrast-stretched for display."""
    import rasterio
    from rasterio.enums import Resampling
    bbox = _bbox(lat, lon, half_km)
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        win = _window(src, bbox)
        scale = min(1.0, max_px / max(win.width, win.height))
        shape = (3, max(1, int(win.height * scale)), max(1, int(win.width * scale)))
        arr = src.read(window=win, out_shape=shape, boundless=True, fill_value=0,
                       resampling=Resampling.bilinear).astype(np.float32)
    valid = arr.sum(0) > 0
    if valid.any():                                    # gentle 1–99 % stretch, same for all bands
        lo, hi = np.percentile(arr[:, valid], [1, 99.5])
        arr = (arr - lo) / max(hi - lo, 1.0)
    arr = np.clip(arr, 0, 1) ** 0.9
    return (arr.transpose(1, 2, 0) * 255).astype(np.uint8)
