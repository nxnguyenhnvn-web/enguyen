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


# ------------------------------------------------------------------ land-cover trend (Sentinel-2 SCL)
def land_trend(lat: float, lon: float, half_km: float = 3.0, months: int = 36, workers: int = 16) -> list[dict]:
    """Monthly share of the site that is water / vegetation / bare-or-built, from the Sentinel-2
    scene classification (20 m). One clear scene per month, oldest first. Rough: turbid water
    and fresh sand fill are sometimes mixed up."""
    import rasterio
    bbox = _bbox(lat, lon, half_km)
    items = []
    for start, end in ((months * 31, months * 31 // 2), (months * 31 // 2, 0)):     # two pages of results
        items += search(lat, lon, start, max_cloud=40, limit=150, until_days=end)

    def shares(it):
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(it["scl"]) as src:
                scl = src.read(1, window=_window(src, bbox), boundless=True, fill_value=0)
        except Exception:
            return None
        valid = scl[~np.isin(scl, (0, 1) + CLOUDY)]
        if scl.size == 0 or valid.size < 0.9 * scl.size:          # >10% cloud / no data over the site
            return None
        n = valid.size
        return {"date": it["date"], "water": float((valid == 6).sum() / n),
                "vegetation": float((valid == 4).sum() / n), "built": float((valid == 5).sum() / n)}

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(shares, items) if r]
    by_month: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["date"]):
        by_month[r["date"][:7]] = r                                  # keep the last clear scene of each month
    return list(by_month.values())


# ------------------------------------------------------------------ Esri Wayback (high resolution)
WAYBACK_CFG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
UA = {"User-Agent": "Mozilla/5.0 (enguyen project tracker)"}


def wayback_captures(lat: float, lon: float, years: int = 6, workers: int = 16) -> list[dict]:
    """Distinct high-resolution photos (capture date, resolution, provider) of the site in the Esri
    World Imagery archive, newest first, each with the archive release that shows it."""
    import re
    cfg = requests.get(WAYBACK_CFG, headers=UA, timeout=30).json()
    rel = sorted(({"id": k, "date": re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1),
                   "url": v["itemURL"], "meta": v["metadataLayerUrl"]} for k, v in cfg.items()),
                 key=lambda r: r["date"], reverse=True)
    cutoff = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    rel = [r for r in rel if r["date"] >= cutoff][::2]                  # releases are ~monthly; photos change rarely

    def capture(r):
        for lid in (4, 3, 5, 2, 6, 1, 7, 0, 8):                     # metadata layer per zoom band; 4 ≈ sub-metre
            try:
                j = requests.get(f"{r['meta']}/{lid}/query", headers=UA, timeout=20, params={
                    "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects", "outFields": "SRC_DATE,SRC_RES,NICE_DESC",
                    "returnGeometry": "false", "f": "json"}).json()
            except Exception:
                continue
            if j.get("features"):
                a = j["features"][0]["attributes"]
                return {"captured": str(a.get("SRC_DATE")), "res": a.get("SRC_RES"), "by": a.get("NICE_DESC")}
        return None

    with ThreadPoolExecutor(workers) as ex:
        caps = list(ex.map(capture, rel))
    out: dict[str, dict] = {}
    for r, c in zip(rel, caps):                                       # newest release first
        if c and c["captured"] and c["captured"] not in out:
            d = c["captured"]
            out[d] = {**c, "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}", "release": r["id"], "url": r["url"]}
    return sorted(out.values(), key=lambda c: c["date"], reverse=True)


def _tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def wayback_image(url: str, lat: float, lon: float, half_km: float = 2.5, max_px: int = 1400) -> np.ndarray:
    """Stitch Esri Wayback tiles of one archive release around the site into an RGB array."""
    from io import BytesIO
    from PIL import Image
    z = 17 if half_km <= 1.3 else 16
    w, s, e, n = _bbox(lat, lon, half_km)
    x0, y0 = _tile_xy(n, w, z)
    x1, y1 = _tile_xy(s, e, z)
    tiles = [(tx, ty) for ty in range(int(y0), int(y1) + 1) for tx in range(int(x0), int(x1) + 1)]

    def get(t):
        tx, ty = t
        try:
            r = requests.get(url.replace("{level}", str(z)).replace("{row}", str(ty)).replace("{col}", str(tx)),
                             headers=UA, timeout=30)
            return t, Image.open(BytesIO(r.content)).convert("RGB")
        except Exception:
            return t, None

    canvas = Image.new("RGB", ((int(x1) - int(x0) + 1) * 256, (int(y1) - int(y0) + 1) * 256), (14, 17, 23))
    with ThreadPoolExecutor(16) as ex:
        for (tx, ty), im in ex.map(get, tiles):
            if im is not None:
                canvas.paste(im, ((tx - int(x0)) * 256, (ty - int(y0)) * 256))
    crop = canvas.crop((int((x0 - int(x0)) * 256), int((y0 - int(y0)) * 256),
                        int((x1 - int(x0)) * 256), int((y1 - int(y0)) * 256)))
    if max(crop.size) > max_px:
        crop.thumbnail((max_px, max_px))
    return np.asarray(crop)


# ------------------------------------------------------------------ Sentinel-1 radar (sees through cloud)
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"


def radar_scenes(lat: float, lon: float, days: int = 400, limit: int = 60) -> list[dict]:
    """Sentinel-1 radar passes over the site (Microsoft Planetary Computer, terrain-corrected), newest
    first, one per date. Radar sees through cloud: useful in the rainy season."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
    body = {"collections": ["sentinel-1-rtc"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{since}/..", "sortby": [{"field": "datetime", "direction": "desc"}], "limit": limit}
    r = requests.post(PC_STAC, json=body, timeout=40)
    r.raise_for_status()
    out: dict[str, dict] = {}
    for it in r.json().get("features", []):
        d = it["properties"]["datetime"][:10]
        if "vv" in it.get("assets", {}) and d not in out:
            out[d] = {"date": d, "vv": it["assets"]["vv"]["href"]}
    return list(out.values())


def radar_image(href: str, lat: float, lon: float, half_km: float = 3.0, max_px: int = 700) -> np.ndarray:
    """Grey-scale radar backscatter (VV, dB) of the site: bright = structures / rough land, dark = calm water."""
    import rasterio
    from rasterio.enums import Resampling
    signed = requests.get(PC_SIGN, params={"href": href}, timeout=30).json()["href"]
    bbox = _bbox(lat, lon, half_km)
    env = {k: v for k, v in GDAL_ENV.items() if k != "CPL_VSIL_CURL_ALLOWED_EXTENSIONS"}   # file is .tiff
    with rasterio.Env(**env), rasterio.open(signed) as src:
        win = _window(src, bbox)
        scale = min(1.0, max_px / max(win.width, win.height))
        arr = src.read(1, window=win, boundless=True, fill_value=0, resampling=Resampling.bilinear,
                       out_shape=(max(1, int(win.height * scale)), max(1, int(win.width * scale)))).astype(np.float32)
    db = 10 * np.log10(np.clip(arr, 1e-4, None))
    g = np.clip((db + 25) / 25, 0, 1)                                  # -25 dB … 0 dB
    g = (g * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)
