"""Adds new monthly container totals by region to data/container_region.csv.

Run by .github/workflows/update_volume.yml. Reads the monthly report that the Vietnam Seaports Association (VPA)
publishes on its website. A report is only saved when its regions add up to its own total and its growth figures match;
otherwise the file is left alone and the run fails, so GitHub sends an e-mail.
Terminal figures (container_volume.csv) are not public by month and are not touched here.
"""
from __future__ import annotations

import csv
import html
import re
import sys
import unicodedata
from pathlib import Path

import requests

OUT = Path(__file__).parent / "data" / "container_region.csv"
API = "https://www.vpa.org.vn/vn/wp-json/wp/v2/posts"
HEAD = {"User-Agent": "Mozilla/5.0 (compatible; container-volume-bot)"}
REGIONS = {"Miền Bắc": "North", "Bắc Trung Bộ": "North Central", "Nam Trung Bộ": "South Central",
           "Đông Nam Bộ": "HCMC, Đồng Nai", "Cái Mép – Thị Vải": "Cái Mép – Thị Vải",
           "Đồng bằng sông Cửu Long": "Mekong Delta"}
NUM = r"\d{1,3}(?:\.\d{3})+"
LINK = re.compile(r'href="(https?://(?:www\.)?vpa\.org\.vn/[^"]+/uploads/[^"]+\.html)"', re.I)


def _text(page: str) -> str:
    page = re.sub(r"(?s)<(style|script).*?</\1>", " ", page)
    page = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", page)).replace("−", "-")


def parse(page: str) -> tuple[str, dict[str, tuple[int, int]]]:
    """(month, {region: (teu, teu a year earlier)}); ValueError when anything does not add up."""
    t = _text(page)
    m = re.search(r"Sản lượng container tháng (\d{1,2}) năm (20\d\d)", t, re.I)
    if not m:
        raise ValueError("no month in the title")
    month = f"{m[2]}-{int(m[1]):02d}"
    total = re.search(rf"Sản lượng tháng {int(m[1])}/{m[2]}\D[^%]*?({NUM}) TEU", t)
    if not total:
        raise ValueError("no national total")
    rows = {}
    for vn, en in REGIONS.items():
        # name, new figure, figure a year earlier, growth
        r = re.search(rf"{re.escape(vn)}(?:(?!{NUM}).){{1,90}}?({NUM}) ({NUM}) ([+-]\d+,\d+)%", t)
        if not r:
            raise ValueError(f"no figures for {vn}")
        new, old = (int(r[i].replace(".", "")) for i in (1, 2))
        if abs((new / old - 1) * 100 - float(r[3].replace(",", "."))) > .02:
            raise ValueError(f"growth of {vn} does not match its figures")
        rows[en] = (new, old)
    if sum(v[0] for v in rows.values()) != int(total[1].replace(".", "")):
        raise ValueError("regions do not add up to the national total")
    return month, rows


def reports() -> list[str]:
    """Links to the report files in VPA's latest posts about container volume."""
    r = requests.get(API, headers=HEAD, timeout=60, params={
        "search": "sản lượng container tháng", "per_page": 15, "orderby": "date", "_fields": "link,content"})
    r.raise_for_status()
    links = []
    for post in r.json():
        for u in LINK.findall(post["content"]["rendered"]):
            if re.search("container", u, re.I) and u not in links:
                links.append(u)
    return links


def main() -> int:
    with OUT.open(encoding="utf-8", newline="") as f:
        data = {(x["month"], x["region"]): (int(x["teu"]), int(x["teu_year_ago"])) for x in csv.DictReader(f)}
    before, bad = dict(data), []
    links = reports()
    print(len(links), "report(s) found; latest month on file:", max(k[0] for k in data))
    for u in links:
        try:
            r = requests.get(u, headers=HEAD, timeout=60)
            r.raise_for_status()
            month, rows = parse(r.content.decode("utf-8"))
        except (ValueError, requests.RequestException) as e:
            print("cannot use", u, "-", e)
            bad.append(u)
            continue
        print("ok", month, f"{sum(v[0] for v in rows.values()):,} TEU", u)
        data.update({(month, k): v for k, v in rows.items()})
    if data != before:
        with OUT.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["month", "region", "teu", "teu_year_ago"])
            w.writerows([m, r, *v] for (m, r), v in sorted(data.items(), key=lambda x: x[0][0]))
        print("saved")
    else:
        print("nothing new")
    return 1 if bad or not links else 0


if __name__ == "__main__":
    sys.exit(main())
