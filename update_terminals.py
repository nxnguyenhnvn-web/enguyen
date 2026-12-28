"""Reads the monthly Excel file from data/excel/ into data/container_volume.csv.

Run by .github/workflows/update_terminals.yml whenever an .xlsx is uploaded to data/excel/.
The sheet needs the columns Date, Region, Company, Port, Total throughput (one row per terminal and month).
Months already on the site are corrected if the file has other figures; months missing from the file are kept.
When any check fails nothing is saved and the run fails, so GitHub sends an e-mail.
A file that was read is deleted from the folder.
"""
from __future__ import annotations

import csv
import io
import os
import sys
import unicodedata
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import openpyxl

DATA = Path(__file__).parent / "data"
OUT, REGION, INBOX = DATA / "container_volume.csv", DATA / "container_region.csv", DATA / "excel"
COLS = ["date", "region", "company", "port", "total throughput"]
R, L, D, S, C = "Hải Phòng river", "Lạch Huyện", "Đà Nẵng", "HCMC, Đồng Nai, Bình Dương", "Cái Mép – Thị Vải"
PORTS = {  # name in the Excel file: (name on the site, cluster). Add a line here for a new terminal.
    "Hai Phong (Chùa Vẽ+Tân Vũ)": ("Chùa Vẽ + Tân Vũ", R), "Green": ("Green Port", R), "VIP Green": ("VIP Green Port", R),
    "Đình Vũ": ("Đình Vũ", R), "Nam Hải Đình Vũ": ("Nam Hải Đình Vũ", R), "Nam Đình Vũ": ("Nam Đình Vũ", R),
    "Tân Cảng 128 Hải Phòng": ("Tân Cảng 128", R), "PTSC Đình Vũ": ("PTSC Đình Vũ", R),
    "HICT (Lạch Huyện 1&2)": ("HICT (Lạch Huyện 1–2)", L), "HTIT (Lạch Huyện 3&4)": ("HTIT (Lạch Huyện 3–4)", L),
    "HHIT (Lạch Huyện 5&6)": ("HHIT (Lạch Huyện 5–6)", L),
    "Da Nang": ("Đà Nẵng (Tiên Sa)", D),
    "Binh Duong": ("Bình Dương", S), "Đồng Nai": ("Đồng Nai", S), "Sai Gon": ("Sài Gòn", S), "Ben Nghe": ("Bến Nghé", S),
    "Tan Cang - Hiệp Phước (*)": ("Tân Cảng Hiệp Phước", S), "Tan Cang - Cat Lai": ("Cát Lái", S), "VICT": ("VICT", S),
    "Lotus": ("Lotus", S), "Phước Long PIP - Bến phao": ("Phước Long (buoys)", S), "ITC- Phú Hữu": ("ITC Phú Hữu", S),
    "Phước An": ("Phước An", S),
    "Tân Cảng - TCIT": ("TCIT", C), "Tân Cảng - TCCT": ("TCIT", C), "Tân Cảng - TCTT (TCOT cũ)": ("TCTT", C),
    "CMIT": ("CMIT", C), "SSIT": ("SSIT", C), "GEMALINK (*)": ("Gemalink", C)}
SKIP = {"spct"}                                                  # listed in the file, handles no containers
LATE = {"VICT", "Bến Nghé", "Sài Gòn", "Lotus"}                  # rows before 2023 are missing or swapped
GROUPS = {"North": (R, L), "South Central": (D,), "HCMC, Đồng Nai": (S,), "Cái Mép – Thị Vải": (C,)}


def _norm(x) -> str:
    return " ".join(unicodedata.normalize("NFC", str(x if x is not None else "")).split())


def _key(x) -> str:
    return _norm(x).lower().replace(" ", "")


NAMES = {_key(k): v for k, v in PORTS.items()}


def read(path: Path, today: date) -> dict[tuple[str, str], tuple[str, str, int]]:
    """{(month, terminal): (cluster, company, teu)}; ValueError with every problem found."""
    book = openpyxl.load_workbook(io.BytesIO(path.read_bytes()), data_only=True, read_only=True)
    for sheet in book.worksheets:
        rows = sheet.iter_rows(values_only=True)
        for n, head in enumerate(rows, 1):                       # the heading may sit a few lines down
            names = [_norm(c).lower() for c in head]
            if all(c in names for c in COLS) or n >= 10:
                break
        else:
            continue
        if all(c in names for c in COLS):
            at = [names.index(c) for c in COLS]
            break
    else:
        raise ValueError("no sheet with the columns Date, Region, Company, Port, Total throughput")
    out, seen, bad = defaultdict(int), {}, []
    who = {}
    for i, r in enumerate(rows, n + 1):
        r = list(r) + [None] * (max(at) + 1 - len(r))
        day, _, company, port, teu = (r[k] for k in at)
        if day is None and not _norm(port):
            continue
        if not isinstance(day, (datetime, date)):
            bad.append(f"row {i}: the date is empty or not a date ({day!r}); open the file in Excel, save it and try again")
            continue
        month = f"{day.year}-{day.month:02d}"
        if not "2020-01" <= month <= f"{today.year}-{today.month:02d}":
            bad.append(f"row {i}: month {month} is out of range")
            continue
        if _key(port) in SKIP:
            continue
        if _key(port) not in NAMES:
            bad.append(f"row {i}: terminal {_norm(port)!r} is not known to the site")
            continue
        if teu is None or teu == "" or teu == 0:                 # 0 or empty = not reported
            continue
        if isinstance(teu, bool) or not isinstance(teu, (int, float)) or not 0 < teu < 2_000_000:
            bad.append(f"row {i}: {_norm(port)} {month} has the figure {teu!r}")
            continue
        if (month, _key(port)) in seen:
            bad.append(f"row {i}: {_norm(port)} {month} is already in row {seen[month, _key(port)]}")
            continue
        seen[month, _key(port)] = i
        name, cluster = NAMES[_key(port)]
        if name in LATE and month < "2023-01":
            continue
        out[month, name] += teu
        who[month, name] = (cluster, "SGP" if name == "Bến Nghé" else _norm(company))
    if bad:
        raise ValueError("\n".join(bad[:15] + ([f"... and {len(bad) - 15} more"] if len(bad) > 15 else [])))
    if not out:
        raise ValueError("no figures in the file")
    return {k: (*who[k], round(v)) for k, v in out.items()}


def check(new: dict, old: dict, regions: dict) -> tuple[list[str], list[str]]:
    """(problems that stop the update, remarks)."""
    stop, note = [], []
    have = sorted({m for m, _ in old})
    for month in sorted({m for m, _ in new} - set(have)):
        now = {p: v[2] for (m, p), v in new.items() if m == month}
        before = {p: v[2] for (m, p), v in old.items() if m == have[-1]}
        gone = sorted(set(before) - set(now))
        if len(gone) > len(before) * .15:
            stop.append(f"{month}: {len(gone)} terminals have no figure: {', '.join(gone)}")
        elif gone:
            note.append(f"{month}: no figure for {', '.join(gone)}")
        for p, v in now.items():
            if p in before and before[p] > 5000 and not .5 < v / before[p] < 2:
                note.append(f"{month}: {p} went from {before[p]:,} to {v:,} TEU, please check")
        if not any(m == month for m, _ in regions):
            note.append(f"{month}: no national report yet, so the sum could not be compared")
    both = [k for k in new if k in old]
    moved = [k for k in both if new[k][2] != old[k][2]]
    large = [k for k in moved if not .8 < new[k][2] / old[k][2] < 1.25]
    if len(large) > max(10, len(both) * .02):
        stop.append(f"{len(large)} figures already on the site differ by more than 20%; the months may be mixed up")
    for m, p in moved[:20]:
        note.append(f"corrected {p} {m}: {old[m, p][2]:,} to {new[m, p][2]:,} TEU")
    if len(moved) > 20:
        note.append(f"... and {len(moved) - 20} more corrections")
    for (month, region), total in sorted(regions.items()):       # terminals may not exceed VPA's figure or fall far below it
        if region not in GROUPS or not any(m == month for m, _ in new):
            continue
        part = sum(v[2] for (m, _), v in {**old, **new}.items() if m == month and v[0] in GROUPS[region])
        if not .8 <= part / total <= 1.02:
            stop.append(f"{month} {region}: terminals add up to {part:,} TEU, the national report says {total:,}")
    return stop, note


def load() -> tuple[dict, dict]:
    with OUT.open(encoding="utf-8", newline="") as f:
        old = {(x["month"], x["port"]): (x["cluster"], x["company"], int(x["teu"])) for x in csv.DictReader(f)}
    with REGION.open(encoding="utf-8", newline="") as f:
        regions = {(x["month"], x["region"]): int(x["teu"]) for x in csv.DictReader(f)}
    return old, regions


def save(data: dict):
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["month", "cluster", "port", "company", "teu"])
        w.writerows([m, c, p, k, t] for m, c, p, k, t in sorted((m, c, p, k, t) for (m, p), (c, k, t) in data.items()))


def main() -> int:
    files = sorted(p for p in INBOX.glob("*.xls*") if not p.name.startswith("~$"))
    log, failed = [], False
    todo = []
    for p in files:
        try:
            if p.suffix.lower() not in (".xlsx", ".xlsm"):
                raise ValueError("save the file as .xlsx first")
            new = read(p, date.today())
            todo.append((max(m for m, _ in new), p, new))
        except Exception as e:                                   # also files openpyxl cannot open
            failed = True
            log += [f"### Not saved: {p.name}", *(f"- {x}" for x in str(e).split("\n"))]
    for _, p, new in sorted(todo, key=lambda x: (x[0], x[1].name)):
        old, regions = load()
        stop, note = check(new, old, regions)
        if stop:
            failed = True
            log += [f"### Not saved: {p.name}", *(f"- {x}" for x in stop + note)]
            continue
        merged = {**old, **new}
        added = sorted({m for m, _ in new} - {m for m, _ in old})
        if merged != old:
            save(merged)
        p.unlink()
        log += [f"### {'Saved' if merged != old else 'Nothing new'}: {p.name}",
                f"- new months: {', '.join(added) or 'none'}", *(f"- {x}" for x in note)]
    text = "\n".join(log) or "No Excel file in data/excel/."
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
