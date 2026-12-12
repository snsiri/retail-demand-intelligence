"""Download UCI Online Retail II (~45 MB zip, CC BY 4.0) into data/raw/.

    python scripts/download_data.py

Streams to disk and resumes with HTTP Range requests, because the UCI server often drops
long transfers part-way.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
Chen, D. (2019). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
"""
from __future__ import annotations

import http.client
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CHUNK = 1 << 20
MAX_ATTEMPTS = 10


def _download(url: str, dest: Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "retail-intelligence-downloader/1.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                total = resp.headers.get("Content-Length")
                total = int(total) + have if total else None
                with open(part, "ab") as fh:
                    while chunk := resp.read(CHUNK):
                        fh.write(chunk)
                        done = fh.tell()
                        msg = f"{done / 1e6:6.1f} MB" + (f" / {total / 1e6:.1f} MB" if total else "")
                        print(f"\r  {msg}", end="", flush=True)
            print()
            if total is None or part.stat().st_size >= total:
                part.replace(dest)
                return
        except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            print(f"\n  attempt {attempt} interrupted ({type(exc).__name__}); resuming...")
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Download failed after {MAX_ATTEMPTS} attempts; partial file kept at {part}")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "online_retail_II.xlsx"
    if target.exists():
        print(f"Already present: {target}")
        return 0
    archive = RAW / "online_retail_ii.zip"
    if not archive.exists():
        print(f"Downloading {URL}")
        _download(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
        target.write_bytes(zf.read(member))
    archive.unlink()
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB). Now run: python -m src.pipeline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
