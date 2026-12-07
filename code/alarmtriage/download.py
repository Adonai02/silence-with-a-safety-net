"""Manifest-driven, resumable, SHA256-verified parallel downloader for PhysioNet.

PhysioNet intermittently answers 502, so every file is retried with exponential
backoff. Re-running resumes: files already on disk with a matching hash are skipped.
"""
from __future__ import annotations

import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import requests

log = logging.getLogger(__name__)
UA = {"User-Agent": "alarmtriage-research-downloader/0.1 (python-requests)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_text(url: str, tries: int = 6) -> str:
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.text
            log.warning("GET %s -> %s", url, r.status_code)
        except requests.RequestException as e:  # pragma: no cover - network
            log.warning("GET %s failed: %s", url, e)
        time.sleep(2 ** i)
    raise RuntimeError(f"could not fetch {url}")


def parse_manifest(text: str) -> list[tuple[str, str]]:
    """Return [(sha256, relative_path)] from a SHA256SUMS file (1 or 2 spaces)."""
    out = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and len(parts[0]) == 64:
            out.append((parts[0], parts[1]))
    return out


def fetch_one(base_url: str, rel: str, digest: str, dest_root: Path, tries: int = 5) -> tuple[str, bool, str]:
    dest = dest_root / rel
    if dest.exists() and sha256(dest) == digest:
        return rel, True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = ""
    for i in range(tries):
        try:
            with requests.get(base_url + rel, headers=UA, timeout=180, stream=True) as r:
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}"
                    raise requests.RequestException(last)
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            if sha256(tmp) != digest:
                last = "sha256 mismatch"
                raise requests.RequestException(last)
            tmp.replace(dest)
            return rel, True, "downloaded"
        except requests.RequestException as e:
            last = str(e) or last
            time.sleep(min(60, 2 ** i))
    if tmp.exists():
        tmp.unlink()
    return rel, False, last


def download(
    base_url: str,
    manifest: list[tuple[str, str]],
    dest_root: Path,
    workers: int = 8,
    progress_every: int = 250,
    printer: Callable[[str], None] = print,
) -> list[tuple[str, str]]:
    """Download every (sha, rel) in manifest. Returns list of (rel, error) failures."""
    dest_root.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[str, str]] = []
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, base_url, rel, sha, dest_root) for sha, rel in manifest]
        for fut in as_completed(futs):
            rel, ok, msg = fut.result()
            done += 1
            if not ok:
                failed.append((rel, msg))
            if done % progress_every == 0 or done == len(manifest):
                printer(f"[{dest_root.name}] {done}/{len(manifest)} files, {len(failed)} failed, {time.time() - t0:.0f}s")
    fail_file = dest_root / "_failed.txt"
    if failed:
        fail_file.write_text("\n".join(f"{r}\t{m}" for r, m in failed) + "\n")
    elif fail_file.exists():
        fail_file.unlink()
    return failed
