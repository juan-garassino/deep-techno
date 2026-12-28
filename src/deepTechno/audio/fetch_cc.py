"""Fetch a small set of Creative-Commons techno tracks from MTG-Jamendo.

    python -m deepTechno.audio.fetch_cc --n-tracks 8

MTG-Jamendo (https://github.com/MTG/mtg-jamendo-dataset) serves audio only as
100 uncompressed TAR archives of about 1.5 GB each (``raw_30s/audio-low``:
mono MP3, track ``<id>`` lives in archive ``id % 100`` as ``NN/<id>.low.mp3``).
To stay small this script never downloads an archive. It reads the genre tags
from ``data/autotagging_genre.tsv``, then walks one archive's 512-byte member
headers with HTTP range requests and downloads only the wanted members (by
default only the first ``--max-track-mb`` of each MP3, which still decodes).

Audio licences are Creative Commons and differ per track (see
``data/audio_licenses.txt`` in the dataset repo); the dataset is for
non-commercial research use. ``tracks.csv`` next to the audio records the ids.

Every network failure is non-fatal: the script keeps what it has and exits 0.
"""
from __future__ import annotations

import argparse
import csv
import http.client
import os
import time
import urllib.parse
import urllib.request
from collections import Counter

TSV_URL = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/autotagging_genre.tsv"
TAR_URL = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/raw_30s_audio-low-{:02d}.tar"
LICENSES_URL = "https://github.com/MTG/mtg-jamendo-dataset/blob/master/data/audio_licenses.txt"
BLOCK = 512


def parse_genre_tsv(path: str) -> dict[int, dict]:
    """``autotagging_genre.tsv`` -> ``{track_id: {"path", "duration", "tags"}}``. Skips broken lines."""
    tracks = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        next(fh, None)
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 6 or not cols[0].startswith("track_"):
                continue
            try:
                track_id, duration = int(cols[0][6:]), float(cols[4])
            except ValueError:
                continue
            tags = tuple(t.split("---", 1)[1] for t in cols[5:] if t.startswith("genre---"))
            tracks[track_id] = {"path": cols[3], "duration": duration, "tags": tags}
    return tracks


def select_tracks(tracks: dict[int, dict], tags: tuple[str, ...]) -> dict[int, dict]:
    wanted = set(tags)
    return {tid: info for tid, info in tracks.items() if wanted & set(info["tags"])}


def parse_tar_header(block: bytes) -> tuple[str, int, bool] | None:
    """One 512-byte TAR header -> (member name, size in bytes, is regular file). None at the end marker."""
    if len(block) < BLOCK or not block.strip(b"\0"):
        return None
    name = block[:100].split(b"\0", 1)[0].decode("utf-8", errors="replace")
    size = int(block[124:136].strip(b"\0 ") or b"0", 8)
    return name, size, block[156:157] in (b"0", b"\0")


def next_header_offset(offset: int, size: int) -> int:
    return offset + BLOCK + (size + BLOCK - 1) // BLOCK * BLOCK


class RangeReader:
    """HTTP range requests over one kept-alive connection, with retries and resume."""

    def __init__(self, url: str, timeout: float = 30.0, retries: int = 5):
        self.url = urllib.parse.urlsplit(url)
        self.timeout, self.retries, self.conn = timeout, retries, None

    def read(self, start: int, length: int) -> bytes:
        data = b""
        for attempt in range(self.retries):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(self.url.netloc, timeout=self.timeout)
                first = start + len(data)
                self.conn.request("GET", self.url.path, headers={"Range": f"bytes={first}-{start + length - 1}"})
                response = self.conn.getresponse()
                if response.status != 206:
                    response.read()
                    raise OSError(f"HTTP {response.status} for a range request")
                while len(data) < length:
                    chunk = response.read(min(65536, length - len(data)))
                    if not chunk:
                        break
                    data += chunk
                if len(data) >= length:
                    return data
                raise OSError("short read")
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt == self.retries - 1:
                    raise
                time.sleep(1 + attempt)
        return data

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def download_resumable(url: str, path: str, timeout: float = 30.0, retries: int = 8) -> None:
    """Plain GET that resumes from the bytes already on disk (``path + '.part'``)."""
    part = path + ".part"
    for attempt in range(retries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, \
                    open(part, "ab" if have and response.status == 206 else "wb") as fh:
                while chunk := response.read(65536):
                    fh.write(chunk)
            os.replace(part, path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(1 + attempt)


def fetch_cc_tracks(out_dir: str = "dataset/audio/jamendo_techno", tags: tuple[str, ...] = ("techno",),
                    n_tracks: int = 8, max_track_bytes: int = 1_500_000, max_total_bytes: int = 100_000_000,
                    max_seconds: float = 1500.0, log=print) -> list[str]:
    """Download up to ``n_tracks`` MP3s tagged with any of ``tags``. Returns the paths that exist afterwards."""
    os.makedirs(out_dir, exist_ok=True)
    deadline, total = time.time() + max_seconds, 0
    manifest = os.path.join(out_dir, "tracks.csv")
    existing = lambda: sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".mp3"))  # noqa: E731
    try:
        tsv = os.path.join(out_dir, "autotagging_genre.tsv")
        if not os.path.exists(tsv):
            log(f"fetching {TSV_URL}")
            download_resumable(TSV_URL, tsv)
        wanted = select_tracks(parse_genre_tsv(tsv), tags)
        have = {int(os.path.basename(p).split(".")[0]) for p in existing()}
        archives = Counter(tid % 100 for tid in wanted if tid not in have)
        log(f"{len(wanted)} tracks tagged {'/'.join(tags)}; {len(have)} already here")
        for archive, _ in archives.most_common():
            if len(have) >= n_tracks:
                break
            reader, offset = RangeReader(TAR_URL.format(archive)), 0
            log(f"walking archive {archive:02d} ({archives[archive]} wanted tracks)")
            try:
                while len(have) < n_tracks and time.time() < deadline and total < max_total_bytes:
                    header = parse_tar_header(reader.read(offset, BLOCK))
                    if header is None:
                        break
                    name, size, is_file = header
                    stem = os.path.basename(name).split(".")[0]
                    if is_file and stem.isdigit() and int(stem) in wanted and int(stem) not in have:
                        tid, n_bytes = int(stem), min(size, max_track_bytes)
                        data = reader.read(offset + BLOCK, n_bytes)
                        path = os.path.join(out_dir, f"{tid}.mp3")
                        with open(path, "wb") as fh:
                            fh.write(data)
                        new = not os.path.exists(manifest)
                        with open(manifest, "a", newline="") as fh:
                            writer = csv.writer(fh)
                            if new:
                                writer.writerow(["file", "track_id", "tags", "bytes", "truncated", "page", "licenses"])
                            writer.writerow([f"{tid}.mp3", tid, " ".join(wanted[tid]["tags"]), n_bytes,
                                             int(n_bytes < size), f"https://www.jamendo.com/track/{tid}", LICENSES_URL])
                        have.add(tid)
                        total += n_bytes
                        log(f"  {tid}.mp3  {n_bytes / 1e6:.1f} MB  [{' '.join(wanted[tid]['tags'])}]")
                    offset = next_header_offset(offset, size)
            finally:
                reader.close()
            if time.time() >= deadline or total >= max_total_bytes:
                log("stopping: time or size budget reached")
                break
    except Exception as error:  # noqa: BLE001 - the download is best effort by design
        log(f"download stopped ({type(error).__name__}: {error}); keeping what is already on disk")
    return existing()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="dataset/audio/jamendo_techno")
    parser.add_argument("--tags", default="techno", help="comma-separated MTG-Jamendo genre tags")
    parser.add_argument("--n-tracks", type=int, default=8)
    parser.add_argument("--max-track-mb", type=float, default=1.5, help="keep only the first N MB of each MP3")
    parser.add_argument("--max-total-mb", type=float, default=100.0)
    parser.add_argument("--max-minutes", type=float, default=25.0)
    args = parser.parse_args()
    paths = fetch_cc_tracks(args.out_dir, tuple(args.tags.split(",")), args.n_tracks,
                            int(args.max_track_mb * 1e6), int(args.max_total_mb * 1e6), args.max_minutes * 60)
    print(f"{len(paths)} tracks in {args.out_dir}")


if __name__ == "__main__":
    main()
