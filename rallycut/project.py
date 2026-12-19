"""Local, opt-in feature reuse. Human labels never feed the detector."""

import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import pose


def _source(video):
    stat = video.stat()
    return dict(path=str(video.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _create_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


class Project:
    def __init__(self, folder, video, meta, decode_format):
        self.folder = Path(folder).resolve()
        self.video = video
        self.source = _source(video)
        self.folder.mkdir(parents=True, exist_ok=True)
        manifest = self.folder / "project.json"
        self.cache = self.folder / "features.npz"
        self.labels = self.folder / "labels.json"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf8"))
            if not isinstance(data, dict) or data.get("format") != "rallycut/1":
                raise ValueError("Not a supported RallyCut project.")
            if data.get("source") != self.source:
                raise ValueError("Different or modified video. Choose another --project directory.")
        else:
            if any(self.folder.iterdir()):
                raise ValueError("A new --project needs an empty directory.")
            _create_json(manifest, dict(
                format="rallycut/1", source=self.source, duration=meta["duration"],
                fps=str(meta["fps"]), audio=meta["audio"],
            ))
        # Bump the feature version for changes to preprocessing or audio extraction.
        self.key = json.dumps(dict(
            version=1, source=self.source, model=pose.SHA, fps=pose.FPS,
            decode=decode_format, audio=meta["audio"],
        ), sort_keys=True)

    def load(self):
        if not self.cache.is_file():
            return None
        try:
            with np.load(self.cache, allow_pickle=False) as saved:
                if saved["key"].item() != self.key:
                    return None
                rows, offsets = saved["poses"], saved["offsets"]
                thumbs, hits = saved["thumbnails"], saved["hits"]
            n = len(hits)
            if not (
                n and hits.shape == (n,) and hits.dtype == np.float64
                and thumbs.shape == (n, 20, 20, 3) and thumbs.dtype == np.uint8
                and rows.shape == (len(rows), 56) and rows.dtype == np.float32
                and offsets.shape == (n + 1,) and offsets.dtype == np.int64
                and offsets[0] == 0 and offsets[-1] == len(rows)
                and np.all(offsets[:-1] <= offsets[1:])
                and np.isfinite(rows).all() and np.isfinite(hits).all()
            ):
                return None
            return np.split(rows, offsets[1:-1]), list(thumbs), hits
        except (BadZipFile, EOFError, KeyError, TypeError, ValueError):
            return None

    def save(self, poses, thumbnails, hits):
        if _source(self.video) != self.source:
            raise ValueError("Source video changed during analysis.")
        # Repeated offsets represent frames without any detected people.
        offsets = np.cumsum([0, *map(len, poses)], dtype=np.int64)
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            dest = Path(tmp) / self.cache.name
            np.savez(dest, key=self.key, poses=np.concatenate(poses), offsets=offsets,
                     thumbnails=np.asarray(thumbnails), hits=hits)
            os.replace(dest, self.cache)

    def seed_labels(self, spans):
        if self.labels.exists():
            return
        rallies = [
            dict(start=a, end=b, reviewed=False, server=None, winner=None,
                 score_after=None, change_ends=None)
            for a, b in spans
        ]
        _create_json(self.labels, dict(version=1, discipline=None, rallies=rallies))
