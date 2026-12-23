"""ScanObjectNN (Uy et al., ICCV 2019): real indoor scans, 15 classes.

Getting the data needs the authors' terms form (ScanNet terms): never put the files or the
download URL in this public repo. The URL is read from wherever the caller keeps it (a Kaggle
Secret on Kaggle).

The release is one 13 GB zip holding every split; we need 4 files (~380 MB) of the main split:
  OBJ_BG     objects with their real background clutter
  PB_T50_RS  the hardest, most reported variant: box shifted, rotated and scaled
fetch() reads just those members over HTTP range requests; zipfile checks each member's CRC32.
"""

import http.client
import io
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

MEMBERS = {
    "obj_bg": ("main_split/training_objectdataset.h5", "main_split/test_objectdataset.h5"),
    "pb_t50_rs": ("main_split/training_objectdataset_augmentedrot_scale75.h5", "main_split/test_objectdataset_augmentedrot_scale75.h5"),
}


class _HTTPRange(io.RawIOBase):
    """A remote file that zipfile can seek in: every read is one HTTP range request."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):  # servers drop long reads now and then; a range is safe to repeat
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    assert r.status == 206, f"server ignored the range request (HTTP {r.status})"
                    data = r.read()
                break
            except (http.client.IncompleteRead, OSError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(zip_url, out_dir):
    """Copy the 4 needed .h5 files out of the remote zip into out_dir/<variant>/."""
    z = zipfile.ZipFile(io.BufferedReader(_HTTPRange(zip_url), 8 << 20))
    for variant, names in MEMBERS.items():
        for name in names:
            dest = Path(out_dir) / variant / Path(name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open("h5_files/" + name) as src, open(dest, "wb") as dst:  # CRC checked at the end of src
                shutil.copyfileobj(src, dst, 8 << 20)
            print(f"{dest}: {dest.stat().st_size / 1e6:.1f} MB")
