"""Fetch single members of a Kaggle dataset's zip without downloading the whole archive.

The Kaggle API's dataset download is a redirect to a cloud-storage URL that accepts HTTP Range requests, so the
zip's central directory and then only the wanted members can be read remotely: one API call in all, instead of one
(rate-limited) call per file with `kaggle datasets download -f`.

Needs the Kaggle package (its credentials) only for `dataset_url`; reading members needs `requests`.

    python scripts/kaggle_zip.py asimandia/rogii-wellbore-train --list | head
    python scripts/kaggle_zip.py asimandia/rogii-wellbore-train --out dir --files names.txt --threads 8
"""
import argparse
import io
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests


def dataset_url(dataset):
    """Signed storage URL of the dataset's zip (one Kaggle API call)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    api = KaggleApi()
    api.authenticate()
    owner, slug = dataset.split("/")
    with api.build_kaggle_client() as kaggle:
        req = ApiDownloadDatasetRequest()
        req.owner_slug, req.dataset_slug = owner, slug
        resp = kaggle.datasets.dataset_api_client.download_dataset(req)
        url = resp.url
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    return url


class HttpFile(io.RawIOBase):
    """Read-only, seekable file over HTTP Range requests (blocks of `block` bytes, a small LRU of blocks)."""

    def __init__(self, url, block=8 << 20, cache=4, session=None):
        self.url, self.block, self.cache = url, block, cache
        self.s = session or requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos, self.blocks, self.order = 0, {}, []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, k):
        if k not in self.blocks:
            a, b = k * self.block, min(self.size, (k + 1) * self.block) - 1
            for t in range(6):
                try:
                    r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                    r.raise_for_status()
                    data = r.content
                    if len(data) == b - a + 1:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2 * (t + 1))
            else:
                raise IOError(f"range {a}-{b} failed")
            self.blocks[k] = data
            self.order.append(k)
            if len(self.order) > self.cache:
                self.blocks.pop(self.order.pop(0), None)
        return self.blocks[k]

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        k, o = divmod(self.pos, self.block)
        data = self._block(k)[o:o + len(buf)]
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


class RemoteZip:
    """zipfile.ZipFile over HttpFile, one handle per thread (zipfile objects are not thread-safe)."""

    def __init__(self, url):
        self.url = url
        self.local = threading.local()
        self.names = {i.filename: i for i in self.zf().infolist()}

    def zf(self):
        z = getattr(self.local, "zf", None)
        if z is None:
            z = self.local.zf = zipfile.ZipFile(HttpFile(self.url))
        return z

    def extract(self, name, dest):
        if os.path.exists(dest) and os.path.getsize(dest) == self.names[name].file_size:
            return dest, 0
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        tmp = f"{dest}.part{threading.get_ident()}"
        with self.zf().open(self.names[name]) as src, open(tmp, "wb") as f:
            while True:
                b = src.read(4 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, dest)
        return dest, self.names[name].compress_size


def fetch_many(rz, names, out, threads=8, log_every=100):
    t0, n, nbytes, bad = time.time(), 0, 0, []

    def job(nm):
        try:
            return nm, rz.extract(nm, os.path.join(out, nm))[1], None
        except Exception as ex:  # noqa: BLE001
            return nm, 0, repr(ex)[:200]

    with ThreadPoolExecutor(threads) as ex:
        for nm, sz, err in ex.map(job, names):
            n += 1
            nbytes += sz
            if err:
                bad.append((nm, err))
            if n % log_every == 0:
                dt = time.time() - t0
                print(f"  {n}/{len(names)} files, {nbytes / 1e9:.2f} GB, {nbytes / 1e6 / max(dt, 1e-6):.0f} MB/s, "
                      f"failed {len(bad)}", flush=True)
    print(f"  fetched {n} files, {nbytes / 1e9:.2f} GB in {time.time() - t0:.0f} s, failed {len(bad)} {bad[:3]}",
          flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--files", help="text file with one member name per line")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    url = dataset_url(a.dataset)
    rz = RemoteZip(url)
    print(f"{len(rz.names)} members, archive {HttpFile(url).size / 1e9:.1f} GB", file=sys.stderr, flush=True)
    if a.list:
        for nm, i in rz.names.items():
            print(f"{nm}\t{i.file_size}\t{i.compress_size}")
        return
    names = [ln.strip() for ln in open(a.files) if ln.strip()]
    fetch_many(rz, names, a.out, a.threads)


if __name__ == "__main__":
    main()
