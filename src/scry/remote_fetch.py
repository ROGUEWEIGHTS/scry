# Depends on: __future__, concurrent.futures, json, typing, urllib.request, numpy.
# Provides: Pure-CPU zero-download HTTP-206 safetensors range fetcher (`RemoteSafetensors`, `decode_tensor_bytes`) for remote Hugging Face model auditing without downloading full checkpoints.
"""Pure-CPU zero-download HTTP-206 safetensors range fetcher for scry."""

from __future__ import annotations

import concurrent.futures
import json
from typing import Any
import urllib.request

import numpy as np

_CHUNK_BYTES = 32 * 1024 * 1024


def decode_tensor_bytes(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw safetensors bytes (`BF16`, `F32`, `F16`) into a float32 NumPy array."""
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype {dtype!r}")


class RemoteSafetensors:
    """Zero-download HTTP-206 safetensors client (uses optional keep-alive client if installed)."""

    def __init__(self, repo: str, subdir: str = "", max_workers: int = 6) -> None:
        self.repo, self.subdir, self.max_workers = repo, subdir, max_workers
        self._cli = None
        try:
            from loom.pack.remote_http import RemoteRangeClient
            self._cli = RemoteRangeClient(repo)
        except Exception:
            self._cli = None
        self.cfg: dict[str, Any] = self._fetch_json("config.json")
        self.wmap: dict[str, str] = {}
        self.hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
        self._load_index()

    def _get(self, rel: str, s: int | None = None, e: int | None = None) -> bytes:
        path = f"{self.subdir}{rel}"
        if self._cli is not None and s is not None and e is not None:
            return self._cli.fetch_many_ranges([("x", path, s, e)], max_workers=1)["x"]
        url = f"https://huggingface.co/{self.repo}/resolve/main/{path}"
        hdrs = {"User-Agent": "scry-remote/0.5"}
        if s is not None and e is not None:
            hdrs["Range"] = f"bytes={s}-{e}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=45) as r:
            return r.read()

    def _fetch_json(self, rel: str) -> dict[str, Any]:
        if self._cli is not None and self.subdir == "":
            return self._cli.fetch_json(rel)
        return json.loads(self._get(rel).decode("utf-8"))

    def _load_index(self) -> None:
        for name in ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"):
            try:
                self.wmap = self._fetch_json(name)["weight_map"]
                return
            except Exception:
                pass
        for sf in ("model.safetensors", "diffusion_pytorch_model.safetensors"):
            try:
                _, hdr = self.header(sf)
                self.wmap = {k: sf for k in hdr if k != "__metadata__"}
                return
            except Exception:
                pass
        raise RuntimeError(f"No safetensors index or single shard found for {self.repo}/{self.subdir}")

    def header(self, shard: str) -> tuple[int, dict[str, Any]]:
        if shard not in self.hdrs:
            if self._cli is not None:
                self.hdrs[shard] = self._cli.fetch_safetensors_header(f"{self.subdir}{shard}")
            else:
                n = int.from_bytes(self._get(shard, 0, 7), "little")
                self.hdrs[shard] = (8 + n, json.loads(self._get(shard, 8, 8 + n - 1).decode("utf-8")))
        return self.hdrs[shard]

    def fetch(self, keys: list[str]) -> dict[str, np.ndarray]:
        tasks, counts, metas = [], {}, {}
        for k in keys:
            if k not in self.wmap:
                continue
            sh = self.wmap[k]
            base, hdr = self.header(sh)
            meta = hdr[k]
            metas[k] = meta
            b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            ci, pos = 0, b0
            while pos < b1:
                end = min(pos + _CHUNK_BYTES, b1)
                tasks.append(((k, ci), f"{self.subdir}{sh}", base + pos, base + end - 1))
                pos, ci = end, ci + 1
            counts[k] = ci
        if self._cli is not None:
            raws = self._cli.fetch_many_ranges(tasks, max_workers=self.max_workers)
        else:
            raws = {}
            def _do(t):
                tag, pth, s, e = t
                return tag, self._get(pth[len(self.subdir):], s, e)
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                for tag, buf in ex.map(_do, tasks):
                    raws[tag] = buf
        return {
            k: decode_tensor_bytes(
                raws[(k, 0)] if counts[k] == 1 else b"".join(raws[(k, i)] for i in range(counts[k])),
                str(m["dtype"]), tuple(int(x) for x in m["shape"]),
            )
            for k, m in metas.items()
        }

    def fetch_rows(self, key: str, starts: list[int], rows_per_band: int) -> np.ndarray:
        """Fetch stratified contiguous row bands from a large `[V, D]` embedding or output-head matrix."""
        sh = self.wmap[key]
        base, hdr = self.header(sh)
        meta = hdr[key]
        dt, (v, d) = str(meta["dtype"]), (int(meta["shape"][0]), int(meta["shape"][1]))
        bpe = 2 if dt in ("BF16", "F16") else 4
        b0 = int(meta["data_offsets"][0])
        tasks = []
        for i, r0 in enumerate(starts):
            rc = min(r0, max(0, v - rows_per_band))
            s = base + b0 + rc * d * bpe
            tasks.append((i, f"{self.subdir}{sh}", s, s + rows_per_band * d * bpe - 1))
        if self._cli is not None:
            raws = self._cli.fetch_many_ranges(tasks, max_workers=self.max_workers)
        else:
            raws = {i: self._get(pth[len(self.subdir):], s, e) for i, pth, s, e in tasks}
        return np.concatenate([decode_tensor_bytes(raws[i], dt, (rows_per_band, d)) for i in range(len(tasks))], axis=0)

    def close(self) -> None:
        if self._cli is not None:
            self._cli.close()
