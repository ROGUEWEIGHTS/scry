# Depends on: __future__, concurrent.futures, json, math, os, pathlib, threading, typing, urllib.error, urllib.parse, urllib.request, numpy.
# Provides: Pure-CPU zero-download HTTP-206 safetensors range fetcher (`RemoteSafetensors`, `decode_tensor_bytes`) with strict range/dtype/byte-cap validation and redirect-safe auth.
"""Pure-CPU zero-download HTTP-206 safetensors range fetcher for scry."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
from pathlib import Path
import threading
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

_CHUNK_BYTES = 32 * 1024 * 1024
_MAX_META_BYTES = 64 * 1024 * 1024
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
_QUANT_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "U8", "I8", "I16", "I32", "I64", "U16", "U32", "U64"})


class _NotFoundError(RuntimeError):
    """Internal sentinel for HTTP 404 during index/shard discovery."""


def _resolve_hf_token() -> str | None:
    """Resolve optional Hugging Face token from environment or standard cache file."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(env_key, "").strip()
        if tok:
            return tok
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    try:
        if tok_file.is_file():
            tok = tok_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    except OSError:
        pass
    return None


def _itemsize_for_dtype(dtype: str) -> int:
    if dtype in _DTYPE_BYTES:
        return _DTYPE_BYTES[dtype]
    if dtype in _QUANT_DTYPES:
        raise ValueError(
            f"Unsupported quantized/packed safetensors dtype {dtype!r}; "
            "scry remote auditing currently requires floating-point (BF16/F16/F32) weights."
        )
    raise ValueError(f"Unsupported safetensors dtype {dtype!r}")


def decode_tensor_bytes(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw safetensors bytes (`BF16`, `F32`, `F16`) into a float32 NumPy array."""
    bpe = _itemsize_for_dtype(dtype)
    expected = math.prod(shape) * bpe if shape else bpe
    if len(raw) != expected:
        raise ValueError(f"Tensor byte length mismatch for dtype={dtype!r}, shape={shape}: got {len(raw)}, expected {expected}")
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)


def _validate_tensor_meta(key: str, meta: dict[str, Any]) -> tuple[str, tuple[int, ...], int, int, int]:
    dt = str(meta.get("dtype", ""))
    bpe = _itemsize_for_dtype(dt)
    shape = tuple(int(x) for x in meta.get("shape", ()))
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(f"Invalid tensor shape {shape!r} for key {key!r}")
    offsets = meta.get("data_offsets")
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
        raise ValueError(f"Invalid data_offsets {offsets!r} for key {key!r}")
    b0, b1 = int(offsets[0]), int(offsets[1])
    expected = math.prod(shape) * bpe
    if b0 < 0 or b1 < b0 or (b1 - b0) != expected:
        raise ValueError(f"Invalid byte span [{b0}, {b1}) for key {key!r} (expected {expected} bytes)")
    return dt, shape, b0, b1, bpe


class RemoteSafetensors:
    """Zero-download HTTP-206 safetensors client with strict range, dtype, and cumulative byte guards."""

    def __init__(
        self,
        repo: str,
        subdir: str = "",
        max_workers: int = 6,
        revision: str = "main",
        *,
        anonymous: bool = False,
        max_bytes: int = 0,
    ) -> None:
        clean_sub = subdir.strip("/")
        self.repo = repo.strip()
        self.revision = str(revision or "main")
        self.subdir = f"{clean_sub}/" if clean_sub else ""
        self.max_workers = max(1, int(max_workers))
        self.anonymous = bool(anonymous)
        self.max_bytes = max(0, int(max_bytes))
        self.bytes_fetched: int = 0
        self._lock = threading.Lock()
        self._token: str | None = None if self.anonymous else _resolve_hf_token()
        self._cli = None
        if not self.anonymous and self.max_bytes == 0 and self.revision == "main":
            try:
                from loom.pack.remote_http import RemoteRangeClient
                self._cli = RemoteRangeClient(self.repo)
            except Exception:
                self._cli = None
        self.cfg: dict[str, Any] = self._fetch_json("config.json")
        self.wmap: dict[str, str] = {}
        self.hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
        self._load_index()

    def __enter__(self) -> RemoteSafetensors:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _check_budget(self, planned: int) -> None:
        if self.max_bytes > 0:
            with self._lock:
                if self.bytes_fetched + planned > self.max_bytes:
                    raise RuntimeError(
                        f"Remote download cap exceeded for {self.repo}: "
                        f"requested {planned / (1024 * 1024):.1f} MB would exceed limit {self.max_bytes / (1024 * 1024):.1f} MB."
                    )

    def _add_bytes(self, n: int) -> None:
        with self._lock:
            self.bytes_fetched += n
            if self.max_bytes > 0 and self.bytes_fetched > self.max_bytes:
                raise RuntimeError(f"Remote download cap ({self.max_bytes} bytes) exceeded for {self.repo}")

    def _get(self, rel: str, s: int | None = None, e: int | None = None, *, max_len: int = _MAX_META_BYTES) -> bytes:
        path = f"{self.subdir}{rel}"
        is_range = s is not None and e is not None
        expected = 0
        if is_range:
            if s < 0 or e < s:
                raise ValueError(f"Invalid byte range [{s}, {e}] for {path}")
            expected = e - s + 1
            self._check_budget(expected)
        if self._cli is not None and is_range:
            buf = self._cli.fetch_many_ranges([("x", path, s, e)], max_workers=1)["x"]
            if len(buf) != expected:
                raise RuntimeError(f"Range length mismatch for {self.repo}/{path}: got {len(buf)}, expected {expected}")
            self._add_bytes(len(buf))
            return buf

        rev_q = urllib.parse.quote(self.revision, safe="")
        path_q = urllib.parse.quote(path, safe="/")
        url = f"https://huggingface.co/{self.repo}/resolve/{rev_q}/{path_q}"
        req = urllib.request.Request(url, headers={"User-Agent": "scry-remote/0.6"})
        if self._token:
            req.add_unredirected_header("Authorization", f"Bearer {self._token}")
        if is_range:
            req.add_header("Range", f"bytes={s}-{e}")
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                status = getattr(r, "status", 206 if is_range else 200)
                if is_range:
                    if status != 206:
                        raise RuntimeError(
                            f"Server ignored HTTP Range request for {self.repo}/{path} (status {status}; refusing full-file read)"
                        )
                    buf = r.read(expected + 1)
                    if len(buf) != expected:
                        raise RuntimeError(f"Range length mismatch for {self.repo}/{path}: got {len(buf)}, expected {expected}")
                else:
                    cap = max_len
                    if self.max_bytes > 0:
                        with self._lock:
                            cap = min(cap, max(0, self.max_bytes - self.bytes_fetched))
                    buf = r.read(cap + 1)
                    if len(buf) > cap:
                        raise RuntimeError(f"Metadata file {self.repo}/{path} exceeded {cap} byte limit")
                self._add_bytes(len(buf))
                return buf
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise _NotFoundError(f"HTTP 404 fetching {self.repo}/{path}") from exc
            hint = " (set HF_TOKEN for gated repos)" if exc.code in (401, 403) else ""
            raise RuntimeError(f"HTTP {exc.code} fetching {self.repo}/{path}{hint}") from exc

    def _fetch_json(self, rel: str) -> dict[str, Any]:
        if self._cli is not None and self.subdir == "":
            try:
                data = self._cli.fetch_json(rel)
            except Exception as exc:
                if "404" in str(exc):
                    raise _NotFoundError(str(exc)) from exc
                raise
            self._add_bytes(len(json.dumps(data).encode("utf-8")))
            return data
        return json.loads(self._get(rel).decode("utf-8"))

    def _load_index(self) -> None:
        for name in ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"):
            try:
                idx = self._fetch_json(name)
                if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
                    raise RuntimeError(f"Malformed safetensors index {name} in {self.repo}")
                self.wmap = idx["weight_map"]
                return
            except _NotFoundError:
                continue
        for sf in ("model.safetensors", "diffusion_pytorch_model.safetensors"):
            try:
                _, hdr = self.header(sf)
                self.wmap = {k: sf for k in hdr if k != "__metadata__"}
                return
            except _NotFoundError:
                continue
        raise RuntimeError(f"No safetensors index or single shard found for {self.repo}/{self.subdir}")

    def header(self, shard: str) -> tuple[int, dict[str, Any]]:
        if shard not in self.hdrs:
            if self._cli is not None:
                try:
                    base, hdr = self._cli.fetch_safetensors_header(f"{self.subdir}{shard}")
                except Exception as exc:
                    if "404" in str(exc):
                        raise _NotFoundError(str(exc)) from exc
                    raise
                self._add_bytes(base)
                self.hdrs[shard] = (base, hdr)
            else:
                n = int.from_bytes(self._get(shard, 0, 7), "little")
                if n <= 0 or n > _MAX_META_BYTES:
                    raise RuntimeError(f"Invalid safetensors header length {n} for {self.repo}/{shard}")
                self.hdrs[shard] = (8 + n, json.loads(self._get(shard, 8, 8 + n - 1).decode("utf-8")))
        return self.hdrs[shard]

    def tensor_shape(self, key: str) -> tuple[int, ...]:
        """Return tensor shape from shard header without downloading tensor weights."""
        _, hdr = self.header(self.wmap[key])
        return tuple(int(x) for x in hdr[key]["shape"])

    def fetch(self, keys: list[str]) -> dict[str, np.ndarray]:
        tasks, counts, specs = [], {}, {}
        planned_bytes = 0
        seen: set[str] = set()
        for k in keys:
            if k in seen or k not in self.wmap:
                continue
            seen.add(k)
            sh = self.wmap[k]
            base, hdr = self.header(sh)
            dt, shape, b0, b1, _ = _validate_tensor_meta(k, hdr[k])
            specs[k] = (dt, shape)
            planned_bytes += b1 - b0
            ci, pos = 0, b0
            while pos < b1:
                end = min(pos + _CHUNK_BYTES, b1)
                tasks.append(((k, ci), f"{self.subdir}{sh}", base + pos, base + end - 1))
                pos, ci = end, ci + 1
            counts[k] = ci
        if not tasks:
            return {}
        self._check_budget(planned_bytes)
        if self._cli is not None:
            raws = self._cli.fetch_many_ranges(tasks, max_workers=self.max_workers)
            self._add_bytes(sum(len(v) for v in raws.values()))
        else:
            raws = {}
            def _do(t: tuple[tuple[str, int], str, int, int]) -> tuple[tuple[str, int], bytes]:
                tag, pth, s, e = t
                return tag, self._get(pth[len(self.subdir):], s, e)
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                for tag, buf in ex.map(_do, tasks):
                    raws[tag] = buf
        return {
            k: decode_tensor_bytes(
                raws[(k, 0)] if counts[k] == 1 else b"".join(raws[(k, i)] for i in range(counts[k])),
                specs[k][0], specs[k][1],
            )
            for k in specs
        }

    def fetch_rows(self, key: str, starts: list[int], rows_per_band: int) -> np.ndarray:
        """Fetch stratified contiguous row bands from a large `[V, D]` embedding or output-head matrix."""
        sh = self.wmap[key]
        base, hdr = self.header(sh)
        dt, shape, b0, _, bpe = _validate_tensor_meta(key, hdr[key])
        if len(shape) != 2:
            raise ValueError(f"Expected 2D matrix for fetch_rows({key!r}), got shape {shape}")
        v, d = shape
        eff_rows = min(int(rows_per_band), v)
        if eff_rows <= 0 or not starts:
            return np.zeros((0, d), dtype=np.float32)
        tasks = []
        for i, r0 in enumerate(starts):
            rc = int(r0)
            if rc < 0 or rc + eff_rows > v:
                raise ValueError(f"Row band [{rc}, {rc + eff_rows}) out of bounds for {key!r} with vocab {v}")
            s = base + b0 + rc * d * bpe
            tasks.append((i, f"{self.subdir}{sh}", s, s + eff_rows * d * bpe - 1))
        self._check_budget(len(tasks) * eff_rows * d * bpe)
        if self._cli is not None:
            raws = self._cli.fetch_many_ranges(tasks, max_workers=self.max_workers)
            self._add_bytes(sum(len(v_b) for v_b in raws.values()))
        else:
            raws = {i: self._get(pth[len(self.subdir):], s, e) for i, pth, s, e in tasks}
        return np.concatenate([decode_tensor_bytes(raws[i], dt, (eff_rows, d)) for i in range(len(tasks))], axis=0)

    def close(self) -> None:
        if self._cli is not None:
            self._cli.close()
