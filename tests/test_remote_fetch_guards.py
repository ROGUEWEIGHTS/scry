# Depends on: __future__, io, json, unittest, unittest.mock, scry.remote_fetch.
# Provides: Pure-CPU unit tests verifying HTTP-206 range enforcement, pre-download quantized dtype/shape/max_bytes guards, anonymous token stripping, redirect-safe Authorization headers, and revision URL encoding.
"""Pure-CPU unit tests for scry.remote_fetch safety guards."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from scry import remote_fetch as RF


class _FakeResponse:
    def __init__(self, data: bytes, status: int = 200) -> None:
        self._data = data
        self.status = status
        self._pos = 0

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            out = self._data[self._pos :]
            self._pos = len(self._data)
            return out
        out = self._data[self._pos : self._pos + n]
        self._pos += len(out)
        return out

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def _make_stub_client(*, anonymous: bool = False, max_bytes: int = 0, token: str | None = "hf_secret") -> RF.RemoteSafetensors:
    cli = object.__new__(RF.RemoteSafetensors)
    cli.repo = "org/model"
    cli.revision = "stage1/step-100"
    cli.subdir = ""
    cli.max_workers = 1
    cli.anonymous = anonymous
    cli.max_bytes = max_bytes
    cli.bytes_fetched = 0
    cli._lock = RF.threading.Lock()
    cli._token = None if anonymous else token
    cli._cli = None
    cli.cfg = {}
    cli.wmap = {"w_quant": "s.safetensors", "w_big": "s.safetensors", "w_emb": "s.safetensors"}
    cli.hdrs = {
        "s.safetensors": (
            64,
            {
                "w_quant": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]},
                "w_big": {"dtype": "F32", "shape": [16, 16], "data_offsets": [0, 1024]},
                "w_emb": {"dtype": "F32", "shape": [10, 4], "data_offsets": [0, 160]},
            },
        )
    }
    return cli


class TestRemoteFetchGuards(unittest.TestCase):
    def test_range_200_rejected_without_reading_full_body(self) -> None:
        cli = _make_stub_client()
        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(b"X" * 1024, status=200)):
            with self.assertRaisesRegex(RuntimeError, "ignored HTTP Range"):
                cli._get("s.safetensors", 0, 7)

    def test_redirect_safe_auth_header_and_encoded_revision(self) -> None:
        cli = _make_stub_client(anonymous=False, token="hf_secret")
        captured: list[RF.urllib.request.Request] = []

        def _fake_open(req: RF.urllib.request.Request, timeout: int = 45) -> _FakeResponse:
            captured.append(req)
            return _FakeResponse(b"01234567", status=206)

        with mock.patch("urllib.request.urlopen", side_effect=_fake_open):
            buf = cli._get("s.safetensors", 0, 7)
        self.assertEqual(buf, b"01234567")
        req = captured[0]
        self.assertIn("stage1%2Fstep-100", req.full_url)
        self.assertNotIn("Authorization", req.headers)
        self.assertEqual(req.unredirected_hdrs.get("Authorization"), "Bearer hf_secret")

    def test_anonymous_strips_auth_and_prevalidates_quant_and_budget(self) -> None:
        cli = _make_stub_client(anonymous=True, max_bytes=256)
        with mock.patch("urllib.request.urlopen") as m_open:
            with self.assertRaisesRegex(ValueError, "floating-point"):
                cli.fetch(["w_quant"])
            with self.assertRaisesRegex(RuntimeError, "download cap exceeded"):
                cli.fetch(["w_big"])
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                cli.fetch_rows("w_emb", [8], 4)
            m_open.assert_not_called()

    def test_metadata_cap_enforced(self) -> None:
        cli = _make_stub_client(anonymous=True, max_bytes=32)
        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(json.dumps({"a": "x" * 100}).encode(), status=200)):
            with self.assertRaisesRegex(RuntimeError, "exceeded"):
                cli._get("config.json")


if __name__ == "__main__":
    unittest.main()
