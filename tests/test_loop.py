# Depends on: contextlib, io, json, numpy, pathlib, scry, tempfile, unittest.
# Provides: Synthetic checks for loop geometry, packed expert tensors and CLI mode isolation.
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scry import cli  # Registers the scry shared tensor reader.
from scry.loop_math import compare_updates, decode, routing
from scry.loop_scan import layout, projection
from scry.options import parse_args


class LoopTests(unittest.TestCase):
    def test_decode(self):
        codes = np.array([[0, 1, 56, 126, 254] + [0]*123 + [184]], dtype=np.uint8)
        x = decode(codes, np.array([2, 3], dtype=np.float32))
        np.testing.assert_equal(x[0, [0, 1, 2, 3, 4, 128]], [0, 1/256, 2, 896, -896, -3])
        for nan in (127, 255):
            with self.assertRaises(ValueError):
                decode(np.array([[nan]], dtype=np.uint8), np.ones(1))

    def test_fused_experts(self):
        codes = np.full((2, 2, 128, 129), 56, dtype=np.uint8)
        scales = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
        header = {}
        data = b""
        for key, array, dtype in [("weight_codes", codes, "F8_E4M3"), ("weight_scale", scales, "F32")]:
            header["model.example." + key] = dict(shape=array.shape, dtype=dtype,
                                                  data_offsets=[len(data), len(data)+array.nbytes])
            data += array.tobytes()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            raw = json.dumps(header).encode()
            (path/"model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + data)
            result = projection(path, "example", dict(shape=list(codes.shape), grouped=True))
            expected = np.sqrt(128*(128*scales[:,:,0]**2 + scales[:,:,1]**2))
            np.testing.assert_allclose(result["frobenius_by_group_and_part"], expected)

    def test_alignment(self):
        rows = compare_updates([[1,0], [0,0], [1,0]], [[-2,0], [1,0], [0,3]])
        self.assertEqual([r["cosine"] for r in rows], [-1, None, 0])
        self.assertEqual(rows[-1]["norms"], [1,3])
        self.assertEqual(routing([0,3,4], [4,3,6])["retained"], 2)
        with self.assertRaises(ValueError):
            routing([1,1], [2,3])
        with self.assertRaises(ValueError):
            compare_updates([[1,2]], [[1]])

    def test_mode(self):
        base = ["cli.py", "--model-dir", ".", "--loop"]
        with patch("sys.argv", base + ["--token-ids", "ids.json"]):
            self.assertEqual(parse_args()[1].token_ids, Path("ids.json"))
        for flag in ["--reuse-only", "--include-mlp", "--compare"]:
            with patch("sys.argv", base + [flag]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args()
        with self.assertRaises(ValueError):
            layout({"model_type":"other"})


if __name__ == "__main__":
    unittest.main()
